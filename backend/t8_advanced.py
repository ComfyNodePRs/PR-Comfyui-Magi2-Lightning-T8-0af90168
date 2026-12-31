"""ComfyUI SamplerCustomAdvanced adapter for a streamed joint MAGI-2 model.

A single DiT call predicts both velocities. The selected ComfyUI Euler
integrator advances them on different shifted clocks. Its independent
variable is the actual clock of that modality, not the other stream's time.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

# The most expensive operation is the double-precision displacement in
# ComfyUI Euler. Bound it even for long high-resolution video latents.
_EULER_ELEMENTS = 4*1024**2


class JointClock:
    """BasicScheduler generates the unshifted time; the DiT owns both shifts."""
    def __init__(self):
        self.sigma_min = torch.tensor(0., device="cpu")
        self.sigma_max = torch.tensor(1., device="cpu")
        self.sigmas = torch.linspace(0., 1., 1001, device="cpu")[1:]

    @staticmethod
    def timestep(sigma):
        return sigma

    @staticmethod
    def sigma(timestep):
        return timestep

    @staticmethod
    def percent_to_sigma(percent):
        return 1. - min(1., max(0., float(percent)))


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    seconds: float
    fps: float

    def shapes(self):
        from .sampler import lengths
        if (type(self.width) is not int or type(self.height) is not int
                or min(self.width,self.height) < 32 or self.width % 16 or self.height % 16
                or not math.isfinite(self.seconds) or not 0 < self.seconds <= 30.):
            raise ValueError("需要 MAGI-2 支持的分辨率与时长，宽高为 16 的倍数。")
        t,a = lengths(self.seconds,self.fps)
        return ((1,48,t,self.height//16,self.width//16),(1,64,a))

    def parts(self, pair):
        if not getattr(pair, "is_nested", False):
            raise TypeError("请连接配套的 MAGI-2 联合音视频 LATENT 与 NOISE。")
        tensors = tuple(pair.unbind())
        if len(tensors)!=2 or any(not isinstance(x,torch.Tensor) or tuple(x.shape)!=shape
                                 or not x.is_floating_point() or x.layout!=torch.strided
                                 for x,shape in zip(tensors,self.shapes())):
            raise ValueError("联合音视频张量尺寸不匹配，请核对宽度、高度、时长与帧率。")
        return tensors

    def empty(self):
        from comfy.nested_tensor import NestedTensor
        return {"samples":NestedTensor([torch.zeros(x,dtype=torch.float32,device="cpu") for x in self.shapes()]),
                "t8_magi2_layout":self}


def nested(video,audio):
    from comfy.nested_tensor import NestedTensor
    return NestedTensor([video,audio.transpose(1,2).contiguous()])


def layout_of(latent):
    layout = latent.get("t8_magi2_layout") if isinstance(latent,dict) else None
    if not isinstance(layout,Layout):
        raise ValueError("请连接 T8 联合采样准备输出的 LATENT。")
    layout.parts(latent.get("samples"))
    return layout


class SeparateNoise:
    """Preserve the seed convention used by the upstream joint sampler."""
    def __init__(self, seed):
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("需要 64 位无符号种子。")
        self.seed = seed

    def generate_noise(self, latent):
        from .sampler import _noise
        v,a = layout_of(latent).shapes()
        return nested(_noise(v[1:],self.seed,"base_video","cpu")[None],
                      _noise((a[2],a[1]),self.seed,"base_audio","cpu")[None])


def clock(sigmas):
    if (not isinstance(sigmas,torch.Tensor) or sigmas.ndim!=1 or not sigmas.is_floating_point()
            or not 2<=len(sigmas)<=101):
        raise ValueError("SIGMAS 需要 1–100 步的一维时间表。")
    t = sigmas.detach().to(device="cpu",dtype=torch.float32,copy=True).contiguous()
    if (not torch.isfinite(t).all().item() or not (t[:-1]>t[1:]).all().item()
            or t[0]>1 or t[-1]!=0):
        raise ValueError("MAGI-2 需要从不超过 1 严格递减到 0 的时间表。推荐 BasicScheduler 的 normal。")
    return t


def select_euler(sampler):
    from comfy.k_diffusion.sampling import sample_euler
    op = getattr(sampler,"sampler_function",None)
    if (op is not sample_euler or getattr(sampler,"extra_options",None)
            or getattr(sampler,"inpaint_options",None)):
        raise ValueError("MAGI-2 需要双时间表，请将 KSamplerSelect 设置为 euler，不支持额外随机项或其他求解器。")
    return op


def increment(euler, velocity, pair):
    """Run Comfy Euler in coordinates relative to the current latent.

    Starting from zero avoids losing small updates to cancellation in
    to_d(x, sigma, denoised). The product sigma * velocity fits exactly
    in float64 for two float32 inputs. Round the displacement to the
    original velocity dtype before adding it, just as in the native path.
    """
    if velocity.numel()>_EULER_ELEMENTS:
        # Euler has no state or stochastic term, so independent spatial
        # or temporal slices have the same update as the full tensor.
        axis=max(range(1,velocity.ndim),key=velocity.size)
        rows=max(1,_EULER_ELEMENTS//(velocity.numel()//velocity.size(axis)))
        out=torch.empty_like(velocity)
        for src,dst in zip(velocity.split(rows,axis),out.split(rows,axis)):
            dst.copy_(increment(euler,src,pair))
        return out
    def forecast(origin, sigma):
        return -(velocity.double()*sigma.reshape((-1,)+(1,)*(velocity.ndim-1)))
    origin = torch.zeros_like(velocity,dtype=torch.float64)
    if velocity.is_cuda and velocity.dtype in (torch.float16,torch.bfloat16):
        # On CUDA the original tensor-times-device-scalar kernel rounds
        # the FP32 interval to the velocity dtype before multiplication.
        # Reconstruct that step in FP64; rounding the endpoints separately
        # would change the difference. No device readback or state change.
        start = pair[0].double()
        delta = (pair[1]-pair[0]).to(velocity.dtype).double()
        pair = torch.stack((start,start+delta))
    result = euler(forecast,origin,pair.to(device=velocity.device),disable=True)
    return result.to(velocity.dtype)


@dataclass(frozen=True)
class PairedSchedule:
    """One shared progress curve. Extrapolate on the two shifted grids separately."""
    power: float
    video_cap: float
    audio_cap: float
    positions: tuple

    @classmethod
    def make(cls,sigmas,power=1.25,video_cap=0.,audio_cap=1.20):
        if not (.6<=power<=2. and 0.<=video_cap<=1.5 and 0.<=audio_cap<=1.5):
            raise ValueError("时间指数需要在 0.6 到 2 之间，步长比上限需要在 0 到 1.5 之间。")
        grid=clock(sigmas)
        if power!=1.:
            # Preserve the initial noise fraction in a truncated schedule.
            start=grid[0].clone()
            grid=clock(start*(grid/start).pow(float(power)))
        return cls(float(power),float(video_cap),float(audio_cap),tuple(grid.tolist())),grid

    def info(self):
        return {"power":self.power,"video_ratio_cap":self.video_cap,
                "audio_ratio_cap":self.audio_cap,"first_and_last":"euler"}


def ab2_velocity(now,previous,times,i,cap):
    # Integrate a linear interpolant of the two newest slopes on this
    # modality's clock. Limit the variable-step ratio near the large tail
    # intervals. Use plain Euler at both ends, including a two-step run.
    if cap==0. or i==0 or i==len(times)-2:
        return now
    if previous is None:
        raise ValueError("缺少前一步速度，无法执行二阶校正。")
    ratio=float(times[i]-times[i+1])/float(times[i-1]-times[i])
    return now.float()+(now.float()-previous.float())*(.5*min(cap,ratio))


class JointRun:
    def __init__(self, layout, noise, initial, sampler, sigmas, callback, paired=None):
        self.layout = layout
        self.schedule = clock(sigmas)
        self.noise = layout.parts(noise)
        self.initial = layout.parts(initial)
        self.euler = select_euler(sampler)
        self.callback = callback
        self.paired = paired
        self.previous = (None,None)
        if paired is not None and paired.positions!=tuple(self.schedule.tolist()):
            raise ValueError("请把时间校正节点的 GUIDER 和 SIGMAS 两个输出都接到同一个高级采样器。")

    def begin(self, vt, at, device):
        if not all(bool((s[:-1]>s[1:]).all()) for s in (vt,at)):
            raise ValueError("时间表在 MAGI-2 时间偏移后有重复时刻，请调整 SIGMAS。")
        def prepare(x, signal, first):
            result = x.to(device=device,dtype=torch.float32,copy=True)
            if first!=1.:
                result.mul_(first).add_(signal.to(device=device,dtype=torch.float32),alpha=1.-first)
            if not torch.isfinite(result).all().item():
                raise ValueError("联合音视频输入包含非有限数值。")
            return result.contiguous()
        v,a = (prepare(x,s,float(t[0])) for x,s,t in zip(self.noise,self.initial,(vt,at)))
        return v,a.transpose(1,2).contiguous()

    def advance(self,i,video,audio,v,u,vt,at,frame):
        if self.callback is not None:
            v0 = video - v*vt[i].to(video.device)
            a0 = audio - u*at[i].to(audio.device)
            if frame is not None:
                v0[:,:,:1].copy_(frame)
            self.callback(i,nested(v0,a0),nested(video,audio),len(vt)-1)
        if self.paired is not None:
            caps=(self.paired.video_cap,self.paired.audio_cap)
            raw=(v,u)
            v,u=(ab2_velocity(y,p,t,i,c) for y,p,t,c in zip(raw,self.previous,(vt,at),caps))
            self.previous=tuple(y.detach().clone() if c and i<len(vt)-3 else None
                                for y,c in zip(raw,caps))
        video.add_(increment(self.euler,v,vt[i:i+2]))
        audio.add_(increment(self.euler,u,at[i:i+2]))


def _result(video,audio,report):
    from comfy.nested_tensor import NestedTensor
    class Completed(NestedTensor):
        def _copy(self):
            obj = Completed(self.tensors)
            obj.t8_report = self.t8_report
            return obj
    result = Completed([video.unsqueeze(0),audio.T.contiguous().unsqueeze(0)])
    result.t8_report = report
    return result


class JointGuider:
    """A per-conditioning guider. All mutable progress belongs to a single run."""
    def __init__(self, model, loaded, text, layout, first_frame, ref_latents, runner):
        self.model_patcher = model
        self.loaded = loaded
        self.text = text
        self.layout = layout
        self.first_frame = first_frame
        self.ref_latents = ref_latents
        self.runner = runner
        self.paired = None

    def reschedule(self,sigmas,power,video_cap,audio_cap):
        if self.paired is not None:
            raise ValueError("同一条 MAGI-2 采样链只能连接一个时间校正节点。")
        clone=JointGuider(self.model_patcher,self.loaded,self.text,self.layout,
                          self.first_frame,self.ref_latents,self.runner)
        clone.paired,grid=PairedSchedule.make(sigmas,power,video_cap,audio_cap)
        return clone,grid

    @torch.inference_mode()
    def sample(self,noise,latent_image,sampler,sigmas,denoise_mask=None,callback=None,disable_pbar=False,seed=None):
        if denoise_mask is not None:
            raise ValueError("MAGI-2 高级采样尚不支持局部噪声遮罩。首帧条件请接到联合采样准备。")
        if type(seed) is not int or not 0<=seed<2**64:
            raise ValueError("请连接带种子的噪声节点。")
        run = JointRun(self.layout,noise,latent_image,sampler,sigmas,callback,self.paired)
        spec = self.layout
        sample,report = self.runner(self.loaded,self.text,spec.width,spec.height,spec.seconds,spec.fps,
                                    len(run.schedule)-1,seed,first_frame=self.first_frame,ref_latents=self.ref_latents,
                                    advanced=run)
        video,audio,fps,_ = sample[:4]
        if fps!=spec.fps:
            raise ValueError("MAGI-2 输出帧率不匹配。")
        result = _result(video,audio,report)
        spec.parts(result)
        return result


def unpack(latent,stats_path):
    spec = layout_of(latent)
    pair = latent["samples"]
    v,a = spec.parts(pair)
    report = getattr(pair,"t8_report",None)
    if report is None:
        from .t8_ksampler import result_report
        report=result_report(v,a,spec)
    if report is None:
        # The host reconstructs x0_output without the report.
        report = '{"summary_zh":"此端口未保留计时。读取采样报告请使用高级采样器的第一个输出。"}'
    from .t8_rate import timing
    return (v[0],a[0].T.contiguous(),*timing(spec.fps,stats_path,spec.seconds)),report
