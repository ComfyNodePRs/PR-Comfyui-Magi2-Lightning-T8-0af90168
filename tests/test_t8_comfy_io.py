"""Native ComfyUI ports. Keep the tests CPU-only and independent of host imports."""
from unittest import TestCase
from unittest.mock import Mock, patch
import torch

from backend import t8_comfy_io as io


class TextAdapter(TestCase):
    def setUp(self):
        self.x = torch.linspace(-.5,.5,3*5120,dtype=torch.float32).reshape(3,-1)
        self.patcher = Mock()
        self.fn = Mock(return_value=(self.x,))
        self.refs = object()
        self.clip = io.TextEncoder(self.fn,'auto',self.refs,patcher=self.patcher)

    def test_text_roundtrip_is_lazy_and_preserves_original_characters_and_refs(self):
        text = "  e\u0301  @图2\n反光，水面。  "
        tokens = self.clip.tokenize(text)
        cloned = self.clip.clone()
        self.patcher.clone.assert_called_once_with()
        self.assertIsNot(cloned,self.clip)
        self.assertIs(cloned.cond_stage_model,cloned.patcher.model)
        self.fn.assert_not_called()
        c = cloned.encode_from_tokens_scheduled(tokens)
        self.assertEqual(c[0][0].shape,(1,3,5120))
        self.assertTrue(torch.equal(io.extract(c),self.x))
        self.fn.assert_called_once_with('auto',text,self.refs)

    def test_reject_foreign_conditioning_and_unsupported_changes(self):
        c = io.conditioning(self.x)
        f,m = c[0]
        for other in ([],c+c,[[f,{}]],[[f,dict(m,start_percent=.3)]],[[f,None]],
                       [[f[:,:,:8],m]],[[f[:,:0],m]],[[f.byte(),m]],[[f.repeat(2,1,1),m]],[[0,m]],None):
            with self.assertRaises(ValueError):
                io.extract(other)
        for x in (self.x[0],self.x[:0],self.x.int(),1):
            with self.assertRaises(ValueError):
                io.conditioning(x)
        self.assertTrue(io.extract(io.conditioning(self.x.T.contiguous().T)).is_contiguous())
        with self.assertRaises(TypeError):
            self.clip.tokenize(None)
        for other in (None,{}, {'clip':self.x}, {io._TAG:[]}, {io._TAG:'', 'clip':0}):
            with self.assertRaises(ValueError):
                self.clip.encode_from_tokens_scheduled(other)
        self.fn.assert_not_called()

    def test_model_patches_allowed_text_patches_rejected(self):
        m = {'diffusion_model.1.qkv.weight':object()}
        self.assertEqual(self.clip.add_patches(m,-.6),[])
        self.assertEqual(self.clip.add_patches({'qwen':None},0.),[])
        for a in ({**m,'qwen':None},{1:None},{'text_model.layer.1':object()}):
            with self.assertRaises(ValueError):
                self.clip.add_patches(a)
        with self.assertRaises(ValueError):
            self.clip.add_patches(m,1.,.8)


    def test_native_shots_preserve_order_and_never_mix_features(self):
        from backend.references import ReferenceLatents
        a,b=io.conditioning(self.x),io.conditioning(self.x[:1].neg())
        r=ReferenceLatents(images=[torch.ones(48,1,8,8)])
        first=io.append_conditions(a,ref_latents=r)
        combined=io.append_conditions(b+a,first)
        self.assertEqual(len(first.items),1)
        self.assertEqual(len(combined.items),3)
        self.assertIs(combined.items[0][1],r)
        for i,y in enumerate((self.x,self.x[:1].neg(),self.x)):
            self.assertTrue(torch.equal(y,combined.items[i][0]))
            if i:self.assertIsNone(combined.items[i][1])
        self.assertEqual(len(io.append_conditions(a*12).items),12)
        for cond in (b+[[b[0][0],{}]],[],None,a*12):
            with self.assertRaises(ValueError):io.append_conditions(cond,first)
        with self.assertRaises(ValueError):io.append_conditions(a,object())
        with self.assertRaises(ValueError):io.extract(a+b)
        self.assertEqual(len(first.items),1)


class DecoderAdapter(TestCase):
    def setUp(self):
        self.video = torch.rand(48,7,2,3)
        self.audio = torch.rand(72,64)
        self.interrupt = object()
        self.prepare = Mock(return_value=('cpu',self.interrupt))

    def make(self,fps=12.5):
        return io.split((self.video,self.audio,fps,'stats'),'video','audio',256,self.prepare)

    def test_video_channels_and_timing(self):
        for fps,frames in [(12.5,25),(25.,26)]:
            vi,v,ai,a,rate = self.make(fps)
            self.assertEqual(rate,fps)
            self.assertEqual(vi['samples'].shape,(1,48,7,2,3))
            rgb=torch.rand(frames,4,6,3)
            with patch('backend.media.decode_video',return_value=rgb) as decoder:
                images = v.decode(vi['samples'])
                decoder.assert_called_once()
                path,data,value,device = decoder.call_args.args
                self.assertEqual((path,value,device),('video',fps,'cpu'))
                self.assertTrue(torch.equal(data,self.video))
                self.assertEqual(decoder.call_args.kwargs,dict(tile_size=256,interrupt=self.interrupt))
                self.assertTrue(torch.equal(images,rgb[None]))
            self.prepare.assert_called_with(4)
            with patch('backend.media.decode_video',return_value=rgb[1:]):
                with self.assertRaises(ValueError):
                    v.decode(vi['samples'])

    def test_audio_output_can_be_normalized_by_host_outside_inference_mode(self):
        for fps,frames in [(12.5,25),(25.,26)]:
            _,_,ai,a,_ = self.make(fps)
            self.assertEqual(ai['samples'].shape,(1,64,72))
            self.assertEqual((ai['sample_rate'],ai['type']),(44100,'audio'))
            n=round(frames*44100/fps)
            with torch.inference_mode():
                source=torch.linspace(-1,1,(n+521)*2).reshape(1,2,-1)
            sample=dict(waveform=source,sample_rate=44100)
            with patch('backend.media.decode_audio',return_value=sample) as decoder:
                out=a.decode(ai['samples'])
            path,stats,features,device = decoder.call_args.args
            self.assertEqual((path,stats,device),('audio','stats','cpu'))
            self.assertIs(decoder.call_args.kwargs['interrupt'],self.interrupt)
            self.assertTrue(torch.equal(features,self.audio))
            self.assertTrue(out.is_contiguous())
            self.assertFalse(out.is_inference())
            self.assertTrue(torch.equal(out,source[:,:,:n].transpose(1,2)))
            waveform=out.movedim(-1,1)
            waveform.div_(max(1.,float(waveform.std()*5)))
            self.assertAlmostEqual(float(waveform.std()),.2,places=5)
            self.assertEqual(float(source.min()),-1.)
            self.prepare.assert_called_with(4)

    def test_reject_misconnected_ports(self):
        vi,v,ai,a,_ = self.make()
        for bad in (ai['samples'],vi['samples'][0],vi['samples'][:,:,:6]):
            with self.assertRaises(ValueError):
                v.decode(bad)
        for bad in (vi['samples'],ai['samples'][0],ai['samples'][:,:,:70]):
            with self.assertRaises(ValueError):
                a.decode(bad)
        self.prepare.assert_not_called()
        for rate,shape in [(44100,(1,1,321)),(44100,(1,2,0)),(48000,(1,2,322))]:
            with patch('backend.media.decode_audio',return_value=dict(waveform=torch.empty(shape),sample_rate=rate)):
                with self.assertRaises(ValueError):
                    a.decode(ai['samples'])
        for pair in [(self.video,self.audio,24.),(self.video,self.audio[:0],25.),
                     (self.video[:,:0],self.audio,25.),(self.video[:47],self.audio,12.5)]:
            with self.assertRaises(ValueError):
                io.split((*pair,'stats'),'video','audio',256,self.prepare)
