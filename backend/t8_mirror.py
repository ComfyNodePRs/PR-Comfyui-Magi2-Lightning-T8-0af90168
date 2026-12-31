"""Read two already verified copies of the same FITQ expert bank in parallel.
The primary remains sufficient. An invalid or slow replica is optional and
never supplies routing, precision or model configuration.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
import time
from math import isfinite

from . import t8_stripe as stripe

log = logging.getLogger(__name__)
VERSION = "MAGI2-T8-FITQ-MIRROR-v1"
M=2**20
PAGE=4096
def partition(spans,goal):
    """Split by destination bytes; both files have identical offsets."""
    main=[]
    aux=[]
    end=0
    if not isinstance(goal,int)or goal<0 or goal%PAGE:raise ValueError('invalid mirror share')
    for dest,n,pos in spans:
        if min(dest,pos)<0 or dest<end or n<=0 or (dest|n|pos)%PAGE:
            raise ValueError('invalid read window')
        end=dest+n
        take=min(n,goal)
        if take:aux.append((dest,take,pos))
        if take<n:main.append((dest+take,n-take,pos+take))
        goal-=take
    return main,aux

class State:
    def __init__(self,rate=30,follow=False):
        if type(rate)is not int or not 5<=rate<=50:raise ValueError('invalid share')
        self.share=rate*.01
        self.cool=0
        self.follow=follow
        self.count=0
        self.issues=0
        self.skips=0
        self.recovered=0
        self.slow_streak=0
        self.failed_reads=0
        self.healthy=0
        self.lock=threading.Lock()
    def stats(self):
        with self.lock:
            return dict(batches=self.count, skipped=self.skips,
                        slow=self.issues-self.failed_reads, failures=self.failed_reads,
                        recovered=self.recovered, share=round(self.share,4))

    def goal(self,n):
        with self.lock:
            if n<16*M:return 0
            if self.cool:
                if time.perf_counter()<self.cool:
                    self.skips+=1
                    return 0
                return min(8*M,n//(PAGE*4)*PAGE)
            return min(64*M,int(n*self.share)//PAGE*PAGE)
    def note(self,n,k,times):
        with self.lock:
            self.count+=1
            if k==0:
                self.cool=time.perf_counter()+600
                self.issues+=1
                self.failed_reads+=1
                self.healthy=0
                return
            a,b=times
            if not isfinite(b)or b<=0:return
            speed=k/b
            # A single slow batch can be caused by a competing reader.
            # Back off progressively and use an 8 MiB probe. A genuine I/O
            # failure above still disables this lane for the full interval.
            if (speed<350e6 and b>.05) or (self.cool and speed<800e6):
                delay=(8,45,120,600)[min(self.slow_streak,3)]
                self.cool=time.perf_counter()+delay
                self.slow_streak+=1
                self.issues+=1
                self.healthy=0
                return
            if self.cool:
                self.recovered+=1
            self.cool=0
            self.healthy+=1
            if self.healthy>=128:
                self.slow_streak=0
            if self.follow and a>0 and n>=32*M and k>=4*M:
                ratio=speed/(speed+(n-k)/a)
                self.share=.90*self.share+.1*min(.4,max(.12,ratio))

class Mirror(stripe.Lane):
    def __init__(self,second,state):
        super().__init__(second,0,0)
        self.state=state
        self.planned=False
        self.last_goal=0
    def partition(self,windows):
        n=sum(v[1]for v in windows)
        self.last_goal=self.state.goal(n)
        self.planned=bool(self.last_goal)
        return partition(windows,self.last_goal)
    def read(self,primary,view,windows,pool):
        self.planned=False
        n=sum(v[1]for v in windows)
        done=super().read(primary,view,windows,pool)
        if self.planned:self.state.note(n,done,self.service_times)
        return done



def specs():
    source = Path(__file__).resolve().parents[1] / "tools" / "fitq_225.json"
    items = json.loads(source.read_text("utf-8"))
    names = {f"2.25bpw/moe_layer_{i:02d}.safetensors" for i in range(2,38)}
    data = {Path(x["path"]).name:(x["size"],x["sha256"]) for x in items if x["path"] in names}
    if len(data) != 36 or not all(size>0 and len(h)==64 for size,h in data.values()):
        raise ValueError("Unsupported FITQ release")
    return data


def _root(value):
    if (not isinstance(value,str) or not Path(value).is_absolute()
            or value.startswith(("//", "\\\\")) or ".." in Path(value).parts):
        raise ValueError("Choose two absolute local model paths")
    return Path(value)


def parse(data, expected):
    if data["version"] != VERSION or set(data["files"]) != expected.keys():
        raise ValueError("Incomplete MAGI-2 mirror directory")
    main = _root(data["primary"])
    other = _root(data["replica"])
    if main == other:
        raise ValueError("Select two independent copies of the same FITQ model")
    mapping = {}
    for name,(n,digest) in expected.items():
        row = data["files"][name]
        a,b = row["primary"],row["replica"]
        if (row["digest"] != digest or any(len(v)!=4 or v[2]!=n or
                any(type(x) is not int for x in v) for v in (a,b)) or a[0]==b[0]):
            raise ValueError("Mismatched FITQ mirror metadata")
        mapping[main/name] = other/name, tuple(a), tuple(b)
    return mapping


def index(file):
    p = _root(str(file))
    if p.stat().st_size > 128*1024:
        raise ValueError("Unexpected FITQ mirror file size")
    data = json.loads(p.read_text("utf-8"))
    return parse(data, specs())


class Session:
    """Keep drive speed and failure history for one sampling operation only."""
    def __init__(self, file):
        self.mapping = index(file)
        self.state = State(30, True)

    def attach(self, reader):
        if not isinstance(reader, stripe.WindowsShard) or not reader.overlapped or reader._stripe is not None:
            return
        info = self.mapping.get(Path(reader.path))
        if info is None:
            return
        source, main, side = info
        if reader._identity != main:
            return
        try:
            st = source.stat()
            if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns) != side:
                return
            reader._stripe = Mirror(stripe.WindowsShard(str(source),st,"windows_nvme"),self.state)
        except OSError:
            return


def attach(staging, readers, file):
    if staging is None or staging.io_profile != "windows_nvme":
        return
    if not hasattr(staging, "_t8_fitq_mirror"):
        try:
            staging._t8_fitq_mirror = Session(file)
        except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError,RecursionError) as exc:
            staging._t8_fitq_mirror = None
            log.warning("MAGI-2 FITQ mirror inactive, keeping primary copy: %s",exc)
    current = staging._t8_fitq_mirror
    if current is not None:
        for reader in readers:
            current.attach(reader)
