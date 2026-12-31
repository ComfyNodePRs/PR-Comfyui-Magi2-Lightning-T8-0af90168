"""Experimental two-volume INT4/FITQ execution. No change to routing.
Interleave whole heads; each bank owns one independent staging worker and
two pinned buffers. The original ordered reduction is applied exactly once.
"""
from __future__ import annotations
from contextlib import ExitStack,closing
import os
import torch
from . import t8_select as select,t8_gather,t8_fitq,weights,stream

G=1024**3
FIELDS=("direct_bytes","skipped_bytes","read_seconds","slow_batches","slow_seconds","pace_seconds",
        "overlapped_batches","overlapped_retries","row_hit_bytes","row_fill_bytes","device_hit_bytes",
        "device_fill_bytes","stripe_bytes","stripe_seconds","primary_seconds","primed_batches",
        "h2d_bytes","h2d_omitted","h2d_partial","h2d_grouped","row_overlap","replaced_rows","deferred_fills")

def window(options):
    q={"auto":256,"standard":options.experts_per_batch,"exact":options.experts_per_batch,
       "wide128":128,"wide256":256}[options.io_window]
    return max(q,options.experts_per_batch)

def split(schedule):
    by_head=[[] for _ in range(16)]
    for row in schedule:
        h=row[0]
        if not 0<=h<16:raise ValueError('invalid expert head')
        by_head[h].append(row)
    if [v for group in by_head for v in group]!=list(schedule):
        raise ValueError('unsorted expert heads')
    return by_head

def allow(options, banks, device, extra, staging, headroom):
    """Opt in only for two complete, file-backed banks on different volumes."""
    if (options.io_profile != 'windows_nvme' or not options.prefetch or staging is None
          or torch.device(device).type != 'cuda' or len(banks) != 2
          or getattr(staging, 'read_limit_gbps', 0) or getattr(staging, 'primary_budget', None) is not None
          or os.getenv('MAGI2_T8_MIRROR_INDEX')
          or os.getenv('MAGI2_T8_STRIPE_DIR')or os.getenv('MAGI2_T8_PACK_DIR')
          or (os.getenv('MAGI2_T8_MIXED_READ','0')!='1' and
              getattr(getattr(staging,'_t8_volumes',None),'mode',None)!='mixed')):
        return False
    if headroom<extra+5*G or weights._host_headroom()<2*G:return False
    volumes=[]
    for pair,fmt in zip(banks,('convrot_w4a4','fitq2'),strict=True):
        if len(pair)!=2 or any(getattr(bank,'fmt',None)!=fmt or not getattr(bank,'_file_parts',None)
                       or not getattr(bank,'_source_stat',None)for bank in pair):return False
        devices={item._source_stat.st_dev for item in pair}
        if len(devices)!=1 or None in devices:return False
        volumes.append(next(iter(devices)))
    return volumes[0]!=volumes[1]

def secondary(staging):
    peer=getattr(staging,'_t8_mixed_peer',None)
    if peer is None:
        peer=weights.PinnedStaging(staging.io_profile)
        staging._t8_mixed_peer=peer
    peer.last_scan=staging.last_scan
    return peer

def release(staging):
    peer=getattr(staging,'_t8_mixed_peer',None)
    if peer is not None:
        staging._t8_mixed_peer=None
        peer.clear()

def interleave(src,options,interrupt,staging,banks,heads,schedule,terms,first,limit):
    width=window(options)
    by_head=[split(bank)for bank in schedule]
    peer=secondary(staging)
    stages=(peer,staging)  # Native rows do not borrow the FITQ cache.
    before={k:getattr(peer,k)for k in FIELDS}
    count=[t.direct_bytes for t in stages]
    time0=[t.read_seconds for t in stages]
    output=torch.empty_like(src)
    cursors=[]
    pending=[]
    # Accumulation slots for only the current head. Unlike a sequential pass
    # this path does not retain a stack of [terms,512] across all heads.
    temporary=2*512*(len(src)*8+max((h.fitq if first else h.native)for h in heads))
    try:
        with ExitStack() as owners:
            for q,(g,d)in enumerate(banks):
                cls=t8_fitq.Reader if q else stream.BankReader
                reader=owners.enter_context(cls(g,d,src.device,True,staging=stages[q]))
                if reader.pool is None:raise RuntimeError('Both staging queues are required')
                chunks=t8_gather.io_batches(reader,schedule[q],width)
                cursors.append(owners.enter_context(closing(chunks)))
            for h,meta in enumerate(heads):
                interrupt()
                prior=None
                for q in (first,1-first):
                    acc=select.Slots(meta,src,q,prior=prior)
                    if by_head[q][h]:
                        gate,down=banks[q]
                        data=gate.encode(src[:,h],h) if q else stream.rotate(src[:,h])
                        _,tok,w=meta.selection(q)
                        for entry in by_head[q][h]:
                            _,lo,hi,lengths,start,stop=entry
                            gs,ds=next(cursors[q])
                            if len(pending)>1:pending.pop(0).synchronize()
                            stream._run_expert_batch(data,tok,w,start,stop,lengths,gs,ds,gate,down,options,limit,acc)
                            pending.append(torch.cuda.current_stream(src.device).record_event())
                            del gs,ds
                        del tok,w,data
                    if q==first:prior=acc.finish()
                    else:output[:,h].copy_(acc.finish())
                    del acc
                del prior
            if any(next(reader,None)is not None for reader in cursors):raise RuntimeError('Unconsumed precision batches')
        actual=[s.direct_bytes-n for s,n in zip(stages,count)]
        service=[s.read_seconds-t for s,t in zip(stages,time0)]
    finally:
        # Every submitted read has retired here, including the exceptional path.
        for k,x in before.items():
            setattr(staging,k,getattr(staging,k)+getattr(peer,k)-x)
    info=dict(first=first,transfers=actual,terms=terms,workspace=temporary,interleaved=True,
              read_service=service,
              experts=[sum(sum(k>0 for k in e[3])for e in seq)for seq in schedule])
    return output.flatten(1),info
