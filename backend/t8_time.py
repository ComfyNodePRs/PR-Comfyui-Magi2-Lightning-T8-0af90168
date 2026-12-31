"""Parallel-in-time Euler experiments for offloaded MAGI-2.

Different guesses of the *same* denoising trajectory can share a read of
each expert. They have separate clock embeddings and attention domains.
Only the first input of each group is the actual current state. The others
are forecasts, so this changes the solver even though every clock is evaluated.
"""
from __future__ import annotations

import torch

MODES = {
    "time_fidelity": (3, (.22,.40), (-.28,-.52)),
    "time_quality": (3, (.22,.40), (-.28,-.52)),
    "time_fast": (3, (.22,.40), (-.28,-.52)),
    "time_feedback": (3, (.22,.40), (-.28,-.52)),
}


def plan(mode, steps, batch):
    """Bound the number of simultaneous trajectories, including true seed batches."""
    width = min(MODES[mode][0], max(1,12//batch)) if mode in MODES else 1
    if width == 1 or steps < 5:
        return (1,)*steps
    # The two initially noisy audio states have little directional coherence.
    # Keep them exact. For the fidelity-oriented option also evaluate the
    # last (largest) Euler interval at its current, unextrapolated input.
    if mode == "time_fidelity":
        # Preserve scene formation and dialogue onset. With 8 steps only
        # clocks 6 and 7 use forecast inputs, and the final interval is fresh.
        start, end = (1,)*((steps+1)//2), (1,)
    elif mode == "time_quality":
        start, end = (1,1,2), (1,)
    else:
        start, end = (1,1), ()
    remaining = steps - sum(start) - sum(end)
    if not remaining:
        return start + end
    count = (remaining+width-1)//width
    size, extra = divmod(remaining, count)
    return start + (size,)*(count-extra) + (size+1,)*extra + end


def schedule(steps, width):
    """Keep first and last model calls sequential, balance the middle groups."""
    if steps < 1 or width < 1:
        raise ValueError("Invalid MAGI-2 time group")
    if steps < 4 or width == 1:
        return (1,)*steps
    inner = steps - 2
    count = (inner+width-1)//width
    base, rest = divmod(inner, count)
    return (1,) + (base+1,)*rest + (base,)*(count-rest) + (1,)


def _lock(state, frame):
    if frame is not None:
        state[0][:, :, :1].copy_(frame)


class Quadrature:
    """Accumulate an alternative endpoint without feeding it back as model input.

    Blend uncertain forecast velocities with the slope from the newest
    anchor. The output state is independent of the forecasting state.
    Only two current latent pairs per seed are needed, even for long grids.
    """
    def __init__(self, mode, state, first_frame):
        self.state = tuple(x.clone() for x in state)
        self.last = [None,None]
        self.frame = first_frame
        _lock(self.state, first_frame)
        if mode in ("time_quality", "time_fidelity"):
            self.gain, self.mix, self.slope, self.decay = (-.50,-.67), (.35,.24), (.45,.55), .30
        elif mode == "time_fast":
            self.gain, self.mix, self.slope, self.decay = (-.80,-.90), (.55,.35), (.30,.65), .45
        else:
            raise ValueError(f"Unknown grouped time mode: {mode}")

    def integrate(self, results, points, times, index, batch):
        for m in range(2):
            target = self.state[m]
            anchor = results[m][:batch]
            previous = self.last[m]
            for j, point in enumerate(points):
                i = index + j
                y = results[m][j*batch:(j+1)*batch]
                if j:
                    gain = self.gain[m] / (1.-float(times[m][i]))
                    y = y + (target-point[m])*gain
                    weight = self.mix[m]*max(0.,1.-self.decay*(j-1))
                    trend = anchor + self.slope[m]*(anchor-previous)
                    y = y + weight*(trend-y)
                target.sub_(y*float(times[m][i]-times[m][i+1]))
                if not m:
                    _lock(self.state,self.frame)
            self.last[m] = y.clone(memory_format=torch.contiguous_format)


def _feedback(state, results, guesses, times, index, batch, history, frame, correction):
    """Feed corrected velocities into the following physical scan.

    All guides are computed from the current sample. The first prediction in
    a group is fresh. It supplies the anchor for every forecast in that group.
    The two modalities use their own shifted time grid and separate gains.
    """
    steps = len(times[0])-1
    early = 2*index < steps and index+len(guesses) < steps
    if early:
        gain, mix, slope = (-1.75,-.92), (.51,.20), (.0,.25)
    else:
        gain, mix, slope = (-.80,-.90), (.55,.35), (.30,.65)
    previous = history[-1]
    anchor = tuple(y[:batch] for y in results)
    # Keep the original integrator's prediction as the reference for the
    # history update. Preserve its FP32 subtraction and addition order.
    raw = tuple(y.clone() for y in state) if early else None
    for j, point in enumerate(guesses):
        accepted = []
        i = index+j
        for m in range(2):
            dt = float(times[m][i]-times[m][i+1])
            y = results[m][j*batch:(j+1)*batch]
            guide = y
            if j:
                interval = 1.-float(times[m][i])
                trend = anchor[m]+slope[m]*(anchor[m]-previous[m])
                if early:
                    guide = y+(raw[m]-point[m])*(correction[m]/interval)
                y = y+(state[m]-point[m])*(gain[m]/interval)
                y = y+(trend-y)*(mix[m]*max(0.,1.-.36*(j-1)))
            state[m].sub_(y*dt)
            if early:
                raw[m].sub_(guide*dt)
                if j:
                    y = guide+(y-guide)
            accepted.append(y.clone(memory_format=torch.contiguous_format))
        _lock(state,frame)
        if early:
            _lock(raw,frame)
        history.append(tuple(accepted))
        del history[:-2]
    return state


def propose(state, times, index, count, history, first_frame, secant):
    """Prepare one group without committing the forecasted states."""
    batch = len(state[0])
    if (batch < 1 or len(state[1]) != batch or not 1 <= count <= 12 or index < 0
            or index+count >= min(map(len,times)) or (count > 1 and not history)):
        raise ValueError("Invalid MAGI-2 time batch or missing initial velocity")
    _lock(state, first_frame)
    guesses = [state]
    for j in range(1, count):
        point = []
        for m in range(2):
            drift = history[-1][m]
            if len(history) > 1 and secant[m]:
                factor = min(1., secant[m]*(1.+.5*(j-1)))
                drift = drift + (drift-history[-2][m])*factor
            dt = float(times[m][index+j-1] - times[m][index+j])
            point.append(guesses[-1][m]-drift*dt)
        _lock(point,first_frame)
        guesses.append(tuple(point))
    return guesses


def block(seq, model, state, times, index, count, history, first_frame=None,
          *, secant=(0.,0.), correction=(0.,0.), endpoint=None, feedback=False):
    """Evaluate a group and update two independent shifted Euler grids in order."""
    guesses = propose(state,times,index,count,history,first_frame,secant)
    batch,t = len(state[0]),state[0].shape[2]
    vt = times[0][index:index+count].repeat_interleave(batch)[:,None].expand(-1,t)
    if first_frame is not None:
        vt = vt.clone()
        vt[:,0] = 0
    at = times[1][index:index+count].repeat_interleave(batch)
    videos, audios = (tuple(torch.cat([point[m] for point in guesses]) for m in range(2))
                      if count > 1 else state)
    result = seq.forward_many(model,videos,vt,audios,at)
    return accept(state,result,guesses,times,index,history,first_frame,correction,endpoint,feedback)


def accept(state, result, guesses, times, index, history, first_frame, correction, endpoint, feedback):
    """Accept the ordered model outputs, independently for each trajectory."""
    batch,count = len(state[0]),len(guesses)
    if feedback and count>1:
        if endpoint is not None:
            raise ValueError("Feedback already integrates the final state")
        return _feedback(state,result,guesses,times,index,batch,history,first_frame,correction)
    if endpoint is not None:
        endpoint.integrate(result,guesses,times,index,batch)
    for j in range(count):
        accepted = []
        for m in range(2):
            y = result[m][j*batch:(j+1)*batch]
            now = float(times[m][index+j])
            if j and correction[m]:
                # A positive coefficient assumes a fixed clean endpoint.
                # A negative one holds the initial noise fixed, rescaling
                # the mean velocity since the start of this trajectory.
                c = correction[m]
                gain = c / now if c > 0 else c / (1.-now)
                y = y + (state[m]-guesses[j][m]) * gain
            state[m].sub_(y * float(times[m][index+j]-times[m][index+j+1]))
            # Never hold the full interleaved video/audio output allocation.
            accepted.append(y.clone(memory_format=torch.contiguous_format))
        history.append(tuple(accepted))
        if len(history)>2:
            del history[0]
        _lock(state,first_frame)
    return state
