"""Experimental native 20 fps, using the same four-frame latent groups as the base video codec."""
import math

RATES = (12.5, 20., 25.)

def target(seconds):
    if not math.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError("Invalid MAGI-2 duration")
    return max(1, math.floor(20 * seconds + .5000001))

def timing(fps, stats, seconds):
    # Keep the original four fields for both original frame rates.
    if fps == 20:
        return float(fps), stats, target(seconds)
    return float(fps), stats

def visible(fps, frames, extra):
    if fps not in RATES or frames < 1:
        raise ValueError("Invalid MAGI-2 video clock")
    if fps == 20:
        if (len(extra) != 1 or type(extra[0]) is not int
                or not max(1, frames - 4) <= extra[0] <= frames):
            raise ValueError("20 fps requires the original target frame count")
        return extra[0]
    if extra:
        raise ValueError("Unexpected extra MAGI-2 timing information")
    return frames
