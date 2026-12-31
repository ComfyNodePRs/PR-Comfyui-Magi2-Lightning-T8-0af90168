"""Optional primary-drive pacing with a shared, finite burst allowance.

Only T8 staging reads are charged. No device queries, OS settings, registry
writes or background threads. Idle time replenishes the allowance, including
between consecutive queued graphs in the same ComfyUI process.
"""
import os
from threading import Lock

class Budget:
    def __init__(self, gbps, burst):
        if not .25 <= gbps <= 64 or not 0 <= burst <= 512:
            raise ValueError("Invalid MAGI-2 sustained rate or burst size")
        self.gbps, self.burst = gbps, burst
        self.deadline = 0.
        self.lock = Lock()

    def reserve(self, nbytes, start):
        if nbytes <= 0:
            return start
        with self.lock:
            # Service time counts towards the requested rate. Credit is
            # limited, even after a long gap between jobs. Never charge a hit
            # in the replica or RAM. The caller sleeps outside this lock.
            self.deadline = max(self.deadline, start) + nbytes/(self.gbps*1.e9)
            return self.deadline - self.burst/self.gbps

_shared = None
_lock = Lock()

def configured():
    global _shared
    try:
        rate = float(os.environ.get("MAGI2_T8_PRIMARY_GBPS", "0"))
        capacity = float(os.environ.get("MAGI2_T8_BURST_GB", "90"))
    except ValueError:
        return None
    if not .25 <= rate <= 64 or not 0 <= capacity <= 512:
        return None
    with _lock:
        if _shared is None or (_shared.gbps, _shared.burst) != (rate, capacity):
            _shared = Budget(rate, capacity)
        return _shared
