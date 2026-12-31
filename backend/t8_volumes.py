"""Opt-in, per-transformer choice of secondary storage.

An instance may serve multiple model types without touching process variables
between requests. The readers retain all their own identity and budget checks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import os

ENV = "MAGI2_T8_AUTO_IO"
MANUAL = ("STRIPE_DIR", "MIRROR_INDEX", "MIXED_READ", "PACK_DIR", "MAX_GBPS", "PRIMARY_GBPS")


def _local(value):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("Expected an absolute local MAGI-2 storage path")
    p = Path(value)
    if (not p.is_absolute() or ".." in p.parts or value.startswith(("//", "\\\\"))
            or len(p.parts) < 2):
        raise ValueError("Use absolute local paths for MAGI-2 secondary storage")
    return str(p)


@dataclass(frozen=True)
class Selection:
    mode: str
    native_rows: str
    fitq_index: str

    def sources(self, fmt):
        if fmt == "convrot_w4a4" and self.mode in ("native", "by_layer"):
            return self.native_rows, None
        if fmt == "fitq2" and self.mode in ("fitq", "by_layer"):
            return None, self.fitq_index
        return None, None


def choose(options, *, fitq, banks, environ=None):
    env = os.environ if environ is None else environ
    raw = env.get(ENV)
    if not raw or options.io_profile != "windows_nvme" or not options.prefetch:
        return None
    if any(env.get("MAGI2_T8_" + k) for k in MANUAL):
        raise ValueError("Choose either MAGI2_T8_AUTO_IO or the manual storage settings")
    if not isinstance(raw, str) or len(raw) > 32768:
        raise ValueError("Unexpected MAGI2_T8_AUTO_IO value")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError("MAGI2_T8_AUTO_IO requires JSON with native_rows and fitq_index") from exc
    if not isinstance(data, dict) or data.keys() != {"native_rows", "fitq_index"}:
        raise ValueError("Specify only native_rows and fitq_index in MAGI2_T8_AUTO_IO")
    native, index = _local(data["native_rows"]), _local(data["fitq_index"])
    if native == index:
        raise ValueError("Select a row directory and a separate FITQ mirror index")
    if banks:
        mode = "by_layer" if getattr(options, "int4_priority", "off") == "off" else "mixed"
    else:
        mode = "fitq" if fitq else "native"
    return Selection(mode, native, index)


def reader_sources(staging, gate):
    plan = getattr(staging, "_t8_volumes", None)
    if plan is not None:
        return plan.sources(getattr(gate, "fmt", None))
    return os.getenv("MAGI2_T8_STRIPE_DIR"), os.getenv("MAGI2_T8_MIRROR_INDEX")
