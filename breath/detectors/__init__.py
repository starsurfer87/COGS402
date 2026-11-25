"""
Detector registry: make_detector(name, overrides) builds a detector by name.

To add a detector, follow README.md in this folder, then register a factory
in DETECTORS below.
"""

from __future__ import annotations

import dataclasses


def _energy(overrides: dict):
    from detectors.energy import EnergyDetector, EnergyParams
    return EnergyDetector(_apply(EnergyParams(), overrides))


def _threshold(overrides: dict):
    from detectors.example_threshold import ThresholdDetector, ThresholdParams
    return ThresholdDetector(_apply(ThresholdParams(), overrides))


def _band(overrides: dict):
    from detectors.band import BandDetector, BandParams
    return BandDetector(_apply(BandParams(), overrides))


DETECTORS = {
    "energy": _energy,
    "band": _band,                 # low-latency two-band detector (BAND_DETECTOR_DESIGN.md)
    "threshold": _threshold,       # toy baseline / template
}


def _apply(params, overrides: dict):
    """Return `params` with overrides applied, casting to each field's type."""
    fields = {f.name: f for f in dataclasses.fields(params)}
    for key, val in overrides.items():
        if key not in fields:
            raise ValueError(f"unknown parameter {key!r} for {type(params).__name__}; "
                             f"choices: {', '.join(sorted(fields))}")
        cur = getattr(params, key)
        if isinstance(cur, bool):
            val = str(val).lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            val = int(float(val))
        elif isinstance(cur, float):
            val = float(val)
        setattr(params, key, val)
    return params


def parse_overrides(items) -> dict:
    """["key=value", ...] -> {"key": "value"} (values are cast by `_apply`)."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--param expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def make_detector(name: str, overrides: dict | None = None):
    if name not in DETECTORS:
        raise ValueError(f"unknown detector {name!r}; choices: {', '.join(DETECTORS)}")
    return DETECTORS[name](overrides or {})


def accepts(name: str, key: str) -> bool:
    """True if detector `name` has a tunable parameter called `key`
    (a field of its `p` params dataclass)."""
    p = getattr(make_detector(name), "p", None)
    return dataclasses.is_dataclass(p) and key in {f.name for f in dataclasses.fields(p)}
