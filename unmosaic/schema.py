"""Unified JSON schema for unmosaic detection, solving, verification, and calibration."""

from __future__ import annotations

import json, math
from dataclasses import asdict, dataclass, field
from typing import Any

BLUR_KINDS = ("gaussian_blur", "box_blur", "frosted_glass")
DEGRADATION_KINDS = ("mean_srgb", "mean_linear", "point_sample", *BLUR_KINDS, "stochastic_point", "jittered_mean", "pixel_scatter")
STOCHASTIC_KINDS = ("stochastic_point", "jittered_mean", "pixel_scatter", "frosted_glass")


@dataclass
class DegradationSpec:
    kind: str = "mean_srgb"
    block_x: float = 8.0
    block_y: float = 8.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    sample_dx: float = 0.5
    sample_dy: float = 0.5
    sigma_x: float = 0.0
    sigma_y: float = 0.0
    jitter_radius: float = 0.0
    scatter_radius: int = 0
    noise_std: float = 0.0
    dither_bound: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    resize_interp: str = "bilinear"
    colorspace: str = "srgb"
    fg: int = 0
    bg: int = 255
    box_radius: int = 2
    box_passes: int = 3

    def __post_init__(self) -> None:
        if self.kind not in DEGRADATION_KINDS:
            raise ValueError(f"Invalid degradation kind: {self.kind!r}; expected one of {DEGRADATION_KINDS}")
        for name in ("block_x", "block_y", "scale_x", "scale_y"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {v!r}")
        for name in ("sample_dx", "sample_dy"):
            v = getattr(self, name)
            if not (0.0 <= v < 1.0):
                raise ValueError(f"{name} must be in [0, 1), got {v!r}")
        for name in ("sigma_x", "sigma_y", "jitter_radius", "noise_std", "dither_bound"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {v!r}")
        for name in ("box_radius", "box_passes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.scatter_radius < 0:
            raise ValueError(f"scatter_radius must be >= 0, got {self.scatter_radius!r}")
        if self.colorspace not in ("srgb", "linear"):
            raise ValueError(f"colorspace must be 'srgb' or 'linear', got {self.colorspace!r}")
        if self.resize_interp not in ("bilinear", "nearest", "bicubic", "area"):
            raise ValueError(f"Invalid resize_interp: {self.resize_interp!r}")

    @property
    def is_stochastic(self) -> bool:
        return self.kind in STOCHASTIC_KINDS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegionBox:
    x: int; y: int; w: int; h: int
    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass
class ResidualMetrics:
    rmse: float; mae: float; max_err: float
    log_likelihood: float | None = None
    block_errors: list[float] = field(default_factory=list)
    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass
class SlotCandidate:
    char: str; score: float; prob: float | None = None
    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass
class PositionInfo:
    index: int; best_char: str; phys_char: str; display_char: str; tied_best: int; local_gap: float; is_uncertain: bool
    credible_set_95: list[str] = field(default_factory=list)
    top: list[SlotCandidate] = field(default_factory=list)
    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass
class CandidateResult:
    text: str; score: float; engine: str
    metrics: ResidualMetrics | None = None
    is_log_lik: bool = False
    note: str = ""
    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass
class RegionResult:
    region_id: int; box: RegionBox; spec: DegradationSpec; engine: str
    best_text: str; phys_only_text: str; honest_text: str; metrics: ResidualMetrics
    positions: list[PositionInfo] = field(default_factory=list)
    candidates: list[CandidateResult] = field(default_factory=list)
    variants: list[dict[str, str]] = field(default_factory=list)
    alt_script_hypothesis: CandidateResult | None = None
    escalated_to_stochastic: bool = False
    notes: list[str] = field(default_factory=list)
    raw_engine_meta: dict[str, Any] = field(default_factory=dict)
    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass
class UnmosaicReport:
    images: list[str]
    regions: list[RegionResult] = field(default_factory=list)
    mode: str = "solve"
    diff_image: str | None = None
    notes: list[str] = field(default_factory=list)
    def to_dict(self) -> dict[str, Any]: return asdict(self)
    def to_json(self, indent: int = 2) -> str: return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
