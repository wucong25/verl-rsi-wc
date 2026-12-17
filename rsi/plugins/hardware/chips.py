"""Ascend chip-family profiles (910B, 910C, 950, ...) for the hardware layer.

Profiles normalize chip identity across npu-smi output formats and carry
per-family link-label cost tables. Numeric capabilities are catalog priors
only: measured topology/probe data always overrides them, and consumers must
surface `provenance` so an assumed value is never read as a specification.
"""

from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class ChipProfile:
    family: str
    patterns: tuple  # regexes matched case-insensitively against chip_name / product_id
    hbm_capacity_gib: float | None  # fallback prior; topology measurement wins
    compute_tflops_bf16: float | None  # dense BF16 catalog prior, NOT a measured rate
    hbm_gb_s: float | None  # catalog peak, NOT a measured rate
    link_cost: dict = field(default_factory=dict)  # family fabric labels, lower is closer
    notes: str = ""


# 910B/910C report HCCS as the on-board mesh; 950 (tested 950DT) replaces it
# with UB links and keeps HCCS_SW for switch paths. Unknown labels always cost
# more than any known label so a new fabric degrades ordering instead of
# crashing the search.
PROFILE_910B = ChipProfile(
    family="910B",
    patterns=(r"910\s*B",),
    hbm_capacity_gib=64.0,
    compute_tflops_bf16=320.0,
    hbm_gb_s=1600.0,
    link_cost={"SIO": 0, "HCCS": 1, "PIX": 2, "PXB": 3, "PHB": 4, "SYS": 5},
    notes="priors from Ascend 910B catalog; calibrate compute/bandwidth with probes",
)
PROFILE_910C = ChipProfile(
    family="910C",
    patterns=(r"910\s*C",),
    hbm_capacity_gib=128.0,
    compute_tflops_bf16=780.0,
    hbm_gb_s=3200.0,
    link_cost={"SIO": 0, "HCCS": 1, "PIX": 2, "PXB": 3, "PHB": 4, "SYS": 5},
    notes="priors from Ascend 910C catalog; calibrate compute/bandwidth with probes",
)
PROFILE_950 = ChipProfile(
    family="950",
    patterns=(r"950",),
    hbm_capacity_gib=144.0,
    compute_tflops_bf16=None,  # no trustworthy catalog value yet; probe required
    hbm_gb_s=None,
    link_cost={"SIO": 0, "UB": 1, "HCCS_SW": 2, "PIX": 3, "PXB": 4, "PHB": 5, "SYS": 6},
    notes="950DT measured at 144 GiB HBM on rack16os2; compute/HBM rates unmeasured",
)

PROFILES = (PROFILE_910B, PROFILE_910C, PROFILE_950)

# Union table used when the chip family is unknown; covers every label any
# profile knows so ordering still works on mixed or unrecognized hardware.
# Conflicting costs resolve to the higher (more conservative) value.
GENERIC_LINK_COST = {}
for _profile in PROFILES:
    for _label, _cost in _profile.link_cost.items():
        GENERIC_LINK_COST[_label] = max(_cost, GENERIC_LINK_COST.get(_label, _cost))
GENERIC_LINK_COST.setdefault("HCCS", 1)
UNKNOWN_LINK_COST = max(GENERIC_LINK_COST.values()) + 1


def identify(chip_name=None, product_id=None):
    """Return the ChipProfile matching observed chip/product strings, or None."""
    text = " ".join(part for part in (chip_name, product_id) if part)
    for profile in PROFILES:
        if any(re.search(pattern, text, re.I) for pattern in profile.patterns):
            return profile
    return None


def link_cost(label, family=None):
    """Cost of one fabric label, optionally resolved against a chip family."""
    if family:
        profile = next((p for p in PROFILES if p.family == family), None)
        if profile and label in profile.link_cost:
            return profile.link_cost[label]
    return GENERIC_LINK_COST.get(label, UNKNOWN_LINK_COST)


def priors(family, measured_capacity_gib=None):
    """Physics-context hardware priors for one family, with explicit provenance.

    Numeric fields are starting points for calibration only; None means the
    catalog has no trustworthy figure and a probe must supply the value.
    """
    profile = next((p for p in PROFILES if p.family == family), None)
    if profile is None:
        raise ValueError(f"Unknown chip family: {family}")
    capacity = measured_capacity_gib or profile.hbm_capacity_gib
    assumptions = []
    if measured_capacity_gib:
        assumptions.append("capacity_gib measured from topology inventory")
    elif capacity:
        assumptions.append(f"capacity_gib={capacity} is a catalog prior, NOT measured")
    if profile.compute_tflops_bf16 is None or profile.hbm_gb_s is None:
        assumptions.append(f"{family} has no catalog compute/HBM-rate prior; run rsi.hardware probe microbenchmarks")
    else:
        assumptions.append(f"compute_tflops/hbm_gb_s are {family} catalog priors, NOT measured rates")
    return {"family": family,
            "capacity_gib": capacity,
            "compute_tflops": profile.compute_tflops_bf16,
            "hbm_gb_s": profile.hbm_gb_s,
            "provenance": "catalog-prior",
            "assumptions": assumptions}


def suggested_hbm_cap_gib(capacity_gib, margin=0.85):
    """Default search cap as a fraction of the measured per-device capacity."""
    capacity_gib = float(capacity_gib)
    if capacity_gib <= 0:
        raise ValueError("HBM capacity must be positive to derive a search cap")
    return round(capacity_gib * margin, 1)
