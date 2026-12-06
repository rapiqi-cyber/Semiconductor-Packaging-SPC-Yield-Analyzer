"""Statistical Process Control (SPC) and Process Capability Engine.

Provides modular, vectorized pandas/numpy functions for X-bar & R control charts,
control limit calculation, process capability indices (Cp, Cpk), automated
out-of-control excursion detection, yield metrics, and defect Pareto analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# Standard SPC control chart constants indexed by subgroup size n.
# n=5 uses the canonical values: A2=0.577, D3=0.0, D4=2.114, d2=2.326.
SPC_CONSTANTS: Dict[int, Dict[str, float]] = {
    2: {"A2": 1.880, "D3": 0.000, "D4": 3.267, "d2": 1.128},
    3: {"A2": 1.023, "D3": 0.000, "D4": 2.574, "d2": 1.693},
    4: {"A2": 0.729, "D3": 0.000, "D4": 2.282, "d2": 2.059},
    5: {"A2": 0.577, "D3": 0.000, "D4": 2.114, "d2": 2.326},
    6: {"A2": 0.483, "D3": 0.000, "D4": 2.004, "d2": 2.534},
    7: {"A2": 0.419, "D3": 0.076, "D4": 1.924, "d2": 2.704},
    8: {"A2": 0.373, "D3": 0.136, "D4": 1.864, "d2": 2.847},
    9: {"A2": 0.337, "D3": 0.184, "D4": 1.816, "d2": 2.970},
    10: {"A2": 0.308, "D3": 0.223, "D4": 1.777, "d2": 3.078},
}


@dataclass(frozen=True)
class ControlLimits:
    """Control limits and centerlines for X-bar and R charts."""

    x_double_bar: float
    r_bar: float
    ucl_x: float
    cl_x: float
    lcl_x: float
    ucl_r: float
    cl_r: float
    lcl_r: float
    subgroup_size: int
    constants: Dict[str, float]


@dataclass(frozen=True)
class CapabilityMetrics:
    """Process capability metrics derived from within-subgroup sigma_hat = R_bar / d2."""

    sigma_hat: float
    cp: float
    cpu: float
    cpl: float
    cpk: float
    lsl: float
    usl: float
    target: float


@dataclass(frozen=True)
class YieldMetrics:
    """Yield and excursion summary metrics."""

    total_dies: int
    in_spec_dies: int
    good_dies: int
    spec_yield_pct: float
    overall_yield_pct: float
    total_lots: int
    flagged_lots_count: int


@dataclass
class SPCResult:
    """Complete output of an SPC & Yield analysis run."""

    raw_df: pd.DataFrame
    subgroup_df: pd.DataFrame
    limits: ControlLimits
    capability: CapabilityMetrics
    yield_metrics: YieldMetrics
    pareto_df: pd.DataFrame


def get_spc_constants(subgroup_size: int) -> Dict[str, float]:
    """Return SPC constants (A2, D3, D4, d2) for a given subgroup size n."""
    if subgroup_size not in SPC_CONSTANTS:
        supported = f"{min(SPC_CONSTANTS)}-{max(SPC_CONSTANTS)}"
        raise ValueError(
            f"Unsupported subgroup size n={subgroup_size}. Supported sizes: {supported}."
        )
    return SPC_CONSTANTS[subgroup_size]


def compute_subgroup_stats(
    df: pd.DataFrame,
    lot_col: str = "Lot_ID",
    value_col: str = "BLT_um",
) -> Tuple[pd.DataFrame, float, float, int]:
    """Compute subgroup X-bar and R per lot, plus overall X-double-bar and R-bar."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    for col in (lot_col, value_col):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in dataset.")

    grouped = (
        df.groupby(lot_col, sort=False)[value_col]
        .agg(
            n="count",
            X_bar="mean",
            Min="min",
            Max="max",
            Std="std",
        )
        .reset_index()
    )
    grouped["R"] = grouped["Max"] - grouped["Min"]

    # Determine nominal subgroup size (mode of subgroup counts)
    subgroup_size = int(grouped["n"].mode().iloc[0])
    x_double_bar = float(grouped["X_bar"].mean())
    r_bar = float(grouped["R"].mean())

    return grouped, x_double_bar, r_bar, subgroup_size


def compute_control_limits(
    x_double_bar: float,
    r_bar: float,
    subgroup_size: int = 5,
) -> ControlLimits:
    """Compute X-bar and R chart control limits using standard SPC constants."""
    c = get_spc_constants(subgroup_size)
    ucl_x = x_double_bar + c["A2"] * r_bar
    lcl_x = x_double_bar - c["A2"] * r_bar
    ucl_r = c["D4"] * r_bar
    lcl_r = c["D3"] * r_bar

    return ControlLimits(
        x_double_bar=float(x_double_bar),
        r_bar=float(r_bar),
        ucl_x=float(ucl_x),
        cl_x=float(x_double_bar),
        lcl_x=float(lcl_x),
        ucl_r=float(ucl_r),
        cl_r=float(r_bar),
        lcl_r=float(lcl_r),
        subgroup_size=subgroup_size,
        constants=c,
    )


def compute_process_capability(
    x_double_bar: float,
    r_bar: float,
    lsl: float,
    usl: float,
    target: float = 25.0,
    subgroup_size: int = 5,
) -> CapabilityMetrics:
    """Compute Cp and Cpk using estimated within-subgroup sigma_hat = R_bar / d2."""
    if usl <= lsl:
        raise ValueError(f"USL ({usl}) must be strictly greater than LSL ({lsl}).")

    c = get_spc_constants(subgroup_size)
    sigma_hat = r_bar / c["d2"]

    if sigma_hat <= 0.0 or np.isnan(sigma_hat):
        cp = float("nan")
        cpu = float("nan")
        cpl = float("nan")
        cpk = float("nan")
    else:
        cp = (usl - lsl) / (6.0 * sigma_hat)
        cpu = (usl - x_double_bar) / (3.0 * sigma_hat)
        cpl = (x_double_bar - lsl) / (3.0 * sigma_hat)
        cpk = min(cpu, cpl)

    return CapabilityMetrics(
        sigma_hat=float(sigma_hat),
        cp=float(cp),
        cpu=float(cpu),
        cpl=float(cpl),
        cpk=float(cpk),
        lsl=float(lsl),
        usl=float(usl),
        target=float(target),
    )


def detect_consecutive_trends(
    values: np.ndarray | pd.Series,
    min_run: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flag points belonging to a monotonic trend of >= min_run consecutive points.

    Returns:
        (upward_flags, downward_flags): boolean numpy arrays of length len(values).
        Flags trigger on the min_run-th consecutive point and any subsequent points
        continuing the same monotonic trend.
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    up_flags = np.zeros(n, dtype=bool)
    down_flags = np.zeros(n, dtype=bool)

    if n < min_run:
        return up_flags, down_flags

    up_run = 1
    down_run = 1
    for i in range(1, n):
        if arr[i] > arr[i - 1]:
            up_run += 1
            down_run = 1
        elif arr[i] < arr[i - 1]:
            down_run += 1
            up_run = 1
        else:
            up_run = 1
            down_run = 1

        if up_run >= min_run:
            up_flags[i] = True
        if down_run >= min_run:
            down_flags[i] = True

    return up_flags, down_flags


def flag_out_of_control(
    subgroup_df: pd.DataFrame,
    limits: ControlLimits,
    min_trend_run: int = 7,
) -> pd.DataFrame:
    """Flag out-of-control lots (outside UCL/LCL or 7+ consecutive trending points)."""
    df = subgroup_df.copy()

    xbar_high = df["X_bar"] > limits.ucl_x
    xbar_low = df["X_bar"] < limits.lcl_x
    r_high = df["R"] > limits.ucl_r
    r_low = (df["R"] < limits.lcl_r) & (limits.lcl_r > 0.0)

    up_trend, down_trend = detect_consecutive_trends(df["X_bar"], min_run=min_trend_run)

    df["Xbar_Limit_OOC"] = xbar_high | xbar_low
    df["R_Limit_OOC"] = r_high | r_low
    df["Trend_Up_OOC"] = up_trend
    df["Trend_Down_OOC"] = down_trend
    df["Xbar_Flagged"] = df["Xbar_Limit_OOC"] | df["Trend_Up_OOC"] | df["Trend_Down_OOC"]
    df["R_Flagged"] = df["R_Limit_OOC"]
    df["Is_Flagged"] = df["Xbar_Flagged"] | df["R_Flagged"]

    reasons: list[str] = []
    for idx in range(len(df)):
        r_list: list[str] = []
        if xbar_high.iloc[idx]:
            r_list.append("X-bar > UCL")
        if xbar_low.iloc[idx]:
            r_list.append("X-bar < LCL")
        if r_high.iloc[idx]:
            r_list.append("R > UCL")
        if r_low.iloc[idx]:
            r_list.append("R < LCL")
        if up_trend[idx]:
            r_list.append(f"{min_trend_run}+ Upward Trend")
        if down_trend[idx]:
            r_list.append(f"{min_trend_run}+ Downward Trend")
        reasons.append("; ".join(r_list) if r_list else "In Control")

    df["Flag_Reason"] = reasons
    return df


def compute_yield_metrics(
    df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    lsl: float,
    usl: float,
    value_col: str = "BLT_um",
    defect_col: str = "Defect_Type",
) -> YieldMetrics:
    """Compute spec yield, overall defect-free yield, and flagged lot counts."""
    total_dies = len(df)
    in_spec_mask = (df[value_col] >= lsl) & (df[value_col] <= usl)
    in_spec_dies = int(in_spec_mask.sum())

    if defect_col in df.columns:
        no_defect_mask = df[defect_col].fillna("None").astype(str).str.strip().isin(["None", "", "nan"])
        good_dies = int((in_spec_mask & no_defect_mask).sum())
    else:
        good_dies = in_spec_dies

    spec_yield_pct = (in_spec_dies / total_dies * 100.0) if total_dies > 0 else 0.0
    overall_yield_pct = (good_dies / total_dies * 100.0) if total_dies > 0 else 0.0

    return YieldMetrics(
        total_dies=total_dies,
        in_spec_dies=in_spec_dies,
        good_dies=good_dies,
        spec_yield_pct=float(spec_yield_pct),
        overall_yield_pct=float(overall_yield_pct),
        total_lots=len(subgroup_df),
        flagged_lots_count=int(subgroup_df["Is_Flagged"].sum()),
    )


def compute_defect_pareto(
    df: pd.DataFrame,
    defect_col: str = "Defect_Type",
) -> pd.DataFrame:
    """Compute defect counts, percentage share, and cumulative percentage for Pareto chart."""
    if defect_col not in df.columns:
        return pd.DataFrame(columns=["Defect_Type", "Count", "Percent", "Cumulative_Pct"])

    cleaned = df[defect_col].fillna("None").astype(str).str.strip()
    defects = cleaned[~cleaned.isin(["None", "", "nan"])]

    if defects.empty:
        return pd.DataFrame(columns=["Defect_Type", "Count", "Percent", "Cumulative_Pct"])

    counts = defects.value_counts().reset_index()
    counts.columns = ["Defect_Type", "Count"]
    total = counts["Count"].sum()
    counts["Percent"] = counts["Count"] / total * 100.0
    counts["Cumulative_Pct"] = counts["Percent"].cumsum()
    return counts


def run_spc_analysis(
    df: pd.DataFrame,
    lsl: float = 20.0,
    usl: float = 30.0,
    target: float = 25.0,
    lot_col: str = "Lot_ID",
    value_col: str = "BLT_um",
    defect_col: str = "Defect_Type",
    min_trend_run: int = 7,
) -> SPCResult:
    """Run the full SPC and Yield analysis pipeline on a Die Attach BLT DataFrame."""
    subgroup_df, x_double_bar, r_bar, subgroup_size = compute_subgroup_stats(
        df, lot_col=lot_col, value_col=value_col
    )
    limits = compute_control_limits(
        x_double_bar=x_double_bar,
        r_bar=r_bar,
        subgroup_size=subgroup_size,
    )
    capability = compute_process_capability(
        x_double_bar=x_double_bar,
        r_bar=r_bar,
        lsl=lsl,
        usl=usl,
        target=target,
        subgroup_size=subgroup_size,
    )
    flagged_subgroups = flag_out_of_control(
        subgroup_df=subgroup_df,
        limits=limits,
        min_trend_run=min_trend_run,
    )
    yield_metrics = compute_yield_metrics(
        df=df,
        subgroup_df=flagged_subgroups,
        lsl=lsl,
        usl=usl,
        value_col=value_col,
        defect_col=defect_col,
    )
    pareto_df = compute_defect_pareto(df=df, defect_col=defect_col)

    return SPCResult(
        raw_df=df,
        subgroup_df=flagged_subgroups,
        limits=limits,
        capability=capability,
        yield_metrics=yield_metrics,
        pareto_df=pareto_df,
    )
