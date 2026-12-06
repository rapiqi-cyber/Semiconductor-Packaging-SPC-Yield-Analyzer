"""Unit tests for the Semiconductor Packaging SPC & Yield Engine."""

from pathlib import Path
import pandas as pd
import pytest

from spc_engine import (
    compute_control_limits,
    compute_process_capability,
    detect_consecutive_trends,
    run_spc_analysis,
)


def test_cp_cpk_centered_process():
    """Verify exact Cp and Cpk formulas using sigma_hat = R_bar / d2 (n=5, d2=2.326)."""
    x_double_bar = 25.0
    r_bar = 2.326  # Chosen so sigma_hat = 2.326 / 2.326 = 1.0 exactly
    lsl, usl, target = 20.0, 30.0, 25.0

    cap = compute_process_capability(
        x_double_bar=x_double_bar,
        r_bar=r_bar,
        lsl=lsl,
        usl=usl,
        target=target,
        subgroup_size=5,
    )

    assert cap.sigma_hat == pytest.approx(1.0, rel=1e-9)
    # Cp = (30 - 20) / (6 * 1.0) = 10 / 6 = 1.666666...
    assert cap.cp == pytest.approx(10.0 / 6.0, rel=1e-9)
    # Centered process: Cpu = Cpl = Cpk = (30 - 25) / (3 * 1.0) = 5 / 3 = Cp
    assert cap.cpu == pytest.approx(5.0 / 3.0, rel=1e-9)
    assert cap.cpl == pytest.approx(5.0 / 3.0, rel=1e-9)
    assert cap.cpk == pytest.approx(5.0 / 3.0, rel=1e-9)


def test_cp_cpk_off_center_process():
    """Verify Cpk equals min(Cpu, Cpl) when process mean is shifted off-target."""
    x_double_bar = 27.0  # Shifted +2.0 um toward USL
    r_bar = 2.326        # sigma_hat = 1.0
    lsl, usl = 20.0, 30.0

    cap = compute_process_capability(
        x_double_bar=x_double_bar,
        r_bar=r_bar,
        lsl=lsl,
        usl=usl,
        subgroup_size=5,
    )

    assert cap.cp == pytest.approx(10.0 / 6.0, rel=1e-9)
    assert cap.cpu == pytest.approx((30.0 - 27.0) / 3.0, rel=1e-9)  # 1.0
    assert cap.cpl == pytest.approx((27.0 - 20.0) / 3.0, rel=1e-9)  # 2.3333...
    assert cap.cpk == pytest.approx(1.0, rel=1e-9)


def test_control_limits_n5_constants():
    """Verify X-bar and R chart control limits using A2=0.577, D3=0, D4=2.114."""
    x_double_bar = 25.0
    r_bar = 2.0

    lim = compute_control_limits(x_double_bar=x_double_bar, r_bar=r_bar, subgroup_size=5)

    assert lim.ucl_x == pytest.approx(25.0 + 0.577 * 2.0, rel=1e-9)
    assert lim.lcl_x == pytest.approx(25.0 - 0.577 * 2.0, rel=1e-9)
    assert lim.ucl_r == pytest.approx(2.114 * 2.0, rel=1e-9)
    assert lim.lcl_r == pytest.approx(0.0, rel=1e-9)


def test_detect_consecutive_trends():
    """Verify 7+ consecutive upward and downward trend detection."""
    up_series = [10, 11, 12, 13, 14, 15, 16, 17, 12]
    up, down = detect_consecutive_trends(up_series, min_run=7)
    assert list(up) == [False, False, False, False, False, False, True, True, False]
    assert not any(down)

    down_series = [20, 19, 18, 17, 16, 15, 14, 15]
    up2, down2 = detect_consecutive_trends(down_series, min_run=7)
    assert not any(up2)
    assert list(down2) == [False, False, False, False, False, False, True, False]


def test_generated_dataset_detects_lot18_and_nozzle_wear_drift():
    """End-to-end check on generated CSV: Lot_018 spike and Lots 35-42 upward trend."""
    csv_path = Path(__file__).resolve().parent.parent / "data" / "die_attach_blt_lots.csv"
    df = pd.read_csv(csv_path)

    result = run_spc_analysis(df, lsl=20.0, usl=30.0, target=25.0)
    sub = result.subgroup_df.set_index("Lot_ID")

    assert len(sub) == 50
    assert sub.loc["Lot_018", "Xbar_Limit_OOC"]
    assert "X-bar > UCL" in sub.loc["Lot_018", "Flag_Reason"]

    # Lots 35..42 form an 8-point monotonic upward trend -> Lots 41 & 42 trigger 7+ trend
    assert sub.loc["Lot_041", "Trend_Up_OOC"]
    assert sub.loc["Lot_042", "Trend_Up_OOC"]
    assert "7+ Upward Trend" in sub.loc["Lot_041", "Flag_Reason"]
