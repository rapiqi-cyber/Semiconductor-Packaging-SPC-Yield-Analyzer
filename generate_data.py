"""Synthetic dataset generator for Die Attach Bond Line Thickness (BLT) SPC monitoring.

Generates 50 production lots (Lot_001 to Lot_050) with 5 die measurements per lot (n=5),
target 25.0 um, LSL 20.0 um, USL 30.0 um, and realistic semiconductor packaging defects.
Injects:
  - Lot 18: Out-of-control excursion spike (elevated BLT & spread).
  - Lots 35-42: Gradual upward drift simulating dispense nozzle wear.
"""

from pathlib import Path
import numpy as np
import pandas as pd

TARGET_UM = 25.0
LSL_UM = 20.0
USL_UM = 30.0
NUM_LOTS = 50
SUBGROUP_SIZE = 5

DEFECT_TYPES = ["Solder Void", "Epoxy Bleed", "Die Tilt", "Delamination"]
BASELINE_DEFECT_WEIGHTS = [0.46, 0.28, 0.16, 0.10]


def generate_blt_dataset(seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible Die Attach BLT dataset with injected process anomalies."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for lot_num in range(1, NUM_LOTS + 1):
        lot_id = f"Lot_{lot_num:03d}"

        if lot_num == 18:
            # Out-of-control excursion spike (e.g., dispense pressure valve surge)
            lot_mean = 29.6
            within_std = 1.45
            measurements = rng.normal(loc=lot_mean, scale=within_std, size=SUBGROUP_SIZE)
        elif 35 <= lot_num <= 42:
            # Gradual upward drift simulating dispense nozzle wear (8 consecutive lots)
            step = lot_num - 35
            target_lot_mean = 24.4 + step * 0.62
            raw = rng.normal(loc=0.0, scale=0.65, size=SUBGROUP_SIZE)
            # Center sample around exact drifting mean so subgroup X-bar trends monotonically
            measurements = target_lot_mean + (raw - raw.mean())
        else:
            # Normal in-control baseline production
            lot_center = rng.normal(loc=TARGET_UM, scale=0.35)
            measurements = rng.normal(loc=lot_center, scale=0.75, size=SUBGROUP_SIZE)

        measurements = np.round(measurements, 3)

        for die_idx, blt in enumerate(measurements, start=1):
            defect = _assign_defect(blt=blt, lot_num=lot_num, rng=rng)
            rows.append(
                {
                    "Lot_ID": lot_id,
                    "Die_Number": die_idx,
                    "BLT_um": float(blt),
                    "Defect_Type": defect,
                }
            )

    return pd.DataFrame(rows)


def _assign_defect(blt: float, lot_num: int, rng: np.random.Generator) -> str:
    """Assign a realistic packaging defect type based on BLT excursion and background rates."""
    if blt > USL_UM:
        return str(rng.choice(["Epoxy Bleed", "Solder Void", "Die Tilt"], p=[0.45, 0.35, 0.20]))
    if blt < LSL_UM:
        return str(rng.choice(["Delamination", "Solder Void", "Die Tilt"], p=[0.50, 0.30, 0.20]))

    # Elevated defect probability during excursion / late nozzle wear
    if lot_num == 18:
        defect_prob = 0.55
    elif 39 <= lot_num <= 42:
        defect_prob = 0.22
    else:
        defect_prob = 0.06

    if rng.random() < defect_prob:
        return str(rng.choice(DEFECT_TYPES, p=BASELINE_DEFECT_WEIGHTS))
    return "None"


def main() -> None:
    output_path = Path(__file__).resolve().parent / "data" / "die_attach_blt_lots.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_blt_dataset(seed=42)
    df.to_csv(output_path, index=False)

    lot_means = df.groupby("Lot_ID")["BLT_um"].mean()
    defects_count = (df["Defect_Type"] != "None").sum()
    oos_count = ((df["BLT_um"] < LSL_UM) | (df["BLT_um"] > USL_UM)).sum()

    print(f"Generated {len(df)} measurements across {df['Lot_ID'].nunique()} lots -> {output_path}")
    print(f"Overall Mean BLT: {df['BLT_um'].mean():.3f} um | Lot_018 Mean: {lot_means['Lot_018']:.3f} um")
    print(f"Out-of-Spec Dies: {oos_count} | Total Defective Dies: {defects_count}")


if __name__ == "__main__":
    main()
