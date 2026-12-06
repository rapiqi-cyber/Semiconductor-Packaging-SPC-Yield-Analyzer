"""Semiconductor Packaging SPC & Yield Analyzer — Interactive Streamlit Dashboard.

Monitors Die Attach Bond Line Thickness (BLT) using X-bar & R control charts,
process capability indices (Cp, Cpk), distribution analysis, and defect Pareto charts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from spc_engine import SPCResult, run_spc_analysis

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "die_attach_blt_lots.csv"

st.set_page_config(
    page_title="Semiconductor Packaging SPC & Yield Analyzer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for portfolio-ready KPI cards and layout polish
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 14px 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_default_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def capability_label(val: float) -> str:
    if np.isnan(val):
        return "N/A"
    if val >= 1.33:
        return "Capable (≥ 1.33)"
    if val >= 1.00:
        return "Marginal (1.00–1.33)"
    return "Incapable (< 1.00)"


def build_xbar_chart(result: SPCResult) -> go.Figure:
    """Create interactive X-bar control chart with red markers on flagged lots."""
    df = result.subgroup_df
    lim = result.limits
    flagged = df[df["Xbar_Flagged"]]

    fig = go.Figure()

    # Main subgroup mean trace
    fig.add_trace(
        go.Scatter(
            x=df["Lot_ID"],
            y=df["X_bar"],
            mode="lines+markers",
            name="Subgroup Mean (X̄)",
            line=dict(color="#1f77b4", width=2),
            marker=dict(color="#1f77b4", size=7),
            customdata=np.stack([df["R"], df["Flag_Reason"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "X̄: %{y:.3f} µm<br>"
                "R: %{customdata[0]:.3f} µm<br>"
                "Status: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    # Red markers for flagged lots
    if not flagged.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged["Lot_ID"],
                y=flagged["X_bar"],
                mode="markers",
                name="Flagged Excursion",
                marker=dict(
                    color="#d62728",
                    size=12,
                    symbol="circle",
                    line=dict(color="#ffffff", width=1.5),
                ),
                customdata=np.stack([flagged["R"], flagged["Flag_Reason"]], axis=-1),
                hovertemplate=(
                    "<b>%{x} (FLAGGED)</b><br>"
                    "X̄: %{y:.3f} µm<br>"
                    "R: %{customdata[0]:.3f} µm<br>"
                    "Reason: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    # Control limits and centerline
    fig.add_hline(
        y=lim.ucl_x,
        line_dash="dash",
        line_color="#d62728",
        annotation_text=f"UCL = {lim.ucl_x:.2f} µm",
        annotation_position="top right",
    )
    fig.add_hline(
        y=lim.cl_x,
        line_dash="solid",
        line_color="#2ca02c",
        annotation_text=f"X̄̄ = {lim.cl_x:.2f} µm",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=lim.lcl_x,
        line_dash="dash",
        line_color="#d62728",
        annotation_text=f"LCL = {lim.lcl_x:.2f} µm",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="X̄ Control Chart — Subgroup Mean BLT (µm)",
        xaxis_title="Lot ID",
        yaxis_title="Mean BLT (µm)",
        height=390,
        margin=dict(l=50, r=30, t=55, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(tickangle=-45, nticks=25),
        hovermode="closest",
    )
    return fig


def build_r_chart(result: SPCResult) -> go.Figure:
    """Create interactive R (Range) control chart with red markers on flagged lots."""
    df = result.subgroup_df
    lim = result.limits
    flagged = df[df["R_Flagged"]]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["Lot_ID"],
            y=df["R"],
            mode="lines+markers",
            name="Subgroup Range (R)",
            line=dict(color="#636efa", width=2),
            marker=dict(color="#636efa", size=7),
            customdata=np.stack([df["X_bar"], df["Flag_Reason"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "R: %{y:.3f} µm<br>"
                "X̄: %{customdata[0]:.3f} µm<br>"
                "Status: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    if not flagged.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged["Lot_ID"],
                y=flagged["R"],
                mode="markers",
                name="Flagged Range Excursion",
                marker=dict(
                    color="#d62728",
                    size=12,
                    symbol="circle",
                    line=dict(color="#ffffff", width=1.5),
                ),
                customdata=np.stack([flagged["X_bar"], flagged["Flag_Reason"]], axis=-1),
                hovertemplate=(
                    "<b>%{x} (FLAGGED)</b><br>"
                    "R: %{y:.3f} µm<br>"
                    "X̄: %{customdata[0]:.3f} µm<br>"
                    "Reason: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=lim.ucl_r,
        line_dash="dash",
        line_color="#d62728",
        annotation_text=f"UCL = {lim.ucl_r:.2f} µm",
        annotation_position="top right",
    )
    fig.add_hline(
        y=lim.cl_r,
        line_dash="solid",
        line_color="#2ca02c",
        annotation_text=f"R̄ = {lim.cl_r:.2f} µm",
        annotation_position="top right",
    )
    fig.add_hline(
        y=lim.lcl_r,
        line_dash="dash",
        line_color="#d62728",
        annotation_text=f"LCL = {lim.lcl_r:.2f} µm",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="R Control Chart — Within-Lot BLT Range (µm)",
        xaxis_title="Lot ID",
        yaxis_title="Range R (µm)",
        height=360,
        margin=dict(l=50, r=30, t=55, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(tickangle=-45, nticks=25),
        hovermode="closest",
    )
    return fig


def build_distribution_histogram(result: SPCResult, value_col: str = "BLT_um") -> go.Figure:
    """Create BLT distribution histogram with LSL, USL, Target, and normal fit overlay."""
    values = result.raw_df[value_col].dropna().to_numpy(dtype=float)
    cap = result.capability
    mean_val = result.limits.x_double_bar
    sigma_hat = cap.sigma_hat

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=values,
            nbinsx=28,
            name="Die BLT Measurements",
            marker_color="#1f77b4",
            opacity=0.75,
            histnorm="probability density",
        )
    )

    # Normal curve based on estimated within-subgroup sigma_hat
    if sigma_hat > 0 and not np.isnan(sigma_hat):
        x_min = min(values.min(), cap.lsl) - 1.0
        x_max = max(values.max(), cap.usl) + 1.0
        x_grid = np.linspace(x_min, x_max, 250)
        y_pdf = (1.0 / (sigma_hat * np.sqrt(2.0 * np.pi))) * np.exp(
            -0.5 * ((x_grid - mean_val) / sigma_hat) ** 2
        )
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_pdf,
                mode="lines",
                name=f"Normal Fit (σ̂ = {sigma_hat:.2f} µm)",
                line=dict(color="#ff7f0e", width=2.5),
            )
        )

    fig.add_vline(
        x=cap.lsl,
        line_dash="dash",
        line_color="#d62728",
        line_width=2,
        annotation_text=f"LSL ({cap.lsl:.1f})",
        annotation_position="top left",
    )
    fig.add_vline(
        x=cap.usl,
        line_dash="dash",
        line_color="#d62728",
        line_width=2,
        annotation_text=f"USL ({cap.usl:.1f})",
        annotation_position="top right",
    )
    fig.add_vline(
        x=cap.target,
        line_dash="dot",
        line_color="#2ca02c",
        line_width=2,
        annotation_text=f"Target ({cap.target:.1f})",
        annotation_position="top",
    )

    fig.update_layout(
        title="Die Attach BLT Distribution vs. Specification Limits",
        xaxis_title="Bond Line Thickness (µm)",
        yaxis_title="Probability Density",
        height=400,
        margin=dict(l=50, r=30, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_pareto_chart(result: SPCResult) -> go.Figure:
    """Create Defect Pareto chart (bar counts + cumulative % line on secondary axis)."""
    pareto = result.pareto_df
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=pareto["Defect_Type"],
            y=pareto["Count"],
            name="Defect Count",
            marker_color="#1f77b4",
            text=pareto["Count"],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=pareto["Defect_Type"],
            y=pareto["Cumulative_Pct"],
            name="Cumulative %",
            mode="lines+markers",
            line=dict(color="#d62728", width=2.5),
            marker=dict(color="#d62728", size=8),
            hovertemplate="<b>%{x}</b><br>Cumulative: %{y:.1f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    # 80% Pareto reference line on secondary axis
    fig.add_hline(
        y=80.0,
        line_dash="dot",
        line_color="rgba(214, 39, 40, 0.55)",
        secondary_y=True,
        annotation_text="80% Threshold",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="Packaging Defect Pareto Analysis",
        height=400,
        margin=dict(l=50, r=50, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text="Defect Mode")
    fig.update_yaxes(title_text="Defect Count", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Percentage (%)", range=[0, 108], secondary_y=True)
    return fig


def main() -> None:
    st.title("🔬 Semiconductor Packaging SPC & Yield Analyzer")
    st.caption(
        "Die Attach Bond Line Thickness (BLT) Statistical Process Control, "
        "Capability Analysis (Cp / Cpk), and Defect Pareto Monitoring"
    )

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("Data & Specifications")

        uploaded_file = st.file_uploader(
            "Upload Custom BLT Dataset (CSV)",
            type=["csv"],
            help="Required columns: Lot_ID, BLT_um. Optional column: Defect_Type.",
        )

        if DEFAULT_DATA_PATH.exists():
            st.download_button(
                label="Download Sample CSV",
                data=DEFAULT_DATA_PATH.read_bytes(),
                file_name="die_attach_blt_lots.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()
        st.subheader("Specification Limits (µm)")
        target = st.number_input("Target BLT (µm)", value=25.0, step=0.5, format="%.2f")
        col_l, col_u = st.columns(2)
        with col_l:
            lsl = st.number_input("LSL (µm)", value=20.0, step=0.5, format="%.2f")
        with col_u:
            usl = st.number_input("USL (µm)", value=30.0, step=0.5, format="%.2f")

        st.subheader("SPC Rules")
        min_trend_run = st.slider(
            "Consecutive Trend Rule (points)",
            min_value=5,
            max_value=10,
            value=7,
            help="Flag lots when this many consecutive subgroup means trend strictly up or down.",
        )

    # --- Load Data ---
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            dataset_label = f"Uploaded dataset: `{uploaded_file.name}`"
        except Exception as exc:
            st.error(f"Failed to read uploaded CSV: {exc}")
            return
    else:
        if not DEFAULT_DATA_PATH.exists():
            st.error(
                f"Default dataset not found at `{DEFAULT_DATA_PATH}`. "
                "Please run `python generate_data.py` or upload a CSV file."
            )
            return
        df = load_default_dataset(DEFAULT_DATA_PATH)
        dataset_label = "Default dataset: `data/die_attach_blt_lots.csv` (50 lots, n=5)"

    # --- Run SPC Engine ---
    try:
        result = run_spc_analysis(
            df=df,
            lsl=lsl,
            usl=usl,
            target=target,
            min_trend_run=min_trend_run,
        )
    except ValueError as exc:
        st.error(f"Analysis Error: {exc}")
        return

    with st.sidebar:
        st.divider()
        st.subheader("Active SPC Constants")
        c = result.limits.constants
        st.markdown(
            f"- Subgroup size `n = {result.limits.subgroup_size}`\n"
            f"- `A2 = {c['A2']:.3f}`, `d2 = {c['d2']:.3f}`\n"
            f"- `D3 = {c['D3']:.3f}`, `D4 = {c['D4']:.3f}`\n"
            f"- `σ̂ = R̄ / d2 = {result.capability.sigma_hat:.3f} µm`"
        )

    st.info(dataset_label)

    # --- KPI Cards ---
    ym = result.yield_metrics
    cap = result.capability

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            label="Yield %",
            value=f"{ym.overall_yield_pct:.1f}%",
            delta=f"Spec Yield: {ym.spec_yield_pct:.1f}% ({ym.good_dies}/{ym.total_dies} dies)",
            delta_color="off",
        )
    with k2:
        st.metric(
            label="Process Capability (Cp)",
            value=f"{cap.cp:.2f}" if not np.isnan(cap.cp) else "N/A",
            delta=capability_label(cap.cp),
            delta_color="normal" if cap.cp >= 1.33 else "inverse",
        )
    with k3:
        st.metric(
            label="Centered Capability (Cpk)",
            value=f"{cap.cpk:.2f}" if not np.isnan(cap.cpk) else "N/A",
            delta=capability_label(cap.cpk),
            delta_color="normal" if cap.cpk >= 1.33 else "inverse",
        )
    with k4:
        st.metric(
            label="Flagged Excursions",
            value=f"{ym.flagged_lots_count}",
            delta=f"out of {ym.total_lots} lots",
            delta_color="inverse" if ym.flagged_lots_count > 0 else "normal",
        )

    # --- Control Charts ---
    st.subheader("Statistical Process Control Charts")
    st.plotly_chart(build_xbar_chart(result), use_container_width=True)
    st.plotly_chart(build_r_chart(result), use_container_width=True)

    # --- Distribution & Defect Pareto ---
    st.subheader("Capability Distribution & Defect Analysis")
    col_dist, col_pareto = st.columns(2)

    with col_dist:
        st.plotly_chart(build_distribution_histogram(result), use_container_width=True)

    with col_pareto:
        if result.pareto_df.empty:
            st.info("No defects recorded in this dataset (all Defect_Type values are 'None').")
        else:
            st.plotly_chart(build_pareto_chart(result), use_container_width=True)

    # --- Excursion Investigation Table ---
    st.subheader("Flagged Excursion Log")
    flagged_df = result.subgroup_df[result.subgroup_df["Is_Flagged"]].copy()
    if flagged_df.empty:
        st.success("All production lots are currently within statistical control.")
    else:
        display_cols = ["Lot_ID", "n", "X_bar", "R", "Min", "Max", "Flag_Reason"]
        st.dataframe(
            flagged_df[display_cols].style.format(
                {"X_bar": "{:.3f}", "R": "{:.3f}", "Min": "{:.3f}", "Max": "{:.3f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("View Full Lot-by-Lot SPC Summary"):
        summary_cols = ["Lot_ID", "n", "X_bar", "R", "Min", "Max", "Std", "Flag_Reason"]
        st.dataframe(
            result.subgroup_df[summary_cols].style.format(
                {
                    "X_bar": "{:.3f}",
                    "R": "{:.3f}",
                    "Min": "{:.3f}",
                    "Max": "{:.3f}",
                    "Std": "{:.3f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
