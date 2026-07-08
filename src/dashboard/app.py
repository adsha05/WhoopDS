"""Streamlit dashboard for PulseIQ wearable analytics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYTICS_DIR = PROJECT_ROOT / "data" / "analytics"

st.set_page_config(
    page_title="PulseIQ Wearable Intelligence",
    page_icon="⌁",
    layout="wide",
)


@st.cache_data
def load_result(name: str) -> pd.DataFrame:
    path = ANALYTICS_DIR / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Run `python -m src.analytics.run_analytics_queries`."
        )
    return pd.read_parquet(path)


def main() -> None:
    st.title("PulseIQ Wearable Intelligence")
    st.caption("Recovery, sleep, strain, device quality, and user-risk monitoring")

    try:
        daily = load_result("01_daily_kpi_summary")
        zones = load_result("02_recovery_zone_analysis")
        sleep = load_result("03_sleep_recovery_analysis")
        strain = load_result("04_strain_next_day_recovery")
        quality = load_result("05_data_quality_summary")
        devices = load_result("06_device_version_quality")
        segments = load_result("07_user_segments")
        risks = load_result("08_user_risk_candidates")
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    daily["date"] = pd.to_datetime(daily["date"])
    latest = daily.sort_values("date").iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active users", f"{int(latest['active_users']):,}")
    c2.metric("Average recovery", f"{latest['avg_recovery_score']:.1f}")
    c3.metric("Average sleep", f"{latest['avg_sleep_hours']:.1f} h")
    c4.metric("Average completeness", f"{100 * latest['avg_data_completeness']:.1f}%")

    overview, recovery, risk, data_quality = st.tabs(
        ["Overview", "Recovery drivers", "Risk candidates", "Data quality"]
    )

    with overview:
        st.plotly_chart(
            px.line(
                daily,
                x="date",
                y=["avg_recovery_score", "avg_sleep_performance"],
                title="Daily recovery and sleep performance",
                labels={"value": "Score", "variable": "Metric"},
            ),
            use_container_width=True,
        )
        left, right = st.columns(2)
        left.plotly_chart(
            px.bar(
                zones,
                x="recovery_zone",
                y="observation_pct",
                color="recovery_zone",
                color_discrete_map={"green": "#20a464", "yellow": "#e3ad29", "red": "#d94b4b"},
                title="Recovery-zone distribution",
            ),
            use_container_width=True,
        )
        segment_counts = (
            segments.groupby("user_segment", as_index=False)
            .size()
            .rename(columns={"size": "users"})
        )
        right.plotly_chart(
            px.pie(
                segment_counts,
                names="user_segment",
                values="users",
                hole=0.45,
                title="User segments",
            ),
            use_container_width=True,
        )

    with recovery:
        left, right = st.columns(2)
        left.plotly_chart(
            px.bar(
                sleep,
                x="sleep_bucket",
                y="avg_next_day_recovery",
                color="avg_next_day_recovery",
                title="Sleep duration vs. next-day recovery",
            ),
            use_container_width=True,
        )
        right.plotly_chart(
            px.bar(
                strain,
                x="strain_bucket",
                y="avg_next_day_recovery",
                color="avg_recovery_change",
                title="Strain vs. next-day recovery",
            ),
            use_container_width=True,
        )
        st.dataframe(zones, use_container_width=True, hide_index=True)

    with risk:
        threshold = st.slider("Minimum risk score", 0, 8, 2)
        filtered_risks = risks.loc[risks["risk_score"] >= threshold]
        st.metric("Flagged users", f"{len(filtered_risks):,}")
        st.dataframe(
            filtered_risks,
            use_container_width=True,
            hide_index=True,
            column_config={
                "risk_score": st.column_config.ProgressColumn(
                    "Risk score", min_value=0, max_value=8
                )
            },
        )

    with data_quality:
        st.plotly_chart(
            px.line(
                quality,
                x="date",
                y="low_quality_pct",
                title="Low-quality records over time",
                labels={"low_quality_pct": "Low-quality records (%)"},
            ),
            use_container_width=True,
        )
        st.subheader("Device comparison")
        st.dataframe(devices, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
