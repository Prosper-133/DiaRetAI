from pathlib import Path
import streamlit as st
import pandas as pd
import altair as alt
from PIL import Image

# ==========================================
# DATA & PREVIEW PATH CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "2. Groundtruths" / "Development Labels.csv"
PREVIEW_DIR = BASE_DIR / "dashboard_imgs"

# Static repository-bound preview images for each DR stage.
STAGE_PREVIEWS = {
    "No DR": "IDRiD_118.jpg",
    "Mild Non-proliferative DR": "IDRiD_021.jpg",
    "Moderate Non-proliferative DR": "IDRiD_003.jpg",
    "Severe Non-proliferative DR": "IDRiD_001.jpg",
    "Proliferative DR": "IDRiD_005.jpg",
}

APP_TITLE = "DiaRetAI Dashboard"

# Sidebar filter buttons use full, plain labels
FILTER_STAGES = [
    "No DR",
    "Mild Non-proliferative DR",
    "Moderate Non-proliferative DR",
    "Severe Non-proliferative DR",
    "Proliferative DR",
]

# Charts and balance table use compact labels
CHART_STAGES = [
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
]

FILTER_TO_CHART = dict(zip(FILTER_STAGES, CHART_STAGES))

DR_COLORS = [
    "#10b981",  # No DR
    "#0284c7",  # Mild NPDR
    "#eab308",  # Moderate NPDR
    "#ea580c",  # Severe NPDR
    "#b91c1c",  # Proliferative DR
]

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def configure_altair_dark(
    chart: alt.Chart,
    height: int = 330,
    padding: dict | None = None,
) -> alt.Chart:
    props = {"height": height}
    if padding is not None:
        props["padding"] = padding
    return (
        chart.properties(**props)
        .configure(background="#0f172a")
        .configure_view(strokeWidth=0, fill="#0f172a")
        .configure_axis(
            domainColor="#334155",
            gridColor="#1e293b",
            tickColor="#334155",
            labelColor="#cbd5e1",
            titleColor="#cbd5e1",
        )
    )


st.markdown(
    """
    <style>
        :root {
            color-scheme: dark;
        }
        html, body,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stSidebar"],
        [data-testid="stSidebarContent"] {
            background-color: #090e16 !important;
            color: #e2e8f0 !important;
            overflow-x: hidden;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.2) !important;
        }

        /* Clearly labeled collapsed sidebar toggle ("Filters") */
        [data-testid="stSidebarCollapsedControl"],
        button[data-testid="collapsedControl"] {
            position: fixed !important;
            top: 0.85rem !important;
            left: 0.85rem !important;
            z-index: 999 !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 6px !important;
            width: auto !important;
            height: auto !important;
            padding: 6px 12px !important;
            border-radius: 999px !important;
            background: #111827 !important;
            border: 1px solid #3b82f6 !important;
            color: #f8fafc !important;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45) !important;
        }
        [data-testid="stSidebarCollapsedControl"]:hover,
        button[data-testid="collapsedControl"]:hover {
            background: #1d4ed8 !important;
            border-color: #60a5fa !important;
        }
        [data-testid="stSidebarCollapsedControl"]::after,
        button[data-testid="collapsedControl"]::after {
            content: "Filters";
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            color: #f8fafc;
        }

        /* Dark sidebar filter buttons (both secondary and primary/active) */
        [data-testid="stSidebar"] button[kind="secondary"],
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
            background-color: #111827 !important;
            color: #e2e8f0 !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 10px !important;
            font-weight: 500 !important;
            transition: background-color 0.15s ease, border-color 0.15s ease !important;
        }
        [data-testid="stSidebar"] button[kind="secondary"]:hover,
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
            background-color: #1e293b !important;
            border-color: #3b82f6 !important;
            color: #f8fafc !important;
        }
        [data-testid="stSidebar"] button[kind="primary"],
        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%) !important;
            color: #ffffff !important;
            border: 1px solid #3b82f6 !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
        }
        [data-testid="stSidebar"] button[kind="primary"]:hover,
        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover {
            background: linear-gradient(135deg, #1e40af 0%, #1d4ed8 100%) !important;
            color: #ffffff !important;
        }

        .block-container {
            padding-top: 3.1rem;
            padding-bottom: 2rem;
            max-width: 100%;
        }
        .hero-box {
            background: linear-gradient(135deg, #1649c7 0%, #1d4ed8 100%);
            padding: 1.25rem 1.55rem;
            border-radius: 12px;
            color: #ffffff;
            margin-bottom: 1rem;
        }
        .hero-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 12px;
            flex-wrap: wrap;
        }
        .hero-box h1 {
            color: #ffffff;
            font-size: clamp(1.35rem, 3vw, 1.9rem);
            margin-bottom: 0.35rem;
            font-weight: 700;
        }
        .hero-box p {
            color: #dbeafe;
            font-size: clamp(0.9rem, 1.5vw, 0.98rem);
            line-height: 1.5;
            margin-bottom: 0;
        }
        .filter-pill {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(255, 255, 255, 0.28);
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            white-space: nowrap;
            color: #f8fafc;
        }
        .panel-card {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 12px;
            padding: 14px 16px;
            background: #0f172a;
            height: 100%;
        }
        .panel-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 2px;
        }
        .chart-subtitle {
            color: #94a3b8;
            font-size: 0.82rem;
            margin-bottom: 10px;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc !important;
            border: 1px solid #e2e8f0 !important;
            border-left: 5px solid #2563eb !important;
            padding: 0.85rem 1.05rem;
            border-radius: 10px;
        }
        div[data-testid="stMetric"] label {
            color: #475569 !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #0f172a !important;
            font-size: clamp(1.3rem, 2.4vw, 1.8rem) !important;
            font-weight: 700 !important;
        }
        .badge-dr {
            display: inline-block;
            background-color: #dbeafe;
            color: #1e3a8a;
            padding: 4px 11px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.82rem;
            margin-bottom: 10px;
            line-height: 1.3;
        }
        .viewer-box [data-testid="stImage"] img {
            width: 100%;
            height: 320px;
            object-fit: cover;
            border-radius: 10px;
        }
        .donut-panel {
            display: flex;
            flex-direction: column;
        }
        .donut-legend-top {
            text-align: center;
            margin-top: 2px;
            margin-bottom: 4px;
            line-height: 1.5;
        }
        .donut-align {
            width: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
            padding-top: 38px;
        }
        .donut-align [data-testid="stVegaLiteChart"] {
            width: 100% !important;
            display: flex !important;
            justify-content: center !important;
            overflow: visible !important;
            background-color: #0f172a !important;
        }
        .donut-align [data-testid="stVegaLiteChart"] > div {
            width: 100% !important;
            display: flex !important;
            justify-content: center !important;
        }
        [data-testid="stVegaLiteChart"],
        [data-testid="stVegaLiteChart"] canvas,
        [data-testid="stVegaLiteChart"] svg {
            background-color: #0f172a !important;
        }

        /* Dark dataframe / glide-data-grid styling */
        [data-testid="stDataFrame"],
        [data-testid="stDataFrame"] > div,
        [data-testid="stDataFrameResizable"] {
            background-color: #0f172a !important;
            border-color: rgba(148, 163, 184, 0.25) !important;
            border-radius: 10px !important;
            color: #e2e8f0 !important;
        }
        [data-testid="stDataFrame"] [role="columnheader"],
        [data-testid="stDataFrame"] [role="gridcell"] {
            background-color: #0f172a !important;
            color: #e2e8f0 !important;
            border-color: rgba(148, 163, 184, 0.18) !important;
        }
        [data-testid="stDataFrame"] [role="columnheader"] {
            background-color: #162033 !important;
            color: #f8fafc !important;
            font-weight: 700 !important;
        }
        .dvn-scroller {
            background-color: #0f172a !important;
            --gdg-bg-cell: #0f172a !important;
            --gdg-bg-cell-medium: #131d31 !important;
            --gdg-bg-header: #162033 !important;
            --gdg-bg-header-has-focus: #1e293b !important;
            --gdg-bg-header-hovered: #1e293b !important;
            --gdg-border-color: rgba(148, 163, 184, 0.2) !important;
            --gdg-text-dark: #e2e8f0 !important;
            --gdg-text-medium: #cbd5e1 !important;
            --gdg-text-header: #f8fafc !important;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 3.1rem;
                padding-left: 0.65rem;
                padding-right: 0.65rem;
            }
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.75rem !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                flex: 1 1 100% !important;
                width: 100% !important;
                min-width: 100% !important;
            }
            .viewer-box [data-testid="stImage"] img {
                height: 260px;
            }
            .donut-legend-top {
                margin-top: 2px;
            }
            .donut-align {
                padding-top: 18px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dr_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        st.error(f"Could not find CSV file at: `{csv_path}`.")
        st.stop()

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.contains("^Unnamed:")]

    grade_to_filter = {
        0: "No DR",
        1: "Mild Non-proliferative DR",
        2: "Moderate Non-proliferative DR",
        3: "Severe Non-proliferative DR",
        4: "Proliferative DR",
    }

    df["Retinopathy grade"] = pd.to_numeric(df["Retinopathy grade"], errors="coerce")
    df = df.dropna(subset=["Retinopathy grade"]).copy()
    df["Retinopathy grade"] = df["Retinopathy grade"].astype(int)
    df["DR_Stage_Full"] = df["Retinopathy grade"].map(grade_to_filter)
    df["DR_Stage"] = df["DR_Stage_Full"].map(FILTER_TO_CHART)
    return df


@st.cache_data
def compute_full_balance_summary(df: pd.DataFrame) -> dict:
    counts = (
        df["DR_Stage"]
        .value_counts()
        .reindex(CHART_STAGES, fill_value=0)
        .reset_index()
    )
    counts.columns = ["DR_Stage", "Count"]
    total = int(counts["Count"].sum())
    n_classes = len(CHART_STAGES)
    expected = total / n_classes if total > 0 else 0.0
    expected_pct = 100.0 / n_classes

    counts["Share_Pct"] = (counts["Count"] / total * 100) if total > 0 else 0.0
    counts["Expected_Pct"] = expected_pct
    counts["Delta_Pct"] = counts["Share_Pct"] - expected_pct
    counts["Delta_Count"] = counts["Count"] - expected

    return {
        "counts_df": counts,
        "total": total,
        "expected": expected,
        "expected_pct": expected_pct,
    }


df = load_dr_data(CSV_PATH)
full_balance = compute_full_balance_summary(df)
counts_df = full_balance["counts_df"]
expected_val = full_balance["expected"]
expected_pct = full_balance["expected_pct"]

# ==========================================
# SIDEBAR: SINGLE-STAGE CLICKABLE BUTTONS
# ==========================================
with st.sidebar:
    st.markdown("### DR Stages")
    st.caption("Select a filter to view scans.")

    if "selected_stage" not in st.session_state:
        st.session_state["selected_stage"] = FILTER_STAGES[0]

    for stage in FILTER_STAGES:
        is_active = stage == st.session_state["selected_stage"]
        clicked = st.button(
            f"{'✓ ' if is_active else ''}{stage}",
            key=f"btn_{stage}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        )
        if clicked:
            st.session_state["selected_stage"] = stage
            st.rerun()

selected_stage = st.session_state["selected_stage"]
filtered_df = df[df["DR_Stage_Full"] == selected_stage].copy()

total_images = len(df)
filtered_pct = (len(filtered_df) / total_images * 100) if total_images > 0 else 0.0

# ==========================================
# HERO HEADER
# ==========================================
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-top">
            <div>
                <h1>👁️ {APP_TITLE}</h1>
                <p>
                    These are IDRiD fundus scans from IEEE DataPort. They show diabetic retinopathy (DR)
                    from healthy eyes to serious stages. The dataset will be used to build a simple tool
                    that helps clinics classify and sort eye scans according to DR stages faster.
                    This dashboard aims to explore the development set for the model training.
                </p>
            </div>
            <span class="filter-pill">
                Active filter: {FILTER_TO_CHART[selected_stage]} · Open sidebar to switch
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# LANE 1: TWO CARDS
# ==========================================
c1, c2 = st.columns(2, gap="medium")
c1.metric("Total Number of Images", total_images)
c2.metric("Filtered Images (%)", f"{filtered_pct:.1f}%")

# ==========================================
# LANE 2: FUNDUS SCAN VIEWER | CLASS SHARE CHART
# ==========================================
lane2_left, lane2_right = st.columns(2, gap="medium")

with lane2_left:
    st.markdown('<div class="panel-card viewer-box">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Fundus Scan Viewer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chart-subtitle">Static preview image from dashboard_imgs/ for the selected DR stage.</div>',
        unsafe_allow_html=True,
    )
    preview_filename = STAGE_PREVIEWS.get(selected_stage)
    preview_path = PREVIEW_DIR / preview_filename if preview_filename else None

    st.markdown(
        f'<span class="badge-dr">{FILTER_TO_CHART[selected_stage]}</span>',
        unsafe_allow_html=True,
    )
    if preview_path and preview_path.is_file():
        with Image.open(preview_path) as img:
            st.image(
                img.copy(),
                caption=f"File: {preview_filename}",
                use_container_width=True,
            )
    else:
        st.warning(f"Preview image `{preview_filename}` not found in `dashboard_imgs/`.")
    st.markdown("</div>", unsafe_allow_html=True)

with lane2_right:
    st.markdown('<div class="panel-card donut-panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Class Share Chart</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chart-subtitle">Share of all five DR stages across the full development set.</div>',
        unsafe_allow_html=True,
    )
    donut_df = counts_df[counts_df["Count"] > 0]
    if len(donut_df) > 0:
        legend_items = "".join(
            f'<span style="display:inline-flex;align-items:center;gap:6px;margin:2px 10px 2px 0;font-size:0.84rem;color:#e2e8f0;">'
            f'<span style="width:10px;height:10px;border-radius:50%;background:{color};display:inline-block;"></span>'
            f'{stage}</span>'
            for stage, color in zip(CHART_STAGES, DR_COLORS)
        )
        st.markdown(
            f'<div class="donut-legend-top">{legend_items}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="donut-align">', unsafe_allow_html=True)
        donut = (
            alt.Chart(donut_df)
            .mark_arc(innerRadius=62, outerRadius=140, stroke="#0f172a", strokeWidth=2)
            .encode(
                theta=alt.Theta("Count:Q"),
                color=alt.Color(
                    "DR_Stage:N",
                    scale=alt.Scale(domain=CHART_STAGES, range=DR_COLORS),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("DR_Stage:N", title="Stage"),
                    alt.Tooltip("Count:Q", title="Scans"),
                    alt.Tooltip("Share_Pct:Q", title="Share (%)", format=".1f"),
                ],
            )
            .properties(width="container")
        )
        st.altair_chart(
            configure_altair_dark(
                donut,
                height=320,
                padding={"top": 24, "bottom": 8, "left": 10, "right": 10},
            ),
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# LANE 3: CLASS BALANCE BAR CHART | DEVIATION FROM 20%
# ==========================================
lane3_left, lane3_right = st.columns(2, gap="medium")

with lane3_left:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Class Balance Bar Chart</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="chart-subtitle">Scan count per stage vs. equal target ({expected_val:.1f} per stage).</div>',
        unsafe_allow_html=True,
    )
    bars = (
        alt.Chart(counts_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "DR_Stage:N",
                sort=CHART_STAGES,
                title="DR Stage",
                axis=alt.Axis(
                    labelAngle=-20,
                    labelLimit=130,
                    labelOverlap=False,
                    labelColor="#cbd5e1",
                    titleColor="#cbd5e1",
                ),
            ),
            y=alt.Y(
                "Count:Q",
                title="Scans",
                axis=alt.Axis(labelColor="#cbd5e1", titleColor="#cbd5e1"),
            ),
            color=alt.Color(
                "DR_Stage:N",
                scale=alt.Scale(domain=CHART_STAGES, range=DR_COLORS),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("DR_Stage:N", title="Stage"),
                alt.Tooltip("Count:Q", title="Scans"),
                alt.Tooltip("Share_Pct:Q", title="Share (%)", format=".1f"),
            ],
        )
    )
    parity_line = (
        alt.Chart(pd.DataFrame({"y": [expected_val]}))
        .mark_rule(strokeDash=[6, 4], color="#3b82f6", strokeWidth=2)
        .encode(y="y:Q")
    )
    st.altair_chart(
        configure_altair_dark(bars + parity_line, height=330),
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

with lane3_right:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Deviation from 20%</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="chart-subtitle">Gap above or below the {expected_pct:.1f}% even split per stage.</div>',
        unsafe_allow_html=True,
    )
    delta_chart = (
        alt.Chart(counts_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y(
                "DR_Stage:N",
                sort=CHART_STAGES,
                title=None,
                axis=alt.Axis(labelLimit=130, labelOverlap=False, labelColor="#cbd5e1"),
            ),
            x=alt.X(
                "Delta_Pct:Q",
                title="Delta vs 20% (pts)",
                axis=alt.Axis(labelColor="#cbd5e1", titleColor="#cbd5e1"),
            ),
            color=alt.condition(
                alt.datum.Delta_Pct >= 0,
                alt.value("#0284c7"),
                alt.value("#f59e0b"),
            ),
            tooltip=[
                alt.Tooltip("DR_Stage:N", title="Stage"),
                alt.Tooltip("Share_Pct:Q", title="Actual (%)", format=".1f"),
                alt.Tooltip("Delta_Pct:Q", title="Delta (pts)", format="+.1f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#64748b").encode(x="x:Q")
    st.altair_chart(
        configure_altair_dark(delta_chart + zero_rule, height=330),
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# LANE 4: STAGE BALANCE TABLE
# ==========================================
st.markdown('<div class="panel-card" style="margin-top: 12px;">', unsafe_allow_html=True)
st.markdown('<div class="panel-title">Stage Balance Table</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="chart-subtitle">Full development set counts and balance deltas across all DR stages.</div>',
    unsafe_allow_html=True,
)

table_df = counts_df[["DR_Stage", "Count", "Share_Pct", "Expected_Pct", "Delta_Pct"]].copy()
table_df["Count"] = table_df["Count"].astype(int)
table_df["Share_Pct"] = table_df["Share_Pct"].round(1)
table_df["Expected_Pct"] = table_df["Expected_Pct"].round(1)
table_df["Delta_Pct"] = table_df["Delta_Pct"].round(1)

st.dataframe(
    table_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "DR_Stage": st.column_config.TextColumn("DR Stage"),
        "Count": st.column_config.NumberColumn("Count", format="%d"),
        "Share_Pct": st.column_config.NumberColumn("Share (%)", format="%.1f"),
        "Expected_Pct": st.column_config.NumberColumn("Expected (%)", format="%.1f"),
        "Delta_Pct": st.column_config.NumberColumn("Delta (pts)", format="%+.1f"),
    },
)
st.markdown("</div>", unsafe_allow_html=True)