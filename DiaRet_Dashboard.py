import streamlit as st
import pandas as pd
import altair as alt
from PIL import Image
import os

# ==========================================
# RELATIVE DATA PATH CONFIGURATION
# ==========================================
DATA_DIR = "."
CSV_PATH = os.path.join(DATA_DIR, "2. Groundtruths", "Development Labels.csv")
IMAGE_DIR = os.path.join(DATA_DIR, "1. Original Images", "Development Set")

# ==========================================
# PAGE & LAYOUT CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="IDRiD Clinical Cohort Explorer",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS FOR MODERN MEDICAL DASHBOARD UI
# ==========================================
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.8rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    .hero-box h1 {
        color: #ffffff;
        font-size: 2rem;
        margin-bottom: 0.4rem;
        font-weight: 700;
    }
    .hero-box p {
        color: #cbd5e1;
        font-size: 0.98rem;
        line-height: 1.5;
        margin-bottom: 0;
    }

    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #2563eb;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] label {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }

    .badge-dr {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-dme {
        background-color: #fef3c7;
        color: #92400e;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-healthy {
        background-color: #dcfce7;
        color: #166534;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# DATA LOADER & CLINICAL TRANSFORMS
# ==========================================
@st.cache_data
def load_local_idrid_data(csv_path):
    """
    Loads, cleans, and transforms local IDRiD ground truth metadata.
    """
    if not os.path.exists(csv_path):
        st.error(f"❌ Could not find CSV file at: `{csv_path}`. Please verify your folder layout.")
        st.stop()

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.contains('^Unnamed:')]

    dr_map = {
        0: "No DR",
        1: "Mild Non-Proliferative DR",
        2: "Moderate Non-Proliferative DR",
        3: "Severe Non-Proliferative DR",
        4: "Proliferative DR"
    }

    dme_map = {
        0: "No DME",
        1: "Mild DME",
        2: "Severe DME (High Risk)"
    }

    df['DR_Condition'] = df['Retinopathy grade'].map(dr_map)
    df['DME_Condition'] = df['Risk of macular edema'].map(dme_map)
    df['Combined_Profile'] = df['DR_Condition'] + " + " + df['DME_Condition']

    return df

df = load_local_idrid_data(CSV_PATH)

# ==========================================
# HERO HEADER & PROJECT INTRODUCTION
# ==========================================
st.markdown("""
<div class="hero-box">
    <h1>👁️ Diabetic Retinopathy & Macular Edema Cohort Explorer</h1>
    <p>
        <strong>IDRiD Clinical Screening Pipeline (Disease Grading Set):</strong> Analyze high-resolution retinal fundus photography
        and clinical severity distributions across Diabetic Retinopathy (DR) and Diabetic Macular Edema (DME) patient cohorts.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR CONTROL FILTERING WITH SUB-GROUPS
# ==========================================
DR_SUBTYPES = [
    "Mild Non-Proliferative DR",
    "Moderate Non-Proliferative DR",
    "Severe Non-Proliferative DR",
    "Proliferative DR"
]

DME_SUBTYPES = [
    "Mild DME",
    "Severe DME (High Risk)"
]

# Ordered from Moderate -> Severe -> Proliferative so Proliferative DR sits at the end
COMBINED_ORDER = [
    "Moderate Non-Proliferative DR + Mild DME",
    "Moderate Non-Proliferative DR + Severe DME (High Risk)",
    "Severe Non-Proliferative DR + Mild DME",
    "Severe Non-Proliferative DR + Severe DME (High Risk)",
    "Proliferative DR + Mild DME",
    "Proliferative DR + Severe DME (High Risk)",
    "Mild Non-Proliferative DR + Mild DME",
    "Mild Non-Proliferative DR + Severe DME (High Risk)"
]

# Moderate: yellow (light Mild DME, dark Severe DME)
# Severe NPDR: orange (light Mild DME, dark Severe DME)
# Proliferative DR: red (light Mild DME, dark Severe DME)
COMBINED_COLORS = [
    "#fef08a", "#eab308",
    "#fdba74", "#ea580c",
    "#fca5a5", "#b91c1c",
    "#bae6fd", "#0284c7"
]

with st.sidebar:
    st.markdown("## 🩺 Cohort & Subtype Controls")
    st.caption("Select a primary clinical cohort, then refine by specific disease severity grades.")
    st.markdown("---")

    selected_group = st.radio(
        "1. Primary Patient Cohort",
        (
            'Healthy Patient',
            'DR Patient',
            'DME Patient',
            'Both DR & DME Patient'
        )
    )

    st.markdown("---")
    st.markdown("### 🔬 Sub-Group Refinement")

    if selected_group == 'Healthy Patient':
        st.success("✅ **Normal Retinal Baseline**\n\n- **DR Status:** No DR (Grade 0)\n- **DME Status:** No DME (Grade 0)")
        filtered_df = df[(df['DR_Condition'] == 'No DR') & (df['DME_Condition'] == 'No DME')]

    elif selected_group == 'DR Patient':
        selected_dr_subtypes = st.multiselect(
            "Select DR Subtypes (No DME):",
            options=DR_SUBTYPES,
            default=DR_SUBTYPES
        )
        filtered_df = df[
            (df['DR_Condition'].isin(selected_dr_subtypes)) &
            (df['DME_Condition'] == 'No DME')
        ]

    elif selected_group == 'DME Patient':
        selected_dme_subtypes = st.multiselect(
            "Select DME Subtypes:",
            options=DME_SUBTYPES,
            default=DME_SUBTYPES
        )
        filtered_df = df[df['DME_Condition'].isin(selected_dme_subtypes)]

    elif selected_group == 'Both DR & DME Patient':
        selected_dr_subtypes = st.multiselect(
            "Filter DR Severity Subtypes:",
            options=DR_SUBTYPES,
            default=DR_SUBTYPES
        )
        selected_dme_subtypes = st.multiselect(
            "Filter DME Risk Subtypes:",
            options=DME_SUBTYPES,
            default=DME_SUBTYPES
        )
        filtered_df = df[
            (df['DR_Condition'].isin(selected_dr_subtypes)) &
            (df['DME_Condition'].isin(selected_dme_subtypes))
        ]

# ==========================================
# TOP KPI METRICS BAR
# ==========================================
patient_count = len(filtered_df)
total_count = len(df)
patient_perc = (patient_count / total_count) * 100 if total_count > 0 else 0

kpi1, kpi2, kpi3 = st.columns([2, 1, 1])

with kpi1:
    st.metric(label="Active Clinical Cohort", value=selected_group)
with kpi2:
    st.metric(label="Filtered Cohort Size", value=f"{patient_count} / {total_count}")
with kpi3:
    st.metric(label="Dataset Share", value=f"{patient_perc:.1f}%")

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# MAIN WORKSPACE: VIEWER & BIG PIE CHART
# ==========================================
viewer_col, chart_col = st.columns([1.05, 1.15], gap="large")

with viewer_col:
    st.subheader("🖼️ Fundus Photography Viewer")

    if patient_count > 0:
        available_images = filtered_df['Image name'].unique().tolist()

        selected_image_name = st.selectbox(
            "Select a retinal scan from this filtered cohort:",
            options=available_images,
            format_func=lambda x: f"Scan ID: {x}"
        )

        if not str(selected_image_name).lower().endswith(('.jpg', '.png', '.jpeg')):
            display_image_name = f"{selected_image_name}.jpg"
        else:
            display_image_name = selected_image_name

        full_image_path = os.path.join(IMAGE_DIR, display_image_name)
        img_row = filtered_df[filtered_df['Image name'] == selected_image_name].iloc[0]

        dr_badge_class = "badge-healthy" if img_row['DR_Condition'] == "No DR" else "badge-dr"
        dme_badge_class = "badge-healthy" if img_row['DME_Condition'] == "No DME" else "badge-dme"

        st.markdown(f"""
        <div style="margin-bottom: 12px; display: flex; gap: 10px; flex-wrap: wrap;">
            <span class="{dr_badge_class}">DR: {img_row['DR_Condition']}</span>
            <span class="{dme_badge_class}">DME: {img_row['DME_Condition']}</span>
        </div>
        """, unsafe_allow_html=True)

        if os.path.exists(full_image_path):
            img = Image.open(full_image_path)
            st.image(img, caption=f"File: {display_image_name}", use_container_width=True)
        else:
            st.warning(f"⚠️ Image file `{display_image_name}` not found in `{IMAGE_DIR}`.")
    else:
        st.info("No patient scans match the selected subtype filters. Select at least one subtype in the sidebar.")

with chart_col:
    st.subheader("📊 Grading Count Visualizer")

    if patient_count == 0:
        st.info("Select at least one subtype in the sidebar to render the distribution chart.")
    else:
        if selected_group == 'Healthy Patient':
            target_col = 'DR_Condition'
            chart_title = "Healthy Cohort Baseline Distribution"
            color_scale = alt.Scale(domain=['No DR'], range=['#10b981'])

        elif selected_group == 'DR Patient':
            target_col = 'DR_Condition'
            chart_title = "Diabetic Retinopathy (DR) Subtype Breakdown"
            color_scale = alt.Scale(
                domain=["Moderate Non-Proliferative DR", "Severe Non-Proliferative DR", "Proliferative DR", "Mild Non-Proliferative DR"],
                range=['#eab308', '#ea580c', '#b91c1c', '#0284c7']
            )

        elif selected_group == 'DME Patient':
            target_col = 'DME_Condition'
            chart_title = "Diabetic Macular Edema (DME) Risk Breakdown"
            color_scale = alt.Scale(
                domain=DME_SUBTYPES,
                range=['#f59e0b', '#991b1b']
            )

        else:
            breakdown_mode = st.radio(
                "Pie Chart Grouping Dimension:",
                ["Combined (DR + DME Subtypes)", "DR Severity Breakdown", "DME Risk Breakdown"],
                horizontal=True
            )
            if breakdown_mode == "DR Severity Breakdown":
                target_col = 'DR_Condition'
                chart_title = "DR Subtypes within Comorbid Cohort"
                color_scale = alt.Scale(
                    domain=["Moderate Non-Proliferative DR", "Severe Non-Proliferative DR", "Proliferative DR", "Mild Non-Proliferative DR"],
                    range=['#eab308', '#ea580c', '#b91c1c', '#0284c7']
                )
            elif breakdown_mode == "DME Risk Breakdown":
                target_col = 'DME_Condition'
                chart_title = "DME Subtypes within Comorbid Cohort"
                color_scale = alt.Scale(domain=DME_SUBTYPES, range=['#f59e0b', '#991b1b'])
            else:
                target_col = 'Combined_Profile'
                chart_title = "Combined DR & DME Subtype Distribution"
                color_scale = alt.Scale(
                    domain=COMBINED_ORDER,
                    range=COMBINED_COLORS
                )

        pie_data = filtered_df.groupby(target_col, observed=True).size().reset_index(name='Count')
        pie_data = pie_data[pie_data['Count'] > 0].copy()

        # Order legend values in severity sequence with Proliferative DR last and Mild DR excluded
        ordered_candidates = COMBINED_ORDER if target_col == 'Combined_Profile' else [
            "Moderate Non-Proliferative DR",
            "Severe Non-Proliferative DR",
            "Proliferative DR",
            "Mild Non-Proliferative DR"
        ]
        present_set = set(pie_data[target_col].tolist())
        legend_values = [
            val for val in ordered_candidates
            if val in present_set and not str(val).startswith("Mild Non-Proliferative DR")
        ]
        for val in pie_data[target_col].tolist():
            if val not in legend_values and not str(val).startswith("Mild Non-Proliferative DR"):
                legend_values.append(val)

        pie_data['Percentage'] = (pie_data['Count'] / pie_data['Count'].sum()) * 100
        pie_data['Label'] = pie_data.apply(lambda r: f"{r['Count']} ({r['Percentage']:.1f}%)", axis=1)

        base = alt.Chart(pie_data).encode(
            theta=alt.Theta(field="Count", type="quantitative", stack=True),
            color=alt.Color(
                field=target_col,
                type="nominal",
                scale=color_scale,
                legend=alt.Legend(
                    title="Clinical Subtype",
                    values=legend_values,
                    orient="bottom",
                    offset=34,
                    padding=22,
                    columns=2,
                    labelLimit=250,
                    titleFontSize=13,
                    labelFontSize=12
                )
            ),
            tooltip=[
                alt.Tooltip(target_col, title="Subtype"),
                alt.Tooltip("Count:Q", title="Patient Count"),
                alt.Tooltip("Percentage:Q", title="Share (%)", format=".1f")
            ]
        )

        pie = base.mark_arc(outerRadius=158, stroke="#ffffff", strokeWidth=2.5)
        text = base.mark_text(radius=184, size=13, fontWeight="bold", color="#e2e8f0").encode(
            text=alt.Text("Label:N")
        )

        final_pie_chart = (pie + text).properties(
            title=alt.TitleParams(
                text=chart_title,
                fontSize=16,
                anchor="middle",
                color="#e2e8f0"
            ),
            height=540
        ).configure_view(strokeWidth=0)

        st.altair_chart(final_pie_chart, use_container_width=True)