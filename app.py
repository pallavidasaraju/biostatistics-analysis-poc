"""
app.py — Clinical Trial Biostatistics Dashboard (Streamlit)

Demonstrates clinical trial biostatistics capabilities for the
ICON Plc Biostatistician II role:
- ADSL/ADAE/ADTTE/ADLB dataset simulation (CDISC ADaM conventions)
- Survival analysis (Kaplan-Meier-style curves)
- Treatment group comparisons (ANCOVA)
- TLF-style safety and efficacy summaries
- Sample size calculation
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sample_data import (
    generate_adsl,
    generate_adae,
    generate_adtte,
    generate_adlb,
    compute_survival_summary,
    compute_ae_summary,
    compute_ancova_summary,
    compute_sample_size,
    TREATMENT_ARMS,
    LAB_PARAMETERS,
)

st.set_page_config(
    page_title="Clinical Trial Biostatistics | ICON Plc POC",
    page_icon="📊",
    layout="wide",
)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("Clinical Trial Biostatistics Analysis Dashboard")
st.markdown(
    "**Proof-of-Concept** by Pallavi Dasaraju — demonstrating clinical trial biostatistics "
    "capabilities for the **ICON Plc Biostatistician II** role. "
    "Includes SDTM/ADaM dataset simulation, survival analysis, ANCOVA, "
    "TLF-style outputs, and sample size calculations. All data is fully synthetic."
)
st.divider()

# ── Load Data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_all_data():
    adsl = generate_adsl(n_subjects=120)
    adae = generate_adae(adsl)
    adtte = generate_adtte(adsl)
    adlb = generate_adlb(adsl)
    return adsl, adae, adtte, adlb

adsl, adae, adtte, adlb = load_all_data()
ae_summary = compute_ae_summary(adae)
survival_pfs = compute_survival_summary(adtte, "PFS")
survival_os = compute_survival_summary(adtte, "OS")

# ── KPI Row ───────────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Subjects (ITT)", int((adsl["ITTFL"] == "Y").sum()))
col2.metric("TRT A (Experimental)", int((adsl["TRT01A"] == "TRT A").sum()))
col3.metric("TRT B (Placebo)", int((adsl["TRT01A"] == "TRT B").sum()))
col4.metric("Total AEs", len(adae))
col5.metric(
    "Serious AEs",
    int((adae["AESER"] == "Y").sum()),
    delta=f"{round((adae['AESER']=='Y').sum()/len(adae)*100, 1)}% of total",
    delta_color="inverse",
)

st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "ADSL Demographics", "Survival Analysis", "ANCOVA / Lab Analysis",
    "Safety (TLF)", "Sample Size"
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1: ADSL Demographics (Table 1)
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Subject Demographics & Baseline Characteristics (ADSL — Table 14.1.1)")
    st.caption("ADaM ADSL dataset — Analysis Set: Intent-to-Treat (ITT)")

    col_a, col_b = st.columns(2)

    with col_a:
        age_fig = px.box(
            adsl,
            x="TRT01A",
            y="AGE",
            color="TRT01A",
            title="Age Distribution by Treatment Arm",
            points="all",
            color_discrete_sequence=["#2196F3", "#FF5722"],
        )
        age_fig.update_layout(height=320, showlegend=False)
        st.plotly_chart(age_fig, use_container_width=True)

    with col_b:
        sex_counts = adsl.groupby(["TRT01A", "SEX"]).size().reset_index(name="n")
        sex_fig = px.bar(
            sex_counts,
            x="TRT01A",
            y="n",
            color="SEX",
            barmode="group",
            title="Sex Distribution by Treatment Arm",
            color_discrete_map={"M": "#2196F3", "F": "#E91E63"},
        )
        sex_fig.update_layout(height=320)
        st.plotly_chart(sex_fig, use_container_width=True)

    # Summary table
    demo_summary = adsl.groupby("TRT01A").agg(
        N=("USUBJID", "count"),
        Age_Mean=("AGE", "mean"),
        Age_SD=("AGE", "std"),
        Pct_Female=("SEX", lambda x: round((x == "F").mean() * 100, 1)),
        Pct_ECOG0=("ECOG", lambda x: round((x == 0).mean() * 100, 1)),
        Pct_Completed=("EOSSTT", lambda x: round((x == "COMPLETED").mean() * 100, 1)),
    ).reset_index()
    demo_summary["Age_Mean"] = demo_summary["Age_Mean"].round(1)
    demo_summary["Age_SD"] = demo_summary["Age_SD"].round(1)
    st.subheader("Table 14.1.1 — Demographic Summary")
    st.dataframe(demo_summary, use_container_width=True)

    with st.expander("View Full ADSL Dataset"):
        st.dataframe(adsl, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2: Survival Analysis
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Survival Analysis — Kaplan-Meier Curves (ADTTE)")
    st.caption("Endpoints: Progression-Free Survival (PFS) and Overall Survival (OS)")

    endpoint = st.selectbox("Select Endpoint", ["PFS", "OS"])
    param_data = adtte[adtte["PARAMCD"] == endpoint].copy()

    # Build KM-style step function
    fig_km = go.Figure()
    colors = {"TRT A": "#2196F3", "TRT B": "#FF5722"}

    for arm in ["TRT A", "TRT B"]:
        arm_data = param_data[param_data["TRT01A"] == arm].sort_values("AVAL")
        n = len(arm_data)
        times = arm_data["AVAL"].values
        events = (arm_data["CNSR"] == 0).astype(int).values

        # Nelson-Aalen / KM approximation
        survival = 1.0
        km_times = [0]
        km_surv = [1.0]
        for t, e in zip(times, events):
            if e == 1:
                survival *= (1 - 1 / max(n, 1))
                n -= 1
            else:
                n -= 1
            km_times.append(t)
            km_surv.append(survival)

        fig_km.add_trace(go.Scatter(
            x=km_times,
            y=km_surv,
            mode="lines",
            name=f"{arm} ({TREATMENT_ARMS[arm]})",
            line=dict(color=colors[arm], width=2.5, shape="hv"),
        ))

    survival_summary = compute_survival_summary(adtte, endpoint)
    fig_km.update_layout(
        title=f"Kaplan-Meier Survival Curve — {endpoint}",
        xaxis_title="Time (Days)",
        yaxis_title="Survival Probability",
        yaxis=dict(range=[0, 1.05]),
        height=420,
        legend=dict(x=0.65, y=0.95),
    )
    fig_km.add_hline(y=0.5, line_dash="dash", line_color="grey", annotation_text="Median")
    st.plotly_chart(fig_km, use_container_width=True)

    # Median survival table
    st.subheader(f"Table — Median {endpoint} by Treatment Arm")
    surv_table = pd.DataFrame([
        {
            "Treatment Arm": arm,
            "Description": TREATMENT_ARMS[arm],
            "N": v["n"],
            "Events (n)": v["n_events"],
            "Event Rate (%)": v["event_rate_pct"],
            "Median Survival (days)": v["median_survival_days"],
        }
        for arm, v in survival_summary.items()
    ])
    st.dataframe(surv_table, use_container_width=True)

    # Distribution
    fig_dist = px.histogram(
        param_data,
        x="AVAL",
        color="TRT01A",
        barmode="overlay",
        opacity=0.65,
        title=f"{endpoint} Time Distribution by Arm",
        labels={"AVAL": "Time (Days)", "TRT01A": "Treatment"},
        color_discrete_map={"TRT A": "#2196F3", "TRT B": "#FF5722"},
    )
    fig_dist.update_layout(height=300)
    st.plotly_chart(fig_dist, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 3: ANCOVA / Lab Analysis
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Lab Parameter Analysis — Change from Baseline (ADLB / ANCOVA)")
    st.caption("ANCOVA: Change from baseline as outcome, baseline as covariate, by treatment arm")

    selected_lab = st.selectbox("Select Lab Parameter", LAB_PARAMETERS)
    lab_data = adlb[adlb["PARAM"] == selected_lab].copy()

    col_a, col_b = st.columns(2)

    with col_a:
        # Mean change from baseline by visit
        visit_means = lab_data.groupby(["AVISIT", "AVISITN", "TRT01A"])["CHG"].mean().reset_index()
        visit_means = visit_means.sort_values("AVISITN")
        fig_visits = px.line(
            visit_means,
            x="AVISIT",
            y="CHG",
            color="TRT01A",
            markers=True,
            title=f"{selected_lab} — Mean Change from Baseline by Visit",
            labels={"CHG": "Mean Change from Baseline", "AVISIT": "Visit"},
            color_discrete_map={"TRT A": "#2196F3", "TRT B": "#FF5722"},
        )
        fig_visits.add_hline(y=0, line_dash="dash", line_color="grey")
        fig_visits.update_layout(height=360)
        st.plotly_chart(fig_visits, use_container_width=True)

    with col_b:
        # Week 24 distribution
        w24 = lab_data[lab_data["AVISIT"] == "Week 24"]
        fig_box = px.box(
            w24,
            x="TRT01A",
            y="AVAL",
            color="TRT01A",
            title=f"{selected_lab} at Week 24 — by Arm",
            points="outliers",
            color_discrete_map={"TRT A": "#2196F3", "TRT B": "#FF5722"},
        )
        fig_box.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    # ANCOVA summary
    ancova = compute_ancova_summary(adlb, selected_lab)
    st.subheader(f"Table — ANCOVA Summary: {selected_lab} at Week 24")
    ancova_df = pd.DataFrame([{
        "Parameter": ancova["param"],
        "Visit": ancova["visit"],
        "N (Treatment)": ancova["n_treatment"],
        "N (Control)": ancova["n_control"],
        "Mean Chg Treatment": ancova["mean_chg_treatment"],
        "Mean Chg Control": ancova["mean_chg_control"],
        "LS Mean Difference": ancova["lsmean_difference"],
        "Pooled SD": ancova["pooled_sd"],
    }])
    st.dataframe(ancova_df, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 4: Safety TLF
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Safety Analysis — TEAE Summary (Table 14.3.1 Format)")
    st.caption("Treatment-Emergent Adverse Events (TEAEs) by System Organ Class and Preferred Term")

    col_a, col_b = st.columns(2)

    with col_a:
        # SOC-level bar chart
        soc_counts = adae.groupby(["TRT01A", "AEBODSYS"])["USUBJID"].nunique().reset_index(name="Subjects")
        fig_soc = px.bar(
            soc_counts,
            x="Subjects",
            y="AEBODSYS",
            color="TRT01A",
            barmode="group",
            orientation="h",
            title="TEAEs by System Organ Class",
            color_discrete_map={"TRT A": "#2196F3", "TRT B": "#FF5722"},
        )
        fig_soc.update_layout(height=420, yaxis_title="")
        st.plotly_chart(fig_soc, use_container_width=True)

    with col_b:
        # Grade distribution
        grade_counts = adae.groupby(["TRT01A", "AETOXGR"]).size().reset_index(name="Count")
        fig_grade = px.bar(
            grade_counts,
            x="AETOXGR",
            y="Count",
            color="TRT01A",
            barmode="group",
            title="AE Distribution by Severity Grade",
            color_discrete_map={"TRT A": "#2196F3", "TRT B": "#FF5722"},
        )
        fig_grade.update_layout(height=420)
        st.plotly_chart(fig_grade, use_container_width=True)

    # Summary table
    pivot = ae_summary.pivot_table(
        index=["AEBODSYS", "AEDECOD"],
        columns="TRT01A",
        values="n_subjects",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()
    pivot.columns.name = None
    st.subheader("Table 14.3.1 — TEAE Summary by SOC and Preferred Term")
    st.dataframe(pivot, use_container_width=True)

    # SAEs
    st.subheader("Serious Adverse Events (SAEs)")
    saes = adae[adae["AESER"] == "Y"][
        ["USUBJID", "TRT01A", "AEDECOD", "AEBODSYS", "AETOXGR", "AEOUT", "AEREL"]
    ]
    st.dataframe(saes, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 5: Sample Size Calculation
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Sample Size Calculation — Two-Sample Comparison")
    st.caption("Based on standard normal approximation for two-sample t-test / log-rank test")

    col1, col2, col3 = st.columns(3)
    effect_size = col1.slider("Effect Size (Cohen's d or HR)", 0.1, 1.5, 0.5, 0.05)
    alpha_level = col2.selectbox("Significance Level (α)", [0.05, 0.025, 0.01], index=0)
    power_level = col3.selectbox("Statistical Power (1-β)", [0.80, 0.85, 0.90], index=0)

    ss_result = compute_sample_size(effect_size, alpha_level, power_level)

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("N per Arm", ss_result["n_per_arm"])
    col_b.metric("Total N (2 Arms)", ss_result["total_n"])
    col_c.metric("Assumed Dropout (20%)", int(ss_result["total_n"] * 1.2))

    # Power curve
    effect_range = np.arange(0.1, 1.6, 0.05)
    power_curve_data = []
    for es in effect_range:
        ss = compute_sample_size(es, alpha_level, power_level)
        power_curve_data.append({
            "Effect Size": round(es, 2),
            "N per Arm": ss["n_per_arm"],
        })
    power_df = pd.DataFrame(power_curve_data)
    fig_power = px.line(
        power_df,
        x="Effect Size",
        y="N per Arm",
        title=f"Sample Size vs Effect Size (α={alpha_level}, Power={power_level})",
        markers=True,
    )
    fig_power.add_vline(
        x=effect_size, line_dash="dash", line_color="red",
        annotation_text=f"Selected: {effect_size}"
    )
    fig_power.update_layout(height=380)
    st.plotly_chart(fig_power, use_container_width=True)

    st.info(
        "This sample size tool demonstrates the statistical planning capabilities "
        "required for SAP development and protocol design in the Biostatistician II role at ICON Plc."
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Pallavi Dasaraju | Biostatistics Analysis POC | "
    "github.com/pallavidasaraju/biostatistics-analysis-poc | "
    "All data is synthetic and for demonstration only."
)
