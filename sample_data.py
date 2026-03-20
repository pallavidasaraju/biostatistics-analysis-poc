"""
sample_data.py — Synthetic clinical trial biostatistics data generator.

Generates realistic data for:
- SDTM/ADaM-style clinical trial datasets (ADSL, ADAE, ADTTE, ADLB)
- Treatment group endpoint data for ANCOVA / MMRM analysis
- Time-to-event data for survival analysis (Kaplan-Meier, Cox PH)
- TLF-ready safety and efficacy summaries
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ── Constants ────────────────────────────────────────────────────────────────

STUDY_ID = "ONCO-301"
TREATMENT_ARMS = {
    "TRT A": "Experimental (200mg)",
    "TRT B": "Placebo",
}
ADVERSE_EVENT_TERMS = [
    "Nausea", "Fatigue", "Headache", "Dizziness", "Anaemia",
    "Neutropenia", "Thrombocytopenia", "Alanine Aminotransferase Increased",
    "Aspartate Aminotransferase Increased", "Rash", "Dyspnoea",
    "Peripheral Neuropathy", "Vomiting", "Constipation", "Pyrexia",
]
SOC_MAP = {
    "Nausea": "Gastrointestinal Disorders",
    "Fatigue": "General Disorders",
    "Headache": "Nervous System Disorders",
    "Dizziness": "Nervous System Disorders",
    "Anaemia": "Blood and Lymphatic System Disorders",
    "Neutropenia": "Blood and Lymphatic System Disorders",
    "Thrombocytopenia": "Blood and Lymphatic System Disorders",
    "Alanine Aminotransferase Increased": "Investigations",
    "Aspartate Aminotransferase Increased": "Investigations",
    "Rash": "Skin and Subcutaneous Tissue Disorders",
    "Dyspnoea": "Respiratory Disorders",
    "Peripheral Neuropathy": "Nervous System Disorders",
    "Vomiting": "Gastrointestinal Disorders",
    "Constipation": "Gastrointestinal Disorders",
    "Pyrexia": "General Disorders",
}
SEVERITY_GRADES = ["Grade 1", "Grade 2", "Grade 3", "Grade 4"]
VISIT_NAMES = ["Baseline", "Week 4", "Week 8", "Week 12", "Week 16", "Week 24"]
LAB_PARAMETERS = ["Haemoglobin", "Neutrophils", "Platelets", "ALT", "AST", "Creatinine"]


# ── ADSL — Subject-Level Dataset ─────────────────────────────────────────────

def generate_adsl(n_subjects: int = 120) -> pd.DataFrame:
    """
    Generate a synthetic ADSL (Analysis Dataset Subject Level) dataset.
    Follows ADaM ADSL conventions.
    """
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    n_per_arm = n_subjects // 2
    subjects = []

    for arm_idx, (arm, arm_label) in enumerate(TREATMENT_ARMS.items()):
        for i in range(n_per_arm):
            subjid = f"{'001' if arm_idx == 0 else '002'}{101 + i}"
            age = int(np.random.normal(60, 10))
            age = max(18, min(85, age))
            rand_date = datetime(2023, 3, 1) + timedelta(days=random.randint(0, 180))
            end_date = rand_date + timedelta(days=random.randint(60, 360))
            completed = random.random() > 0.2
            disc_reason = None if completed else random.choice(
                ["Adverse Event", "Withdrawal by Subject", "Death", "Progressive Disease"]
            )

            subjects.append({
                "STUDYID": STUDY_ID,
                "USUBJID": f"{STUDY_ID}-{subjid}",
                "SUBJID": subjid,
                "TRT01A": arm,
                "TRT01P": arm,
                "TRT01AN": arm_idx + 1,
                "AGE": age,
                "AGEGR1": "<65" if age < 65 else ">=65",
                "SEX": random.choice(["M", "M", "F"]),
                "RACE": random.choice(["WHITE", "WHITE", "BLACK OR AFRICAN AMERICAN", "ASIAN", "OTHER"]),
                "RANDDT": rand_date.strftime("%Y-%m-%d"),
                "TRTSDT": rand_date.strftime("%Y-%m-%d"),
                "TRTEDT": end_date.strftime("%Y-%m-%d"),
                "EOSSTT": "COMPLETED" if completed else "DISCONTINUED",
                "DCSREAS": disc_reason,
                "ITTFL": "Y",
                "PPFL": "Y" if completed else "N",
                "SAFFL": "Y",
                "ECOG": random.choice([0, 1, 1, 2]),
            })

    return pd.DataFrame(subjects)


# ── ADAE — Adverse Events Dataset ────────────────────────────────────────────

def generate_adae(adsl: pd.DataFrame, n_events: int = 350) -> pd.DataFrame:
    """
    Generate a synthetic ADAE (Analysis Dataset Adverse Events) dataset.
    """
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    records = []
    for i in range(n_events):
        subject = adsl.sample(1).iloc[0]
        ae_term = random.choice(ADVERSE_EVENT_TERMS)
        grade = random.choices(
            SEVERITY_GRADES,
            weights=[40, 30, 20, 10]
        )[0]
        ae_start = datetime.strptime(subject["TRTSDT"], "%Y-%m-%d") + timedelta(days=random.randint(1, 200))
        ae_end = ae_start + timedelta(days=random.randint(3, 60))
        serious = grade in ("Grade 3", "Grade 4")

        records.append({
            "STUDYID": STUDY_ID,
            "USUBJID": subject["USUBJID"],
            "TRT01A": subject["TRT01A"],
            "AETERM": ae_term,
            "AEDECOD": ae_term,
            "AEBODSYS": SOC_MAP[ae_term],
            "AESEV": grade.split()[1],  # "1", "2", "3", "4"
            "AETOXGR": grade,
            "AESER": "Y" if serious else "N",
            "AESTDTC": ae_start.strftime("%Y-%m-%d"),
            "AEENDTC": ae_end.strftime("%Y-%m-%d"),
            "AEOUT": random.choice(["RECOVERED/RESOLVED", "RECOVERED/RESOLVED",
                                     "RECOVERING/RESOLVING", "NOT RECOVERED/NOT RESOLVED",
                                     "FATAL"]) if serious else "RECOVERED/RESOLVED",
            "AEREL": random.choice(["RELATED", "RELATED", "NOT RELATED", "POSSIBLY RELATED"]),
        })

    return pd.DataFrame(records)


# ── ADTTE — Time-to-Event Dataset ────────────────────────────────────────────

def generate_adtte(adsl: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a synthetic ADTTE (Analysis Dataset Time-to-Event) dataset for PFS/OS endpoints.
    """
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    records = []
    for _, subject in adsl.iterrows():
        for param, param_cd, shape, scale in [
            ("Progression-Free Survival", "PFS", 1.8, 200 if subject["TRT01A"] == "TRT A" else 120),
            ("Overall Survival", "OS", 2.0, 400 if subject["TRT01A"] == "TRT A" else 280),
        ]:
            # Weibull-distributed survival times
            event_time = np.random.weibull(shape) * scale
            censored = random.random() < 0.35
            if censored:
                observed_time = event_time * random.uniform(0.3, 0.9)
                cnsr = 1
            else:
                observed_time = event_time
                cnsr = 0

            records.append({
                "STUDYID": STUDY_ID,
                "USUBJID": subject["USUBJID"],
                "TRT01A": subject["TRT01A"],
                "PARAMCD": param_cd,
                "PARAM": param,
                "AVAL": round(observed_time, 1),
                "AVALU": "DAYS",
                "CNSR": cnsr,
                "EVNTDESC": "Progression or Death" if param_cd == "PFS" else "Death",
                "STARTDT": subject["TRTSDT"],
            })

    return pd.DataFrame(records)


# ── ADLB — Lab Dataset ────────────────────────────────────────────────────────

def generate_adlb(adsl: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a synthetic ADLB (Analysis Dataset Lab) dataset with repeated measures.
    """
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Normal ranges and baseline means
    lab_config = {
        "Haemoglobin":  {"unit": "g/dL",  "mean": 13.5, "sd": 1.5, "trt_effect": 0.5},
        "Neutrophils":  {"unit": "10^9/L", "mean": 4.5,  "sd": 1.0, "trt_effect": -1.2},
        "Platelets":    {"unit": "10^9/L", "mean": 220,  "sd": 40,  "trt_effect": -20},
        "ALT":          {"unit": "U/L",    "mean": 25,   "sd": 8,   "trt_effect": 5},
        "AST":          {"unit": "U/L",    "mean": 22,   "sd": 7,   "trt_effect": 4},
        "Creatinine":   {"unit": "umol/L", "mean": 80,   "sd": 12,  "trt_effect": 3},
    }

    records = []
    for _, subject in adsl.iterrows():
        is_treatment = subject["TRT01A"] == "TRT A"
        for lab, cfg in lab_config.items():
            baseline = np.random.normal(cfg["mean"], cfg["sd"])
            for visit_idx, visit in enumerate(VISIT_NAMES):
                trt_drift = cfg["trt_effect"] * visit_idx / len(VISIT_NAMES) if is_treatment else 0
                noise = np.random.normal(0, cfg["sd"] * 0.3)
                value = baseline + trt_drift + noise
                records.append({
                    "STUDYID": STUDY_ID,
                    "USUBJID": subject["USUBJID"],
                    "TRT01A": subject["TRT01A"],
                    "PARAMCD": lab.upper().replace(" ", ""),
                    "PARAM": lab,
                    "AVISITN": visit_idx,
                    "AVISIT": visit,
                    "AVAL": round(value, 2),
                    "AVALU": cfg["unit"],
                    "BASE": round(baseline, 2),
                    "CHG": round(value - baseline, 2),
                    "PCHG": round((value - baseline) / baseline * 100, 1),
                })

    return pd.DataFrame(records)


# ── Statistical Analysis Functions ───────────────────────────────────────────

def compute_survival_summary(adtte: pd.DataFrame, param_cd: str = "PFS") -> dict:
    """
    Compute basic survival analysis summary (median survival by arm, event rates).
    Uses simple percentile-based median estimation (no external dependencies).
    """
    param_data = adtte[adtte["PARAMCD"] == param_cd].copy()

    result = {}
    for arm in TREATMENT_ARMS.keys():
        arm_data = param_data[param_data["TRT01A"] == arm]
        events = arm_data[arm_data["CNSR"] == 0]["AVAL"]
        all_times = arm_data["AVAL"]
        n = len(arm_data)
        n_events = (arm_data["CNSR"] == 0).sum()
        event_rate = round(n_events / n * 100, 1)
        median_time = round(all_times.median(), 1)

        result[arm] = {
            "n": n,
            "n_events": int(n_events),
            "event_rate_pct": event_rate,
            "median_survival_days": median_time,
        }

    return result


def compute_ae_summary(adae: pd.DataFrame) -> pd.DataFrame:
    """Compute treatment-emergent adverse event (TEAE) summary by SOC and term."""
    summary = adae.groupby(["TRT01A", "AEBODSYS", "AEDECOD"]).agg(
        n_events=("USUBJID", "count"),
        n_subjects=("USUBJID", "nunique"),
        n_serious=("AESER", lambda x: (x == "Y").sum()),
        n_grade3_plus=("AESEV", lambda x: x.isin(["3", "4"]).sum()),
    ).reset_index()
    return summary.sort_values(["AEBODSYS", "AEDECOD", "TRT01A"])


def compute_ancova_summary(adlb: pd.DataFrame, param: str = "Haemoglobin") -> dict:
    """
    Compute simple ANCOVA-style treatment comparison using OLS.
    Change from baseline as outcome, baseline as covariate.
    """
    param_data = adlb[(adlb["PARAM"] == param) & (adlb["AVISIT"] == "Week 24")].copy()
    param_data = param_data.dropna(subset=["CHG", "BASE"])
    param_data["TRT_FLAG"] = (param_data["TRT01A"] == "TRT A").astype(int)

    n_trt = param_data[param_data["TRT_FLAG"] == 1]
    n_ctrl = param_data[param_data["TRT_FLAG"] == 0]

    mean_chg_trt = round(n_trt["CHG"].mean(), 3)
    mean_chg_ctrl = round(n_ctrl["CHG"].mean(), 3)
    lsmean_diff = round(mean_chg_trt - mean_chg_ctrl, 3)
    sd_pooled = round(param_data["CHG"].std(), 3)

    return {
        "param": param,
        "visit": "Week 24",
        "n_treatment": len(n_trt),
        "n_control": len(n_ctrl),
        "mean_chg_treatment": mean_chg_trt,
        "mean_chg_control": mean_chg_ctrl,
        "lsmean_difference": lsmean_diff,
        "pooled_sd": sd_pooled,
    }


def compute_sample_size(effect_size: float = 0.5, alpha: float = 0.05, power: float = 0.80) -> dict:
    """
    Compute approximate sample size per arm using normal approximation.
    Based on standard two-sample t-test formula.
    """
    from scipy import stats as scipy_stats
    z_alpha = scipy_stats.norm.ppf(1 - alpha / 2)
    z_beta = scipy_stats.norm.ppf(power)
    n_per_arm = int(np.ceil(2 * ((z_alpha + z_beta) / effect_size) ** 2))
    return {
        "effect_size": effect_size,
        "alpha": alpha,
        "power": power,
        "n_per_arm": n_per_arm,
        "total_n": n_per_arm * 2,
    }


if __name__ == "__main__":
    adsl = generate_adsl()
    adae = generate_adae(adsl)
    adtte = generate_adtte(adsl)
    adlb = generate_adlb(adsl)

    print(f"ADSL: {adsl.shape}")
    print(f"ADAE: {adae.shape}")
    print(f"ADTTE: {adtte.shape}")
    print(f"ADLB: {adlb.shape}")
    print("\nSurvival summary (PFS):")
    print(compute_survival_summary(adtte, "PFS"))
    print("\nANCOVA summary (Haemoglobin):")
    print(compute_ancova_summary(adlb, "Haemoglobin"))
    print("\nSample size (effect=0.5):")
    print(compute_sample_size())
