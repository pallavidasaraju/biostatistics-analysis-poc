"""
test_biostatistics.py — Unit tests for clinical trial biostatistics data generators and analytics.
"""

import pytest
import pandas as pd
import numpy as np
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
    STUDY_ID,
    VISIT_NAMES,
    LAB_PARAMETERS,
)


# ── generate_adsl ─────────────────────────────────────────────────────────────

class TestGenerateAdsl:
    def test_returns_dataframe(self):
        df = generate_adsl()
        assert isinstance(df, pd.DataFrame)

    def test_default_subject_count(self):
        df = generate_adsl(n_subjects=120)
        assert len(df) == 120

    def test_balanced_arms(self):
        df = generate_adsl(n_subjects=120)
        arm_counts = df["TRT01A"].value_counts()
        assert arm_counts["TRT A"] == arm_counts["TRT B"] == 60

    def test_required_adsl_columns(self):
        df = generate_adsl()
        required = ["STUDYID", "USUBJID", "TRT01A", "AGE", "SEX", "ITTFL", "SAFFL"]
        for col in required:
            assert col in df.columns, f"Missing ADSL column: {col}"

    def test_study_id_consistent(self):
        df = generate_adsl()
        assert (df["STUDYID"] == STUDY_ID).all()

    def test_usubjid_unique(self):
        df = generate_adsl()
        assert df["USUBJID"].nunique() == len(df)

    def test_age_in_valid_range(self):
        df = generate_adsl()
        assert df["AGE"].between(18, 85).all()

    def test_ittfl_all_yes(self):
        df = generate_adsl()
        assert (df["ITTFL"] == "Y").all()

    def test_sex_values_valid(self):
        df = generate_adsl()
        assert set(df["SEX"].unique()).issubset({"M", "F"})

    def test_eosstt_values_valid(self):
        df = generate_adsl()
        assert set(df["EOSSTT"].unique()).issubset({"COMPLETED", "DISCONTINUED"})


# ── generate_adae ─────────────────────────────────────────────────────────────

class TestGenerateAdae:
    def test_returns_dataframe(self):
        adsl = generate_adsl()
        df = generate_adae(adsl)
        assert isinstance(df, pd.DataFrame)

    def test_default_event_count(self):
        adsl = generate_adsl()
        df = generate_adae(adsl, n_events=350)
        assert len(df) == 350

    def test_required_adae_columns(self):
        adsl = generate_adsl()
        df = generate_adae(adsl)
        required = ["STUDYID", "USUBJID", "TRT01A", "AETERM", "AEDECOD",
                    "AEBODSYS", "AESEV", "AESER"]
        for col in required:
            assert col in df.columns

    def test_aeser_values_valid(self):
        adsl = generate_adsl()
        df = generate_adae(adsl)
        assert set(df["AESER"].unique()).issubset({"Y", "N"})

    def test_severity_values_valid(self):
        adsl = generate_adsl()
        df = generate_adae(adsl)
        assert set(df["AESEV"].unique()).issubset({"1", "2", "3", "4"})

    def test_all_subjects_from_adsl(self):
        adsl = generate_adsl()
        df = generate_adae(adsl)
        assert set(df["USUBJID"]).issubset(set(adsl["USUBJID"]))

    def test_study_id_consistent(self):
        adsl = generate_adsl()
        df = generate_adae(adsl)
        assert (df["STUDYID"] == STUDY_ID).all()


# ── generate_adtte ────────────────────────────────────────────────────────────

class TestGenerateAdtte:
    def test_returns_dataframe(self):
        adsl = generate_adsl()
        df = generate_adtte(adsl)
        assert isinstance(df, pd.DataFrame)

    def test_two_endpoints_per_subject(self):
        adsl = generate_adsl(n_subjects=120)
        df = generate_adtte(adsl)
        # Each subject has PFS and OS
        assert len(df) == len(adsl) * 2

    def test_required_adtte_columns(self):
        adsl = generate_adsl()
        df = generate_adtte(adsl)
        required = ["STUDYID", "USUBJID", "TRT01A", "PARAMCD", "AVAL", "CNSR"]
        for col in required:
            assert col in df.columns

    def test_paramcd_values(self):
        adsl = generate_adsl()
        df = generate_adtte(adsl)
        assert set(df["PARAMCD"].unique()) == {"PFS", "OS"}

    def test_cnsr_values_binary(self):
        adsl = generate_adsl()
        df = generate_adtte(adsl)
        assert set(df["CNSR"].unique()).issubset({0, 1})

    def test_aval_positive(self):
        adsl = generate_adsl()
        df = generate_adtte(adsl)
        assert (df["AVAL"] > 0).all()

    def test_trt_a_longer_pfs_than_placebo(self):
        """Treatment arm should have longer median PFS than placebo (by design)."""
        adsl = generate_adsl(n_subjects=200)
        df = generate_adtte(adsl)
        pfs = df[df["PARAMCD"] == "PFS"]
        median_trt = pfs[pfs["TRT01A"] == "TRT A"]["AVAL"].median()
        median_ctrl = pfs[pfs["TRT01A"] == "TRT B"]["AVAL"].median()
        assert median_trt > median_ctrl


# ── generate_adlb ─────────────────────────────────────────────────────────────

class TestGenerateAdlb:
    def test_returns_dataframe(self):
        adsl = generate_adsl()
        df = generate_adlb(adsl)
        assert isinstance(df, pd.DataFrame)

    def test_all_visits_present(self):
        adsl = generate_adsl(n_subjects=10)
        df = generate_adlb(adsl)
        assert set(df["AVISIT"].unique()) == set(VISIT_NAMES)

    def test_required_adlb_columns(self):
        adsl = generate_adsl()
        df = generate_adlb(adsl)
        required = ["STUDYID", "USUBJID", "TRT01A", "PARAMCD", "PARAM",
                    "AVISIT", "AVAL", "BASE", "CHG"]
        for col in required:
            assert col in df.columns

    def test_all_lab_parameters_present(self):
        adsl = generate_adsl(n_subjects=10)
        df = generate_adlb(adsl)
        for lab in LAB_PARAMETERS:
            assert lab in df["PARAM"].unique()

    def test_chg_sign_consistent_with_aval_minus_base(self):
        """CHG sign should agree with (AVAL - BASE) sign — rounding may cause tiny differences."""
        adsl = generate_adsl(n_subjects=20)
        df = generate_adlb(adsl)
        # Allow for rounding: CHG should be close to AVAL - BASE within 0.05
        diff = (df["CHG"] - (df["AVAL"] - df["BASE"])).abs()
        assert (diff <= 0.05).all(), "CHG deviates from AVAL - BASE by more than rounding tolerance"

    def test_pchg_not_all_zero(self):
        """PCHG should have non-zero variance — i.e., real change-from-baseline values."""
        adsl = generate_adsl()
        df = generate_adlb(adsl)
        assert df["PCHG"].std() > 0


# ── compute_survival_summary ──────────────────────────────────────────────────

class TestComputeSurvivalSummary:
    def test_returns_dict(self):
        adsl = generate_adsl()
        adtte = generate_adtte(adsl)
        result = compute_survival_summary(adtte, "PFS")
        assert isinstance(result, dict)

    def test_both_arms_present(self):
        adsl = generate_adsl()
        adtte = generate_adtte(adsl)
        result = compute_survival_summary(adtte, "PFS")
        assert "TRT A" in result
        assert "TRT B" in result

    def test_required_keys_per_arm(self):
        adsl = generate_adsl()
        adtte = generate_adtte(adsl)
        result = compute_survival_summary(adtte, "OS")
        for arm in result:
            assert "n" in result[arm]
            assert "n_events" in result[arm]
            assert "median_survival_days" in result[arm]
            assert "event_rate_pct" in result[arm]

    def test_event_rate_in_range(self):
        adsl = generate_adsl()
        adtte = generate_adtte(adsl)
        result = compute_survival_summary(adtte, "PFS")
        for arm in result:
            assert 0 <= result[arm]["event_rate_pct"] <= 100

    def test_works_for_os_endpoint(self):
        adsl = generate_adsl()
        adtte = generate_adtte(adsl)
        result = compute_survival_summary(adtte, "OS")
        assert len(result) == 2


# ── compute_ae_summary ────────────────────────────────────────────────────────

class TestComputeAeSummary:
    def test_returns_dataframe(self):
        adsl = generate_adsl()
        adae = generate_adae(adsl)
        result = compute_ae_summary(adae)
        assert isinstance(result, pd.DataFrame)

    def test_required_columns(self):
        adsl = generate_adsl()
        adae = generate_adae(adsl)
        result = compute_ae_summary(adae)
        for col in ["TRT01A", "AEBODSYS", "AEDECOD", "n_events", "n_subjects", "n_serious"]:
            assert col in result.columns

    def test_n_serious_leq_n_events(self):
        adsl = generate_adsl()
        adae = generate_adae(adsl)
        result = compute_ae_summary(adae)
        assert (result["n_serious"] <= result["n_events"]).all()


# ── compute_ancova_summary ────────────────────────────────────────────────────

class TestComputeAncovaSum:
    def test_returns_dict(self):
        adsl = generate_adsl()
        adlb = generate_adlb(adsl)
        result = compute_ancova_summary(adlb, "Haemoglobin")
        assert isinstance(result, dict)

    def test_required_keys(self):
        adsl = generate_adsl()
        adlb = generate_adlb(adsl)
        result = compute_ancova_summary(adlb, "Haemoglobin")
        for key in ["param", "visit", "n_treatment", "n_control",
                    "mean_chg_treatment", "mean_chg_control", "lsmean_difference"]:
            assert key in result

    def test_param_name_matches_input(self):
        adsl = generate_adsl()
        adlb = generate_adlb(adsl)
        result = compute_ancova_summary(adlb, "ALT")
        assert result["param"] == "ALT"

    def test_sample_counts_positive(self):
        adsl = generate_adsl()
        adlb = generate_adlb(adsl)
        result = compute_ancova_summary(adlb, "Neutrophils")
        assert result["n_treatment"] > 0
        assert result["n_control"] > 0


# ── compute_sample_size ───────────────────────────────────────────────────────

class TestComputeSampleSize:
    def test_returns_dict(self):
        result = compute_sample_size()
        assert isinstance(result, dict)

    def test_required_keys(self):
        result = compute_sample_size()
        for key in ["effect_size", "alpha", "power", "n_per_arm", "total_n"]:
            assert key in result

    def test_total_n_is_twice_n_per_arm(self):
        result = compute_sample_size()
        assert result["total_n"] == result["n_per_arm"] * 2

    def test_larger_effect_needs_fewer_subjects(self):
        small = compute_sample_size(effect_size=0.2)
        large = compute_sample_size(effect_size=0.8)
        assert small["n_per_arm"] > large["n_per_arm"]

    def test_higher_power_needs_more_subjects(self):
        low_power = compute_sample_size(power=0.80)
        high_power = compute_sample_size(power=0.90)
        assert high_power["n_per_arm"] > low_power["n_per_arm"]

    def test_stricter_alpha_needs_more_subjects(self):
        standard = compute_sample_size(alpha=0.05)
        strict = compute_sample_size(alpha=0.01)
        assert strict["n_per_arm"] > standard["n_per_arm"]

    def test_n_per_arm_positive(self):
        result = compute_sample_size(effect_size=0.5)
        assert result["n_per_arm"] > 0


# ── Reproducibility ───────────────────────────────────────────────────────────

class TestReproducibility:
    def test_adsl_reproducible(self):
        df1 = generate_adsl()
        df2 = generate_adsl()
        pd.testing.assert_frame_equal(df1, df2)

    def test_adtte_reproducible(self):
        adsl = generate_adsl()
        df1 = generate_adtte(adsl)
        df2 = generate_adtte(adsl)
        pd.testing.assert_frame_equal(df1, df2)

    def test_adlb_reproducible(self):
        adsl = generate_adsl()
        df1 = generate_adlb(adsl)
        df2 = generate_adlb(adsl)
        pd.testing.assert_frame_equal(df1, df2)
