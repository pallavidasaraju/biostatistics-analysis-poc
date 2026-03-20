# Biostatistics Analysis POC

**Author:** Pallavi Dasaraju
**GitHub:** https://github.com/pallavidasaraju/biostatistics-analysis-poc
**Role Target:** Biostatistician II — ICON Plc (UK Remote)

---

## What This Project Demonstrates

This proof-of-concept Streamlit dashboard demonstrates core biostatistics capabilities required for a **Biostatistician II** role at a global CRO (ICON Plc). It simulates a Phase III oncology clinical trial (ONCO-301) end-to-end — from CDISC-compliant dataset generation through to TLF-style statistical outputs suitable for regulatory submissions.

### Key Capabilities Demonstrated

| Dashboard Feature | Relevant Biostatistician II Skill |
|---|---|
| ADSL generation (Table 14.1.1) | ADaM dataset construction, demographic summaries |
| Kaplan-Meier survival curves (PFS/OS) | Survival analysis, ADTTE, time-to-event endpoints |
| ANCOVA / change from baseline analysis | SAP execution, efficacy endpoint analysis, ADLB |
| TEAE summary table (Table 14.3.1) | Safety analysis, ADAE, regulatory TLF format |
| Sample size calculation tool | Statistical planning, SAP development, protocol input |

---

## Architecture

```
biostatistics-analysis-poc/
├── sample_data.py       # ADaM dataset generators + statistical analysis functions
├── app.py               # Streamlit dashboard (5 tabs)
├── tests/
│   └── test_biostatistics.py   # pytest unit tests
├── requirements.txt
└── README.md
```

### Data Layer (`sample_data.py`) — ADaM CDISC Conventions

| Dataset | ADaM Standard | Description |
|---------|--------------|-------------|
| `generate_adsl()` | ADSL | Subject-level dataset — 120 subjects, 2 arms, demographics, flags |
| `generate_adae()` | ADAE | Adverse events — 350 TEAEs with SOC/PT, severity grades, SAE flag |
| `generate_adtte()` | ADTTE | Time-to-event — PFS and OS endpoints with censoring indicator (CNSR) |
| `generate_adlb()` | ADLB | Lab parameters — 6 labs × 6 visits × 120 subjects with CHG/PCHG |

### Statistical Functions
- `compute_survival_summary()` — KM-approximated median survival, event rates by arm
- `compute_ae_summary()` — TEAE counts by SOC/PT/treatment, SAE and Grade 3+ counts
- `compute_ancova_summary()` — Change from baseline comparison by arm (ANCOVA framework)
- `compute_sample_size()` — Normal approximation sample size with power curve

### Dashboard (`app.py`)
Five tabs mirroring real biostatistics deliverables:
1. **ADSL Demographics** — Table 14.1.1 format, age/sex distributions
2. **Survival Analysis** — KM step curves, median survival table (PFS/OS)
3. **ANCOVA / Lab Analysis** — Mean change by visit, Week 24 box plots, ANCOVA table
4. **Safety TLF** — TEAE by SOC, grade distribution, Table 14.3.1 format
5. **Sample Size** — Interactive calculator with power curve

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the dashboard
streamlit run app.py

# 3. Run tests
pytest tests/ -v
```

---

## Relevance to ICON Plc Biostatistician II Role

- **SDTM/ADaM (CDISC):** ADSL, ADAE, ADTTE, and ADLB datasets follow ADaM naming conventions and variable standards consistent with CDISC implementation guides.
- **SAP Execution:** Statistical outputs follow SAP-defined analysis population flags (ITTFL, SAFFL, PPFL) and visit-based analysis windows.
- **Survival Analysis:** KM curves with median and censoring annotation directly map to primary PFS/OS endpoint analysis in oncology TLFs.
- **ANCOVA:** Change-from-baseline framework with baseline covariate mirrors the standard approach for continuous secondary endpoints in SAPs following ICH E9.
- **TLF Format:** Table numbering (14.1.1, 14.3.1) and structure follow CTD Module 5 / clinical study report conventions.
- **Sample Size:** Interactive power analysis tool demonstrates statistical planning skills required for SAP and protocol contributions.
- **Regulatory Context:** NDA/MAA-relevant safety and efficacy output formats with GCP-compliant data handling assumptions throughout.

---

## Technologies Used

- Python 3.10+
- Streamlit (dashboard framework)
- pandas (ADaM dataset manipulation)
- NumPy (synthetic data generation, survival simulation)
- SciPy (sample size calculations, statistical distributions)
- Plotly (TLF-style interactive charts and KM curves)
- pytest (unit testing)
