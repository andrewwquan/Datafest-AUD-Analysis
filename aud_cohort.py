"""
AUD Cohort Builder
==================
Subsets the DataFest dataset to patients with Alcohol Use Disorder (AUD)
and those engaged in recovery/treatment, then joins SDoH data for analysis.

Data sources expected (relative to DATA_DIR):
    diagnosis.csv
    encounters.csv
    patients.csv
    social_determinants.csv
"""

import pandas as pd
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")

# ICD-10 group codes that indicate alcohol-related disorders
AUD_GROUP_CODES = ["F10"]

# Visit types that indicate active SUD treatment or recovery care
RECOVERY_VISIT_TYPES = [
      # All clinic visit formats
      'Clinic Visits- In Person',
      'Clinic Visit- In Person',
      'Clinic Visits- Virtual',
      'Clinic Visits- In person',
      'Clinic Visit- Virtual',
      'Clinic Visit',
      'Clinic Visits- Follow Up',
      'Acute Clinic Visits',
      'Acute Clinic Visit',
      'New Patient Intake Visit',
      'Virtual Visits',
      'Hospital Visit',

      # Mental health & behavioral — core for AUD recovery
      'Psychiatry',
      'Therapy',

      # Pain & medication management (withdrawal, Naltrexone/Vivitrol infusions)
      'Pain Management',
      'Infusion Services',
      'Infusion',
      'Infusion Servies',   # typo variant in data

      # Lab monitoring (liver function, blood panels during recovery)
      'Laboratory draw',
      'Laboratory Draw',

      # Physical & occupational rehab
      'Physical Therapy',
      'Occupational Medicine',

      # Sleep (commonly disrupted in AUD recovery)
      'Sleep Services',
      'Sleep',
      'In Lab- Sleep Study',
      'Home Sleep Study- Location',

      # Yearly / preventive — catches ongoing primary care follow-up
      'Yearly Physical',]

# SDoH domain name for alcohol screening questions
ALCOHOL_SDOH_DOMAIN = "Alcohol Use"

# ICD-10 group code prefixes for recovery-adjacent visits:
# These are not alcohol-coded but are clinically linked to AUD recovery —
# treating co-occurring mental health conditions and other substance use
# is a core part of evidence-based alcohol treatment.
RECOVERY_ADJACENT_GROUPS = [
    "Z71",   # counseling and medical advice (includes alcohol counseling Z71.41/Z71.42)
    "T51",   # toxic effect of alcohol
    "F11",   # opioid related disorders      (polysubstance)
    "F12",   # cannabis related disorders    (polysubstance)
    "F13",   # sedative/hypnotic disorders   (polysubstance)
    "F14",   # cocaine related disorders     (polysubstance)
    "F15",   # stimulant related disorders   (polysubstance)
    "F16",   # hallucinogen related disorders
    "F18",   # inhalant related disorders
    "F19",   # other psychoactive substance  (polysubstance)
    "F25",   # schizoaffective disorders     (co-occurring SMI)
    "F31",   # bipolar disorder              (co-occurring)
    "F32",   # major depressive disorder, single episode
    "F33",   # major depressive disorder, recurrent
    "F34",   # persistent mood disorders
    "F39",   # unspecified mood disorder
    "F41",   # anxiety disorders             (co-occurring)
    "F43",   # adjustment/stress disorders   (co-occurring)
    "F60",   # personality disorders         (co-occurring)
]


# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")

dx_lookup    = pd.read_csv(DATA_DIR / "diagnosis.csv")
encounters   = pd.read_csv(DATA_DIR / "encounters.csv")
patients     = pd.read_csv(DATA_DIR / "patients.csv")
sdoh         = pd.read_csv(DATA_DIR / "social_determinants.csv", low_memory=False)

# Normalize key types across tables (encounters=int64, patients/sdoh=float64)
encounters["PatientDurableKey"] = pd.to_numeric(encounters["PatientDurableKey"], errors="coerce").astype("Int64")
patients["DurableKey"] = pd.to_numeric(patients["DurableKey"], errors="coerce").astype("Int64")
sdoh["PatientDurableKey"] = pd.to_numeric(sdoh["PatientDurableKey"], errors="coerce").astype("Int64")

# Parse AdmissionInstant as datetime; fall back to Date column (~86% of rows lack AdmissionInstant)
encounters["AdmissionInstant"] = pd.to_datetime(
    encounters["AdmissionInstant"], errors="coerce"
)
date_fallback = pd.to_datetime(encounters["Date"], format="%m/%d/%y", errors="coerce")
encounters["AdmissionInstant"] = encounters["AdmissionInstant"].fillna(date_fallback)


# ── Step 1: Find AUD diagnosis keys ──────────────────────────────────────────
# Primary match: GroupCode column (e.g. "F10")
# Fallback: DiagnosisValue starts with any AUD prefix (handles datasets where
#           GroupCode is absent or formatted differently)
# GroupCode in real data uses prefix "ICD-10-CM: F10" — match by contained substring
group_match = (
    dx_lookup["GroupCode"].str.contains("|".join(AUD_GROUP_CODES), na=False)
    if "GroupCode" in dx_lookup.columns
    else pd.Series(False, index=dx_lookup.index)
)
value_match = dx_lookup["DiagnosisValue"].astype(str).str.startswith(tuple(AUD_GROUP_CODES))

aud_dx_keys = dx_lookup.loc[group_match | value_match, "DiagnosisKey"].unique()

print(f"\nAUD-related diagnosis codes found:")
print(dx_lookup[dx_lookup["DiagnosisKey"].isin(aud_dx_keys)][
    ["DiagnosisKey", "DiagnosisName", "DiagnosisValue"]
].to_string(index=False))


# ── Step 2: Find patient IDs via two signals ──────────────────────────────────

# Signal A: patients with an AUD diagnosis on any encounter
aud_enc = encounters[encounters["PrimaryDiagnosisKey"].isin(aud_dx_keys)].copy()
aud_patients_dx = set(aud_enc["PatientDurableKey"].unique())

# Signal B: patients who have an Alcohol Use SDoH screening response
aud_patients_sdoh = set(
    sdoh.loc[sdoh["Domain"] == ALCOHOL_SDOH_DOMAIN, "PatientDurableKey"].unique()
)

# Union: any patient flagged by either signal
all_aud_patients = aud_patients_dx | aud_patients_sdoh

print(f"\nPatients identified:")
print(f"  Via AUD diagnosis code : {len(aud_patients_dx)}")
print(f"  Via Alcohol Use SDoH   : {len(aud_patients_sdoh)}")
print(f"  Combined (union)       : {len(all_aud_patients)}")


# ── Step 3: Pull AUD-related encounters ──────────────────────────────────────
cohort_encounters = encounters[
    encounters["PatientDurableKey"].isin(all_aud_patients) &
    encounters["PrimaryDiagnosisKey"].isin(aud_dx_keys)
].copy()

cohort_encounters["IsAUDEncounter"] = True
cohort_encounters["IsRecoveryAdjacentEncounter"] = False

# Tag recovery/treatment visits by visit type
cohort_encounters["IsRecoveryVisit"] = (
    cohort_encounters["VisitTypeDescription"].isin(RECOVERY_VISIT_TYPES)
)

print(f"\nAUD encounter summary:")
print(f"  Total encounters        : {len(cohort_encounters)}")
print(f"  AUD-primary encounters  : {cohort_encounters['IsAUDEncounter'].sum()}")
print(f"  Recovery-type visits    : {cohort_encounters['IsRecoveryVisit'].sum()}")


# ── Step 3b: Pull recovery-adjacent encounters ────────────────────────────────
# Encounters for AUD patients coded with mental health, counseling, or other
# SUD diagnoses — not F10-coded but clinically relevant to recovery.
recovery_adjacent_pattern = "|".join(
    f"ICD-10-CM: {g}" for g in RECOVERY_ADJACENT_GROUPS
)
recovery_dx_keys = dx_lookup.loc[
    dx_lookup["GroupCode"].str.contains(recovery_adjacent_pattern, na=False, regex=True),
    "DiagnosisKey"
].unique()

recovery_adjacent_enc = encounters[
    encounters["PatientDurableKey"].isin(all_aud_patients) &
    encounters["PrimaryDiagnosisKey"].isin(recovery_dx_keys) &
    ~encounters["EncounterKey"].isin(cohort_encounters["EncounterKey"])  # no duplicates
].copy()

recovery_adjacent_enc["IsAUDEncounter"] = False
recovery_adjacent_enc["IsRecoveryAdjacentEncounter"] = True
recovery_adjacent_enc["IsRecoveryVisit"] = (
    recovery_adjacent_enc["VisitTypeDescription"].isin(RECOVERY_VISIT_TYPES)
)

print(f"\nRecovery-adjacent encounter summary:")
print(f"  Mental health / counseling / other SUD encounters: {len(recovery_adjacent_enc)}")
print(f"  Unique patients with recovery-adjacent visits     : {recovery_adjacent_enc['PatientDurableKey'].nunique()}")

# Combine AUD + recovery-adjacent encounters into one cohort encounter table
cohort_encounters = pd.concat([cohort_encounters, recovery_adjacent_enc], ignore_index=True)


# ── Step 4: Attach diagnosis names to combined encounter table ────────────────
cohort_encounters = cohort_encounters.merge(
    dx_lookup[["DiagnosisKey", "DiagnosisName", "DiagnosisValue", "GroupName", "GroupCode"]],
    left_on="PrimaryDiagnosisKey",
    right_on="DiagnosisKey",
    how="left"
).drop(columns="DiagnosisKey")

cohort_encounters = cohort_encounters.sort_values(
    ["PatientDurableKey", "AdmissionInstant"]
).reset_index(drop=True)


# ── Step 5: Pull SDoH data for cohort ────────────────────────────────────────
cohort_sdoh = sdoh[sdoh["PatientDurableKey"].isin(all_aud_patients)].copy()

# Separate out the alcohol-specific screening responses
cohort_sdoh_alcohol = cohort_sdoh[cohort_sdoh["Domain"] == ALCOHOL_SDOH_DOMAIN].copy()


# ── Step 6: Pull patient demographics for cohort ─────────────────────────────
cohort_patients = patients[
    patients["DurableKey"].isin(all_aud_patients)
].copy()


# ── Step 7: Build master cohort table ────────────────────────────────────────
# One row per patient — encounter counts + first/last encounter dates
encounter_summary = (
    cohort_encounters
    .sort_values("AdmissionInstant")
    .groupby("PatientDurableKey")
    .agg(
        total_encounters                = ("EncounterKey", "count"),
        aud_encounters                  = ("IsAUDEncounter", "sum"),
        recovery_adjacent_encounters    = ("IsRecoveryAdjacentEncounter", "sum"),
        recovery_visits                 = ("IsRecoveryVisit", "sum"),
        ed_visits                       = ("IsEdVisit", "sum"),
        inpatient_admissions            = ("IsInpatientAdmission", "sum"),
        first_encounter_date            = ("AdmissionInstant", "min"),
        last_encounter_date             = ("AdmissionInstant", "max"),
    )
    .reset_index()
)

# Flag patients who ever had a recovery-adjacent visit (mental health/counseling)
encounter_summary["had_recovery_adjacent_visit"] = (
    encounter_summary["recovery_adjacent_encounters"] > 0
)

cohort_master = cohort_patients.merge(
    encounter_summary,
    left_on="DurableKey",
    right_on="PatientDurableKey",
    how="left"
).drop(columns="PatientDurableKey")


# ── Output ────────────────────────────────────────────────────────────────────
print("\nSaving outputs to data/...")

cohort_master.to_csv(DATA_DIR / "cohort_aud_patients.csv", index=False)
cohort_encounters.to_csv(DATA_DIR / "cohort_aud_encounters.csv", index=False)
cohort_sdoh.to_csv(DATA_DIR / "cohort_aud_sdoh.csv", index=False)
cohort_sdoh_alcohol.to_csv(DATA_DIR / "cohort_aud_sdoh_alcohol_only.csv", index=False)

print("  cohort_aud_patients.csv          — one row per AUD patient + encounter summary")
print("  cohort_aud_encounters.csv        — AUD + recovery-adjacent encounters")
print("  cohort_aud_sdoh.csv              — all SDoH responses for AUD patients")
print("  cohort_aud_sdoh_alcohol_only.csv — Alcohol Use domain responses only")

print("\nDone.")
print(f"\nFinal cohort : {len(cohort_master)} patients")
print(f"Had recovery-adjacent visit: {cohort_master['had_recovery_adjacent_visit'].sum()} patients")
print(cohort_master[["SexAssignedAtBirth", "OmbRace", "PatientBirthYearBin"]].describe())
