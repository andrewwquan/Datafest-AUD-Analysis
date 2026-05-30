"""
ED Follow-up Gap Analysis
=========================
For each AUD patient with an ED visit, finds the next encounter and measures
whether they received follow-up care and how quickly.
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

# ── Load ───────────────────────────────────────────────────────────────────────
enc = pd.read_csv(DATA_DIR / "cohort_aud_encounters.csv")
enc["AdmissionInstant"] = pd.to_datetime(enc["AdmissionInstant"], errors="coerce")
enc = enc.sort_values(["PatientDurableKey", "AdmissionInstant"])

# ── Step 1: Isolate ED visits ──────────────────────────────────────────────────
ed_visits = enc[enc["IsEdVisit"] == 1].copy()
print(f"Total ED visits (AUD cohort): {len(ed_visits)}")
print(f"Unique patients with ED visit: {ed_visits['PatientDurableKey'].nunique()}")

# ── Step 2: For each ED visit, find the next encounter ────────────────────────
# Merge each ED visit against all encounters for the same patient, then keep
# only rows where the follow-up comes strictly after the ED visit.
ed_visits = ed_visits[["PatientDurableKey", "EncounterKey", "AdmissionInstant",
                        "DiagnosisValue", "DiagnosisName"]].rename(columns={
    "EncounterKey":       "ed_encounter_key",
    "AdmissionInstant":   "ed_date",
    "DiagnosisValue":     "ed_diagnosis_value",
    "DiagnosisName":      "ed_diagnosis_name",
})

followup_cols = ["PatientDurableKey", "EncounterKey", "AdmissionInstant",
                 "IsEdVisit", "IsOutpatientFaceToFaceVisit", "IsInpatientAdmission",
                 "IsObservation", "VisitTypeDescription", "DiagnosisValue"]

merged = ed_visits.merge(
    enc[followup_cols].rename(columns={
        "EncounterKey":              "followup_encounter_key",
        "AdmissionInstant":          "followup_date",
        "IsEdVisit":                 "followup_is_ed",
        "IsOutpatientFaceToFaceVisit": "followup_is_outpatient",
        "IsInpatientAdmission":      "followup_is_inpatient",
        "IsObservation":             "followup_is_observation",
        "VisitTypeDescription":      "followup_visit_type",
        "DiagnosisValue":            "followup_diagnosis_value",
    }),
    on="PatientDurableKey"
)

# Keep only encounters that happen after the ED visit
merged = merged[merged["followup_date"] > merged["ed_date"]].copy()

# Keep only the immediate next encounter per ED visit
merged["days_to_followup"] = (
    merged["followup_date"] - merged["ed_date"]
).dt.days

next_visit = (
    merged.sort_values("days_to_followup")
    .groupby("ed_encounter_key", as_index=False)
    .first()
)

# ── Step 3: Classify follow-up type ───────────────────────────────────────────
def classify_followup(row):
    if row["followup_is_outpatient"] == 1:
        return "Outpatient"
    elif row["followup_is_ed"] == 1:
        return "Return ED visit"
    elif row["followup_is_inpatient"] == 1:
        return "Inpatient admission"
    elif row["followup_is_observation"] == 1:
        return "Observation"
    else:
        return "Other"

next_visit["followup_type"] = next_visit.apply(classify_followup, axis=1)

# ── Step 4: Attach no-followup patients ───────────────────────────────────────
all_ed_keys = set(ed_visits["ed_encounter_key"])
has_followup = set(next_visit["ed_encounter_key"])
no_followup_keys = all_ed_keys - has_followup

no_followup_df = ed_visits[ed_visits["ed_encounter_key"].isin(no_followup_keys)].copy()
no_followup_df["days_to_followup"] = None
no_followup_df["followup_type"] = "No follow-up recorded"

result = pd.concat([next_visit, no_followup_df], ignore_index=True)

# ── Step 5: Time-window classification ────────────────────────────────────────
def time_window(days):
    if pd.isna(days):
        return "No follow-up"
    elif days <= 7:
        return "Within 7 days"
    elif days <= 30:
        return "Within 30 days"
    elif days <= 90:
        return "Within 90 days"
    else:
        return "After 90 days"

result["followup_window"] = result["days_to_followup"].apply(time_window)

# ── Step 6: Print summary stats ───────────────────────────────────────────────
total_ed = len(result)
print("\n" + "="*55)
print("ED FOLLOW-UP SUMMARY")
print("="*55)

# Overall follow-up rate
no_fu = (result["followup_window"] == "No follow-up").sum()
print(f"\nTotal ED visits analyzed : {total_ed}")
print(f"With any follow-up       : {total_ed - no_fu} ({(total_ed - no_fu)/total_ed*100:.1f}%)")
print(f"No follow-up recorded    : {no_fu} ({no_fu/total_ed*100:.1f}%)")

# Time window breakdown
print("\n--- Follow-up Timing ---")
window_counts = result["followup_window"].value_counts()
window_order = ["Within 7 days", "Within 30 days", "Within 90 days",
                "After 90 days", "No follow-up"]
for w in window_order:
    n = window_counts.get(w, 0)
    print(f"  {w:<22}: {n:>5}  ({n/total_ed*100:.1f}%)")

# Follow-up type breakdown (excluding no follow-up)
has_fu = result[result["followup_window"] != "No follow-up"]
print("\n--- Follow-up Type (among those with follow-up) ---")
type_counts = has_fu["followup_type"].value_counts()
for t, n in type_counts.items():
    print(f"  {t:<25}: {n:>5}  ({n/len(has_fu)*100:.1f}%)")

# Median days to follow-up
median_days = result["days_to_followup"].median()
mean_days = result["days_to_followup"].mean()
print(f"\nMedian days to follow-up : {median_days:.0f}")
print(f"Mean days to follow-up   : {mean_days:.0f}")

# Outpatient follow-up within 30 days (key stat)
outpatient_30d = (
    (result["followup_type"] == "Outpatient") &
    (result["days_to_followup"] <= 30)
).sum()
print(f"\nKey stat — Outpatient follow-up within 30 days: "
      f"{outpatient_30d} / {total_ed} ({outpatient_30d/total_ed*100:.1f}%)")

# Return ED visits within 30 days
return_ed_30d = (
    (result["followup_type"] == "Return ED visit") &
    (result["days_to_followup"] <= 30)
).sum()
print(f"Return ED visit within 30 days                : "
      f"{return_ed_30d} / {total_ed} ({return_ed_30d/total_ed*100:.1f}%)")

# ── Step 7: Save detail file ───────────────────────────────────────────────────
out_cols = ["PatientDurableKey", "ed_encounter_key", "ed_date", "ed_diagnosis_value",
            "followup_encounter_key", "followup_date", "days_to_followup",
            "followup_window", "followup_type", "followup_visit_type",
            "followup_diagnosis_value"]

save_cols = [c for c in out_cols if c in result.columns]
result[save_cols].to_csv(DATA_DIR / "ed_followup_gaps.csv", index=False)
print("\nDetailed results saved to data/ed_followup_gaps.csv")
