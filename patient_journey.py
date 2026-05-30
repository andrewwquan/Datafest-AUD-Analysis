"""
Patient Journey Table
=====================
For each patient's first AUD-related ED visit, summarise every encounter
that occurred afterward into a single row per patient.

Output: data/patient_journey.csv
"""
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading data...")
eps     = pd.read_csv(DATA_DIR / "aud_episodes.csv")
enc_all = pd.read_csv(DATA_DIR / "encounters.csv")
enc_aud = pd.read_csv(DATA_DIR / "cohort_aud_encounters.csv")
pat     = pd.read_csv(DATA_DIR / "cohort_aud_patients.csv")

enc_all["AdmissionInstant"] = pd.to_datetime(enc_all["AdmissionInstant"], errors="coerce")
enc_aud["AdmissionInstant"] = pd.to_datetime(enc_aud["AdmissionInstant"], errors="coerce")

# ── AUD flags lookup from cohort_aud_encounters ───────────────────────────────
aud_flags = enc_aud[["EncounterKey", "IsAUDEncounter",
                      "IsRecoveryVisit", "IsRecoveryAdjacentEncounter",
                      "DiagnosisValue"]].drop_duplicates("EncounterKey")

# ── First episode per patient ─────────────────────────────────────────────────
first_eps = eps[eps["is_first_episode"] == 1][[
    "patient_id", "episode_start", "episode_end",
    "got_outpatient_followup", "days_to_next_visit",
    "next_visit_type", "revolving_door", "total_episodes",
    "worst_diagnosis",
]].copy()
first_eps["episode_start"] = pd.to_datetime(first_eps["episode_start"])

# ── Filter all encounters to AUD patients ─────────────────────────────────────
aud_pids = set(first_eps["patient_id"])
enc = enc_all[enc_all["PatientDurableKey"].isin(aud_pids)].copy()

# Join AUD flags onto all encounters
enc = enc.merge(aud_flags, on="EncounterKey", how="left")
enc["IsAUDEncounter"]              = enc["IsAUDEncounter"].fillna(False)
enc["IsRecoveryVisit"]             = enc["IsRecoveryVisit"].fillna(False)
enc["IsRecoveryAdjacentEncounter"] = enc["IsRecoveryAdjacentEncounter"].fillna(False)

print(f"AUD patients: {len(aud_pids):,}")
print(f"Total encounters for AUD patients: {len(enc):,}")

# ── Build 1 row per patient ───────────────────────────────────────────────────
rows = []

for _, fp in first_eps.iterrows():
    pid        = fp["patient_id"]
    index_date = fp["episode_start"]

    # All encounters AFTER the first AUD ED visit
    future = enc[
        (enc["PatientDurableKey"] == pid) &
        (enc["AdmissionInstant"] > index_date)
    ].sort_values("AdmissionInstant")

    if future.empty:
        n_total = n_ed = n_aud_ed = n_inpatient = n_outpatient = 0
        n_recovery = n_recovery_adj = 0
        days_to_first_any = days_to_first_ed = days_to_first_outpatient = None
        days_to_first_recovery = last_enc_date = None
        followup_span_days = 0
        last_aud_ed_date = None
        days_first_to_last_aud_ed = None
    else:
        n_total     = len(future)
        n_ed        = int(future["IsEdVisit"].sum())
        n_aud_ed    = int(((future["IsEdVisit"] == 1) & (future["IsAUDEncounter"] == True)).sum())
        n_inpatient = int(future["IsInpatientAdmission"].sum())
        n_outpatient= int(future["IsOutpatientFaceToFaceVisit"].sum())
        n_recovery  = int((future["IsRecoveryVisit"] == True).sum())
        n_recovery_adj = int((future["IsRecoveryAdjacentEncounter"] == True).sum())

        def days_to_first(mask):
            sub = future[mask]
            if sub.empty:
                return None
            return (sub.iloc[0]["AdmissionInstant"] - index_date).days

        days_to_first_any        = days_to_first(future["AdmissionInstant"].notna())
        days_to_first_ed         = days_to_first(future["IsEdVisit"] == 1)
        days_to_first_outpatient = days_to_first(future["IsOutpatientFaceToFaceVisit"] == 1)
        days_to_first_recovery   = days_to_first(
            (future["IsRecoveryVisit"] == True) | (future["IsRecoveryAdjacentEncounter"] == True)
        )

        last_enc_date      = future["AdmissionInstant"].max()
        followup_span_days = (last_enc_date - index_date).days

        aud_ed_visits = future[(future["IsEdVisit"] == 1) & (future["IsAUDEncounter"] == True)]
        last_aud_ed_date = aud_ed_visits["AdmissionInstant"].max() if not aud_ed_visits.empty else None
        days_first_to_last_aud_ed = (last_aud_ed_date - index_date).days if last_aud_ed_date is not None else None

    rows.append({
        # Identity
        "patient_id":                   pid,

        # Index event
        "first_aud_ed_date":            index_date,
        "worst_diagnosis":              fp["worst_diagnosis"],

        # First-episode outcome
        "got_outpatient_followup":      fp["got_outpatient_followup"],
        "days_to_next_visit":           fp["days_to_next_visit"],
        "next_visit_type":              fp["next_visit_type"],

        # Subsequent encounter counts (after index date)
        "total_encounters_after":       n_total,
        "ed_visits_after":              n_ed,
        "aud_ed_visits_after":          n_aud_ed,
        "inpatient_admissions_after":   n_inpatient,
        "outpatient_visits_after":      n_outpatient,
        "recovery_visits_after":        n_recovery,
        "recovery_adjacent_after":      n_recovery_adj,

        # Timing of first subsequent event
        "days_to_first_any_visit":      days_to_first_any,
        "days_to_first_ed":             days_to_first_ed,
        "days_to_first_outpatient":     days_to_first_outpatient,
        "days_to_first_recovery_visit": days_to_first_recovery,

        # Observation window
        "last_encounter_date":          last_enc_date,
        "followup_span_days":           followup_span_days,
        "last_aud_ed_date":             last_aud_ed_date,
        "days_first_to_last_aud_ed":    days_first_to_last_aud_ed,

        # Patient-level flags
        "revolving_door":               fp["revolving_door"],
        "total_aud_episodes":           fp["total_episodes"],
    })

journey = pd.DataFrame(rows)

# Merge in demographics
journey = journey.merge(
    pat[["DurableKey", "OmbRace", "SexAssignedAtBirth",
         "PatientBirthYearBin", "SmokingStatus", "MaritalStatus"]],
    left_on="patient_id", right_on="DurableKey", how="left"
).drop(columns="DurableKey")

# ── Save ──────────────────────────────────────────────────────────────────────
journey.to_csv(DATA_DIR / "patient_journey.csv", index=False)

print(f"\nSaved data/patient_journey.csv")
print(f"  Rows    : {len(journey):,}  (1 per patient)")
print(f"  Columns : {len(journey.columns)}")
print()
print("=== Summary ===")
print(f"  Patients with encounters after index : {(journey['total_encounters_after'] > 0).sum():,}")
print(f"  Patients with no subsequent encounters: {(journey['total_encounters_after'] == 0).sum():,}")
print(f"  Median encounters after index date   : {journey['total_encounters_after'].median():.0f}")
print(f"  Patients with ED return              : {(journey['ed_visits_after'] > 0).sum():,}")
print(f"  Patients with AUD ED return          : {(journey['aud_ed_visits_after'] > 0).sum():,}")
print(f"  Patients with any recovery visit     : {(journey['recovery_visits_after'] > 0).sum():,}")
print(f"  Got outpatient follow-up             : {(journey['got_outpatient_followup'] == True).sum():,}")
print()
print(journey.head(5).to_string())
