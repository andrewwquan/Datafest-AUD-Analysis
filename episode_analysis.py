"""
AUD Episode Analysis
====================
Groups consecutive ED/inpatient visits into care episodes, then measures
whether patients received outpatient follow-up between episodes or relapsed.

Key logic:
  - Consecutive ED or inpatient visits within EPISODE_GAP_DAYS = same episode
    (patient still acutely ill, not realistic to expect outpatient follow-up)
  - A new ED visit after EPISODE_GAP_DAYS = new episode (potential relapse)
  - Between episodes: did the patient get outpatient care before relapsing?
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

# ── Config ─────────────────────────────────────────────────────────────────────
# Visits within this many days of the last acute visit = same episode
EPISODE_GAP_DAYS = 3

# F10 severity order — higher index = more severe
SEVERITY_ORDER = [
    "F10.10", "F10.11", "F10.120", "F10.121", "F10.129",  # abuse
    "F10.130", "F10.131", "F10.132", "F10.139",            # abuse + withdrawal
    "F10.14",                                               # abuse + withdrawal delirium
    "F10.19", "F10.180", "F10.188",                        # abuse + other
    "F10.20", "F10.21",                                    # dependence / remission
    "F10.220", "F10.221", "F10.229",                       # dependence + intoxication
    "F10.230", "F10.231", "F10.232", "F10.239",            # dependence + withdrawal
    "F10.24",                                              # dependence + withdrawal delirium
    "F10.27", "F10.280", "F10.288", "F10.29",              # dependence + other
    "F10.90", "F10.91", "F10.920", "F10.921", "F10.929",  # unspecified
    "F10.930", "F10.931", "F10.932", "F10.939",
    "F10.959", "F10.982", "F10.988", "F10.99",
]

def severity_rank(code):
    try:
        return SEVERITY_ORDER.index(str(code).strip())
    except ValueError:
        return -1


# ── Load ───────────────────────────────────────────────────────────────────────
enc = pd.read_csv(DATA_DIR / "cohort_aud_encounters.csv")
enc["AdmissionInstant"] = pd.to_datetime(enc["AdmissionInstant"], errors="coerce")
enc["DischargeInstant"] = pd.to_datetime(enc["DischargeInstant"], errors="coerce")
enc = enc.sort_values(["PatientDurableKey", "AdmissionInstant"]).reset_index(drop=True)

# Acute visits form episode cores — must be ED or inpatient AND alcohol-coded
# (IsAUDEncounter=True). Recovery-adjacent encounters (depression, counseling,
# etc.) are not alcohol episodes — they are potential follow-up visits only.
enc["IsAcute"] = (
    ((enc["IsEdVisit"] == 1) | (enc["IsInpatientAdmission"] == 1)) &
    (enc["IsAUDEncounter"] == True)
)


# ── Step 1: Assign episode IDs per patient ────────────────────────────────────
episode_records = []
episode_id_counter = 0

for patient_id, group in enc.groupby("PatientDurableKey"):
    group = group.sort_values("AdmissionInstant").reset_index(drop=True)

    current_episode_id = None
    episode_start = None  # fixed anchor — never moves once episode starts
    episode_end = None    # deadline = episode_start + EPISODE_GAP_DAYS

    for _, row in group.iterrows():
        if not row["IsAcute"]:
            # Non-acute visits don't start episodes but can belong to one if
            # they fall within the current episode window
            if current_episode_id is not None and row["AdmissionInstant"] <= episode_end:
                ep_id = current_episode_id
            else:
                ep_id = None
        else:
            if (current_episode_id is None or
                    row["AdmissionInstant"] > episode_end):
                # Start a new episode — window is fixed from this first visit
                episode_id_counter += 1
                current_episode_id = episode_id_counter
                episode_start = row["AdmissionInstant"]
                episode_end = episode_start + pd.Timedelta(days=EPISODE_GAP_DAYS)

            ep_id = current_episode_id

        episode_records.append({
            "EncounterKey":        row["EncounterKey"],
            "PatientDurableKey":   patient_id,
            "AdmissionInstant":    row["AdmissionInstant"],
            "DischargeInstant":    row["DischargeInstant"],
            "IsEdVisit":           row["IsEdVisit"],
            "IsInpatientAdmission": row["IsInpatientAdmission"],
            "IsOutpatientFaceToFaceVisit": row["IsOutpatientFaceToFaceVisit"],
            "IsAUDEncounter":              row["IsAUDEncounter"],
            "IsRecoveryVisit":             row["IsRecoveryVisit"],
            "IsRecoveryAdjacentEncounter": row["IsRecoveryAdjacentEncounter"],
            "IsAcute":                     row["IsAcute"],
            "VisitTypeDescription":        row["VisitTypeDescription"],
            "DiagnosisValue":              row["DiagnosisValue"],
            "DiagnosisName":               row["DiagnosisName"],
            "episode_id":                  ep_id,
        })

enc_ep = pd.DataFrame(episode_records)


# ── Step 2: Build one row per episode ─────────────────────────────────────────
acute_only = enc_ep[enc_ep["IsAcute"] & enc_ep["episode_id"].notna()].copy()
acute_only["severity_rank"] = acute_only["DiagnosisValue"].apply(severity_rank)

episodes = (
    acute_only.groupby("episode_id")
    .agg(
        patient_id          = ("PatientDurableKey", "first"),
        episode_start       = ("AdmissionInstant", "min"),
        episode_end         = ("AdmissionInstant", "max"),
        num_acute_visits    = ("EncounterKey", "count"),
        num_ed_visits       = ("IsEdVisit", "sum"),
        num_inpatient       = ("IsInpatientAdmission", "sum"),
        worst_diagnosis     = ("DiagnosisValue",
                               lambda x: x.iloc[x.apply(severity_rank).argmax()]),
        diagnoses_seen      = ("DiagnosisValue",
                               lambda x: ", ".join(sorted(x.dropna().unique()))),
    )
    .reset_index()
)

episodes["episode_length_days"] = (
    episodes["episode_end"] - episodes["episode_start"]
).dt.days


# ── Step 3: For each episode, find what happens next ──────────────────────────
# "next" = any encounter strictly after the episode window ends
episode_end_map = (
    acute_only.groupby("episode_id")["AdmissionInstant"].max()
    + pd.Timedelta(days=EPISODE_GAP_DAYS)
).to_dict()

results = []

for _, ep in episodes.iterrows():
    ep_id    = ep["episode_id"]
    pat_id   = ep["patient_id"]
    ep_window_end = episode_end_map[ep_id]

    # All encounters for this patient after this episode's window
    future = enc_ep[
        (enc_ep["PatientDurableKey"] == pat_id) &
        (enc_ep["AdmissionInstant"] > ep_window_end)
    ].sort_values("AdmissionInstant")

    if future.empty:
        results.append({**ep.to_dict(),
                        "next_visit_date": None,
                        "days_to_next_visit": None,
                        "next_visit_type": "No follow-up recorded",
                        "next_diagnosis": None,
                        "next_is_ed": None,
                        "got_outpatient_followup": "N/A"})
        continue

    next_enc = future.iloc[0]
    days_gap = (next_enc["AdmissionInstant"] - ep["episode_end"]).days

    next_is_alcohol_dx    = str(next_enc["DiagnosisValue"]).startswith("F10")
    next_is_recovery      = next_enc["IsRecoveryVisit"] == True
    next_is_recovery_adj  = next_enc["IsRecoveryAdjacentEncounter"] == True

    if next_enc["IsEdVisit"] == 1 and next_enc["IsAUDEncounter"] == True:
        next_type = "Return ED visit (relapse)"
    elif next_enc["IsInpatientAdmission"] == 1 and next_enc["IsAUDEncounter"] == True:
        next_type = "Inpatient admission"
    elif next_enc["IsOutpatientFaceToFaceVisit"] == 1 and (next_is_alcohol_dx or next_is_recovery):
        next_type = "Alcohol-related outpatient visit"
    elif next_enc["IsOutpatientFaceToFaceVisit"] == 1 and next_is_recovery_adj:
        next_type = "Recovery-adjacent outpatient visit"
    elif next_enc["IsOutpatientFaceToFaceVisit"] == 1:
        next_type = "Unrelated outpatient visit"
    else:
        next_type = "Other"

    # Recovery follow-up counts as meaningful if:
    #   (a) F10.x coded outpatient visit, or
    #   (b) flagged as a recovery visit type (Psychiatry, Rehab, etc.), or
    #   (c) recovery-adjacent encounter (counseling, mental health, other SUD)
    is_alcohol_outpatient = (
        (future["IsOutpatientFaceToFaceVisit"] == 1) &
        (
            future["DiagnosisValue"].astype(str).str.startswith("F10") |
            (future["IsRecoveryVisit"] == True) |
            (future["IsRecoveryAdjacentEncounter"] == True)
        )
    )

    # TRUE  = got alcohol-related outpatient/recovery follow-up
    # FALSE = next acute visit was another ED visit (relapsed)
    # N/A   = no follow-up of any kind recorded
    next_ed = future[future["IsEdVisit"] == 1]
    next_alcohol_outpatient = future[is_alcohol_outpatient]

    if not next_alcohol_outpatient.empty and (
        next_ed.empty or
        next_alcohol_outpatient.iloc[0]["AdmissionInstant"] <= next_ed.iloc[0]["AdmissionInstant"]
    ):
        got_outpatient_followup = True
    elif not next_ed.empty:
        got_outpatient_followup = False
    else:
        got_outpatient_followup = "N/A"

    results.append({**ep.to_dict(),
                    "next_visit_date":           next_enc["AdmissionInstant"],
                    "days_to_next_visit":        days_gap,
                    "next_visit_type":           next_type,
                    "next_diagnosis":            next_enc["DiagnosisValue"],
                    "next_is_ed":                int(next_enc["IsEdVisit"]),
                    "got_outpatient_followup": got_outpatient_followup})

episodes_out = pd.DataFrame(results)


# ── Step 4: Classify return window ────────────────────────────────────────────
def return_window(days):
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

episodes_out["return_window"] = episodes_out["days_to_next_visit"].apply(return_window)


# ── Step 5: Episode count per patient (revolving door flag) ───────────────────
ep_counts = episodes_out.groupby("patient_id")["episode_id"].count().rename("total_episodes")
episodes_out = episodes_out.merge(ep_counts, on="patient_id")
episodes_out["revolving_door"] = episodes_out["total_episodes"] >= 3

# ── Step 5b: Flag first episode per patient ────────────────────────────────────
# Sort by patient and episode start date, then rank — rank 1 = first episode
episodes_out = episodes_out.sort_values(["patient_id", "episode_start"]).reset_index(drop=True)
episodes_out["episode_rank"] = episodes_out.groupby("patient_id").cumcount() + 1
# 1 = first ED alcohol episode for this patient, 0 = subsequent visit
episodes_out["is_first_episode"] = (episodes_out["episode_rank"] == 1).astype(int)


# ── Step 6: Print summary ─────────────────────────────────────────────────────
total_ep   = len(episodes_out)
total_pat  = episodes_out["patient_id"].nunique()

print("=" * 60)
print("EPISODE-BASED AUD CARE ANALYSIS")
print("=" * 60)
print(f"\nTotal episodes identified : {total_ep}")
print(f"Unique patients           : {total_pat}")
print(f"Avg episodes per patient  : {total_ep/total_pat:.1f}")

ep_len = episodes_out["episode_length_days"]
print(f"\nEpisode length:")
print(f"  Single-day episodes     : {(ep_len == 0).sum()} ({(ep_len == 0).mean()*100:.1f}%)")
print(f"  Multi-day episodes      : {(ep_len > 0).sum()} ({(ep_len > 0).mean()*100:.1f}%)")
print(f"  Median length (days)    : {ep_len.median():.0f}")

print(f"\n--- What happens after each episode ---")
type_counts = episodes_out["next_visit_type"].value_counts()
for t, n in type_counts.items():
    print(f"  {t:<35}: {n:>4}  ({n/total_ep*100:.1f}%)")

print(f"\n--- Return window (next visit of any type) ---")
window_order = ["Within 7 days", "Within 30 days", "Within 90 days",
                "After 90 days", "No follow-up"]
for w in window_order:
    n = (episodes_out["return_window"] == w).sum()
    print(f"  {w:<22}: {n:>4}  ({n/total_ep*100:.1f}%)")

relapse_30d = (
    (episodes_out["next_visit_type"] == "Return ED visit (relapse)") &
    (episodes_out["days_to_next_visit"] <= 30)
).sum()
outpatient_30d = (
    (episodes_out["next_visit_type"] == "Alcohol-related outpatient visit") &
    (episodes_out["days_to_next_visit"] <= 30)
).sum()

print(f"\n--- Key stats ---")
print(f"  ED relapse within 30 days         : {relapse_30d} ({relapse_30d/total_ep*100:.1f}%)")
print(f"  Outpatient follow-up within 30 days: {outpatient_30d} ({outpatient_30d/total_ep*100:.1f}%)")
fu = episodes_out["got_outpatient_followup"]
print(f"  Got outpatient follow-up (TRUE)   : {(fu == True).sum()}")
print(f"  Relapsed without outpatient (FALSE): {(fu == False).sum()}")
print(f"  No follow-up at all (N/A)         : {(fu == 'N/A').sum()}")

print(f"\n--- Revolving door patients (3+ episodes) ---")
revolving = episodes_out[episodes_out["revolving_door"]]["patient_id"].nunique()
print(f"  {revolving} patients ({revolving/total_pat*100:.1f}%) had 3+ separate episodes")
ep_dist = episodes_out.groupby("patient_id")["episode_id"].count().value_counts().sort_index()
for count, n_patients in ep_dist.items():
    print(f"  {count} episode(s): {n_patients} patients")


# ── Step 7: Save ───────────────────────────────────────────────────────────────
episodes_out.to_csv(DATA_DIR / "aud_episodes.csv", index=False)
print(f"\nSaved to data/aud_episodes.csv")
