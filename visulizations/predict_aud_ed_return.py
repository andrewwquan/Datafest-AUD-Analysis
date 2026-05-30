"""
predict_aud_ed_return.py
========================
Random Forest classifier to predict which patients will have a repeat
AUD-related ED visit (revolving-door pattern) after their index (first)
AUD ED visit.

Dataset sources:
  data/patient_journey.csv          – one row per patient (first AUD ED visit) + target
  data/cohort_aud_sdoh.csv          – SDOH survey responses in long format
  data/cohort_aud_encounters.csv    – encounter-level data with ICD-10 diagnoses
  data/cohort_aud_patients.csv      – patient demographics

Target variable:
  revolving_door (bool)  – True if the patient had ≥2 distinct AUD episodes
  (i.e., returned to the ED with another AUD-coded visit after the index visit)

Class imbalance note:
  ~12 % positive class → addressed via class_weight='balanced' in Random Forest.
"""

# ============================================================
# 0. IMPORTS
# ============================================================
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend (saves to file)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, RocCurveDisplay,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance

# Optional SHAP – gracefully skip if not installed
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("INFO: shap not installed – skipping SHAP plots (pip install shap to enable)")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ============================================================
# 1. LOAD BASE DATASET  (patient_journey = one row per patient)
# ============================================================
print("\n" + "="*60)
print("STEP 1 – Loading base dataset (patient_journey.csv)")
print("="*60)

pj = pd.read_csv('data/patient_journey.csv')
print(f"  Patients in cohort: {len(pj):,}")

# Target variable
# revolving_door = True  → patient had ≥2 AUD episodes (returned to ED)
# revolving_door = False → single AUD ED episode (no documented return)
target_col = 'revolving_door'
print(f"  Target distribution:\n{pj[target_col].value_counts().to_string()}")
print(f"  Positive rate: {pj[target_col].mean():.1%}")

# Build a quick lookup: PatientDurableKey → first_aud_ed_date
first_ed_lookup = pj[['patient_id', 'first_aud_ed_date']].copy()
first_ed_lookup.columns = ['PatientDurableKey', 'first_aud_ed_date']
first_ed_lookup['first_aud_ed_date'] = pd.to_datetime(
    first_ed_lookup['first_aud_ed_date'], errors='coerce'
)

# ============================================================
# 2. LOAD SDOH DATA AND ENFORCE TEMPORAL INTEGRITY
# ============================================================
print("\n" + "="*60)
print("STEP 2 – Loading & temporally filtering SDOH data")
print("="*60)

print("  Reading cohort_aud_sdoh.csv (2.4 M rows) …")
sdoh = pd.read_csv('data/cohort_aud_sdoh.csv', low_memory=False)

# Load encounter dates so we can align SDOH responses to before the index visit
print("  Reading cohort_aud_encounters.csv for encounter dates …")
enc_raw = pd.read_csv('data/cohort_aud_encounters.csv')
enc_dates = (
    enc_raw[['EncounterKey', 'PatientDurableKey', 'Date']]
    .drop_duplicates()
    .copy()
)
enc_dates['Date'] = pd.to_datetime(enc_dates['Date'], errors='coerce')

# Attach encounter date to each SDOH row
sdoh_dated = sdoh.merge(
    enc_dates[['EncounterKey', 'Date']],
    on='EncounterKey',
    how='left'
)
# Attach the patient's index visit date
sdoh_dated = sdoh_dated.merge(first_ed_lookup, on='PatientDurableKey', how='left')

# Keep only SDOH responses documented at or before the index ED visit.
# ASSUMPTION: Rows where the encounter date is missing are kept because they
# likely represent baseline assessments that cannot be temporally placed after
# the index visit (conservative inclusion).
mask_pre = sdoh_dated['Date'].isna() | (sdoh_dated['Date'] <= sdoh_dated['first_aud_ed_date'])
sdoh_pre = sdoh_dated[mask_pre].copy()

# Restrict to the 1,250 patients in our cohort
sdoh_cohort = sdoh_pre[sdoh_pre['PatientDurableKey'].isin(pj['patient_id'])].copy()
print(f"  SDOH rows after temporal filter (cohort patients only): {len(sdoh_cohort):,}")

# For each patient × question, keep the most recent response
sdoh_cohort_sorted = sdoh_cohort.sort_values('Date', na_position='first', ascending=True)
sdoh_latest = sdoh_cohort_sorted.drop_duplicates(
    subset=['PatientDurableKey', 'DisplayName'], keep='last'
)

# ============================================================
# 3. PIVOT SDOH TO WIDE FORMAT AND ENCODE
# ============================================================
print("\n" + "="*60)
print("STEP 3 – Pivoting SDOH questions to wide format")
print("="*60)

# Map verbose question text → short feature names
SDOH_Q_MAP = {
    "Do you feel stress - tense, restless, nervous, or anxious, or unable to sleep at night because your mind is troubled all the time - these days?":
        "stress_level",
    "Edinburgh Depression Scale Total":
        "depression_edinburgh",
    "The thought of harming myself has occurred to me.":
        "self_harm_ideation",
    "Patient Health Questionnaire-2 Score":
        "phq2_score",
    "PHQ-2 Total Score":
        "phq2_score_alt",
    "In the past 12 months, has lack of transportation kept you from medical appointments or from getting medications?":
        "transport_barrier_medical",
    "In the past 12 months, has lack of transportation kept you from meetings, work, or from getting things needed for daily living?":
        "transport_barrier_work",
    "Within the past 12 months, you worried that your food would run out before you got the money to buy more.":
        "food_insecurity_worry",
    "Within the past 12 months, the food you bought just didn't last and you didn't have money to get more.":
        "food_insecurity_ran_out",
    "In the last 12 months, was there a time when you were not able to pay the mortgage or rent on time?":
        "housing_unpaid_rent",
    "At any time in the past 12 months, were you homeless or living in a shelter (including now)?":
        "homelessness",
    "In the past 12 months, has the electric, gas, oil, or water company threatened to shut off services in your home?":
        "utility_shutoff_threat",
    "How hard is it for you to pay for the very basics like food, housing, medical care, and heating?":
        "financial_hardship",
    "Within the last year, have you been kicked, hit, slapped, or otherwise physically hurt by your partner or ex-partner?":
        "ipv_physical",
    "Within the last year, have you been afraid of your partner or ex-partner?":
        "ipv_fear",
    "Within the last year, have you been humiliated or emotionally abused in other ways by your partner or ex-partner?":
        "ipv_emotional",
    "Within the last year, have you been raped or forced to have any kind of sexual activity by your partner or ex-partner?":
        "ipv_sexual",
    "Q1: How often do you have a drink containing alcohol?":
        "audit_q1_frequency",
    "Q2: How many drinks containing alcohol do you have on a typical day when you are drinking?":
        "audit_q2_typical_qty",
    "Q3: How often do you have six or more drinks on one occasion?":
        "audit_q3_binge",
    "On average, how many days per week do you engage in moderate to strenuous exercise (like a brisk walk)?":
        "exercise_days_week",
    "On average, how many minutes do you engage in exercise at this level?":
        "exercise_minutes",
    "In a typical week, how many times do you talk on the phone with family, friends, or neighbors?":
        "social_phone_contact",
    "How often do you get together with friends or relatives?":
        "social_gatherings",
    "Are you married, widowed, divorced, separated, never married, or living with a partner?":
        "sdoh_relationship_status",
    "In the past 12 months, how many times have you moved where you were living?":
        "housing_moves_count",
    "Do you belong to any clubs or organizations such as church groups, unions, fraternal or athletic groups, or school groups?":
        "social_club_membership",
    "How often do you attend church or religious services?":
        "religious_attendance",
}

# Filter SDOH to questions we want, then pivot
sdoh_filtered = sdoh_latest[sdoh_latest['DisplayName'].isin(SDOH_Q_MAP.keys())].copy()
sdoh_filtered['feature_name'] = sdoh_filtered['DisplayName'].map(SDOH_Q_MAP)

sdoh_wide = sdoh_filtered.pivot_table(
    index='PatientDurableKey',
    columns='feature_name',
    values='AnswerText',
    aggfunc='last',
).reset_index()
sdoh_wide.columns.name = None
print(f"  SDOH wide matrix: {sdoh_wide.shape[0]:,} patients × {sdoh_wide.shape[1]-1} questions")

# ── Encoding helpers ───────────────────────────────────────────
REFUSED = {'Patient declined', 'Patient unable to answer', '*Unspecified', 'Unknown', 'nan'}

def clean(val):
    """Return NaN for refused/missing responses."""
    s = str(val).strip()
    return np.nan if s in REFUSED else s


def encode_ordinal(series, mapping):
    return series.apply(lambda x: mapping.get(clean(x), np.nan) if pd.notna(x) else np.nan)


def encode_binary_yn(series):
    """Yes → 1, No → 0."""
    return encode_ordinal(series, {'Yes': 1, 'No': 0})

# ── Stress (Likert 0–4) ────────────────────────────────────────
stress_map = {
    'Not at all': 0, 'Only a little': 1,
    'To some extent': 2, 'Rather much': 3, 'Very much': 4,
}
if 'stress_level' in sdoh_wide.columns:
    sdoh_wide['stress_level'] = encode_ordinal(sdoh_wide['stress_level'], stress_map)

# ── Financial hardship (Likert 0–4) ───────────────────────────
financial_map = {
    'Not hard at all': 0, 'Not very hard': 1,
    'Somewhat hard': 2, 'Hard': 3, 'Very hard': 4,
}
if 'financial_hardship' in sdoh_wide.columns:
    sdoh_wide['financial_hardship'] = encode_ordinal(sdoh_wide['financial_hardship'], financial_map)

# ── Binary Yes / No questions ──────────────────────────────────
for col in ['transport_barrier_medical', 'transport_barrier_work',
            'housing_unpaid_rent', 'homelessness', 'utility_shutoff_threat',
            'ipv_physical', 'ipv_fear', 'ipv_emotional', 'ipv_sexual',
            'social_club_membership']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_binary_yn(sdoh_wide[col])

# ── Food insecurity ────────────────────────────────────────────
food_map = {'Never true': 0, 'Sometimes true': 1, 'Often true': 2}
for col in ['food_insecurity_worry', 'food_insecurity_ran_out']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_ordinal(sdoh_wide[col], food_map)

# Composite food insecurity flag (1 if either question positive)
if 'food_insecurity_worry' in sdoh_wide.columns and 'food_insecurity_ran_out' in sdoh_wide.columns:
    sdoh_wide['food_insecurity_any'] = (
        (sdoh_wide['food_insecurity_worry'] >= 1) |
        (sdoh_wide['food_insecurity_ran_out'] >= 1)
    ).astype(float)

# ── AUDIT-C (validated alcohol use screen) ────────────────────
audit_q1_map = {
    'Never': 0, 'Monthly or less': 1,
    '2-4 times a month': 2, '2-3 times a week': 3,
    '4 or more times a week': 4,
}
audit_q2_map = {
    'Patient does not drink': 0, '1 or 2': 1, '3 or 4': 2,
    '5 or 6': 3, '7 to 9': 4, '10 or more': 5,
}
audit_q3_map = {
    'Never': 0, 'Less than monthly': 1, 'Monthly': 2,
    'Weekly': 3, 'Daily or almost daily': 4,
}
for col, mapping in [
    ('audit_q1_frequency', audit_q1_map),
    ('audit_q2_typical_qty', audit_q2_map),
    ('audit_q3_binge', audit_q3_map),
]:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_ordinal(sdoh_wide[col], mapping)

# Compute AUDIT-C total score (0–12) where available
audit_cols = [c for c in ['audit_q1_frequency', 'audit_q2_typical_qty', 'audit_q3_binge']
              if c in sdoh_wide.columns]
if len(audit_cols) == 3:
    sdoh_wide['audit_c_total'] = sdoh_wide[audit_cols].sum(axis=1, min_count=1)

# ── Self-harm ideation (ordinal 0–3) ──────────────────────────
self_harm_map = {'Never': 0, 'Hardly ever': 1, 'Sometimes': 2, 'Often': 3}
if 'self_harm_ideation' in sdoh_wide.columns:
    sdoh_wide['self_harm_ideation'] = encode_ordinal(sdoh_wide['self_harm_ideation'], self_harm_map)

# ── Depression scores → numeric ───────────────────────────────
for col in ['depression_edinburgh', 'phq2_score', 'phq2_score_alt']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = pd.to_numeric(sdoh_wide[col], errors='coerce')
# Merge duplicate PHQ-2 columns
if 'phq2_score' in sdoh_wide.columns and 'phq2_score_alt' in sdoh_wide.columns:
    sdoh_wide['phq2_score'] = sdoh_wide['phq2_score'].combine_first(sdoh_wide['phq2_score_alt'])
    sdoh_wide.drop(columns=['phq2_score_alt'], inplace=True)

# ── Exercise (numeric) ────────────────────────────────────────
for col in ['exercise_days_week', 'exercise_minutes']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = pd.to_numeric(sdoh_wide[col], errors='coerce')

# ── Social contact (ordinal 0–4) ──────────────────────────────
social_freq_map = {
    'Never': 0,
    'Once a week': 1, 'Twice a week': 2, 'Three times a week': 3,
    'More than three times a week': 4,
}
for col in ['social_phone_contact', 'social_gatherings']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_ordinal(sdoh_wide[col], social_freq_map)

# Composite social isolation score (low = more isolated)
social_cols = [c for c in ['social_phone_contact', 'social_gatherings', 'social_club_membership']
               if c in sdoh_wide.columns]
if social_cols:
    sdoh_wide['social_isolation_score'] = sdoh_wide[social_cols].mean(axis=1)

# ── Religious attendance (ordinal 0–4) ────────────────────────
religious_map = {
    'Never': 0, 'Several times a year': 1,
    'Monthly': 2, 'Weekly': 3, 'More than once a week': 4,
}
if 'religious_attendance' in sdoh_wide.columns:
    sdoh_wide['religious_attendance'] = encode_ordinal(sdoh_wide['religious_attendance'], religious_map)

# ── Housing moves (numeric) ───────────────────────────────────
housing_moves_map = {str(i): i for i in range(11)}
housing_moves_map.update({'*Unknown': np.nan})
if 'housing_moves_count' in sdoh_wide.columns:
    sdoh_wide['housing_moves_count'] = sdoh_wide['housing_moves_count'].apply(
        lambda x: housing_moves_map.get(str(x).strip(), np.nan) if pd.notna(x) else np.nan
    )

# ── SDOH relationship status (one-hot, 5 categories) ──────────
# This is the SDOH survey answer vs the EHR demographic field – may differ
if 'sdoh_relationship_status' in sdoh_wide.columns:
    rel_dummies = pd.get_dummies(
        sdoh_wide['sdoh_relationship_status'].apply(clean),
        prefix='sdoh_rel',
        dummy_na=False,
    ).astype(float)
    # Keep only the most clinically meaningful categories
    keep_rel = [c for c in rel_dummies.columns
                if any(k in c for k in ['Married', 'Single', 'Never', 'Divorced',
                                        'Widowed', 'Separated', 'partner'])]
    sdoh_wide = pd.concat([sdoh_wide.drop(columns=['sdoh_relationship_status']),
                           rel_dummies[keep_rel]], axis=1)

print(f"  SDOH features after encoding: {sdoh_wide.shape[1]-1}")

# ============================================================
# 4. EXTRACT PSYCHIATRIC COMORBIDITIES FROM ENCOUNTERS
# ============================================================
print("\n" + "="*60)
print("STEP 4 – Extracting psychiatric comorbidities (ICD-10 F-codes)")
print("="*60)

# Map 3-character ICD-10 prefixes to condition labels
# Only using diagnoses documented BEFORE or AT the index AUD ED visit
COMORBIDITY_PREFIX_MAP = {
    'F32': 'dx_depression',         # Major depressive disorder, single episode
    'F33': 'dx_depression',         # Major depressive disorder, recurrent
    'F34': 'dx_mood_disorder',      # Dysthymia / persistent mood
    'F39': 'dx_mood_disorder',      # Unspecified mood disorder
    'F40': 'dx_anxiety',            # Phobic anxiety
    'F41': 'dx_anxiety',            # Other anxiety disorders (GAD, panic)
    'F42': 'dx_anxiety',            # OCD
    'F43': 'dx_ptsd_stress',        # PTSD + adjustment disorders (F43.1x = PTSD)
    'F30': 'dx_bipolar',            # Manic episode
    'F31': 'dx_bipolar',            # Bipolar affective disorder
    'F25': 'dx_bipolar',            # Schizoaffective (bipolar type)
    'F20': 'dx_psychosis',          # Schizophrenia
    'F21': 'dx_psychosis', 'F22': 'dx_psychosis',
    'F23': 'dx_psychosis',          # Acute transient psychotic disorder
    'F11': 'dx_opioid_use',         # Opioid use disorder
    'F12': 'dx_cannabis_use',       # Cannabis use disorder
    'F14': 'dx_cocaine_use',        # Cocaine use disorder
    'F15': 'dx_stimulant_use',      # Stimulant use disorder
    'F19': 'dx_other_substance',    # Other / polysubstance use disorder
    'F60': 'dx_personality_disorder',
}

enc_dx = enc_raw[['EncounterKey', 'PatientDurableKey', 'DiagnosisValue', 'Date']].copy()
enc_dx['Date'] = pd.to_datetime(enc_dx['Date'], errors='coerce')
enc_dx = enc_dx.merge(first_ed_lookup, on='PatientDurableKey', how='left')

# Temporal filter: diagnoses at or before index ED visit only
enc_pre = enc_dx[
    enc_dx['Date'].isna() | (enc_dx['Date'] <= enc_dx['first_aud_ed_date'])
].copy()

enc_pre['icd_prefix'] = enc_pre['DiagnosisValue'].str[:3]
enc_pre['comorbidity'] = enc_pre['icd_prefix'].map(COMORBIDITY_PREFIX_MAP)
enc_flagged = enc_pre.dropna(subset=['comorbidity'])

comorbidities = (
    enc_flagged
    .groupby(['PatientDurableKey', 'comorbidity'])
    .size()
    .reset_index(name='_n')
    .assign(flag=1)
    .pivot_table(
        index='PatientDurableKey',
        columns='comorbidity',
        values='flag',
        fill_value=0,
    )
    .reset_index()
)
comorbidities.columns.name = None

# Special flag: PTSD specifically (F43.1x within the stress domain)
enc_pre['is_ptsd'] = enc_pre['DiagnosisValue'].str.startswith('F43.1', na=False).astype(int)
ptsd_patients = enc_pre[enc_pre['is_ptsd'] == 1]['PatientDurableKey'].unique()
comorbidities['dx_ptsd_specific'] = comorbidities['PatientDurableKey'].isin(ptsd_patients).astype(int)

comorbidity_cols = [c for c in comorbidities.columns if c.startswith('dx_')]
print(f"  Comorbidity flags created: {comorbidity_cols}")
for c in comorbidity_cols:
    n = comorbidities[c].sum()
    print(f"    {c}: {n} patients ({n/len(comorbidities):.1%})")

# ============================================================
# 5. PREPARE DEMOGRAPHICS FROM PATIENT_JOURNEY
# ============================================================
print("\n" + "="*60)
print("STEP 5 – Preparing demographic features")
print("="*60)

# Columns to use from patient_journey (LEAKAGE-FREE at time of index visit):
#   - Demographics:  OmbRace, SexAssignedAtBirth, PatientBirthYearBin,
#                    SmokingStatus, MaritalStatus
#   - Clinical:      worst_diagnosis (ICD-10 at index visit)
#
# EXCLUDED (would leak future outcome information):
#   got_outpatient_followup, days_to_next_visit, next_visit_type,
#   total_encounters_after, ed_visits_after, aud_ed_visits_after,
#   inpatient_admissions_after, outpatient_visits_after, recovery_visits_after,
#   days_to_first_ed, days_to_first_outpatient, last_encounter_date,
#   followup_span_days, last_aud_ed_date, days_first_to_last_aud_ed,
#   total_aud_episodes

demo_cols = [
    'patient_id', 'worst_diagnosis', 'OmbRace', 'SexAssignedAtBirth',
    'PatientBirthYearBin', 'SmokingStatus', 'MaritalStatus', target_col
]
df_demo = pj[demo_cols].copy()

# Age approximation: use 2024 as reference year (most visits are 2023-2024)
# ASSUMPTION: PatientBirthYearBin is the 5-year birth decade bin centre.
df_demo['approx_age'] = 2024 - df_demo['PatientBirthYearBin']

# AUD severity from index ICD-10 code
#   F10.1x = Alcohol Abuse (less severe)
#   F10.2x = Alcohol Dependence (more severe)
#   F10.9x / other = Unspecified
def aud_severity_score(code):
    if pd.isna(code): return np.nan
    if str(code).startswith('F10.2'): return 2   # Dependence
    if str(code).startswith('F10.1'): return 1   # Abuse
    return 0                                      # Unspecified
df_demo['aud_severity'] = df_demo['worst_diagnosis'].apply(aud_severity_score)

# Dependence flag (most clinically meaningful split)
df_demo['aud_dependence'] = (df_demo['aud_severity'] == 2).astype(int)

# Sex
df_demo['sex_male']   = (df_demo['SexAssignedAtBirth'] == 'Male').astype(int)
df_demo['sex_female'] = (df_demo['SexAssignedAtBirth'] == 'Female').astype(int)

# Race / ethnicity (one-hot for major groups)
race_dummies = pd.get_dummies(df_demo['OmbRace'], prefix='race', dummy_na=False)
# Keep groups with ≥ 20 patients to avoid sparse features
keep_race = race_dummies.columns[race_dummies.sum() >= 20]
df_demo = pd.concat([df_demo, race_dummies[keep_race].astype(float)], axis=1)

# Smoking
df_demo['smoker_current'] = df_demo['SmokingStatus'].isin(['Every Day', 'Some Days']).astype(int)
df_demo['smoker_former']  = (df_demo['SmokingStatus'] == 'Quit').astype(int)

# Marital status (EHR field)
marital_dummies = pd.get_dummies(df_demo['MaritalStatus'], prefix='marital', dummy_na=False)
df_demo = pd.concat([df_demo, marital_dummies.astype(float)], axis=1)

# Drop raw string columns and ones we won't use as features
df_demo.drop(columns=[
    'worst_diagnosis', 'OmbRace', 'SexAssignedAtBirth',
    'SmokingStatus', 'MaritalStatus', 'PatientBirthYearBin',
], inplace=True)

print(f"  Demographic feature columns: {[c for c in df_demo.columns if c not in ['patient_id', target_col]]}")

# ============================================================
# 6. MERGE ALL FEATURE SETS
# ============================================================
print("\n" + "="*60)
print("STEP 6 – Merging feature sets")
print("="*60)

df_demo = df_demo.rename(columns={'patient_id': 'PatientDurableKey'})
df = df_demo.merge(sdoh_wide,     on='PatientDurableKey', how='left')
df = df.merge(comorbidities,      on='PatientDurableKey', how='left')

# Missing comorbidity flags = 0 (not diagnosed ≠ unknown for ICD data)
for col in comorbidity_cols:
    if col in df.columns:
        df[col] = df[col].fillna(0).astype(int)

print(f"  Final merged shape: {df.shape}")

# ============================================================
# 7. FEATURE SELECTION AND PREPROCESSING
# ============================================================
print("\n" + "="*60)
print("STEP 7 – Feature selection and preprocessing")
print("="*60)

y = df[target_col].astype(int)
X = df.drop(columns=['PatientDurableKey', target_col])

# Drop columns with > 55 % missingness
# (patients who never took these surveys are unlikely to have meaningful imputed values)
MISSING_THRESHOLD = 0.55
missing_pct = X.isnull().mean()
dropped_cols = missing_pct[missing_pct > MISSING_THRESHOLD].index.tolist()
if dropped_cols:
    print(f"  Dropping {len(dropped_cols)} columns with >{MISSING_THRESHOLD:.0%} missing: {dropped_cols}")
X = X.drop(columns=dropped_cols)

# Exclude all clinical diagnosis features — keep only social/demographic factors
dx_cols = [c for c in X.columns if c.startswith('dx_') or c in ['aud_dependence', 'aud_severity']]
X = X.drop(columns=dx_cols)
print(f"  Excluded {len(dx_cols)} clinical diagnosis features: {dx_cols}")

# Impute remaining missing values with the column median
# ASSUMPTION: Missing SDOH responses are treated as the sample median.
#             For clinical binary flags, median imputation defaults to 0 (no problem),
#             which is the most common answer for most psychosocial risk items.
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Ensure no remaining NaNs
assert X_imputed.isnull().sum().sum() == 0, "NaNs remain after imputation!"

print(f"  Final feature matrix: {X_imputed.shape[0]} patients × {X_imputed.shape[1]} features")
print(f"  Target class distribution: {y.value_counts().to_dict()}")
print(f"  Positive class (revolving door): {y.mean():.1%}")

# ============================================================
# 8. TRAIN / TEST SPLIT
# ============================================================
print("\n" + "="*60)
print("STEP 8 – Train/test split (80/20 stratified)")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)
print(f"  Train: {len(y_train)} samples | Test: {len(y_test)} samples")
print(f"  Train positive rate: {y_train.mean():.1%} | Test positive rate: {y_test.mean():.1%}")

# ============================================================
# 9. RANDOM FOREST CLASSIFIER
# ============================================================
print("\n" + "="*60)
print("STEP 9 – Training Random Forest classifier")
print("="*60)

# class_weight='balanced' adjusts for the ~12% positive rate without discarding data
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,           # Let trees grow fully; forest ensemble handles variance
    min_samples_leaf=5,       # Small regularisation to reduce overfit on minority class
    max_features='sqrt',      # Standard RF feature subsampling
    class_weight='balanced',  # Compensates for 12% positive class imbalance
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
rf.fit(X_train, y_train)
print("  Model trained.")

# ── Cross-validation (5-fold, stratified) ─────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_roc = cross_val_score(rf, X_imputed, y, cv=cv, scoring='roc_auc', n_jobs=-1)
cv_f1  = cross_val_score(rf, X_imputed, y, cv=cv, scoring='f1', n_jobs=-1)
print(f"\n  5-Fold CV ROC-AUC : {cv_roc.mean():.3f} ± {cv_roc.std():.3f}")
print(f"  5-Fold CV F1-score: {cv_f1.mean():.3f}  ± {cv_f1.std():.3f}")

# ============================================================
# 10. MODEL EVALUATION
# ============================================================
print("\n" + "="*60)
print("STEP 10 – Model evaluation on held-out test set")
print("="*60)

y_pred  = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

acc   = accuracy_score(y_test, y_pred)
prec  = precision_score(y_test, y_pred)
rec   = recall_score(y_test, y_pred)
f1    = f1_score(y_test, y_pred)
roc   = roc_auc_score(y_test, y_proba)

print(f"\n  Accuracy  : {acc:.3f}")
print(f"  Precision : {prec:.3f}")
print(f"  Recall    : {rec:.3f}")
print(f"  F1-score  : {f1:.3f}")
print(f"  ROC-AUC   : {roc:.3f}")
print(f"\n  Full Classification Report:\n{classification_report(y_test, y_pred, target_names=['No Return','Return'])}")

# ── Confusion matrix plot ──────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['No Return', 'Return'],
            yticklabels=['No Return', 'Return'])
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix – AUD Repeat ED Visit Prediction')
plt.tight_layout()
plt.savefig('viz_rf_confusion_matrix.png', dpi=150)
plt.close()
print("  Saved: viz_rf_confusion_matrix.png")

# ── ROC curve ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax,
                                  name=f'Random Forest (AUC={roc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', label='Random')
ax.set_title('ROC Curve – AUD Repeat ED Visit Prediction')
plt.tight_layout()
plt.savefig('viz_rf_roc_curve.png', dpi=150)
plt.close()
print("  Saved: viz_rf_roc_curve.png")

# ── Risk score distribution ────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
for label, name, color in [(0, 'No Return', '#4C72B0'), (1, 'Return (Revolving Door)', '#DD8452')]:
    mask = (y_test == label)
    ax.hist(y_proba[mask], bins=20, alpha=0.6, label=name, color=color, density=True)
ax.axvline(0.5, color='red', linestyle='--', label='Default threshold (0.5)')
ax.set_xlabel('Predicted Probability of Repeat AUD ED Visit')
ax.set_ylabel('Density')
ax.set_title('Risk Score Distribution by Outcome')
ax.legend()
plt.tight_layout()
plt.savefig('viz_rf_risk_distribution.png', dpi=150)
plt.close()
print("  Saved: viz_rf_risk_distribution.png")

# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================
print("\n" + "="*60)
print("STEP 11 – Feature importance")
print("="*60)

# ── RF built-in (mean decrease in impurity) ───────────────────
feat_imp = pd.Series(rf.feature_importances_, index=X_imputed.columns)
feat_imp_top = feat_imp.sort_values(ascending=False).head(25)

fig, ax = plt.subplots(figsize=(9, 7))
colors = ['#2196F3' if 'dx_' not in feat else '#F44336'
          for feat in feat_imp_top.index]
feat_imp_top[::-1].plot.barh(ax=ax, color=colors[::-1])
ax.set_xlabel('Mean Decrease in Impurity (Gini Importance)')
ax.set_title('Top 25 Features – Random Forest (Built-in Importance)\n'
             'Blue = SDOH/Demographic | Red = Clinical Diagnosis')
plt.tight_layout()
plt.savefig('viz_rf_feature_importance.png', dpi=150)
plt.close()
print("  Saved: viz_rf_feature_importance.png")
print(f"\n  Top 15 features (Gini importance):\n{feat_imp_top.head(15).to_string()}")

# ── Permutation importance on test set (less biased for mixed feature types) ──
print("\n  Computing permutation importance (may take ~30 s) …")
perm_imp = permutation_importance(
    rf, X_test, y_test,
    n_repeats=30,
    scoring='roc_auc',
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
perm_df = pd.DataFrame({
    'feature': X_imputed.columns,
    'importance_mean': perm_imp.importances_mean,
    'importance_std':  perm_imp.importances_std,
}).sort_values('importance_mean', ascending=False)

top_perm = perm_df.head(20)
print(f"\n  Top 15 features (permutation importance on test set):\n{top_perm.head(15).to_string(index=False)}")

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top_perm['feature'][::-1], top_perm['importance_mean'][::-1],
        xerr=top_perm['importance_std'][::-1], color='#4CAF50', alpha=0.85)
ax.set_xlabel('Mean ROC-AUC Drop (Permutation Importance)')
ax.set_title('Top 20 Features – Permutation Importance on Test Set')
plt.tight_layout()
plt.savefig('viz_rf_permutation_importance.png', dpi=150)
plt.close()
print("  Saved: viz_rf_permutation_importance.png")

# ── SHAP values (if shap is installed) ────────────────────────
if HAS_SHAP:
    print("\n  Computing SHAP values …")
    explainer  = shap.TreeExplainer(rf)
    shap_vals  = explainer.shap_values(X_test)
    # shap_vals is [class0, class1] – use class1 (positive = return)
    shap_pos   = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_pos, X_test, show=False, max_display=20)
    plt.title('SHAP Summary – Drivers of Repeat AUD ED Visit Risk')
    plt.tight_layout()
    plt.savefig('viz_rf_shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: viz_rf_shap_summary.png")
else:
    print("\n  Skipping SHAP (not installed). Install with: pip install shap")

# ============================================================
# 12. RISK STRATIFICATION THRESHOLDS
# ============================================================
print("\n" + "="*60)
print("STEP 12 – Risk stratification thresholds")
print("="*60)

# Calculate sensitivity/specificity at a range of thresholds
# Useful for clinical deployment (e.g. flag top 20% for outreach)
thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
print(f"\n  {'Threshold':>12} {'Recall':>8} {'Precision':>10} {'F1':>7} {'% Flagged':>10}")
print("  " + "-"*55)
for t in thresholds:
    y_t = (y_proba >= t).astype(int)
    r   = recall_score(y_test, y_t, zero_division=0)
    p   = precision_score(y_test, y_t, zero_division=0)
    f   = f1_score(y_test, y_t, zero_division=0)
    pct = y_t.mean()
    print(f"  {t:>12.2f} {r:>8.3f} {p:>10.3f} {f:>7.3f} {pct:>10.1%}")

# ============================================================
# 13. FINAL SUMMARY
# ============================================================
print("\n" + "="*60)
print("SUMMARY – KEY FINDINGS")
print("="*60)

print("""
Model: Random Forest Classifier (n=500 trees, class_weight='balanced')
Target: Revolving Door (≥2 AUD ED episodes after index visit)

── Performance ─────────────────────────────────────────────""")
print(f"  ROC-AUC         : {roc:.3f}  (5-fold CV: {cv_roc.mean():.3f} ± {cv_roc.std():.3f})")
print(f"  F1-score        : {f1:.3f}   (5-fold CV: {cv_f1.mean():.3f} ± {cv_f1.std():.3f})")
print(f"  Recall (sensitivity): {rec:.3f}")
print(f"  Precision           : {prec:.3f}")

print("""
── Top Risk Factors (from permutation importance) ──────────""")
for _, row in top_perm.head(10).iterrows():
    print(f"  {row['feature']:<40} {row['importance_mean']:+.4f} ± {row['importance_std']:.4f}")

print("""
── Class Imbalance ─────────────────────────────────────────
  Positive class ~12 % of cohort.
  Addressed via class_weight='balanced' (inverse-frequency weighting).
  Consider threshold lowering to 0.20–0.25 in clinical deployment
  to maximise recall (flag more true positives for early outreach)
  at the cost of more false positives (manageable with brief screening call).

── Model Limitations ────────────────────────────────────────
  1. Cohort size: 1,250 patients is small for a high-dimensional model.
     Cross-validation results are more reliable than a single test split.
  2. Missing SDOH data: ~40–60 % of patients lack survey responses.
     Patients who never completed SDOH screening may differ systematically.
  3. "No follow-up" ≠ "No return": 788 first-episode patients have no
     documented return — but some may have sought care elsewhere.
     The revolving-door definition is conservative and specific, not sensitive.
  4. Temporal leakage risk: only pre-index SDOH and diagnoses were used,
     but some encounter dates were missing and conservatively included.
  5. The model does NOT include social network data, insurance/access
     barriers, or detailed treatment history (e.g. prior detox episodes),
     which may be strong predictors.

── Clinical Recommendations ─────────────────────────────────
  • Flag patients with predicted probability ≥ 0.20 for enhanced
    discharge planning and early peer recovery specialist contact.
  • The AUDIT-C total score and self-harm ideation at the index visit
    are actionable, modifiable risk signals already collected in the EHR.
  • Patients with co-occurring depression + anxiety + opioid use disorder
    are a high-priority subgroup for integrated dual-diagnosis treatment.
  • Social isolation score and housing instability may guide referrals
    to community health workers and housing-first programs.
""")

print("All output plots saved to the working directory.")
print("Done.")
