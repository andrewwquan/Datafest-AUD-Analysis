"""
models/04_rehab_social/logistic_regression_rehab_social.py
===========================================================
Model 4 of 4 — Predicting Rehab Attendance (Social Factors Only)
              *** Composite SDoH Risk Scores ***

Mirrors Model 3 (03_relapse_social) in structure and feature engineering,
but the TARGET is rehab attendance rather than revolving-door relapse.

TARGET: went_to_rehab = 1 if patient had ≥1 recovery-adjacent encounter
        (mental health, counseling, or SUD treatment) after their index AUD
        ED visit; 0 otherwise.  (recovery_adjacent_after > 0)

FEATURES (social / demographic only — NO ICD-10 diagnosis codes):
  • Demographics  : age (centered + quadratic), sex, race, marital, smoking
  • SDoH composites (all pre-index, same scoring as Model 3):
      audit_c_score            — AUDIT-C alcohol use severity (0–13)
      stress_level             — self-reported stress severity (0–4)
      mental_health_distress_score — depression + self-harm composite (0–1)
      food_insecurity_score    — food worry + ran-out severity (0–4)
      housing_instability_score — unpaid rent + homelessness + moves (0–4)
      utility_insecurity_score — utility shut-off severity (0–2)
      transport_barrier_score  — medical + daily-life barriers (0–2)
      financial_hardship_score — self-rated financial strain (0–4)
      ipv_score                — intimate partner violence exposure (0–4)
      social_isolation_score   — inverted social contact & connection (0–9)
  • Summary composites (output / interpretation only):
      basic_needs_insecurity_score
      social_risk_total

INTENTIONALLY EXCLUDED:
  • Psychiatric comorbidities (dx_*) — these are in Model 1
  • AUD severity / aud_dependence    — diagnosis-derived (Model 1)
  • Post-index utilization            — no-leakage rule

MODELS FIT:
  A. Demographic-only logistic regression (baseline)
  B. Demographic + SDoH composite scores logistic regression (main model)
  C. Random Forest with same features (AUC comparison)

COMPARE TO:
  Model 1 (01_rehab_prediction): full model with dx codes
  Model 3 (03_relapse_social):   same SDoH approach, different target

OUTPUTS (saved to this directory):
  results.csv
  results_sdoh_subgroup.csv
  viz_class_balance.png
  viz_forest_plot.png
  viz_all_predictors.png
  viz_model_comparison.png
  viz_confusion_matrix.png
  viz_domain_scores_heatmap.png
  viz_rf_importances.png
"""

from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, RocCurveDisplay, ConfusionMatrixDisplay,
    roc_curve,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

HERE        = Path(__file__).parent
DATA_DIR    = HERE.parent.parent / 'data'
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def out(f):
    return str(HERE / f)


# ===========================================================================
# HELPER FUNCTIONS  (identical to Model 3 — shared scoring logic)
# ===========================================================================

REFUSED = {'Patient declined', 'Patient unable to answer',
           '*Unspecified', 'Unknown', 'nan'}

def clean(val):
    s = str(val).strip()
    return np.nan if s in REFUSED else s

def encode_ordinal(series, mapping):
    return series.apply(
        lambda x: mapping.get(clean(x), np.nan) if pd.notna(x) else np.nan)

def encode_binary_yn(series):
    return encode_ordinal(series, {'Yes': 1, 'No': 0})

def encode_utility(series):
    """No=0, Threatened=1, Already shut off=2."""
    return encode_ordinal(series, {'No': 0, 'Yes': 1, 'Already shut off': 2})


def build_domain_scores(w):
    """
    Build composite SDoH domain scores (identical scoring to Model 3).
    Higher = more risk / burden. Missing = unknown, NOT zero risk.
    """
    # 1. AUDIT-C  (0–13): Q1 freq + Q2 qty + Q3 binge
    audit_cols = [c for c in ['audit_q1_frequency','audit_q2_typical_qty',
                               'audit_q3_binge'] if c in w.columns]
    w['audit_c_score'] = w[audit_cols].sum(axis=1, min_count=1) if len(audit_cols)==3 else np.nan

    # 2. Food insecurity  (0–4): worry(0-2) + ran_out(0-2)
    fi = [c for c in ['food_insecurity_worry','food_insecurity_ran_out'] if c in w.columns]
    w['food_insecurity_score'] = w[fi].sum(axis=1, min_count=1) if fi else np.nan

    # 3. Transport barrier  (0–2): medical + daily barriers
    tr = [c for c in ['transport_barrier_medical','transport_barrier_work'] if c in w.columns]
    w['transport_barrier_score'] = w[tr].sum(axis=1, min_count=1) if tr else np.nan

    # 4. Housing instability  (0–4): unpaid rent + homelessness + moves binned
    if 'housing_moves_count' in w.columns:
        w['housing_moves_binned'] = w['housing_moves_count'].apply(
            lambda x: 0 if x==0 else (1 if x==1 else (2 if pd.notna(x) else np.nan)))
    else:
        w['housing_moves_binned'] = np.nan
    hi = [c for c in ['housing_unpaid_rent','homelessness','housing_moves_binned']
          if c in w.columns]
    w['housing_instability_score'] = w[hi].sum(axis=1, min_count=1) if hi else np.nan

    # 5. Utility insecurity  (0–2): already encoded above

    # 6. Financial hardship  (0–4): already encoded ordinal

    # 7. IPV score  (0–4): physical + fear + emotional + sexual
    ipv = [c for c in ['ipv_physical','ipv_fear','ipv_emotional','ipv_sexual']
           if c in w.columns]
    w['ipv_score'] = w[ipv].sum(axis=1, min_count=1) if ipv else np.nan

    # 8. Social isolation  (0–9): inverted phone + gatherings + no club
    iso = []
    if 'social_phone_contact' in w.columns: iso.append(4 - w['social_phone_contact'])
    if 'social_gatherings'    in w.columns: iso.append(4 - w['social_gatherings'])
    if 'social_club_membership' in w.columns: iso.append(1 - w['social_club_membership'])
    w['social_isolation_score'] = pd.concat(iso, axis=1).sum(axis=1, min_count=1) if iso else np.nan

    # 9. Mental health distress  (0–1 composite): row-mean of normalised components
    mh = []
    if 'stress_level'         in w.columns: mh.append(w['stress_level'] / 4)
    if 'self_harm_ideation'   in w.columns: mh.append(w['self_harm_ideation'] / 3)
    if 'depression_edinburgh' in w.columns: mh.append(w['depression_edinburgh'] / 30)
    if 'phq2_score'           in w.columns: mh.append(w['phq2_score'] / 6)
    w['mental_health_distress_score'] = pd.concat(mh, axis=1).mean(axis=1) if mh else np.nan

    # 10. Basic needs insecurity  (sum of 4 normalised domains, 0–4)
    bn = []
    if 'food_insecurity_score'     in w.columns: bn.append(w['food_insecurity_score'] / 4)
    if 'financial_hardship_score'  in w.columns: bn.append(w['financial_hardship_score'] / 4)
    if 'housing_instability_score' in w.columns: bn.append(w['housing_instability_score'] / 4)
    if 'utility_insecurity_score'  in w.columns: bn.append(w['utility_insecurity_score'] / 2)
    w['basic_needs_insecurity_score'] = pd.concat(bn, axis=1).sum(axis=1, min_count=1) if bn else np.nan

    # 11. Social risk total  (sum of all normalised domains)
    sr = []
    for col, denom in [('audit_c_score',13),('mental_health_distress_score',1),
                       ('food_insecurity_score',4),('housing_instability_score',4),
                       ('utility_insecurity_score',2),('transport_barrier_score',2),
                       ('financial_hardship_score',4),('ipv_score',4),
                       ('social_isolation_score',9)]:
        if col in w.columns: sr.append(w[col] / denom)
    w['social_risk_total'] = pd.concat(sr, axis=1).sum(axis=1, min_count=1) if sr else np.nan

    return w


# ===========================================================================
# 1. BASE DATASET
# ===========================================================================
print("\n" + "="*60)
print("STEP 1 – Loading patient_journey.csv")
print("="*60)

pj = pd.read_csv(DATA_DIR / 'patient_journey.csv')
print(f"  Patients: {len(pj):,}")

# Target: ≥1 recovery-adjacent encounter after index ED visit
pj['went_to_rehab'] = (
    pd.to_numeric(pj['recovery_adjacent_after'], errors='coerce').fillna(0) > 0
).astype(int)
TARGET = 'went_to_rehab'
print(f"  Target counts:\n{pj[TARGET].value_counts().to_string()}")
print(f"  Positive rate (went to rehab): {pj[TARGET].mean():.1%}")

first_ed = (pj[['patient_id','first_aud_ed_date']]
            .rename(columns={'patient_id':'PatientDurableKey'}))
first_ed['first_aud_ed_date'] = pd.to_datetime(first_ed['first_aud_ed_date'], errors='coerce')


# ===========================================================================
# 2. SDOH – LOAD & TEMPORAL FILTER (NO LEAKAGE)
# ===========================================================================
print("\n" + "="*60)
print("STEP 2 – SDOH: load and filter to pre-index responses only")
print("="*60)

sdoh    = pd.read_csv(DATA_DIR / 'cohort_aud_sdoh.csv', low_memory=False)
enc_raw = pd.read_csv(DATA_DIR / 'cohort_aud_encounters.csv')
enc_dates = (enc_raw[['EncounterKey','PatientDurableKey','Date']]
             .drop_duplicates()
             .assign(Date=lambda d: pd.to_datetime(d['Date'], errors='coerce')))

sdoh_dated = (sdoh
              .merge(enc_dates[['EncounterKey','Date']], on='EncounterKey', how='left')
              .merge(first_ed, on='PatientDurableKey', how='left'))

mask_pre  = sdoh_dated['Date'].isna() | (sdoh_dated['Date'] <= sdoh_dated['first_aud_ed_date'])
sdoh_pre  = sdoh_dated[mask_pre & sdoh_dated['PatientDurableKey'].isin(pj['patient_id'])]
sdoh_latest = (sdoh_pre.sort_values('Date', na_position='first')
               .drop_duplicates(subset=['PatientDurableKey','DisplayName'], keep='last'))
print(f"  Pre-index SDOH rows: {len(sdoh_latest):,}")


# ===========================================================================
# 3. SDOH – PIVOT & ENCODE RAW RESPONSES
# ===========================================================================
print("\n" + "="*60)
print("STEP 3 – SDOH: pivot to wide format, apply ordinal encodings")
print("="*60)

SDOH_Q_MAP = {
    "Do you feel stress - tense, restless, nervous, or anxious, or unable to sleep at night because your mind is troubled all the time - these days?":
        "stress_level",
    "Edinburgh Depression Scale Total":          "depression_edinburgh",
    "The thought of harming myself has occurred to me.": "self_harm_ideation",
    "Patient Health Questionnaire-2 Score":       "phq2_score",
    "PHQ-2 Total Score":                          "phq2_score_alt",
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
    "In the past 12 months has the electric, gas, oil, or water company threatened to shut off services in your home?":
        "utility_shutoff_raw",
    "How hard is it for you to pay for the very basics like food, housing, medical care, and heating?":
        "financial_hardship_score",
    "Within the last year, have you been kicked, hit, slapped, or otherwise physically hurt by your partner or ex-partner?":
        "ipv_physical",
    "Within the last year, have you been afraid of your partner or ex-partner?":         "ipv_fear",
    "Within the last year, have you been humiliated or emotionally abused in other ways by your partner or ex-partner?":
        "ipv_emotional",
    "Within the last year, have you been raped or forced to have any kind of sexual activity by your partner or ex-partner?":
        "ipv_sexual",
    "Q1: How often do you have a drink containing alcohol?":     "audit_q1_frequency",
    "Q2: How many drinks containing alcohol do you have on a typical day when you are drinking?":
        "audit_q2_typical_qty",
    "Q3: How often do you have six or more drinks on one occasion?": "audit_q3_binge",
    "On average, how many days per week do you engage in moderate to strenuous exercise (like a brisk walk)?":
        "exercise_days_week",
    "In a typical week, how many times do you talk on the phone with family, friends, or neighbors?":
        "social_phone_contact",
    "How often do you get together with friends or relatives?":  "social_gatherings",
    "In the past 12 months, how many times have you moved where you were living?":
        "housing_moves_count",
    "Do you belong to any clubs or organizations such as church groups, unions, fraternal or athletic groups, or school groups?":
        "social_club_membership",
}

sdoh_f = sdoh_latest[sdoh_latest['DisplayName'].isin(SDOH_Q_MAP)].copy()
sdoh_f['feature_name'] = sdoh_f['DisplayName'].map(SDOH_Q_MAP)
sdoh_wide = (sdoh_f.pivot_table(index='PatientDurableKey', columns='feature_name',
                                 values='AnswerText', aggfunc='last')
             .reset_index())
sdoh_wide.columns.name = None

# Ordinal encodings
STRESS_MAP    = {'Not at all':0,'Only a little':1,'To some extent':2,'Rather much':3,'Very much':4}
FINANCIAL_MAP = {'Not hard at all':0,'Not very hard':1,'Somewhat hard':2,'Hard':3,'Very hard':4}
FOOD_MAP      = {'Never true':0,'Sometimes true':1,'Often true':2}
SOCIAL_FREQ   = {'Never':0,'Once a week':1,'Twice a week':2,
                 'Three times a week':3,'More than three times a week':4}
SELF_HARM_MAP = {'Never':0,'Hardly ever':1,'Sometimes':2,'Often':3}
AUDIT_Q1_MAP  = {'Never':0,'Monthly or less':1,'2-4 times a month':2,
                 '2-3 times a week':3,'4 or more times a week':4}
AUDIT_Q2_MAP  = {'Patient does not drink':0,'1 or 2':1,'3 or 4':2,
                 '5 or 6':3,'7 to 9':4,'10 or more':5}
AUDIT_Q3_MAP  = {'Never':0,'Less than monthly':1,'Monthly':2,
                 'Weekly':3,'Daily or almost daily':4}

for col, m in [('stress_level',STRESS_MAP),('financial_hardship_score',FINANCIAL_MAP),
               ('food_insecurity_worry',FOOD_MAP),('food_insecurity_ran_out',FOOD_MAP),
               ('social_phone_contact',SOCIAL_FREQ),('social_gatherings',SOCIAL_FREQ),
               ('self_harm_ideation',SELF_HARM_MAP),('audit_q1_frequency',AUDIT_Q1_MAP),
               ('audit_q2_typical_qty',AUDIT_Q2_MAP),('audit_q3_binge',AUDIT_Q3_MAP)]:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_ordinal(sdoh_wide[col], m)

for col in ['transport_barrier_medical','transport_barrier_work','housing_unpaid_rent',
            'homelessness','ipv_physical','ipv_fear','ipv_emotional','ipv_sexual',
            'social_club_membership']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_binary_yn(sdoh_wide[col])

if 'utility_shutoff_raw' in sdoh_wide.columns:
    sdoh_wide['utility_insecurity_score'] = encode_utility(sdoh_wide['utility_shutoff_raw'])
    sdoh_wide.drop(columns=['utility_shutoff_raw'], inplace=True)

for col in ['depression_edinburgh','phq2_score','phq2_score_alt','exercise_days_week']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = pd.to_numeric(sdoh_wide[col], errors='coerce')

if 'phq2_score' in sdoh_wide.columns and 'phq2_score_alt' in sdoh_wide.columns:
    sdoh_wide['phq2_score'] = sdoh_wide['phq2_score'].combine_first(sdoh_wide['phq2_score_alt'])
    sdoh_wide.drop(columns=['phq2_score_alt'], inplace=True)

if 'housing_moves_count' in sdoh_wide.columns:
    sdoh_wide['housing_moves_count'] = pd.to_numeric(
        sdoh_wide['housing_moves_count'].apply(
            lambda x: np.nan if str(x).strip() in ('*Unknown','nan') else str(x).strip()
        ), errors='coerce').clip(upper=10)


# ===========================================================================
# 4. BUILD COMPOSITE SOCIAL RISK DOMAIN SCORES
# ===========================================================================
print("\n" + "="*60)
print("STEP 4 – Building composite social risk domain scores")
print("="*60)

sdoh_wide = build_domain_scores(sdoh_wide)

DOMAIN_COLS = [
    'audit_c_score','stress_level','mental_health_distress_score',
    'food_insecurity_score','housing_instability_score','utility_insecurity_score',
    'transport_barrier_score','financial_hardship_score','ipv_score',
    'social_isolation_score','basic_needs_insecurity_score','social_risk_total',
]
present = [c for c in DOMAIN_COLS if c in sdoh_wide.columns]
print("  Domain score missingness (within screened patients):")
for c in present:
    print(f"    {c:40s} {sdoh_wide[c].isnull().mean():.1%}")


# ===========================================================================
# 5. DEMOGRAPHICS
# ===========================================================================
print("\n" + "="*60)
print("STEP 5 – Demographics (NO clinical dx codes)")
print("="*60)

df = pj[['patient_id','OmbRace','SexAssignedAtBirth',
          'PatientBirthYearBin','SmokingStatus','MaritalStatus',TARGET]].copy()

df['approx_age']      = 2024 - df['PatientBirthYearBin']
age_mean              = df['approx_age'].mean()
df['age_centered']    = df['approx_age'] - age_mean
df['age_centered_sq'] = df['age_centered'] ** 2
df.drop(columns=['PatientBirthYearBin'], inplace=True)

df['sex_male']   = (df['SexAssignedAtBirth'] == 'Male').astype(int)
df['sex_female'] = (df['SexAssignedAtBirth'] == 'Female').astype(int)

race_d = pd.get_dummies(df['OmbRace'], prefix='race', dummy_na=False)
df = pd.concat([df, race_d[race_d.columns[race_d.sum() >= 20]].astype(float)], axis=1)

df['smoker_current'] = df['SmokingStatus'].isin(['Every Day','Some Days']).astype(int)
df['smoker_former']  = (df['SmokingStatus'] == 'Quit').astype(int)

marital_d = pd.get_dummies(df['MaritalStatus'], prefix='marital', dummy_na=False)
df = pd.concat([df, marital_d.astype(float)], axis=1)
df.drop(columns=['OmbRace','SexAssignedAtBirth','SmokingStatus','MaritalStatus'], inplace=True)


# ===========================================================================
# 6. MERGE + has_sdoh_screening FLAG
# ===========================================================================
print("\n" + "="*60)
print("STEP 6 – Merge demographics and SDoH composites")
print("="*60)

SUPER_COMPOSITES = ['basic_needs_insecurity_score','social_risk_total']
SDOH_KEEP = DOMAIN_COLS + ['stress_level']   # stress_level also in DOMAIN_COLS, dedup below
sdoh_model = sdoh_wide[['PatientDurableKey'] +
                        [c for c in SDOH_KEEP if c in sdoh_wide.columns]].copy()
sdoh_model = sdoh_model.loc[:, ~sdoh_model.columns.duplicated()]

df = (df.rename(columns={'patient_id':'PatientDurableKey'})
        .merge(sdoh_model, on='PatientDurableKey', how='left'))

sdoh_pts = set(sdoh_model['PatientDurableKey'].dropna())
df['has_sdoh_screening'] = df['PatientDurableKey'].isin(sdoh_pts).astype(int)

print(f"  Patients with SDoH screening : {df['has_sdoh_screening'].sum()} "
      f"({df['has_sdoh_screening'].mean():.1%})")
print(f"  Rehab rate — with SDoH       : "
      f"{df[df['has_sdoh_screening']==1][TARGET].mean():.1%}")
print(f"  Rehab rate — without SDoH    : "
      f"{df[df['has_sdoh_screening']==0][TARGET].mean():.1%}")
print(f"  Shape after merge: {df.shape}")


# ===========================================================================
# 7. FEATURE SELECTION & IMPUTATION
# ===========================================================================
print("\n" + "="*60)
print("STEP 7 – Feature selection and imputation")
print("="*60)

y = df[TARGET].astype(int)
X = df.drop(columns=['PatientDurableKey',TARGET])

MISS_THRESH = 0.80
miss = X.isnull().mean()
drop_cols = miss[miss > MISS_THRESH].index.tolist()
print(f"  Dropped {len(drop_cols)} cols with >{MISS_THRESH:.0%} missing: {drop_cols}")
X = X.drop(columns=drop_cols)

sdoh_retained = [c for c in X.columns
                 if not c.startswith(('approx','age_','sex','race','marital','smoker'))]
print(f"  SDoH features retained: {sdoh_retained}")

print("\n  Missingness in retained SDoH columns:")
for c in sdoh_retained:
    r = X[c].isnull().mean()
    if r > 0:
        print(f"    {c:42s} {r:.1%}")

imputer = SimpleImputer(strategy='median')
X_imp   = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
print(f"\n  Final feature matrix: {X_imp.shape[0]} × {X_imp.shape[1]}")


# ===========================================================================
# 8. TRAIN / TEST SPLIT
# ===========================================================================
print("\n" + "="*60)
print("STEP 8 – Train/test split (80/20, stratified)")
print("="*60)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_imp, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print(f"  Train: {len(y_tr):,}  Test: {len(y_te):,}  "
      f"Pos rate train: {y_tr.mean():.1%}  test: {y_te.mean():.1%}")


# ===========================================================================
# 9. FEATURE SUBSETS
# ===========================================================================
DEMO_COLS   = [c for c in X_imp.columns
               if c.startswith(('approx_','age_','sex_','race_','marital_','smoker_'))]
LR_FEAT_COLS = [c for c in X_imp.columns if c not in SUPER_COMPOSITES]

print(f"\n  Model A (demo only):      {len(DEMO_COLS)} features")
print(f"  Model B (demo + SDoH LR): {len(LR_FEAT_COLS)} features")
print(f"  Model C (RF, all):        {X_imp.shape[1]} features")


# ===========================================================================
# 10. SCALE
# ===========================================================================
scaler_A = StandardScaler()
X_tr_A   = pd.DataFrame(scaler_A.fit_transform(X_tr[DEMO_COLS]),   columns=DEMO_COLS)
X_te_A   = pd.DataFrame(scaler_A.transform(X_te[DEMO_COLS]),       columns=DEMO_COLS)
X_all_A  = pd.DataFrame(scaler_A.transform(X_imp[DEMO_COLS]),      columns=DEMO_COLS)

scaler_B = StandardScaler()
X_tr_B   = pd.DataFrame(scaler_B.fit_transform(X_tr[LR_FEAT_COLS]),columns=LR_FEAT_COLS)
X_te_B   = pd.DataFrame(scaler_B.transform(X_te[LR_FEAT_COLS]),    columns=LR_FEAT_COLS)
X_all_B  = pd.DataFrame(scaler_B.transform(X_imp[LR_FEAT_COLS]),   columns=LR_FEAT_COLS)


# ===========================================================================
# 11. MODEL A — DEMOGRAPHIC-ONLY (BASELINE)
# ===========================================================================
print("\n" + "="*60)
print("STEP 11 – Model A: Demographic-Only Logistic Regression (baseline)")
print("="*60)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

lr_A = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                           solver='lbfgs', max_iter=2000, random_state=RANDOM_STATE)
lr_A.fit(X_tr_A, y_tr)
y_pred_A  = lr_A.predict(X_te_A)
y_proba_A = lr_A.predict_proba(X_te_A)[:,1]
roc_A     = roc_auc_score(y_te, y_proba_A)
cv_roc_A  = cross_val_score(lr_A, X_all_A, y, cv=cv, scoring='roc_auc')

print(f"  Accuracy : {accuracy_score(y_te, y_pred_A):.3f}")
print(f"  Precision: {precision_score(y_te, y_pred_A, zero_division=0):.3f}")
print(f"  Recall   : {recall_score(y_te, y_pred_A):.3f}")
print(f"  F1       : {f1_score(y_te, y_pred_A):.3f}")
print(f"  ROC-AUC  : {roc_A:.3f}")
print(f"  5-Fold CV ROC-AUC: {cv_roc_A.mean():.3f} ± {cv_roc_A.std():.3f}")


# ===========================================================================
# 12. MODEL B — DEMOGRAPHIC + SDOH COMPOSITES (MAIN)
# ===========================================================================
print("\n" + "="*60)
print("STEP 12 – Model B: Demographic + SDoH Composite Logistic Regression")
print("="*60)

lr_B = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                           solver='lbfgs', max_iter=2000, random_state=RANDOM_STATE)
lr_B.fit(X_tr_B, y_tr)
y_pred_B  = lr_B.predict(X_te_B)
y_proba_B = lr_B.predict_proba(X_te_B)[:,1]
roc_B     = roc_auc_score(y_te, y_proba_B)
cv_roc_B  = cross_val_score(lr_B, X_all_B, y, cv=cv, scoring='roc_auc')
cv_f1_B   = cross_val_score(lr_B, X_all_B, y, cv=cv, scoring='f1')

print(f"  Accuracy : {accuracy_score(y_te, y_pred_B):.3f}")
print(f"  Precision: {precision_score(y_te, y_pred_B, zero_division=0):.3f}")
print(f"  Recall   : {recall_score(y_te, y_pred_B):.3f}")
print(f"  F1       : {f1_score(y_te, y_pred_B):.3f}")
print(f"  ROC-AUC  : {roc_B:.3f}")
print(f"\n{classification_report(y_te, y_pred_B, target_names=['No Rehab','Attended Rehab'])}")
print(f"  5-Fold CV ROC-AUC : {cv_roc_B.mean():.3f} ± {cv_roc_B.std():.3f}")
print(f"  5-Fold CV F1      : {cv_f1_B.mean():.3f} ± {cv_f1_B.std():.3f}")
print(f"\n  Delta ROC-AUC (B vs A): {roc_B - roc_A:+.3f}")


# ===========================================================================
# 13. MODEL C — RANDOM FOREST
# ===========================================================================
print("\n" + "="*60)
print("STEP 13 – Model C: Random Forest (demo + SDoH composites)")
print("="*60)

rf = RandomForestClassifier(n_estimators=300, max_depth=6, class_weight='balanced',
                             min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_tr[LR_FEAT_COLS], y_tr)
y_proba_C = rf.predict_proba(X_te[LR_FEAT_COLS])[:,1]
y_pred_C  = rf.predict(X_te[LR_FEAT_COLS])
roc_C     = roc_auc_score(y_te, y_proba_C)
cv_roc_C  = cross_val_score(rf, X_imp[LR_FEAT_COLS], y, cv=cv, scoring='roc_auc')

print(f"  Accuracy : {accuracy_score(y_te, y_pred_C):.3f}")
print(f"  Precision: {precision_score(y_te, y_pred_C, zero_division=0):.3f}")
print(f"  Recall   : {recall_score(y_te, y_pred_C):.3f}")
print(f"  F1       : {f1_score(y_te, y_pred_C):.3f}")
print(f"  ROC-AUC  : {roc_C:.3f}")
print(f"  5-Fold CV ROC-AUC: {cv_roc_C.mean():.3f} ± {cv_roc_C.std():.3f}")


# ===========================================================================
# 14. STATSMODELS — ODDS RATIOS + P-VALUES (Model B)
# ===========================================================================
print("\n" + "="*60)
print("STEP 14 – Statistical inference: Odds Ratios + p-values (Model B)")
print("="*60)

drop_ref = []
if 'sex_female' in X_all_B.columns:
    drop_ref.append('sex_female')
race_all = sorted(c for c in X_all_B.columns if c.startswith('race_'))
if len(race_all) > 1:
    drop_ref.append(race_all[0])
marital_all = sorted(c for c in X_all_B.columns if c.startswith('marital_'))
if len(marital_all) > 1:
    drop_ref.append(marital_all[0])

X_sm_data = X_all_B.drop(columns=drop_ref, errors='ignore')
sparse    = [c for c in X_sm_data.columns
             if set(X_imp[c].dropna().unique()).issubset({0,1,0.0,1.0}) and
             (X_imp[c].sum() < 10 or (len(X_imp) - X_imp[c].sum()) < 10)]
X_sm_data = X_sm_data.drop(columns=sparse, errors='ignore')
print(f"  Dropped refs   : {drop_ref}")
print(f"  Dropped sparse : {sparse}")
print(f"  Features in Logit: {X_sm_data.shape[1]}")

X_sm   = sm.add_constant(X_sm_data, has_constant='add')
start  = np.array([lr_B.intercept_[0]] + [
    lr_B.coef_[0][list(X_tr_B.columns).index(c)] if c in X_tr_B.columns else 0.0
    for c in X_sm_data.columns])

res = sm.Logit(y.values, X_sm.values).fit(
    start_params=start, method='bfgs', maxiter=500, disp=False)

coef  = res.params[1:]
pvals = res.pvalues[1:]
ci    = res.conf_int()[1:]

results = pd.DataFrame({
    'feature':     X_sm_data.columns,
    'coef':        coef,
    'odds_ratio':  np.exp(coef),
    'ci_lower_95': np.exp(ci[:,0]),
    'ci_upper_95': np.exp(ci[:,1]),
    'p_value':     pvals,
    'significant': pvals < 0.05,
    'domain': [
        'alcohol'       if 'audit'   in c else
        'mental_health' if any(k in c for k in ['stress','mental','harm','phq','edinburgh']) else
        'basic_needs'   if any(k in c for k in ['food','financial','housing','utility','transport']) else
        'violence'      if 'ipv'     in c else
        'social'        if any(k in c for k in ['social','exercise']) else
        'demographics'
        for c in X_sm_data.columns
    ],
}).sort_values('p_value')

print("\n  Top 20 predictors (Model B):")
print(results.head(20).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
sig = results[results['significant']]
print(f"\n  Significant (p<0.05): {len(sig)}")

results.to_csv(out('results.csv'), index=False)
print("  Saved: results.csv")


# ===========================================================================
# 15. VISUALISATIONS
# ===========================================================================
print("\n" + "="*60)
print("STEP 15 – Saving visualisations")
print("="*60)

DOMAIN_COLORS = {
    'alcohol':       '#e63946',
    'mental_health': '#6a4c93',
    'basic_needs':   '#f4a261',
    'violence':      '#c1121f',
    'social':        '#2a9d8f',
    'demographics':  '#457b9d',
}

# (a) Class balance
fig, ax = plt.subplots(figsize=(5, 4))
counts = y.value_counts().sort_index()
bars = ax.bar(['No Rehab','Attended Rehab'], counts.values,
              color=['#4878cf','#2ca02c'], edgecolor='white')
for bar, n in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'n={n:,}\n({n/len(y):.1%})',
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_ylabel('Patients')
ax.set_title('Target: Rehab Attendance After First AUD ED Visit')
ax.set_ylim(0, counts.max() * 1.25)
plt.tight_layout()
plt.savefig(out('viz_class_balance.png'), dpi=150)
plt.close()

# (b) Forest plot — top 20 by effect size, domain-coloured
plot_df = (results
           .dropna(subset=['p_value','coef','ci_lower_95','ci_upper_95'])
           .pipe(lambda d: d[d['p_value'] < 0.20])
           .assign(_abs=lambda d: d['coef'].abs())
           .sort_values('_abs', ascending=False).head(20)
           .drop(columns=['_abs']).sort_values('coef'))

if not plot_df.empty:
    fig, ax = plt.subplots(figsize=(10, max(5, len(plot_df)*0.55)))
    for i, (_, row) in enumerate(plot_df.iterrows()):
        c = DOMAIN_COLORS.get(row['domain'],'#888')
        a = 0.95 if row['significant'] else 0.45
        ax.barh(i, row['coef'], color=c, alpha=a)
    ax.errorbar(plot_df['coef'], range(len(plot_df)),
                xerr=[plot_df['coef'] - np.log(plot_df['ci_lower_95'].clip(1e-9)),
                      np.log(plot_df['ci_upper_95']) - plot_df['coef']],
                fmt='none', color='black', capsize=3, linewidth=1.2)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df['feature'], fontsize=8)
    ax.set_xlabel('Log Odds Ratio (95% CI)')
    ax.set_title('Model 4: Predictors of Rehab Attendance — SDoH Composite Scores\n'
                 '(solid = p<0.05, faded = p 0.05–0.20)')
    legend_handles = [Patch(color=v, label=k.replace('_',' ').title())
                      for k,v in DOMAIN_COLORS.items() if k in plot_df['domain'].values]
    legend_handles += [Patch(color='grey', alpha=0.45, label='p 0.05–0.20')]
    ax.legend(handles=legend_handles, fontsize=8, loc='lower right')
    plt.tight_layout()
    plt.savefig(out('viz_forest_plot.png'), dpi=150)
    plt.close()

# (c) All-predictors OR dot plot
all_valid = results.dropna(subset=['p_value','odds_ratio','ci_lower_95','ci_upper_95'])
if not all_valid.empty:
    ap = all_valid.sort_values('odds_ratio')
    fig, ax = plt.subplots(figsize=(10, max(5, len(ap)*0.5)))
    for i, (_, row) in enumerate(ap.iterrows()):
        c = DOMAIN_COLORS.get(row['domain'],'#888')
        a = 1.0 if row['p_value'] < 0.05 else 0.4
        ax.scatter(row['odds_ratio'], i, color=c, s=55, alpha=a, zorder=3)
        ax.errorbar(row['odds_ratio'], i,
                    xerr=[[row['odds_ratio']-row['ci_lower_95']],
                          [row['ci_upper_95']-row['odds_ratio']]],
                    fmt='none', color=c, capsize=3, linewidth=1.2, alpha=a*0.7)
    ax.axvline(1, color='black', linewidth=0.9, linestyle='--')
    ax.set_yticks(range(len(ap)))
    ax.set_yticklabels(ap['feature'], fontsize=8)
    ax.set_xlabel('Odds Ratio (95% CI)')
    ax.set_title('Model 4: All Predictors of Rehab Attendance\n'
                 'Odds Ratios with 95% CI  (solid = p<0.05; colour = domain)')
    ax.set_xscale('log')
    legend_handles = [Patch(color=v, label=k.replace('_',' ').title())
                      for k,v in DOMAIN_COLORS.items() if k in ap['domain'].values]
    ax.legend(handles=legend_handles, fontsize=8, loc='lower right')
    plt.tight_layout()
    plt.savefig(out('viz_all_predictors.png'), dpi=150)
    plt.close()

# (d) ROC comparison: A vs B vs C
fpr_A, tpr_A, _ = roc_curve(y_te, y_proba_A)
fpr_B, tpr_B, _ = roc_curve(y_te, y_proba_B)
fpr_C, tpr_C, _ = roc_curve(y_te, y_proba_C)
common_fpr  = np.linspace(0, 1, 200)
tpr_A_interp = np.interp(common_fpr, fpr_A, tpr_A)
tpr_B_interp = np.interp(common_fpr, fpr_B, tpr_B)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr_A, tpr_A, color='#457b9d', linewidth=2, linestyle=':',
        label=f'A: Demographics Only        (AUC={roc_A:.3f})')
ax.plot(fpr_B, tpr_B, color='#2ca02c', linewidth=2.5,
        label=f'B: Demo + SDoH Composites   (AUC={roc_B:.3f})')
ax.plot(fpr_C, tpr_C, color='#e87722', linewidth=2, linestyle='--',
        label=f'C: Random Forest             (AUC={roc_C:.3f})')
ax.plot([0,1],[0,1],'k--', linewidth=1, label='Random')
ax.fill_between(common_fpr, tpr_B_interp, tpr_A_interp,
                alpha=0.1, color='#2ca02c',
                label=f'Δ AUC (B−A) = {roc_B-roc_A:+.3f}')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('Model 4: ROC Comparison — Rehab Attendance Prediction\n'
             'A (demographics) vs B (+ SDoH composites) vs C (random forest)')
ax.legend(fontsize=9, loc='lower right')
plt.tight_layout()
plt.savefig(out('viz_model_comparison.png'), dpi=150)
plt.close()

# (e) Confusion matrix (Model B)
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_te, y_pred_B, ax=ax,
    display_labels=['No Rehab','Attended Rehab'],
    colorbar=False, cmap='Greens')
ax.set_title('Model 4: Confusion Matrix\n(Demo + SDoH Composite Scores)')
plt.tight_layout()
plt.savefig(out('viz_confusion_matrix.png'), dpi=150)
plt.close()

# (f) Domain scores heatmap by outcome
domain_score_cols = [c for c in [
    'audit_c_score','stress_level','mental_health_distress_score',
    'food_insecurity_score','housing_instability_score','utility_insecurity_score',
    'transport_barrier_score','financial_hardship_score','ipv_score',
    'social_isolation_score',
] if c in X_imp.columns]

if domain_score_cols:
    domain_norms = {'audit_c_score':13,'stress_level':4,
                    'mental_health_distress_score':1,'food_insecurity_score':4,
                    'housing_instability_score':4,'utility_insecurity_score':2,
                    'transport_barrier_score':2,'financial_hardship_score':4,
                    'ipv_score':4,'social_isolation_score':9}
    ddf = X_imp[domain_score_cols].copy()
    for col in domain_score_cols:
        if col in domain_norms:
            ddf[col] = ddf[col] / domain_norms[col]
    ddf['outcome'] = y.values
    means = ddf.groupby('outcome')[domain_score_cols].mean()
    means.index = [f'No Rehab (n={int((y==0).sum())})',
                   f'Attended Rehab (n={int((y==1).sum())})']
    fig, ax = plt.subplots(figsize=(12, 3))
    sns.heatmap(means, annot=True, fmt='.2f', cmap='YlGn', ax=ax,
                linewidths=0.5, vmin=0, vmax=0.6)
    ax.set_title('Mean Domain Risk Scores by Rehab Outcome (0–1 normalized)\n'
                 'Higher = more burden in that domain')
    ax.set_xticklabels([c.replace('_score','').replace('_',' ')
                        for c in domain_score_cols],
                       rotation=35, ha='right', fontsize=8)
    plt.tight_layout()
    plt.savefig(out('viz_domain_scores_heatmap.png'), dpi=150)
    plt.close()

print("  Saved all visualisations")


# ===========================================================================
# 16. RF FEATURE IMPORTANCES
# ===========================================================================
print("\n" + "="*60)
print("STEP 16 – Random Forest feature importances")
print("="*60)

fi = pd.Series(rf.feature_importances_, index=LR_FEAT_COLS).sort_values(ascending=False)
print("  Top 15 RF importances:")
print(fi.head(15).to_string())

fig, ax = plt.subplots(figsize=(8, 5))
colors_fi = [DOMAIN_COLORS.get(
    'alcohol' if 'audit' in c else
    'mental_health' if any(k in c for k in ['stress','mental','harm','phq']) else
    'basic_needs' if any(k in c for k in ['food','financial','housing','utility','transport']) else
    'violence' if 'ipv' in c else
    'social' if 'social' in c else
    'demographics','#888') for c in fi.head(15).index]
fi.head(15).plot(kind='barh', ax=ax, color=colors_fi[::-1], alpha=0.8)
ax.set_xlabel('Mean Decrease in Impurity')
ax.set_title('Model 4: Random Forest Feature Importances (top 15)')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(out('viz_rf_importances.png'), dpi=150)
plt.close()
print("  Saved: viz_rf_importances.png")


# ===========================================================================
# 17. SDOH SUBGROUP ANALYSIS (screened patients only)
# ===========================================================================
print("\n" + "="*60)
print("STEP 17 – SDoH Subgroup Analysis (screened patients only)")
print("="*60)

sdoh_mask = X_imp['has_sdoh_screening'] == 1
X_sub     = X_imp[sdoh_mask].copy()
y_sub     = y[sdoh_mask.values].copy()
print(f"  Subgroup: {len(y_sub)} patients | "
      f"Positive rate: {y_sub.mean():.1%} | n_rehab={y_sub.sum()}")

if y_sub.sum() >= 20:
    X_sub_lr = X_sub[LR_FEAT_COLS]
    X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(
        X_sub_lr, y_sub, test_size=0.20, stratify=y_sub, random_state=RANDOM_STATE)
    sc_s = StandardScaler()
    X_tr_s_sc  = pd.DataFrame(sc_s.fit_transform(X_tr_s), columns=LR_FEAT_COLS)
    X_te_s_sc  = pd.DataFrame(sc_s.transform(X_te_s),     columns=LR_FEAT_COLS)
    X_all_s_sc = pd.DataFrame(sc_s.transform(X_sub_lr),   columns=LR_FEAT_COLS)

    lr_s = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                               solver='lbfgs', max_iter=2000, random_state=RANDOM_STATE)
    lr_s.fit(X_tr_s_sc, y_tr_s)
    roc_s    = roc_auc_score(y_te_s, lr_s.predict_proba(X_te_s_sc)[:,1])
    cv_roc_s = cross_val_score(lr_s, X_all_s_sc, y_sub, cv=cv, scoring='roc_auc')

    print(f"  Subgroup LR ROC-AUC (test): {roc_s:.3f}")
    print(f"  Subgroup LR CV ROC-AUC    : {cv_roc_s.mean():.3f} ± {cv_roc_s.std():.3f}")

    drop_ref_s = [c for c in drop_ref if c in X_all_s_sc.columns]
    X_sm_s = X_all_s_sc.drop(columns=drop_ref_s + sparse, errors='ignore')
    sparse_s = [c for c in X_sm_s.columns
                if set(X_sub[c].dropna().unique()).issubset({0,1,0.0,1.0}) and
                (X_sub[c].sum() < 5 or (len(X_sub)-X_sub[c].sum()) < 5)]
    X_sm_s = X_sm_s.drop(columns=sparse_s, errors='ignore')
    try:
        res_s = sm.Logit(y_sub.values, sm.add_constant(X_sm_s, has_constant='add').values).fit(
            start_params=np.array([lr_s.intercept_[0]] + [
                lr_s.coef_[0][list(X_tr_s_sc.columns).index(c)]
                if c in X_tr_s_sc.columns else 0.0 for c in X_sm_s.columns]),
            method='bfgs', maxiter=500, disp=False)
        coef_s  = res_s.params[1:]; pvals_s = res_s.pvalues[1:]; ci_s = res_s.conf_int()[1:]
        res_sub_df = pd.DataFrame({
            'feature': X_sm_s.columns, 'coef': coef_s,
            'odds_ratio': np.exp(coef_s),
            'ci_lower_95': np.exp(ci_s[:,0]), 'ci_upper_95': np.exp(ci_s[:,1]),
            'p_value': pvals_s, 'significant': pvals_s < 0.05,
        }).sort_values('p_value')
        sig_s = res_sub_df[res_sub_df['significant']]
        print(f"\n  Subgroup significant predictors: {len(sig_s)}")
        print(res_sub_df.head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        res_sub_df.to_csv(out('results_sdoh_subgroup.csv'), index=False)
        print("  Saved: results_sdoh_subgroup.csv")
    except Exception as e:
        print(f"  Subgroup statsmodels failed ({e})")
else:
    print("  Too few positive cases — skipping subgroup.")


# ===========================================================================
# 18. FINAL SUMMARY
# ===========================================================================
print("\n" + "="*60)
print("MODEL 4 COMPLETE — REHAB ATTENDANCE, COMPOSITE SDOH SCORING")
print("="*60)

print(f"""
  ┌───────────────────────────────────────────────────────────────┐
  │              MODEL COMPARISON (Rehab Attendance)              │
  ├──────────────────────────────────────┬──────────┬────────────┤
  │ Model                                │ Test AUC │ CV AUC     │
  ├──────────────────────────────────────┼──────────┼────────────┤
  │ A: Demographics Only                 │  {roc_A:.3f}   │ {cv_roc_A.mean():.3f}±{cv_roc_A.std():.3f}  │
  │ B: Demo + SDoH Composites (LR)       │  {roc_B:.3f}   │ {cv_roc_B.mean():.3f}±{cv_roc_B.std():.3f}  │
  │ C: Demo + SDoH Composites (RF)       │  {roc_C:.3f}   │ {cv_roc_C.mean():.3f}±{cv_roc_C.std():.3f}  │
  └──────────────────────────────────────┴──────────┴────────────┘
  Delta AUC (B vs A): {roc_B-roc_A:+.3f}
""")

print(f"  Significant predictors (p<0.05) in Model B: {len(sig)}")
for _, r in sig.sort_values('p_value').iterrows():
    d = '↑ MORE likely' if r['odds_ratio'] > 1 else '↓ LESS likely'
    print(f"    [{r['domain']:12s}] {r['feature']:42s}  "
          f"OR={r['odds_ratio']:.3f}  p={r['p_value']:.4f}  {d} to attend rehab")

print("""
  ── SCORE INTERPRETATION GUIDE ──────────────────────────────────
  audit_c_score          0–13  AUDIT-C: ≥3(F)/≥4(M) = positive screen
  stress_level           0–4   0=none, 4=very much
  mental_health_distress 0–1   composite (stress+Edinburgh+PHQ-2+self-harm)
  food_insecurity_score  0–4   0=none, 4=often ran out AND worried
  housing_instability    0–4   unpaid rent + homelessness + 2+ moves
  utility_insecurity     0–2   0=fine, 1=threatened, 2=already shut off
  transport_barrier      0–2   0=no barriers, 2=both medical & daily
  financial_hardship     0–4   0=not hard, 4=very hard to pay basics
  ipv_score              0–4   count of IPV types experienced
  social_isolation       0–9   0=well-connected, 9=completely isolated
  ─────────────────────────────────────────────────────────────────
  Compare with Model 3 (revolving-door relapse) to see which social
  domains predict attendance vs. repeat crises differently.
""")
