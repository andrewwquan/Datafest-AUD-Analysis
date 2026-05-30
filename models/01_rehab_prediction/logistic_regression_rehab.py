"""
models/01_rehab_prediction/logistic_regression_rehab.py
========================================================
Model 1 of 3 — Predicting Rehabilitation Attendance

TARGET: went_to_rehab = 1 if the patient had ≥1 recovery-adjacent encounter
        (mental health, counseling, or SUD treatment) after their index AUD
        ED visit; 0 otherwise.

FEATURES (all temporally safe — at or before index ED visit):
  • Demographics     : age, sex, race, marital status, smoking status
  • AUD severity     : F10.1 (harmful use) vs F10.2 (dependence)
  • Comorbidities    : ICD-10 psychiatric diagnoses (pre-index encounters)
  • Social factors   : SDoH survey responses (pre-index)

OUTPUTS (saved to this directory):
  results.csv
  viz_class_balance.png
  viz_forest_plot.png
  viz_roc_curve.png
  viz_significant_predictors.png
  viz_confusion_matrix.png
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

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, RocCurveDisplay, ConfusionMatrixDisplay,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

HERE     = Path(__file__).parent          # models/01_rehab_prediction/
DATA_DIR = HERE.parent.parent / 'data'   # repo_root/data/
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def out(filename):
    """Return absolute path for an output file saved next to this script."""
    return str(HERE / filename)

# ── helpers ────────────────────────────────────────────────────────────────
REFUSED = {'Patient declined', 'Patient unable to answer', '*Unspecified', 'Unknown', 'nan'}

def clean(val):
    s = str(val).strip()
    return np.nan if s in REFUSED else s

def encode_ordinal(series, mapping):
    return series.apply(lambda x: mapping.get(clean(x), np.nan) if pd.notna(x) else np.nan)

def encode_binary_yn(series):
    return encode_ordinal(series, {'Yes': 1, 'No': 0})

# ===========================================================================
# 1. BASE DATASET
# ===========================================================================
print("\n" + "="*60)
print("STEP 1 – Loading patient_journey.csv")
print("="*60)

pj = pd.read_csv(DATA_DIR / 'patient_journey.csv')
print(f"  Patients: {len(pj):,}")

# Target: ≥1 recovery-adjacent encounter after index ED visit
# (recovery_visits_after has only 6 positives; recovery_adjacent_after has 123)
pj['went_to_rehab'] = (
    pd.to_numeric(pj['recovery_adjacent_after'], errors='coerce').fillna(0) > 0
).astype(int)
TARGET = 'went_to_rehab'
print(f"  Target counts:\n{pj[TARGET].value_counts().to_string()}")
print(f"  Positive rate: {pj[TARGET].mean():.1%}")

first_ed = (pj[['patient_id','first_aud_ed_date']]
            .rename(columns={'patient_id':'PatientDurableKey'}))
first_ed['first_aud_ed_date'] = pd.to_datetime(first_ed['first_aud_ed_date'], errors='coerce')

# ===========================================================================
# 2. SDOH – LOAD & TEMPORAL FILTER
# ===========================================================================
print("\n" + "="*60)
print("STEP 2 – SDOH: load and filter to pre-index responses")
print("="*60)

sdoh    = pd.read_csv(DATA_DIR / 'cohort_aud_sdoh.csv', low_memory=False)
enc_raw = pd.read_csv(DATA_DIR / 'cohort_aud_encounters.csv')
enc_dates = (enc_raw[['EncounterKey','PatientDurableKey','Date']]
             .drop_duplicates()
             .assign(Date=lambda d: pd.to_datetime(d['Date'], errors='coerce')))

sdoh_dated = (sdoh
              .merge(enc_dates[['EncounterKey','Date']], on='EncounterKey', how='left')
              .merge(first_ed, on='PatientDurableKey', how='left'))

mask_pre   = sdoh_dated['Date'].isna() | (sdoh_dated['Date'] <= sdoh_dated['first_aud_ed_date'])
sdoh_pre   = sdoh_dated[mask_pre & sdoh_dated['PatientDurableKey'].isin(pj['patient_id'])]
sdoh_latest = (sdoh_pre.sort_values('Date', na_position='first')
               .drop_duplicates(subset=['PatientDurableKey','DisplayName'], keep='last'))
print(f"  Pre-index SDOH rows: {len(sdoh_latest):,}")

# ===========================================================================
# 3. SDOH – PIVOT & ENCODE
# ===========================================================================
print("\n" + "="*60)
print("STEP 3 – SDOH: pivot to wide format and encode")
print("="*60)

SDOH_Q_MAP = {
    "Do you feel stress - tense, restless, nervous, or anxious, or unable to sleep at night because your mind is troubled all the time - these days?": "stress_level",
    "Edinburgh Depression Scale Total":                          "depression_edinburgh",
    "The thought of harming myself has occurred to me.":         "self_harm_ideation",
    "Patient Health Questionnaire-2 Score":                      "phq2_score",
    "PHQ-2 Total Score":                                         "phq2_score_alt",
    "In the past 12 months, has lack of transportation kept you from medical appointments or from getting medications?": "transport_barrier_medical",
    "In the past 12 months, has lack of transportation kept you from meetings, work, or from getting things needed for daily living?": "transport_barrier_work",
    "Within the past 12 months, you worried that your food would run out before you got the money to buy more.": "food_insecurity_worry",
    "Within the past 12 months, the food you bought just didn't last and you didn't have money to get more.": "food_insecurity_ran_out",
    "In the last 12 months, was there a time when you were not able to pay the mortgage or rent on time?": "housing_unpaid_rent",
    "At any time in the past 12 months, were you homeless or living in a shelter (including now)?": "homelessness",
    "In the past 12 months, has the electric, gas, oil, or water company threatened to shut off services in your home?": "utility_shutoff_threat",
    "How hard is it for you to pay for the very basics like food, housing, medical care, and heating?": "financial_hardship",
    "Within the last year, have you been kicked, hit, slapped, or otherwise physically hurt by your partner or ex-partner?": "ipv_physical",
    "Within the last year, have you been afraid of your partner or ex-partner?":         "ipv_fear",
    "Within the last year, have you been humiliated or emotionally abused in other ways by your partner or ex-partner?": "ipv_emotional",
    "Within the last year, have you been raped or forced to have any kind of sexual activity by your partner or ex-partner?": "ipv_sexual",
    "Q1: How often do you have a drink containing alcohol?":     "audit_q1_frequency",
    "Q2: How many drinks containing alcohol do you have on a typical day when you are drinking?": "audit_q2_typical_qty",
    "Q3: How often do you have six or more drinks on one occasion?": "audit_q3_binge",
    "On average, how many days per week do you engage in moderate to strenuous exercise (like a brisk walk)?": "exercise_days_week",
    "On average, how many minutes do you engage in exercise at this level?": "exercise_minutes",
    "In a typical week, how many times do you talk on the phone with family, friends, or neighbors?": "social_phone_contact",
    "How often do you get together with friends or relatives?":  "social_gatherings",
    "Are you married, widowed, divorced, separated, never married, or living with a partner?": "sdoh_relationship_status",
    "In the past 12 months, how many times have you moved where you were living?": "housing_moves_count",
    "Do you belong to any clubs or organizations such as church groups, unions, fraternal or athletic groups, or school groups?": "social_club_membership",
    "How often do you attend church or religious services?":     "religious_attendance",
}

sdoh_f = sdoh_latest[sdoh_latest['DisplayName'].isin(SDOH_Q_MAP)].copy()
sdoh_f['feature_name'] = sdoh_f['DisplayName'].map(SDOH_Q_MAP)
sdoh_wide = (sdoh_f.pivot_table(index='PatientDurableKey', columns='feature_name',
                                 values='AnswerText', aggfunc='last')
             .reset_index())
sdoh_wide.columns.name = None

stress_map    = {'Not at all':0,'Only a little':1,'To some extent':2,'Rather much':3,'Very much':4}
financial_map = {'Not hard at all':0,'Not very hard':1,'Somewhat hard':2,'Hard':3,'Very hard':4}
food_map      = {'Never true':0,'Sometimes true':1,'Often true':2}
social_freq   = {'Never':0,'Once a week':1,'Twice a week':2,'Three times a week':3,'More than three times a week':4}
religious_map = {'Never':0,'Several times a year':1,'Monthly':2,'Weekly':3,'More than once a week':4}
self_harm_map = {'Never':0,'Hardly ever':1,'Sometimes':2,'Often':3}
audit_q1_map  = {'Never':0,'Monthly or less':1,'2-4 times a month':2,'2-3 times a week':3,'4 or more times a week':4}
audit_q2_map  = {'Patient does not drink':0,'1 or 2':1,'3 or 4':2,'5 or 6':3,'7 to 9':4,'10 or more':5}
audit_q3_map  = {'Never':0,'Less than monthly':1,'Monthly':2,'Weekly':3,'Daily or almost daily':4}

for col, m in [('stress_level', stress_map), ('financial_hardship', financial_map),
               ('food_insecurity_worry', food_map), ('food_insecurity_ran_out', food_map),
               ('social_phone_contact', social_freq), ('social_gatherings', social_freq),
               ('religious_attendance', religious_map), ('self_harm_ideation', self_harm_map),
               ('audit_q1_frequency', audit_q1_map), ('audit_q2_typical_qty', audit_q2_map),
               ('audit_q3_binge', audit_q3_map)]:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_ordinal(sdoh_wide[col], m)

for col in ['transport_barrier_medical','transport_barrier_work','housing_unpaid_rent',
            'homelessness','utility_shutoff_threat','ipv_physical','ipv_fear',
            'ipv_emotional','ipv_sexual','social_club_membership']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_binary_yn(sdoh_wide[col])

for col in ['depression_edinburgh','phq2_score','phq2_score_alt','exercise_days_week','exercise_minutes']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = pd.to_numeric(sdoh_wide[col], errors='coerce')
if 'phq2_score' in sdoh_wide.columns and 'phq2_score_alt' in sdoh_wide.columns:
    sdoh_wide['phq2_score'] = sdoh_wide['phq2_score'].combine_first(sdoh_wide['phq2_score_alt'])
    sdoh_wide.drop(columns=['phq2_score_alt'], inplace=True)

if 'food_insecurity_worry' in sdoh_wide.columns and 'food_insecurity_ran_out' in sdoh_wide.columns:
    sdoh_wide['food_insecurity_any'] = (
        (sdoh_wide['food_insecurity_worry'] >= 1) | (sdoh_wide['food_insecurity_ran_out'] >= 1)
    ).astype(float)

audit_cols = [c for c in ['audit_q1_frequency','audit_q2_typical_qty','audit_q3_binge'] if c in sdoh_wide.columns]
if len(audit_cols) == 3:
    sdoh_wide['audit_c_total'] = sdoh_wide[audit_cols].sum(axis=1, min_count=1)

social_cols = [c for c in ['social_phone_contact','social_gatherings','social_club_membership'] if c in sdoh_wide.columns]
if social_cols:
    sdoh_wide['social_isolation_score'] = sdoh_wide[social_cols].mean(axis=1)

if 'housing_moves_count' in sdoh_wide.columns:
    hm = {str(i): i for i in range(11)}
    hm['*Unknown'] = np.nan
    sdoh_wide['housing_moves_count'] = sdoh_wide['housing_moves_count'].apply(
        lambda x: hm.get(str(x).strip(), np.nan) if pd.notna(x) else np.nan)

if 'sdoh_relationship_status' in sdoh_wide.columns:
    rel_d = pd.get_dummies(sdoh_wide['sdoh_relationship_status'].apply(clean),
                           prefix='sdoh_rel', dummy_na=False).astype(float)
    keep = [c for c in rel_d.columns if any(k in c for k in
            ['Married','Single','Never','Divorced','Widowed','Separated','partner'])]
    sdoh_wide = pd.concat([sdoh_wide.drop(columns=['sdoh_relationship_status']), rel_d[keep]], axis=1)

# ===========================================================================
# 4. PSYCHIATRIC COMORBIDITIES
# ===========================================================================
print("\n" + "="*60)
print("STEP 4 – Comorbidities from pre-index ICD-10 codes")
print("="*60)

COMORBIDITY_MAP = {
    'F32':'dx_depression',    'F33':'dx_depression',
    'F34':'dx_mood_disorder', 'F39':'dx_mood_disorder',
    'F40':'dx_anxiety',       'F41':'dx_anxiety',  'F42':'dx_anxiety',
    'F43':'dx_ptsd_stress',
    'F30':'dx_bipolar',       'F31':'dx_bipolar',  'F25':'dx_bipolar',
    'F20':'dx_psychosis',     'F21':'dx_psychosis','F22':'dx_psychosis','F23':'dx_psychosis',
    'F11':'dx_opioid_use',    'F12':'dx_cannabis_use',
    'F14':'dx_cocaine_use',   'F15':'dx_stimulant_use',
    'F19':'dx_other_substance','F60':'dx_personality_disorder',
}

enc_dx = (enc_raw[['EncounterKey','PatientDurableKey','DiagnosisValue','Date']].copy()
          .assign(Date=lambda d: pd.to_datetime(d['Date'], errors='coerce'))
          .merge(first_ed, on='PatientDurableKey', how='left'))
enc_pre = enc_dx[enc_dx['Date'].isna() | (enc_dx['Date'] <= enc_dx['first_aud_ed_date'])].copy()
enc_pre['comorbidity'] = enc_pre['DiagnosisValue'].str[:3].map(COMORBIDITY_MAP)
enc_flagged = enc_pre.dropna(subset=['comorbidity'])

comorbidities = (enc_flagged.groupby(['PatientDurableKey','comorbidity']).size()
                 .reset_index(name='_n').assign(flag=1)
                 .pivot_table(index='PatientDurableKey', columns='comorbidity',
                              values='flag', fill_value=0)
                 .reset_index())
comorbidities.columns.name = None

ptsd_pts = enc_pre[enc_pre['DiagnosisValue'].str.startswith('F43.1', na=False)]['PatientDurableKey'].unique()
comorbidities['dx_ptsd_specific'] = comorbidities['PatientDurableKey'].isin(ptsd_pts).astype(int)
dx_cols = [c for c in comorbidities.columns if c.startswith('dx_')]
print(f"  Comorbidities: {dx_cols}")

# ===========================================================================
# 5. DEMOGRAPHICS
# ===========================================================================
print("\n" + "="*60)
print("STEP 5 – Demographics and AUD severity")
print("="*60)

df = pj[['patient_id','worst_diagnosis','OmbRace','SexAssignedAtBirth',
          'PatientBirthYearBin','SmokingStatus','MaritalStatus', TARGET]].copy()
df['approx_age'] = 2024 - df['PatientBirthYearBin']  

df['aud_severity']   = df['worst_diagnosis'].apply(
    lambda c: 2 if str(c).startswith('F10.2') else (1 if str(c).startswith('F10.1') else 0) if pd.notna(c) else np.nan)
df['aud_dependence'] = (df['aud_severity'] == 2).astype(int)
df['sex_male']       = (df['SexAssignedAtBirth'] == 'Male').astype(int)
df['sex_female']     = (df['SexAssignedAtBirth'] == 'Female').astype(int)

race_d = pd.get_dummies(df['OmbRace'], prefix='race', dummy_na=False)
df = pd.concat([df, race_d[race_d.columns[race_d.sum() >= 20]].astype(float)], axis=1)

df['smoker_current'] = df['SmokingStatus'].isin(['Every Day','Some Days']).astype(int)
df['smoker_former']  = (df['SmokingStatus'] == 'Quit').astype(int)

marital_d = pd.get_dummies(df['MaritalStatus'], prefix='marital', dummy_na=False)
df = pd.concat([df, marital_d.astype(float)], axis=1)
df.drop(columns=['worst_diagnosis','OmbRace','SexAssignedAtBirth',
                  'SmokingStatus','MaritalStatus','PatientBirthYearBin'], inplace=True)

# ===========================================================================
# 6. MERGE
# ===========================================================================
print("\n" + "="*60)
print("STEP 6 – Merge all feature sets")
print("="*60)

df = (df.rename(columns={'patient_id':'PatientDurableKey'})
        .merge(sdoh_wide,    on='PatientDurableKey', how='left')
        .merge(comorbidities, on='PatientDurableKey', how='left'))

for col in dx_cols:
    if col in df.columns:
        df[col] = df[col].fillna(0).astype(int)
print(f"  Shape after merge: {df.shape}")

# ===========================================================================
# 7. FEATURE SELECTION
# ===========================================================================
print("\n" + "="*60)
print("STEP 7 – Drop high-missingness features and impute")
print("="*60)

y = df[TARGET].astype(int)
X = df.drop(columns=['PatientDurableKey', TARGET])

MISS_THRESH = 0.55
miss = X.isnull().mean()
drop = miss[miss > MISS_THRESH].index.tolist()
print(f"  Dropped {len(drop)} cols with >{MISS_THRESH:.0%} missing")
X = X.drop(columns=drop)

imputer = SimpleImputer(strategy='median')
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
print(f"  Feature matrix: {X_imp.shape[0]} × {X_imp.shape[1]}")

# ===========================================================================
# 8. TRAIN / TEST SPLIT
# ===========================================================================
X_tr, X_te, y_tr, y_te = train_test_split(X_imp, y, test_size=0.20,
                                            stratify=y, random_state=RANDOM_STATE)
print(f"\n  Train: {len(y_tr)} | Test: {len(y_te)} | Pos rate: {y_tr.mean():.1%}")

# ===========================================================================
# 9. SCALE
# ===========================================================================
scaler   = StandardScaler()
X_tr_sc  = pd.DataFrame(scaler.fit_transform(X_tr), columns=X_tr.columns)
X_te_sc  = pd.DataFrame(scaler.transform(X_te),     columns=X_te.columns)
X_all_sc = pd.DataFrame(scaler.transform(X_imp),    columns=X_imp.columns)

# ===========================================================================
# 10. SKLEARN LOGISTIC REGRESSION  (prediction metrics)
# ===========================================================================
print("\n" + "="*60)
print("STEP 10 – Logistic Regression (sklearn)")
print("="*60)

lr = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                         solver='lbfgs', max_iter=2000, random_state=RANDOM_STATE)
lr.fit(X_tr_sc, y_tr)

y_pred  = lr.predict(X_te_sc)
y_proba = lr.predict_proba(X_te_sc)[:, 1]
roc = roc_auc_score(y_te, y_proba)

print(f"  Accuracy : {accuracy_score(y_te, y_pred):.3f}")
print(f"  Precision: {precision_score(y_te, y_pred, zero_division=0):.3f}")
print(f"  Recall   : {recall_score(y_te, y_pred):.3f}")
print(f"  F1       : {f1_score(y_te, y_pred):.3f}")
print(f"  ROC-AUC  : {roc:.3f}")
print(f"\n{classification_report(y_te, y_pred, target_names=['No Rehab','Went to Rehab'])}")

cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_roc = cross_val_score(lr, X_all_sc, y, cv=cv, scoring='roc_auc')
cv_f1  = cross_val_score(lr, X_all_sc, y, cv=cv, scoring='f1')
print(f"  5-Fold CV ROC-AUC : {cv_roc.mean():.3f} ± {cv_roc.std():.3f}")
print(f"  5-Fold CV F1      : {cv_f1.mean():.3f} ± {cv_f1.std():.3f}")

# ===========================================================================
# 11. STATSMODELS  (odds ratios + p-values on full dataset)
# ===========================================================================
print("\n" + "="*60)
print("STEP 11 – Statistical inference (statsmodels Logit)")
print("="*60)

drop_ref = []
if 'sex_female' in X_all_sc.columns:
    drop_ref.append('sex_female')
race_cols = sorted(c for c in X_all_sc.columns if c.startswith('race_'))
if len(race_cols) > 1:
    drop_ref.append(race_cols[0])
marital_cols = sorted(c for c in X_all_sc.columns if c.startswith('marital_'))
if len(marital_cols) > 1:
    drop_ref.append(marital_cols[0])
sdoh_rel_cols = sorted(c for c in X_all_sc.columns if c.startswith('sdoh_rel_'))
if len(sdoh_rel_cols) > 1:
    drop_ref.append(sdoh_rel_cols[0])

X_sm_data = X_all_sc.drop(columns=drop_ref, errors='ignore')
sparse = [c for c in X_sm_data.columns
          if set(X_imp[c].dropna().unique()).issubset({0, 1, 0.0, 1.0}) and
          (X_imp[c].sum() < 10 or (len(X_imp) - X_imp[c].sum()) < 10)]
X_sm_data = X_sm_data.drop(columns=sparse, errors='ignore')
print(f"  Dropped refs: {drop_ref}")
print(f"  Dropped sparse (<10 obs): {sparse}")
print(f"  Features for inference: {X_sm_data.shape[1]}")

X_sm = sm.add_constant(X_sm_data, has_constant='add')
start = np.array([lr.intercept_[0]] + [
    lr.coef_[0][list(X_tr_sc.columns).index(c)] if c in X_tr_sc.columns else 0.0
    for c in X_sm_data.columns])

res = sm.Logit(y.values, X_sm.values).fit(
    start_params=start, method='bfgs', maxiter=500, disp=False)

coef     = res.params[1:]
pvals    = res.pvalues[1:]
ci       = res.conf_int()[1:]
results  = pd.DataFrame({
    'feature':     X_sm_data.columns,
    'coef':        coef,
    'odds_ratio':  np.exp(coef),
    'ci_lower_95': np.exp(ci[:, 0]),
    'ci_upper_95': np.exp(ci[:, 1]),
    'p_value':     pvals,
    'significant': pvals < 0.05,
}).sort_values('p_value')

print("\n  Top 15 predictors:")
print(results.head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
sig = results[results['significant']]
print(f"\n  Significant (p<0.05): {len(sig)}")

results.to_csv(out('results.csv'), index=False)
print(f"  Saved: results.csv")

# ===========================================================================
# 12. VISUALISATIONS
# ===========================================================================
print("\n" + "="*60)
print("STEP 12 – Saving visualisations")
print("="*60)

# (a) Class balance
fig, ax = plt.subplots(figsize=(5, 4))
counts = y.value_counts().sort_index()
bars = ax.bar(['No Rehab', 'Went to Rehab'], counts.values,
              color=['#4878cf','#e87722'], edgecolor='white')
for bar, n in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'n={n:,}\n({n/len(y):.1%})', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_ylabel('Patients')
ax.set_title('Target: Rehab Attendance After Index AUD ED Visit')
ax.set_ylim(0, counts.max() * 1.2)
plt.tight_layout()
plt.savefig(out('viz_class_balance.png'), dpi=150)
plt.close()

# (b) Forest plot — drop NaN p-values before filtering
plot_df = (results
           .dropna(subset=['p_value', 'coef', 'ci_lower_95', 'ci_upper_95'])
           .pipe(lambda d: d[d['p_value'] < 0.20])
           .assign(_abs=lambda d: d['coef'].abs())
           .sort_values('_abs', ascending=False)
           .head(20)
           .drop(columns=['_abs'])
           .sort_values('coef'))
if not plot_df.empty:
    fig, ax = plt.subplots(figsize=(9, max(5, len(plot_df) * 0.5)))
    colors = ['#d62728' if s else '#1f77b4' for s in plot_df['significant']]
    ax.barh(range(len(plot_df)), plot_df['coef'], color=colors, alpha=0.75)
    ax.errorbar(plot_df['coef'], range(len(plot_df)),
                xerr=[plot_df['coef'] - np.log(plot_df['ci_lower_95'].clip(1e-9)),
                      np.log(plot_df['ci_upper_95']) - plot_df['coef']],
                fmt='none', color='black', capsize=3, linewidth=1.2)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df['feature'], fontsize=8)
    ax.set_xlabel('Log Odds Ratio (95% CI)')
    ax.set_title('Model 1: Predictors of Rehab Attendance\n(red = p<0.05, blue = p 0.05–0.20)')
    ax.legend(handles=[Patch(color='#d62728', alpha=0.75, label='p < 0.05'),
                       Patch(color='#1f77b4', alpha=0.75, label='p 0.05–0.20')], fontsize=8)
    plt.tight_layout()
    plt.savefig(out('viz_forest_plot.png'), dpi=150)
    plt.close()

# (c) ROC curve
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_te, y_proba, ax=ax,
                                  name=f'Logistic Regression (AUC={roc:.3f})')
ax.plot([0,1],[0,1],'k--', label='Random')
ax.legend(fontsize=9)
ax.set_title('Model 1: ROC Curve – Rehab Attendance Prediction')
plt.tight_layout()
plt.savefig(out('viz_roc_curve.png'), dpi=150)
plt.close()

# (d) All predictors OR dot plot (replaces significant-only plot)
all_valid = results.dropna(subset=['p_value', 'odds_ratio', 'ci_lower_95', 'ci_upper_95'])
if not all_valid.empty:
    ap = all_valid.sort_values('odds_ratio')
    fig, ax = plt.subplots(figsize=(9, max(5, len(ap) * 0.45)))
    dot_colors = ['#d62728' if p < 0.05 else '#888888' for p in ap['p_value']]
    y_pos = range(len(ap))
    ax.scatter(ap['odds_ratio'], y_pos, color=dot_colors, zorder=3, s=55)
    ax.errorbar(ap['odds_ratio'], y_pos,
                xerr=[ap['odds_ratio'] - ap['ci_lower_95'], ap['ci_upper_95'] - ap['odds_ratio']],
                fmt='none', color='#555', capsize=3, linewidth=1.2, alpha=0.7)
    ax.axvline(1, color='black', linewidth=0.9, linestyle='--')
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(ap['feature'], fontsize=8)
    ax.set_xlabel('Odds Ratio (95% CI)')
    ax.set_title('Model 1: All Predictors of Rehab Attendance\nOdds Ratios with 95% CI  (red = p<0.05, grey = p≥0.05)')
    ax.set_xscale('log')
    ax.legend(handles=[Patch(color='#d62728', label='p < 0.05 (significant)'),
                       Patch(color='#888888', label='p ≥ 0.05')], fontsize=8)
    plt.tight_layout()
    plt.savefig(out('viz_all_predictors.png'), dpi=150)
    plt.close()

# (e) Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_te, y_pred, ax=ax,
    display_labels=['No Rehab','Went to Rehab'], colorbar=False, cmap='Blues')
ax.set_title('Model 1: Confusion Matrix – Rehab Attendance')
plt.tight_layout()
plt.savefig(out('viz_confusion_matrix.png'), dpi=150)
plt.close()

print("  Saved: viz_class_balance.png")
print("  Saved: viz_forest_plot.png")
print("  Saved: viz_roc_curve.png")
print("  Saved: viz_significant_predictors.png  (if sig. predictors exist)")
print("  Saved: viz_confusion_matrix.png")

print("\n" + "="*60)
print("MODEL 1 COMPLETE")
print("="*60)
print(f"  ROC-AUC (test)   : {roc:.3f}")
print(f"  CV ROC-AUC       : {cv_roc.mean():.3f} ± {cv_roc.std():.3f}")
print(f"  Sig. predictors  : {len(sig)}")
for _, r in sig.iterrows():
    d = '↑ higher' if r['odds_ratio'] > 1 else '↓ lower'
    print(f"    {r['feature']:45s}  OR={r['odds_ratio']:.3f}  p={r['p_value']:.4f}  {d} rehab odds")
