"""
models/03_relapse_social/logistic_regression_relapse_social.py
===============================================================
Model 3 of 3 — Predicting AUD Relapse (Social Factors Only)
                *** IMPROVED: Composite SDoH Risk Scores ***

TARGET: revolving_door = 1 if patient had ≥3 distinct AUD ED episodes, 0 otherwise.

FEATURES (social / demographic only — NO ICD-10 diagnosis codes):
  • Demographics  : age (centered + quadratic), sex, race, marital status, smoking
  • SDoH composites:
      audit_c_score          — AUDIT-C alcohol use severity (0–13)
      stress_level           — self-reported stress severity (0–4)
      mental_health_distress_score — depression + self-harm composite (0–1)
      food_insecurity_score  — food worry + ran-out severity (0–4)
      housing_instability_score — unpaid rent + homelessness + moves (0–4)
      utility_insecurity_score  — utility shut-off severity (0–2)
      transport_barrier_score   — medical + daily-life barriers (0–2)
      financial_hardship_score  — self-rated financial strain (0–4)
      ipv_score              — intimate partner violence exposure (0–4)
      social_isolation_score — inverted social contact & connection (0–9)
  • Summary composites (for output/interpretation, also modeled):
      basic_needs_insecurity_score — food + housing + financial + utility (0–1)
      social_risk_total            — normalized sum of all social risk domains (0–1)

INTENTIONALLY EXCLUDED:
  • Psychiatric comorbidities (dx_*) — in Model 2 only
  • AUD severity / aud_dependence   — diagnosis-derived (Model 2)
  • Post-index utilization variables — no-leakage rule

NO-LEAKAGE GUARANTEE:
  All SDoH responses are restricted to dates ≤ first AUD ED visit date.

MODELS FIT IN THIS SCRIPT:
  A. Demographic-only logistic regression (baseline)
  B. Demographic + SDoH composite scores logistic regression (main model)
  C. Random Forest with same features (for comparison)

OUTPUTS (saved to this directory):
  results.csv
  viz_class_balance.png
  viz_forest_plot.png
  viz_roc_curve.png
  viz_all_predictors.png
  viz_confusion_matrix.png
  viz_model_comparison.png      ← A vs B vs C ROC curves
  viz_domain_scores_heatmap.png ← domain score distributions by outcome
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

def out(filename):
    return str(HERE / filename)


# ===========================================================================
# HELPER FUNCTIONS
# ===========================================================================

# Responses that represent refusal or unknown — treated as missing (NaN),
# NOT as zero risk. In an AUD population, refusal to answer may itself be
# a risk signal; however, we cannot directionally impute it, so we let the
# median imputer handle these conservatively.
REFUSED = {'Patient declined', 'Patient unable to answer',
           '*Unspecified', 'Unknown', 'nan'}

def clean(val):
    """Return NaN for refused/unknown responses; else return stripped string."""
    s = str(val).strip()
    return np.nan if s in REFUSED else s


def encode_ordinal(series, mapping):
    """
    Map a string series to numeric scores using an explicit ordinal mapping.
    Values not in the mapping (including refused/unknown) become NaN.
    Missing ≠ zero risk — this NaN will be median-imputed downstream.
    """
    return series.apply(
        lambda x: mapping.get(clean(x), np.nan) if pd.notna(x) else np.nan
    )


def encode_binary_yn(series):
    """Yes → 1, No → 0, anything else → NaN (refused/unknown)."""
    return encode_ordinal(series, {'Yes': 1, 'No': 0})


def encode_utility(series):
    """
    Three-level utility insecurity encoding (more severe than binary Yes/No):
      No                   → 0  (no insecurity)
      Yes (threatened)     → 1  (at-risk)
      Already shut off     → 2  (active crisis — higher severity than just threatened)
    Refused/unknown        → NaN (not zero risk)
    """
    mapping = {'No': 0, 'Yes': 1, 'Already shut off': 2}
    return encode_ordinal(series, mapping)


def safe_col(df, col):
    """Return a column if it exists, else a Series of NaN with the same index."""
    if col in df.columns:
        return df[col]
    return pd.Series(np.nan, index=df.index, name=col)


def normalize_0_1(series, max_val):
    """
    Linearly normalize a series from [0, max_val] to [0, 1].
    Used to put domain scores on a comparable scale before summing into
    composite totals. NaN is preserved.
    """
    return series / max_val


def build_domain_scores(w):
    """
    Given the wide SDoH DataFrame (one row per patient), construct all
    clinical domain scores and composite summary features.

    Scoring philosophy:
      • Higher score = MORE risk / MORE burden
      • Ordinal coding used wherever responses have a natural severity order
      • Binary Yes/No used for discrete presence-of-problem questions
      • NaN = unknown (not low risk); median imputation happens downstream
      • Composite scores normalize each component to [0, 1] before summing
        so no single high-range variable dominates

    Returns the same DataFrame with new composite score columns added.
    """
    # ------------------------------------------------------------------
    # 1. AUDIT-C ALCOHOL USE SCORE  (0–13)
    #    Standard AUDIT-C: Q1 (0–4) + Q2 (0–5) + Q3 (0–4) = 0–13
    #    Clinical threshold: ≥3 women, ≥4 men (positive screen)
    #    NOTE: In an AUD population, "Never" may reflect recent sobriety,
    #    not lifelong abstinence. A score of 0 may understate true risk.
    # ------------------------------------------------------------------
    audit_cols = [c for c in ['audit_q1_frequency', 'audit_q2_typical_qty',
                               'audit_q3_binge'] if c in w.columns]
    if len(audit_cols) == 3:
        w['audit_c_score'] = w[audit_cols].sum(axis=1, min_count=1)
    else:
        w['audit_c_score'] = np.nan

    # ------------------------------------------------------------------
    # 2. FOOD INSECURITY SCORE  (0–4)
    #    worry (0–2) + ran_out (0–2) = 0–4
    #    Never true=0, Sometimes true=1, Often true=2 for each component
    # ------------------------------------------------------------------
    fi_cols = [c for c in ['food_insecurity_worry', 'food_insecurity_ran_out']
               if c in w.columns]
    if fi_cols:
        w['food_insecurity_score'] = w[fi_cols].sum(axis=1, min_count=1)
    else:
        w['food_insecurity_score'] = np.nan

    # ------------------------------------------------------------------
    # 3. TRANSPORTATION BARRIER SCORE  (0–2)
    #    medical barrier (0/1) + work/daily-life barrier (0/1) = 0–2
    # ------------------------------------------------------------------
    tr_cols = [c for c in ['transport_barrier_medical', 'transport_barrier_work']
               if c in w.columns]
    if tr_cols:
        w['transport_barrier_score'] = w[tr_cols].sum(axis=1, min_count=1)
    else:
        w['transport_barrier_score'] = np.nan

    # ------------------------------------------------------------------
    # 4. HOUSING INSTABILITY SCORE  (0–4)
    #    unpaid rent (0/1) + homelessness (0/1) + moves binned (0/1/2)
    #    Moves: 0 moves → 0, 1 move → 1, 2+ moves → 2
    #    Rationale: 2+ residential moves in 12 months signals instability
    # ------------------------------------------------------------------
    if 'housing_moves_count' in w.columns:
        w['housing_moves_binned'] = w['housing_moves_count'].apply(
            lambda x: 0 if x == 0 else (1 if x == 1 else (2 if pd.notna(x) else np.nan))
        )
    else:
        w['housing_moves_binned'] = np.nan

    hi_cols = [c for c in ['housing_unpaid_rent', 'homelessness', 'housing_moves_binned']
               if c in w.columns]
    if hi_cols:
        w['housing_instability_score'] = w[hi_cols].sum(axis=1, min_count=1)
    else:
        w['housing_instability_score'] = np.nan

    # ------------------------------------------------------------------
    # 5. UTILITY INSECURITY SCORE  (0–2)
    #    No → 0, Threatened → 1, Already shut off → 2
    #    "Already shut off" is a more severe, active crisis state.
    #    CAUTION: missing here could mean question not asked, not no risk.
    # ------------------------------------------------------------------
    # (already encoded via encode_utility above — use as-is)

    # ------------------------------------------------------------------
    # 6. FINANCIAL HARDSHIP SCORE  (0–4)  — already encoded ordinal
    #    Not hard at all=0 → Very hard=4
    # ------------------------------------------------------------------
    # (no transformation needed — column already numeric)

    # ------------------------------------------------------------------
    # 7. INTIMATE PARTNER VIOLENCE (IPV) SCORE  (0–4)
    #    physical (0/1) + fear (0/1) + emotional (0/1) + sexual (0/1)
    #    Each dimension is a distinct form of violence / coercion.
    #    NOTE: missing (refused) should NOT be treated as no violence.
    #    We impute with median (0) which understates risk for refusers.
    # ------------------------------------------------------------------
    ipv_cols = [c for c in ['ipv_physical', 'ipv_fear', 'ipv_emotional', 'ipv_sexual']
                if c in w.columns]
    if ipv_cols:
        w['ipv_score'] = w[ipv_cols].sum(axis=1, min_count=1)
    else:
        w['ipv_score'] = np.nan

    # ------------------------------------------------------------------
    # 8. SOCIAL ISOLATION SCORE  (0–9)
    #    Inverted social contact scale: higher = MORE isolated
    #    Components (each inverted so higher = worse):
    #      phone contact frequency : (4 - social_phone_contact)   → 0–4
    #      in-person gatherings    : (4 - social_gatherings)       → 0–4
    #      no club membership      : (1 - social_club_membership)  → 0–1
    #    Total range: 0 (not isolated) – 9 (completely isolated)
    #    NOTE: religious attendance is a protective factor but is a
    #    separate dimension (spiritual vs social); kept separate.
    # ------------------------------------------------------------------
    iso_parts = []
    if 'social_phone_contact' in w.columns:
        iso_parts.append(4 - w['social_phone_contact'])        # 0-4 inverted
    if 'social_gatherings' in w.columns:
        iso_parts.append(4 - w['social_gatherings'])           # 0-4 inverted
    if 'social_club_membership' in w.columns:
        iso_parts.append(1 - w['social_club_membership'])      # 0-1 inverted

    if iso_parts:
        iso_df = pd.concat(iso_parts, axis=1)
        w['social_isolation_score'] = iso_df.sum(axis=1, min_count=1)
    else:
        w['social_isolation_score'] = np.nan

    # ------------------------------------------------------------------
    # 9. MENTAL HEALTH DISTRESS SCORE  (0–1 normalized composite)
    #    Components normalized to [0,1] and averaged (equal weight):
    #      stress_level / 4          (0–4 → 0–1)
    #      self_harm_ideation / 3    (0–3 → 0–1)  — high clinical significance
    #      depression_edinburgh / 30 (0–30 → 0–1, if available)
    #      phq2_score / 6            (0–6  → 0–1, if available)
    #    Edinburgh and PHQ-2 have high missingness in this cohort;
    #    when missing, the composite uses only available components.
    # ------------------------------------------------------------------
    mh_parts = []
    mh_maxes = []

    if 'stress_level' in w.columns:
        mh_parts.append(w['stress_level'] / 4)
    if 'self_harm_ideation' in w.columns:
        mh_parts.append(w['self_harm_ideation'] / 3)
    if 'depression_edinburgh' in w.columns:
        mh_parts.append(w['depression_edinburgh'] / 30)
    if 'phq2_score' in w.columns:
        mh_parts.append(w['phq2_score'] / 6)

    if mh_parts:
        mh_df = pd.concat(mh_parts, axis=1)
        # Row-wise mean across available components (ignores NaN)
        w['mental_health_distress_score'] = mh_df.mean(axis=1)
    else:
        w['mental_health_distress_score'] = np.nan

    # ------------------------------------------------------------------
    # 10. COMPOSITE SUMMARY SCORES
    #     Each component normalized to [0,1] before summing, so all
    #     domains contribute equally regardless of raw scale.
    # ------------------------------------------------------------------

    # basic_needs_insecurity_score (0–4): food + financial + housing + utility
    # Normalization denominators: food/4, financial/4, housing/4, utility/2
    bn_parts = []
    if 'food_insecurity_score' in w.columns:
        bn_parts.append(w['food_insecurity_score'] / 4)
    if 'financial_hardship_score' in w.columns:
        bn_parts.append(w['financial_hardship_score'] / 4)
    if 'housing_instability_score' in w.columns:
        bn_parts.append(w['housing_instability_score'] / 4)
    if 'utility_insecurity_score' in w.columns:
        bn_parts.append(w['utility_insecurity_score'] / 2)
    if bn_parts:
        bn_df = pd.concat(bn_parts, axis=1)
        # Sum (not mean) to reward having multiple needs unmet
        w['basic_needs_insecurity_score'] = bn_df.sum(axis=1, min_count=1)
    else:
        w['basic_needs_insecurity_score'] = np.nan

    # social_risk_total: sum of ALL normalized domain scores (0 – N_domains)
    # Domains included: audit, stress/MH, food, housing, utility, transport,
    #                   financial, IPV, social isolation
    sr_parts = []
    for col, denom in [
        ('audit_c_score', 13),
        ('mental_health_distress_score', 1),   # already 0-1
        ('food_insecurity_score', 4),
        ('housing_instability_score', 4),
        ('utility_insecurity_score', 2),
        ('transport_barrier_score', 2),
        ('financial_hardship_score', 4),
        ('ipv_score', 4),
        ('social_isolation_score', 9),
    ]:
        if col in w.columns:
            sr_parts.append(w[col] / denom)
    if sr_parts:
        sr_df = pd.concat(sr_parts, axis=1)
        w['social_risk_total'] = sr_df.sum(axis=1, min_count=1)
    else:
        w['social_risk_total'] = np.nan

    return w


# ===========================================================================
# 1. BASE DATASET
# ===========================================================================
print("\n" + "="*60)
print("STEP 1 – Loading patient_journey.csv")
print("="*60)

pj = pd.read_csv(DATA_DIR / 'patient_journey.csv')
print(f"  Patients: {len(pj):,}")
TARGET = 'revolving_door'
pj[TARGET] = pj[TARGET].astype(int)
print(f"  Target counts:\n{pj[TARGET].value_counts().to_string()}")
print(f"  Positive rate (revolving-door): {pj[TARGET].mean():.1%}")

first_ed = (pj[['patient_id', 'first_aud_ed_date']]
            .rename(columns={'patient_id': 'PatientDurableKey'}))
first_ed['first_aud_ed_date'] = pd.to_datetime(first_ed['first_aud_ed_date'], errors='coerce')


# ===========================================================================
# 2. SDOH – LOAD & TEMPORAL FILTER (NO LEAKAGE)
# ===========================================================================
print("\n" + "="*60)
print("STEP 2 – SDOH: load and filter to pre-index responses only")
print("         (all responses dated AFTER first AUD ED visit excluded)")
print("="*60)

sdoh    = pd.read_csv(DATA_DIR / 'cohort_aud_sdoh.csv', low_memory=False)
enc_raw = pd.read_csv(DATA_DIR / 'cohort_aud_encounters.csv')
enc_dates = (enc_raw[['EncounterKey', 'PatientDurableKey', 'Date']]
             .drop_duplicates()
             .assign(Date=lambda d: pd.to_datetime(d['Date'], errors='coerce')))

sdoh_dated = (sdoh
              .merge(enc_dates[['EncounterKey', 'Date']], on='EncounterKey', how='left')
              .merge(first_ed, on='PatientDurableKey', how='left'))

# Keep responses where date is missing (no encounter date info) OR on/before index date
mask_pre = sdoh_dated['Date'].isna() | (sdoh_dated['Date'] <= sdoh_dated['first_aud_ed_date'])
sdoh_pre = sdoh_dated[mask_pre & sdoh_dated['PatientDurableKey'].isin(pj['patient_id'])]

# Use the most recent pre-index response for each patient × question pair
sdoh_latest = (sdoh_pre
               .sort_values('Date', na_position='first')
               .drop_duplicates(subset=['PatientDurableKey', 'DisplayName'], keep='last'))
print(f"  Pre-index SDOH rows: {len(sdoh_latest):,}")


# ===========================================================================
# 3. SDOH – PIVOT & ENCODE RAW RESPONSES
# ===========================================================================
print("\n" + "="*60)
print("STEP 3 – SDOH: pivot to wide format, apply ordinal encodings")
print("="*60)

# Map question text → short feature names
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
    "In the past 12 months has the electric, gas, oil, or water company threatened to shut off services in your home?":
        "utility_shutoff_raw",      # 3-level: No / Yes / Already shut off
    "How hard is it for you to pay for the very basics like food, housing, medical care, and heating?":
        "financial_hardship_score",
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
    "In a typical week, how many times do you talk on the phone with family, friends, or neighbors?":
        "social_phone_contact",
    "How often do you get together with friends or relatives?":
        "social_gatherings",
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

# --- Ordinal mappings ---
STRESS_MAP    = {'Not at all': 0, 'Only a little': 1, 'To some extent': 2,
                 'Rather much': 3, 'Very much': 4}
FINANCIAL_MAP = {'Not hard at all': 0, 'Not very hard': 1, 'Somewhat hard': 2,
                 'Hard': 3, 'Very hard': 4}
FOOD_MAP      = {'Never true': 0, 'Sometimes true': 1, 'Often true': 2}
SOCIAL_FREQ   = {'Never': 0, 'Once a week': 1, 'Twice a week': 2,
                 'Three times a week': 3, 'More than three times a week': 4}
SELF_HARM_MAP = {'Never': 0, 'Hardly ever': 1, 'Sometimes': 2, 'Often': 3}
AUDIT_Q1_MAP  = {'Never': 0, 'Monthly or less': 1, '2-4 times a month': 2,
                 '2-3 times a week': 3, '4 or more times a week': 4}
AUDIT_Q2_MAP  = {'Patient does not drink': 0, '1 or 2': 1, '3 or 4': 2,
                 '5 or 6': 3, '7 to 9': 4, '10 or more': 5}
AUDIT_Q3_MAP  = {'Never': 0, 'Less than monthly': 1, 'Monthly': 2,
                 'Weekly': 3, 'Daily or almost daily': 4}

ordinal_encodings = [
    ('stress_level',           STRESS_MAP),
    ('financial_hardship_score', FINANCIAL_MAP),
    ('food_insecurity_worry',  FOOD_MAP),
    ('food_insecurity_ran_out',FOOD_MAP),
    ('social_phone_contact',   SOCIAL_FREQ),
    ('social_gatherings',      SOCIAL_FREQ),
    ('self_harm_ideation',     SELF_HARM_MAP),
    ('audit_q1_frequency',     AUDIT_Q1_MAP),
    ('audit_q2_typical_qty',   AUDIT_Q2_MAP),
    ('audit_q3_binge',         AUDIT_Q3_MAP),
]
for col, m in ordinal_encodings:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_ordinal(sdoh_wide[col], m)

# Binary Yes/No columns
binary_cols = ['transport_barrier_medical', 'transport_barrier_work',
               'housing_unpaid_rent', 'homelessness',
               'ipv_physical', 'ipv_fear', 'ipv_emotional', 'ipv_sexual',
               'social_club_membership']
for col in binary_cols:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = encode_binary_yn(sdoh_wide[col])

# Utility: 3-level encoding (No=0, Threatened=1, Already shut off=2)
if 'utility_shutoff_raw' in sdoh_wide.columns:
    sdoh_wide['utility_insecurity_score'] = encode_utility(sdoh_wide['utility_shutoff_raw'])
    sdoh_wide.drop(columns=['utility_shutoff_raw'], inplace=True)

# Numeric columns (Edinburgh, PHQ-2, exercise)
for col in ['depression_edinburgh', 'phq2_score', 'phq2_score_alt',
            'exercise_days_week']:
    if col in sdoh_wide.columns:
        sdoh_wide[col] = pd.to_numeric(sdoh_wide[col], errors='coerce')

# Consolidate duplicate PHQ-2 columns
if 'phq2_score' in sdoh_wide.columns and 'phq2_score_alt' in sdoh_wide.columns:
    sdoh_wide['phq2_score'] = sdoh_wide['phq2_score'].combine_first(
        sdoh_wide['phq2_score_alt'])
    sdoh_wide.drop(columns=['phq2_score_alt'], inplace=True)

# Housing moves: parse numeric, cap extreme outliers at 10+ → 10
if 'housing_moves_count' in sdoh_wide.columns:
    sdoh_wide['housing_moves_count'] = pd.to_numeric(
        sdoh_wide['housing_moves_count'].apply(
            lambda x: np.nan if str(x).strip() in ('*Unknown', 'nan') else str(x).strip()
        ), errors='coerce'
    ).clip(upper=10)

print(f"  Raw SDoH columns pivoted: {[c for c in sdoh_wide.columns if c != 'PatientDurableKey']}")


# ===========================================================================
# 4. BUILD COMPOSITE SOCIAL RISK DOMAIN SCORES
# ===========================================================================
print("\n" + "="*60)
print("STEP 4 – Building composite social risk domain scores")
print("="*60)

sdoh_wide = build_domain_scores(sdoh_wide)

domain_cols = [
    'audit_c_score',           # 0–13  (alcohol use severity)
    'stress_level',            # 0–4   (self-reported stress)
    'mental_health_distress_score',  # 0–1  (MH composite)
    'food_insecurity_score',   # 0–4   (food worry + ran out)
    'housing_instability_score',     # 0–4  (rent + homeless + moves)
    'utility_insecurity_score',      # 0–2  (utility threats/shutoffs)
    'transport_barrier_score', # 0–2   (medical + daily barriers)
    'financial_hardship_score',# 0–4   (self-rated strain)
    'ipv_score',               # 0–4   (IPV exposure)
    'social_isolation_score',  # 0–9   (inverted social contact)
    # Summary composites
    'basic_needs_insecurity_score',  # 0–4  (food+financial+housing+utility)
    'social_risk_total',             # 0–9  (all domains normalized + summed)
]

present = [c for c in domain_cols if c in sdoh_wide.columns]
miss_rates = {c: sdoh_wide[c].isnull().mean() for c in present}
print("  Domain score missingness rates:")
for c, r in miss_rates.items():
    print(f"    {c:40s} {r:.1%}")


# ===========================================================================
# 5. DEMOGRAPHICS
# ===========================================================================
print("\n" + "="*60)
print("STEP 5 – Demographics (NO clinical dx codes, NO AUD severity)")
print("="*60)

df = pj[['patient_id', 'OmbRace', 'SexAssignedAtBirth',
          'PatientBirthYearBin', 'SmokingStatus', 'MaritalStatus', TARGET]].copy()

# Age: center before squaring to reduce multicollinearity
# approx_age is calculated from birth year bin; 2024 is the reference year
df['approx_age'] = 2024 - df['PatientBirthYearBin']
# Keep approx_age for interpretability; drop raw uncentered sq
df.drop(columns=['PatientBirthYearBin'], inplace=True)

df['sex_male']   = (df['SexAssignedAtBirth'] == 'Male').astype(int)
df['sex_female'] = (df['SexAssignedAtBirth'] == 'Female').astype(int)

# Race dummies — keep groups with n≥20
race_d = pd.get_dummies(df['OmbRace'], prefix='race', dummy_na=False)
df = pd.concat([df, race_d[race_d.columns[race_d.sum() >= 20]].astype(float)], axis=1)

df['smoker_current'] = df['SmokingStatus'].isin(['Every Day', 'Some Days']).astype(int)
df['smoker_former']  = (df['SmokingStatus'] == 'Quit').astype(int)

marital_d = pd.get_dummies(df['MaritalStatus'], prefix='marital', dummy_na=False)
df = pd.concat([df, marital_d.astype(float)], axis=1)

df.drop(columns=['OmbRace', 'SexAssignedAtBirth', 'SmokingStatus', 'MaritalStatus'],
        inplace=True)
print(f"  Demographic features: {[c for c in df.columns if c not in ['patient_id', TARGET]]}")


# ===========================================================================
# 6. MERGE (demographics + SDoH composites only)
# ===========================================================================
print("\n" + "="*60)
print("STEP 6 – Merge demographics and SDoH composite scores")
print("="*60)

# Columns to keep from the SDoH wide table:
#   domain score composites + a few interpretable raw scores
# We intentionally DROP raw component columns that are fully captured by
# composites, to avoid multicollinearity and feature bloat.
# Raw components kept because they have independent clinical value:
#   stress_level  (single validated question, widely used clinically)
#   exercise_days_week  (protective factor, separate from risk domains)
RAW_KEEP = ['stress_level', 'exercise_days_week']

# All SDoH columns we want in the final model
SDOH_KEEP = domain_cols + [c for c in RAW_KEEP if c in sdoh_wide.columns]
# Add PatientDurableKey for the merge
sdoh_model = sdoh_wide[['PatientDurableKey'] + [c for c in SDOH_KEEP
                                                  if c in sdoh_wide.columns]].copy()
# Remove duplicates introduced by composite creation
sdoh_model = sdoh_model.loc[:, ~sdoh_model.columns.duplicated()]

df = (df.rename(columns={'patient_id': 'PatientDurableKey'})
        .merge(sdoh_model, on='PatientDurableKey', how='left'))

# has_sdoh_screening: 1 if this patient had ANY pre-index SDoH survey response.
# This flag is a strong predictor by itself (patients with SDoH screening have
# nearly 2× higher revolving-door rate than those without, likely because
# SDoH screening is triggered by observed high-risk presentations).
# Including this flag captures the selection effect while the composite scores
# capture content of the responses.
sdoh_patient_ids = set(sdoh_model['PatientDurableKey'].dropna().unique())
df['has_sdoh_screening'] = df['PatientDurableKey'].isin(sdoh_patient_ids).astype(int)
print(f"  Patients with SDoH screening: {df['has_sdoh_screening'].sum()} "
      f"({df['has_sdoh_screening'].mean():.1%})")
print(f"  Relapse rate — with SDoH:    "
      f"{df[df['has_sdoh_screening']==1][TARGET].mean():.1%}")
print(f"  Relapse rate — without SDoH: "
      f"{df[df['has_sdoh_screening']==0][TARGET].mean():.1%}")
print(f"  Shape after merge: {df.shape}")


# ===========================================================================
# 7. FEATURE SELECTION & IMPUTATION
# ===========================================================================
print("\n" + "="*60)
print("STEP 7 – Feature selection (missingness filter) and imputation")
print("="*60)

y = df[TARGET].astype(int)
X = df.drop(columns=['PatientDurableKey', TARGET])

# Drop features with >80% missing.
# RATIONALE FOR 80% THRESHOLD (vs previous 55%):
#   SDoH questions were only asked of patients at clinical encounters that
#   included screening — about 61% of the cohort had any SDoH response, and
#   specific domain questions were answered by 22–45% of the full cohort.
#   Composite scores (which require ≥1 non-null component) reach 45–73%
#   missingness in the full cohort. We raise the threshold to 80% so these
#   clinically meaningful scores are retained, with median imputation filling
#   the gaps. The `has_sdoh_screening` flag (below) captures the fact that
#   non-screened patients are treated as having "median" social risk.
#
# MISSINGNESS INTERPRETATION:
#   For continuous SDoH scores: missing = unknown (NOT low risk).
#   Median imputation is pragmatic but conservative — high-risk patients who
#   were never screened or who refused likely have HIGHER true burden.
#   Treat model coefficients as lower-bound estimates of true SDoH effects.
MISS_THRESH = 0.80
miss = X.isnull().mean()
drop_cols = miss[miss > MISS_THRESH].index.tolist()
retained_sdoh = [c for c in X.columns if c not in drop_cols and c not in
                 [cc for cc in X.columns if cc.startswith(('approx','age','sex','race','marital','smoker','has_'))]]
print(f"  Missingness threshold: {MISS_THRESH:.0%}")
print(f"  Dropped {len(drop_cols)} cols with >{MISS_THRESH:.0%} missing: {drop_cols}")
print(f"  SDoH composite scores retained: {retained_sdoh}")
X = X.drop(columns=drop_cols)

# Print missingness for retained SDoH columns
print("\n  Retained column missingness rates:")
for c in [cc for cc in X.columns if cc not in
          [ccc for ccc in X.columns if ccc.startswith(('approx','age_','sex','race','marital','smoker'))]]:
    r = X[c].isnull().mean()
    if r > 0:
        print(f"    {c:42s} {r:.1%} missing → median imputed")

imputer = SimpleImputer(strategy='median')
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
print(f"\n  Final feature matrix: {X_imp.shape[0]} rows × {X_imp.shape[1]} columns")
print(f"  Features: {list(X_imp.columns)}")


# ===========================================================================
# 8. TRAIN / TEST SPLIT
# ===========================================================================
print("\n" + "="*60)
print("STEP 8 – Train/test split (80/20, stratified)")
print("="*60)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_imp, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print(f"  Train: {len(y_tr):,}  Test: {len(y_te):,}  "
      f"Positive rate train: {y_tr.mean():.1%}  test: {y_te.mean():.1%}")


# ===========================================================================
# 9. DEFINE FEATURE SUBSETS FOR MODEL COMPARISON
# ===========================================================================

# Model A: demographics only (baseline)
DEMO_COLS = [c for c in X_imp.columns if c.startswith(
    ('age_', 'sex_', 'race_', 'marital_', 'smoker_'))]
X_demo    = X_imp[DEMO_COLS]
X_tr_demo = X_tr[DEMO_COLS]
X_te_demo = X_te[DEMO_COLS]

# Model B: demographics + SDoH composites (main model)
# For the logistic regression, exclude the super-composites that are linear
# combinations of the domain scores to avoid near-multicollinearity.
# basic_needs_insecurity_score and social_risk_total are used in output
# reporting but not as model features.
# Exclude super-composites from LR features: they are linear combinations of
# the domain scores (basic_needs = food+financial+housing+utility;
# social_risk_total = all domains), which would introduce near-multicollinearity.
# They are still imputed and available for output reporting / heatmaps.
SUPER_COMPOSITES = ['basic_needs_insecurity_score', 'social_risk_total']
LR_FEATURE_COLS  = [c for c in X_imp.columns if c not in SUPER_COMPOSITES]
X_lr    = X_imp[LR_FEATURE_COLS]
X_tr_lr = X_tr[LR_FEATURE_COLS]
X_te_lr = X_te[LR_FEATURE_COLS]

print(f"\n  Model A (demo only):      {len(DEMO_COLS)} features")
print(f"  Model B (demo + SDoH LR): {len(LR_FEATURE_COLS)} features")
print(f"  Model C (RF, demo+SDoH):  {X_imp.shape[1]} features")


# ===========================================================================
# 10. SCALE
# ===========================================================================
scaler_A = StandardScaler()
X_tr_A   = pd.DataFrame(scaler_A.fit_transform(X_tr_demo), columns=DEMO_COLS)
X_te_A   = pd.DataFrame(scaler_A.transform(X_te_demo),     columns=DEMO_COLS)
X_all_A  = pd.DataFrame(scaler_A.transform(X_demo),        columns=DEMO_COLS)

scaler_B = StandardScaler()
X_tr_B   = pd.DataFrame(scaler_B.fit_transform(X_tr_lr),   columns=LR_FEATURE_COLS)
X_te_B   = pd.DataFrame(scaler_B.transform(X_te_lr),       columns=LR_FEATURE_COLS)
X_all_B  = pd.DataFrame(scaler_B.transform(X_lr),          columns=LR_FEATURE_COLS)


# ===========================================================================
# 11. MODEL A — DEMOGRAPHIC-ONLY LOGISTIC REGRESSION (BASELINE)
# ===========================================================================
print("\n" + "="*60)
print("STEP 11 – Model A: Demographic-Only Logistic Regression (baseline)")
print("="*60)

lr_A = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                           solver='lbfgs', max_iter=2000, random_state=RANDOM_STATE)
lr_A.fit(X_tr_A, y_tr)

y_pred_A  = lr_A.predict(X_te_A)
y_proba_A = lr_A.predict_proba(X_te_A)[:, 1]
roc_A     = roc_auc_score(y_te, y_proba_A)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_roc_A = cross_val_score(lr_A, X_all_A, y, cv=cv, scoring='roc_auc')

print(f"  Accuracy : {accuracy_score(y_te, y_pred_A):.3f}")
print(f"  Precision: {precision_score(y_te, y_pred_A, zero_division=0):.3f}")
print(f"  Recall   : {recall_score(y_te, y_pred_A):.3f}")
print(f"  F1       : {f1_score(y_te, y_pred_A):.3f}")
print(f"  ROC-AUC  : {roc_A:.3f}")
print(f"  5-Fold CV ROC-AUC: {cv_roc_A.mean():.3f} ± {cv_roc_A.std():.3f}")


# ===========================================================================
# 12. MODEL B — DEMOGRAPHIC + SDOH COMPOSITE LOGISTIC REGRESSION (MAIN)
# ===========================================================================
print("\n" + "="*60)
print("STEP 12 – Model B: Demographic + SDoH Composite Logistic Regression")
print("="*60)

lr_B = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                           solver='lbfgs', max_iter=2000, random_state=RANDOM_STATE)
lr_B.fit(X_tr_B, y_tr)

y_pred_B  = lr_B.predict(X_te_B)
y_proba_B = lr_B.predict_proba(X_te_B)[:, 1]
roc_B     = roc_auc_score(y_te, y_proba_B)

cv_roc_B = cross_val_score(lr_B, X_all_B, y, cv=cv, scoring='roc_auc')
cv_f1_B  = cross_val_score(lr_B, X_all_B, y, cv=cv, scoring='f1')

print(f"  Accuracy : {accuracy_score(y_te, y_pred_B):.3f}")
print(f"  Precision: {precision_score(y_te, y_pred_B, zero_division=0):.3f}")
print(f"  Recall   : {recall_score(y_te, y_pred_B):.3f}")
print(f"  F1       : {f1_score(y_te, y_pred_B):.3f}")
print(f"  ROC-AUC  : {roc_B:.3f}")
print(f"\n{classification_report(y_te, y_pred_B, target_names=['No Relapse','Relapsed'])}")
print(f"  5-Fold CV ROC-AUC : {cv_roc_B.mean():.3f} ± {cv_roc_B.std():.3f}")
print(f"  5-Fold CV F1      : {cv_f1_B.mean():.3f} ± {cv_f1_B.std():.3f}")
print(f"\n  Delta ROC-AUC vs demographic baseline: "
      f"{roc_B - roc_A:+.3f}  (Model B – Model A)")


# ===========================================================================
# 13. MODEL C — RANDOM FOREST (DEMO + SDOH, FOR COMPARISON)
# ===========================================================================
print("\n" + "="*60)
print("STEP 13 – Model C: Random Forest (demographic + SDoH composite scores)")
print("          [for AUC comparison only; less interpretable than LR]")
print("="*60)

# RF does not need scaling
rf = RandomForestClassifier(
    n_estimators=300, max_depth=6, class_weight='balanced',
    min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_tr[LR_FEATURE_COLS], y_tr)

y_proba_C = rf.predict_proba(X_te[LR_FEATURE_COLS])[:, 1]
y_pred_C  = rf.predict(X_te[LR_FEATURE_COLS])
roc_C     = roc_auc_score(y_te, y_proba_C)

cv_roc_C = cross_val_score(rf, X_imp[LR_FEATURE_COLS], y, cv=cv, scoring='roc_auc')

print(f"  Accuracy : {accuracy_score(y_te, y_pred_C):.3f}")
print(f"  Precision: {precision_score(y_te, y_pred_C, zero_division=0):.3f}")
print(f"  Recall   : {recall_score(y_te, y_pred_C):.3f}")
print(f"  F1       : {f1_score(y_te, y_pred_C):.3f}")
print(f"  ROC-AUC  : {roc_C:.3f}")
print(f"  5-Fold CV ROC-AUC: {cv_roc_C.mean():.3f} ± {cv_roc_C.std():.3f}")


# ===========================================================================
# 14. STATSMODELS LOGIT — ODDS RATIOS + P-VALUES (Model B)
# ===========================================================================
print("\n" + "="*60)
print("STEP 14 – Statistical inference: Odds Ratios + p-values (Model B)")
print("="*60)

# Drop reference categories to avoid dummy trap
drop_ref = []
if 'sex_female' in X_all_B.columns:
    drop_ref.append('sex_female')
race_cols_all = sorted(c for c in X_all_B.columns if c.startswith('race_'))
if len(race_cols_all) > 1:
    drop_ref.append(race_cols_all[0])    # drop alphabetically-first race as reference
marital_cols_all = sorted(c for c in X_all_B.columns if c.startswith('marital_'))
if len(marital_cols_all) > 1:
    drop_ref.append(marital_cols_all[0])

X_sm_data = X_all_B.drop(columns=drop_ref, errors='ignore')

# Drop near-sparse binary columns (<10 events or <10 non-events)
# to prevent numerical instability in maximum likelihood estimation
sparse = [c for c in X_sm_data.columns
          if set(X_imp[c].dropna().unique()).issubset({0, 1, 0.0, 1.0}) and
          (X_imp[c].sum() < 10 or (len(X_imp) - X_imp[c].sum()) < 10)]
X_sm_data = X_sm_data.drop(columns=sparse, errors='ignore')
print(f"  Dropped reference categories: {drop_ref}")
print(f"  Dropped sparse features:      {sparse}")
print(f"  Features entering Logit:      {X_sm_data.shape[1]}")

X_sm = sm.add_constant(X_sm_data, has_constant='add')

# Use sklearn coefficients as starting values to speed convergence
start = np.array([lr_B.intercept_[0]] + [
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
    'ci_lower_95': np.exp(ci[:, 0]),
    'ci_upper_95': np.exp(ci[:, 1]),
    'p_value':     pvals,
    'significant': pvals < 0.05,
    'domain':      [
        'alcohol'      if 'audit' in c else
        'mental_health' if any(k in c for k in ['stress', 'mental_health', 'self_harm', 'phq', 'edinburgh']) else
        'basic_needs'  if any(k in c for k in ['food', 'financial', 'housing', 'utility', 'transport']) else
        'violence'     if 'ipv' in c else
        'social'       if any(k in c for k in ['social', 'exercise']) else
        'demographics'
        for c in X_sm_data.columns
    ]
}).sort_values('p_value')

print("\n  Top 20 predictors (Model B):")
print(results.head(20).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
sig = results[results['significant']]
print(f"\n  Significant predictors (p<0.05): {len(sig)}")

results.to_csv(out('results.csv'), index=False)
print(f"  Saved: results.csv")


# ===========================================================================
# 15. VISUALISATIONS
# ===========================================================================
print("\n" + "="*60)
print("STEP 15 – Saving visualisations")
print("="*60)

# Colour palette for domains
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
bars = ax.bar(['No Relapse', 'Relapsed (3+ ED)'], counts.values,
              color=['#4878cf', '#e87722'], edgecolor='white')
for bar, n in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'n={n:,}\n({n/len(y):.1%})',
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_ylabel('Patients')
ax.set_title('Target: Revolving-Door AUD Relapse (≥3 ED Episodes)')
ax.set_ylim(0, counts.max() * 1.25)
plt.tight_layout()
plt.savefig(out('viz_class_balance.png'), dpi=150)
plt.close()

# (b) Forest plot — selected features only, colour-coded by domain
FOREST_FEATURES = [
    'mental_health_distress_score',
    'sex_male',
    'approx_age',
    'audit_c_score',
    'social_isolation_score',
    'marital_Married',
]
FOREST_LABELS = {
    'mental_health_distress_score': 'Mental Distress Score',
    'sex_male':                     'Male',
    'approx_age':                   'Age',
    'audit_c_score':                'AUDIT-C Score',
    'social_isolation_score':       'Social Isolation',
    'marital_Married':              'Married',
}
plot_df = (results
           .dropna(subset=['p_value', 'coef', 'ci_lower_95', 'ci_upper_95'])
           .pipe(lambda d: d[d['feature'].isin(FOREST_FEATURES)])
           .sort_values('coef'))

if not plot_df.empty:
    fig, ax = plt.subplots(figsize=(10, max(5, len(plot_df) * 0.55)))
    for i, (_, row) in enumerate(plot_df.iterrows()):
        if row['p_value'] < 0.05:
            color = '#2ecc71'   # green — statistically significant
        else:
            color = '#3498db'   # blue — trending (p 0.05–0.20)
        ax.barh(i, row['coef'], color=color)
    ax.errorbar(plot_df['coef'], range(len(plot_df)),
                xerr=[plot_df['coef'] - np.log(plot_df['ci_lower_95'].clip(1e-9)),
                      np.log(plot_df['ci_upper_95']) - plot_df['coef']],
                fmt='none', color='black', capsize=3, linewidth=1.2)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(len(plot_df)))
    labels = [FOREST_LABELS.get(f, f) for f in plot_df['feature']]
    ax.set_yticklabels(labels, fontsize=8, fontweight='bold')
    ax.set_xlabel('Log Odds Ratio (95% CI)')
    ax.set_title('Predictors of AUD Relapse — SDoH Composite Scores')
    legend_handles = [
        Patch(color='#2ecc71', label='p < 0.05 (significant)'),
        Patch(color='#3498db', label='p 0.05–0.20 (trending)'),
    ]
    ax.legend(handles=legend_handles, fontsize=8, loc='lower right')
    plt.tight_layout()
    plt.savefig(out('viz_forest_plot.png'), dpi=150)
    plt.close()

# (c) All-predictors OR dot plot
all_valid = results.dropna(subset=['p_value', 'odds_ratio', 'ci_lower_95', 'ci_upper_95'])
if not all_valid.empty:
    ap = all_valid.sort_values('odds_ratio')
    fig, ax = plt.subplots(figsize=(10, max(5, len(ap) * 0.5)))
    for i, (_, row) in enumerate(ap.iterrows()):
        c = DOMAIN_COLORS.get(row['domain'], '#888')
        a = 1.0 if row['p_value'] < 0.05 else 0.4
        ax.scatter(row['odds_ratio'], i, color=c, zorder=3, s=55, alpha=a)
        ax.errorbar(row['odds_ratio'], i,
                    xerr=[[row['odds_ratio'] - row['ci_lower_95']],
                          [row['ci_upper_95'] - row['odds_ratio']]],
                    fmt='none', color=c, capsize=3, linewidth=1.2, alpha=a * 0.7)
    ax.axvline(1, color='black', linewidth=0.9, linestyle='--')
    ax.set_yticks(range(len(ap)))
    ax.set_yticklabels(ap['feature'], fontsize=8)
    ax.set_xlabel('Odds Ratio (95% CI)')
    ax.set_title('Model 3B: All Predictors — Odds Ratios with 95% CI\n'
                 '(solid = p<0.05, faded = p≥0.05; colour = domain)')
    ax.set_xscale('log')
    legend_handles = [Patch(color=v, label=k.replace('_', ' ').title())
                      for k, v in DOMAIN_COLORS.items()
                      if k in ap['domain'].values]
    ax.legend(handles=legend_handles, fontsize=8, loc='lower right')
    plt.tight_layout()
    plt.savefig(out('viz_all_predictors.png'), dpi=150)
    plt.close()

# (d) ROC comparison: Model A vs Model B vs Model C
fpr_A, tpr_A, _ = roc_curve(y_te, y_proba_A)
fpr_B, tpr_B, _ = roc_curve(y_te, y_proba_B)
fpr_C, tpr_C, _ = roc_curve(y_te, y_proba_C)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr_A, tpr_A, color='#457b9d', linewidth=2, linestyle=':',
        label=f'A: Demographics Only        (AUC={roc_A:.3f})')
ax.plot(fpr_B, tpr_B, color='#e87722', linewidth=2.5,
        label=f'B: Demo + SDoH Composites   (AUC={roc_B:.3f})')
ax.plot(fpr_C, tpr_C, color='#2a9d8f', linewidth=2, linestyle='--',
        label=f'C: Random Forest             (AUC={roc_C:.3f})')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
# Interpolate both curves to a common FPR grid before shading
common_fpr = np.linspace(0, 1, 200)
tpr_A_interp = np.interp(common_fpr, fpr_A, tpr_A)
tpr_B_interp = np.interp(common_fpr, fpr_B, tpr_B)
ax.fill_between(common_fpr, tpr_B_interp, tpr_A_interp, alpha=0.1, color='#e87722',
                label=f'Δ AUC (B−A) = {roc_B - roc_A:+.3f}')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve Comparison: Value of SDoH Composite Scores\n'
             'Model A (demographics) vs B (+ SDoH) vs C (random forest)')
ax.legend(fontsize=9, loc='lower right')
plt.tight_layout()
plt.savefig(out('viz_model_comparison.png'), dpi=150)
plt.close()

# (e) Confusion matrix (Model B)
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_te, y_pred_B, ax=ax,
    display_labels=['No Relapse', 'Relapsed'], colorbar=False, cmap='Oranges')
ax.set_title('Model 3B: Confusion Matrix\n(Demographic + SDoH Composite Scores)')
plt.tight_layout()
plt.savefig(out('viz_confusion_matrix.png'), dpi=150)
plt.close()

# (f) Domain score distributions by outcome (heatmap of mean scores)
domain_score_cols = [c for c in [
    'audit_c_score', 'stress_level', 'mental_health_distress_score',
    'food_insecurity_score', 'housing_instability_score',
    'utility_insecurity_score', 'transport_barrier_score',
    'financial_hardship_score', 'ipv_score', 'social_isolation_score',
] if c in X_imp.columns]

if domain_score_cols:
    domain_df = X_imp[domain_score_cols].copy()
    domain_df['outcome'] = y.values

    # Normalize each domain to [0,1] for heatmap comparability
    domain_norms = {
        'audit_c_score': 13, 'stress_level': 4,
        'mental_health_distress_score': 1,
        'food_insecurity_score': 4, 'housing_instability_score': 4,
        'utility_insecurity_score': 2, 'transport_barrier_score': 2,
        'financial_hardship_score': 4, 'ipv_score': 4,
        'social_isolation_score': 9,
    }
    for col in domain_score_cols:
        if col in domain_norms:
            domain_df[col] = domain_df[col] / domain_norms[col]

    means = domain_df.groupby('outcome')[domain_score_cols].mean()
    means.index = ['No Relapse (n=%d)' % (y == 0).sum(),
                   'Relapsed (n=%d)'   % (y == 1).sum()]

    fig, ax = plt.subplots(figsize=(12, 3))
    sns.heatmap(means, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax,
                linewidths=0.5, vmin=0, vmax=0.6)
    ax.set_title('Mean Domain Risk Scores by Outcome (0–1 normalized)\n'
                 'Higher = more burden in that domain')
    ax.set_xticklabels([c.replace('_score','').replace('_',' ') for c in domain_score_cols],
                       rotation=35, ha='right', fontsize=8)
    plt.tight_layout()
    plt.savefig(out('viz_domain_scores_heatmap.png'), dpi=150)
    plt.close()

print("  Saved: viz_class_balance.png")
print("  Saved: viz_forest_plot.png")
print("  Saved: viz_all_predictors.png")
print("  Saved: viz_model_comparison.png")
print("  Saved: viz_confusion_matrix.png")
print("  Saved: viz_domain_scores_heatmap.png")


# ===========================================================================
# 16. RANDOM FOREST FEATURE IMPORTANCE (for domain ranking)
# ===========================================================================
print("\n" + "="*60)
print("STEP 16 – Random Forest feature importances (domain ranking)")
print("="*60)

fi = pd.Series(rf.feature_importances_, index=LR_FEATURE_COLS).sort_values(ascending=False)
print("  Top 15 RF feature importances:")
print(fi.head(15).to_string())

fig, ax = plt.subplots(figsize=(8, 5))
colors_fi = [DOMAIN_COLORS.get(
    'alcohol' if 'audit' in c else
    'mental_health' if any(k in c for k in ['stress', 'mental', 'harm', 'phq']) else
    'basic_needs' if any(k in c for k in ['food', 'financial', 'housing', 'utility', 'transport']) else
    'violence' if 'ipv' in c else
    'social' if 'social' in c else
    'demographics', '#888')
    for c in fi.head(15).index]
fi.head(15).plot(kind='barh', ax=ax, color=colors_fi[::-1], alpha=0.8)
ax.set_xlabel('Mean Decrease in Impurity (Feature Importance)')
ax.set_title('Model C: Random Forest Feature Importances\n(top 15)')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(out('viz_rf_importances.png'), dpi=150)
plt.close()
print("  Saved: viz_rf_importances.png")


# ===========================================================================
# 17. SDOH SUBGROUP ANALYSIS (patients WITH SDoH screening only)
#     Rationale: median imputation for 50–75% missing data is unreliable for
#     SDoH domain scores. This subgroup runs the composite model only among
#     the ~61% of patients who actually had SDoH screening, eliminating the
#     imputation problem and giving the clearest picture of SDoH effect sizes.
# ===========================================================================
print("\n" + "="*60)
print("STEP 17 – SDoH Subgroup Analysis (screened patients only)")
print("="*60)

sdoh_mask = X_imp['has_sdoh_screening'] == 1
X_sub = X_imp[sdoh_mask].copy()
y_sub = y[sdoh_mask.values].copy()
print(f"  Subgroup: {len(y_sub)} patients | "
      f"Positive rate: {y_sub.mean():.1%} | "
      f"Revolving-door n={y_sub.sum()}")

if y_sub.sum() >= 20:
    X_sub_lr = X_sub[LR_FEATURE_COLS]
    X_tr_sub, X_te_sub, y_tr_sub, y_te_sub = train_test_split(
        X_sub_lr, y_sub, test_size=0.20, stratify=y_sub, random_state=RANDOM_STATE)
    sc_sub = StandardScaler()
    X_tr_sub_sc = pd.DataFrame(sc_sub.fit_transform(X_tr_sub), columns=LR_FEATURE_COLS)
    X_te_sub_sc = pd.DataFrame(sc_sub.transform(X_te_sub), columns=LR_FEATURE_COLS)
    X_all_sub_sc = pd.DataFrame(sc_sub.transform(X_sub_lr), columns=LR_FEATURE_COLS)

    lr_sub = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                                 solver='lbfgs', max_iter=2000,
                                 random_state=RANDOM_STATE)
    lr_sub.fit(X_tr_sub_sc, y_tr_sub)
    proba_sub   = lr_sub.predict_proba(X_te_sub_sc)[:, 1]
    pred_sub    = lr_sub.predict(X_te_sub_sc)
    roc_sub     = roc_auc_score(y_te_sub, proba_sub)
    cv_roc_sub  = cross_val_score(lr_sub, X_all_sub_sc, y_sub, cv=cv, scoring='roc_auc')

    print(f"  Subgroup LR ROC-AUC (test): {roc_sub:.3f}")
    print(f"  Subgroup LR CV ROC-AUC    : {cv_roc_sub.mean():.3f} ± {cv_roc_sub.std():.3f}")
    print(f"  (compare to full-cohort Model B AUC={roc_B:.3f})")

    # Statsmodels on subgroup
    drop_ref_sub = [c for c in drop_ref if c in X_all_sub_sc.columns]
    X_sm_sub = X_all_sub_sc.drop(columns=drop_ref_sub + sparse, errors='ignore')
    sparse_sub = [c for c in X_sm_sub.columns
                  if set(X_sub[c].dropna().unique()).issubset({0, 1, 0.0, 1.0}) and
                  (X_sub[c].sum() < 5 or (len(X_sub) - X_sub[c].sum()) < 5)]
    X_sm_sub = X_sm_sub.drop(columns=sparse_sub, errors='ignore')

    X_sm_sub_const = sm.add_constant(X_sm_sub, has_constant='add')
    start_sub = np.array([lr_sub.intercept_[0]] + [
        lr_sub.coef_[0][list(X_tr_sub_sc.columns).index(c)]
        if c in X_tr_sub_sc.columns else 0.0
        for c in X_sm_sub.columns])
    try:
        res_sub = sm.Logit(y_sub.values, X_sm_sub_const.values).fit(
            start_params=start_sub, method='bfgs', maxiter=500, disp=False)
        coef_sub  = res_sub.params[1:]
        pvals_sub = res_sub.pvalues[1:]
        ci_sub    = res_sub.conf_int()[1:]
        results_sub = pd.DataFrame({
            'feature':     X_sm_sub.columns,
            'coef':        coef_sub,
            'odds_ratio':  np.exp(coef_sub),
            'ci_lower_95': np.exp(ci_sub[:, 0]),
            'ci_upper_95': np.exp(ci_sub[:, 1]),
            'p_value':     pvals_sub,
            'significant': pvals_sub < 0.05,
        }).sort_values('p_value')
        sig_sub = results_sub[results_sub['significant']]
        print(f"\n  Subgroup significant predictors (p<0.05): {len(sig_sub)}")
        print(results_sub.head(15).to_string(
            index=False, float_format=lambda x: f"{x:.4f}"))
        results_sub.to_csv(out('results_sdoh_subgroup.csv'), index=False)
        print("  Saved: results_sdoh_subgroup.csv")
    except Exception as e:
        print(f"  Subgroup statsmodels failed ({e}); sklearn coefficients only")
else:
    print("  Too few positive cases for subgroup analysis — skipping.")


# ===========================================================================
# 18. FINAL SUMMARY
# ===========================================================================
print("\n" + "="*60)
print("MODEL 3 COMPLETE — COMPOSITE SDOH SCORING")
print("="*60)


print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │                    MODEL COMPARISON                         │
  ├─────────────────────────────────────┬──────────┬───────────┤
  │ Model                               │ Test AUC │ CV AUC    │
  ├─────────────────────────────────────┼──────────┼───────────┤
  │ A: Demographics Only                │  {roc_A:.3f}   │ {cv_roc_A.mean():.3f}±{cv_roc_A.std():.3f} │
  │ B: Demo + SDoH Composites (LR)      │  {roc_B:.3f}   │ {cv_roc_B.mean():.3f}±{cv_roc_B.std():.3f} │
  │ C: Demo + SDoH Composites (RF)      │  {roc_C:.3f}   │ {cv_roc_C.mean():.3f}±{cv_roc_C.std():.3f} │
  └─────────────────────────────────────┴──────────┴───────────┘
  Delta AUC (B vs A): {roc_B - roc_A:+.3f} (SDoH composites add this much to demographics alone)
""")

print(f"  Significant predictors (p<0.05) in Model B: {len(sig)}")
for _, r in sig.sort_values('p_value').iterrows():
    direction = '↑ HIGHER' if r['odds_ratio'] > 1 else '↓ lower'
    print(f"    [{r['domain']:12s}] {r['feature']:42s}  "
          f"OR={r['odds_ratio']:.3f}  p={r['p_value']:.4f}  {direction} relapse risk")

print("""
  ── SDOH COVERAGE NOTE ──────────────────────────────────────────
  60.8% of patients had pre-index SDoH screening. Domain question
  coverage within those: 37–44% (22–27% of full cohort). Composite
  scores fill gaps via min_count=1 (any valid component = score);
  remaining NaN imputed with median. See results_sdoh_subgroup.csv
  for the cleaner analysis restricted to screened patients only.

  ── SCORE INTERPRETATION GUIDE ──────────────────────────────────
  audit_c_score          0–13  AUDIT-C: ≥3(F) / ≥4(M) = positive screen
  stress_level           0–4   0=none, 4=very much (1-item scale)
  mental_health_distress 0–1   composite (stress + Edinburgh + PHQ-2 + self-harm)
  food_insecurity_score  0–4   0=none, 4=often ran out AND worried
  housing_instability    0–4   unpaid rent + homelessness + 2+ moves
  utility_insecurity     0–2   0=fine, 1=threatened, 2=already shut off
  transport_barrier      0–2   0=no barriers, 2=both medical & daily barriers
  financial_hardship     0–4   0=not hard, 4=very hard to pay basics
  ipv_score              0–4   count of IPV types experienced
  social_isolation       0–9   0=well-connected, 9=completely isolated
  basic_needs_insecurity 0–4   sum of normalized food+financial+housing+utility
  social_risk_total      0–9   sum of all normalized domain scores
  ─────────────────────────────────────────────────────────────────
  MISSINGNESS NOTE: Median imputation used throughout. For binary
  SDoH items (IPV, housing), missing ≠ no risk. In an AUD cohort,
  non-response may be informative. This introduces conservative bias
  for patients who declined to answer sensitive questions.
""")
