# -*- coding: utf-8 -*-
"""
IB9BW0 Analytics in Practice | Phase 2: Modelling and Evaluation

Input:  campaign_data.csv (52,000 x 21), next_campaign.csv (12,000 x 20)
Output: audit printed to stdout; figures and the recommendation file written to outputs/.

Design (see the group's modelling note and the decision log):
  * The campaign was randomised into three arms, so the object of interest is the
    INCREMENTAL visit probability: P(visit | e-mail) - P(visit | no e-mail), not
    P(visit) alone. A customer who would have visited anyway earns the campaign
    nothing, so a model of P(visit) alone cannot support a mailing decision.
  * The smallest sufficient statistic for the decision is the triple
    (p_Mens, p_Womens, p_No): profit is linear in the probabilities, so any
    collapsed version (one P(visit), one increment) loses what the argmax needs.
  * One model per family with the arm as a decision variable, not three models per
    arm: every row is used and the trees learn arm x customer interactions.
  * Four families are compared - logistic regression, a single tree, XGBoost and a
    random forest - plus a logistic regression with explicit arm x feature
    interactions, which is the interpretable way to allow heterogeneity.
  * Models are compared on the design-based (IPS) value computed out of fold on
    the training set; the test set is touched once.
  * next_campaign.csv: the 12,000 are Universal Plus's NEXT campaign, still to be
    decided. Its email_segment and spend columns are schema artefacts copied from
    the test campaign (spend is measured in the same two-week window as visit, so
    spend > 0 implies visit = 1). Neither is used as an input, and the file is not
    used to evaluate the model. The system outputs three counterfactual
    probabilities per customer and the action they imply.
  * Two evaluation curves answer different questions and only one is evidence of
    targeting. The captured-visits curve is an operational KPI: it counts every
    visitor, including the ones no e-mail would have moved, so a demand model can
    win it. The cumulative-uplift curve (treated minus control, ranked by
    predicted increment) is the targeting result, and the Qini coefficient
    summarises it.

Path: set AIP_DATA_DIR to the folder holding the two CSV files, or replace the
      placeholder below.
"""

import os
import warnings

# joblib workers are separate processes and do not inherit warning filters, so the
# filter has to travel in the environment; set it before sklearn is imported.
os.environ["PYTHONWARNINGS"] = "ignore"

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

# ----------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------
TRAIN_FILE = "campaign_data.csv"
DEPLOY_FILE = "next_campaign.csv"


def find_data_dir():
    """Folder that holds the two CSVs: AIP_DATA_DIR if usable, else look around.

    The two files ship next to the script, so the normal case needs no environment
    variable at all; AIP_DATA_DIR only exists for running the file from elsewhere.
    """
    env = os.environ.get("AIP_DATA_DIR")
    if env and all(os.path.isfile(os.path.join(env, f))
                   for f in (TRAIN_FILE, DEPLOY_FILE)):
        return env
    here = os.getcwd()
    candidates = [here, os.path.dirname(here),
                  os.path.join(here, "dataset"),
                  os.path.join(here, "assignment",
                               "IB9BW0_Group Assignment Files", "dataset")]
    if "__file__" in globals():
        root = os.path.dirname(os.path.abspath(__file__))
        candidates[:0] = [root, os.path.join(root, "dataset")]
    for c in candidates:
        if all(os.path.isfile(os.path.join(c, f))
               for f in (TRAIN_FILE, DEPLOY_FILE)):
            return c
    return env or here


DATA_DIR = find_data_dir()
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

COST_PER_EMAIL = 3.50        # board figure: cost of one campaign e-mail
SPEND_PER_VISIT = 93.0       # board figure: average spend of a visiting customer
MARGIN = 0.30                # board figure: gross margin on sales
VALUE_PER_VISIT = SPEND_PER_VISIT * MARGIN          # 27.9 -> the board's "about 28"
BREAKEVEN_PP = COST_PER_EMAIL / VALUE_PER_VISIT * 100   # 12.5pp

ARMS = ["Mens E-Mail", "Womens E-Mail", "No E-Mail"]
CONTROL = "No E-Mail"
# Level order for the reference coding: the control arm is the baseline, so its
# dummy is the one that gets dropped and every arm coefficient reads as "vs none".
ARM_LEVELS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]

SEED = 123
N_BOOT = 1000

SEG_BINS = [0, 100, 200, 350, 500, 750, 1000, np.inf]

MISSING_FLAGS = ["recency_missing", "age_missing", "satisfaction_missing"]

# The arm is a decision variable: it is a column the model may split on,
# not a customer attribute to be interpreted.
FEATURES = ["recency", "recency_missing", "purchase", "mens", "womens",
            "zip_area", "new_customer", "channel", "age", "age_missing",
            "dependent", "employed", "phone", "delivery", "marriage",
            "payment_card", "satisfaction_score", "satisfaction_missing",
            "email_segment"]
NUM_FEATURES = ["recency", "purchase", "age", "satisfaction_score"] + \
               ["mens", "womens", "new_customer", "dependent", "employed",
                "phone", "payment_card"] + MISSING_FLAGS
CAT_FEATURES = ["zip_area", "channel", "delivery", "marriage", "email_segment"]


# ----------------------------------------------------------------
# 2. Loading and the Phase 1 cleaning decisions
# ----------------------------------------------------------------
def check_data_dir():
    missing = [f for f in (TRAIN_FILE, DEPLOY_FILE)
               if not os.path.isfile(os.path.join(DATA_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"Could not find {', '.join(missing)} in DATA_DIR = {DATA_DIR!r}.\n"
            f"Put the two CSV files next to this script (the usual case), or set\n"
            f"AIP_DATA_DIR to the folder that holds them:\n"
            f'    export AIP_DATA_DIR="/path/to/dataset"')


def load(name):
    """Blank cells are the only missing marker; nothing else is turned into NaN."""
    return pd.read_csv(os.path.join(DATA_DIR, name),
                       keep_default_na=False, na_values=[""], dtype=str)


def parse_segment(df):
    """purchase_segment -> ordinal 1..7, rebuilt from the purchase amount."""
    return (pd.to_numeric(df["purchase"], errors="coerce")
            .pipe(lambda s: pd.cut(s, bins=SEG_BINS, labels=False, right=False)) + 1)


def segment_agreement(df):
    """Compare the published band with the band rebuilt from the amount.

    The two should agree for every row; any disagreement would mean the band is
    not a function of the amount, which is the only reason to keep both columns.
    """
    given = df["purchase_segment"].astype(str).str.extract(r"^(\d)\)")[0]
    built = parse_segment(df)
    ok = pd.to_numeric(given, errors="coerce") == built
    return float(ok.mean() * 100), int(ok.isna().sum())


def prepare(df, is_training):
    """Re-apply the Phase 1 decisions, then add email_segment as the decision variable.

    Nothing is imputed at this stage. recency / age / satisfaction_score keep
    their NaN so that the tree models can use missingness as information; the
    logistic regression imputes inside its own pipeline, so the imputation is
    fitted on training folds only.

    Variable types follow readme.txt:
      drop       account (constant 1 in both files), spend (measured after the
                 campaign, in the same two weeks as visit), purchase_segment
                 (a band of purchase, kept only as a cross-check)
      continuous recency, purchase, age, satisfaction_score
      binary     mens, womens, new_customer, dependent, employed, phone,
                 payment_card and the three *_missing flags - 0/1 as numbers,
                 which is exactly what a one-hot encoding of a two-level column
                 would produce, so nothing is lost
      nominal    zip_area, channel, delivery (1 home / 2 work / 3 multiple),
                 marriage (0 other / 1 married / 2 single), email_segment.
                 delivery and marriage carry integer codes but the codes have no
                 order or scale, so both are handled as categories, never as
                 numbers. satisfaction_score is ordinal 1..10 and stays numeric.
    """
    df = df.copy()
    ids = df.pop("Customer_ID")

    # zero variance
    if df["account"].nunique(dropna=False) == 1:
        df = df.drop(columns=["account"])

    # post-outcome variable: spend is measured in the same window as visit
    df = df.drop(columns=["spend"])

    # coarse copy of purchase: redundant with the continuous amount
    df["purchase"] = pd.to_numeric(df["purchase"], errors="coerce")
    df = df.drop(columns=["purchase_segment"])

    for c in ["recency", "age", "satisfaction_score"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["recency_missing"] = df["recency"].isna().astype(int)
    df["age_missing"] = df["age"].isna().astype(int)
    df["satisfaction_missing"] = df["satisfaction_score"].isna().astype(int)

    # blank is a valid level, not a mode to be filled
    for c in ["zip_area", "channel"]:
        df[c] = df[c].fillna("Unknown")

    # integer codes that are nominal categories, not quantities
    for c in ["delivery", "marriage"]:
        s = pd.to_numeric(df[c], errors="coerce").astype("Int64").astype(str)
        df[c] = s.replace({"<NA>": "Unknown", "nan": "Unknown"})

    # binary flags as float so that scikit-learn sees one numeric block
    for c in ["mens", "womens", "new_customer", "dependent",
              "employed", "phone", "payment_card"] + MISSING_FLAGS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")

    for c in NUM_FEATURES[:4]:
        df[c] = df[c].astype("float64")

    for c in CAT_FEATURES:
        df[c] = df[c].astype("category")

    if is_training:
        df["visit"] = pd.to_numeric(df["visit"]).astype(int)

    return df, ids


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ----------------------------------------------------------------
# 3. Preprocessing pipelines
# ----------------------------------------------------------------
def make_onehot(drop=None, categories="auto"):
    """Dense output so that every downstream model accepts the same matrix."""
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                         dtype=np.float64, drop=drop, categories=categories)


def explicit_categories(frame):
    """Category levels in a fixed order, so drop='first' drops the control arm.

    Without an explicit order scikit-learn drops the alphabetically first level,
    which for email_segment is 'Mens E-Mail' - the reference level would silently
    become the men's campaign and every coefficient would be read against it.
    """
    levels = []
    for c in CAT_FEATURES:
        if c == "email_segment":
            levels.append(ARM_LEVELS)
        else:
            levels.append(sorted(frame[c].astype(str).unique()))
    return levels


def prep_for_linear(drop=None, categories="auto"):
    """Linear model: imputation is unavoidable, so it is fitted inside the pipeline."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    return ColumnTransformer(
        [("num", num, NUM_FEATURES),
         ("cat", make_onehot(drop=drop, categories=categories), CAT_FEATURES)],
        sparse_threshold=1.0).set_output(transform="pandas")


def prep_for_trees():
    """Trees: NaN is passed through, never filled."""
    return ColumnTransformer(
        [("num", "passthrough", NUM_FEATURES), ("cat", make_onehot(), CAT_FEATURES)],
        sparse_threshold=1.0).set_output(transform="pandas")


# ----------------------------------------------------------------
# 4. Decision rule: three actions, one comparator
# ----------------------------------------------------------------
def expected_values(probs, p_control, value=VALUE_PER_VISIT, cost=COST_PER_EMAIL):
    """Expected profit per customer for each action, in pounds.

    None : organic visits only, no cost.
    Arm  : revenue at the arm's visit probability, minus the cost of the e-mail.
    """
    ev = pd.DataFrame({
        "Mens E-Mail": value * probs["Mens E-Mail"] - cost,
        "Womens E-Mail": value * probs["Womens E-Mail"] - cost,
        "No E-Mail": value * p_control,
    })
    return ev


def decide(probs, p_control, value=VALUE_PER_VISIT, cost=COST_PER_EMAIL):
    """Pick the action with the highest expected profit, and report its value."""
    ev = expected_values(probs, p_control, value, cost)
    action = ev.idxmax(axis=1)
    return action, ev.max(axis=1), ev


def value_of_actions(action, probs, value=VALUE_PER_VISIT, cost=COST_PER_EMAIL):
    """Expected profit per customer under a given (possibly constrained) policy."""
    ev = expected_values(probs, probs[CONTROL], value, cost)
    chosen = pd.Series(
        np.select([action.values == "Mens E-Mail", action.values == "Womens E-Mail"],
                  [ev["Mens E-Mail"].values, ev["Womens E-Mail"].values],
                  default=ev["No E-Mail"].values),
        index=action.index)
    return float(chosen.mean()), chosen


def quota_policy(probs, emails_per_arm=None, value=VALUE_PER_VISIT,
                 cost=COST_PER_EMAIL):
    """The same decision under a fixed allocation: exactly k e-mails to each arm.

    The client may insist on keeping the 1:1:1 design instead of trusting a
    model-driven mix. This is a scenario, not a statement about the file: pick the
    2k customers with the largest gain from any e-mail, then split them between
    the arms by their differential, respecting the cap on each arm.
    """
    n = len(probs[CONTROL])
    k = n // 3 if emails_per_arm is None else emails_per_arm
    p0 = probs[CONTROL]
    d_m = value * probs["Mens E-Mail"] - cost - value * p0
    d_w = value * probs["Womens E-Mail"] - cost - value * p0
    best_gain = pd.concat([d_m, d_w], axis=1).max(axis=1)
    chosen = best_gain.nlargest(min(2 * k, n)).index
    gap = (d_m - d_w).loc[chosen].sort_values(ascending=False)
    action = pd.Series(CONTROL, index=d_m.index)
    action.loc[gap.index[:k]] = "Mens E-Mail"
    action.loc[gap.index[k:2 * k]] = "Womens E-Mail"
    return action


def policy_value_model_implied(ev_by_customer):
    """Value of the policy under the model's own beliefs, in pounds per customer.

    Takes the per-customer maximum expected profit produced by decide().
    This is the number the business case is built on; it inherits any
    miscalibration, which is why it is checked against the design-based estimate.
    """
    return float(pd.Series(ev_by_customer).mean())


def policy_value_ips(action, y, arm_observed, value=VALUE_PER_VISIT,
                     cost=COST_PER_EMAIL, propensity=1.0 / 3.0):
    """Design-based value of a policy, using the known randomisation probability.

    Each customer contributes its realised outcome only when the policy agrees
    with the arm the customer actually received; the outcome is then reweighted
    by 1/propensity. Unbiased when assignment was random and customers do not
    interfere with each other. Unlike the model-implied value, it cannot reward a
    model for being overconfident, which is why it selects the final model.
    """
    matched = (action.values == arm_observed.values).astype(float)
    sent = (action.values != CONTROL).astype(float)
    reward = value * y.values * matched / propensity - cost * sent
    return reward


def bootstrap_ci(reward, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(reward)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        means[b] = reward[idx].mean()
    return float(reward.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ----------------------------------------------------------------
# 5. A logistic regression that can express heterogeneity
# ----------------------------------------------------------------
class ArmInteractedLogit(BaseEstimator, ClassifierMixin):
    """Logistic regression with the arm as a decision variable and arm x feature terms.

    The plain main-effects model is a fine producer of P(visit) but a poor producer
    of the increment: with a shared slope the predicted increment is a nearly
    fixed multiple of the baseline probability (correlation 0.99 on this data),
    so the customers it wants to e-mail are simply the ones who would have come
    anyway - the free riders. Adding one interaction block per treatment arm lets
    the effect of the e-mail depend on the customer, which is the whole point of
    targeting, while every term stays a coefficient that can be read and argued.

    The control arm is the reference: its dummy and its interaction block are
    omitted, so the design is [features, arm_M, arm_W, arm_M * features] with the
    same identifiable parameterisation a reference-coded model would have.
    """

    def __init__(self, C=0.1):
        self.C = C

    def _split(self, Z):
        cols = list(Z.columns)
        arm_cols = [c for c in cols if c.startswith("cat__email_segment_")]
        treat_cols = [c for c in arm_cols if not c.endswith(CONTROL)]
        other_cols = [c for c in cols if c not in arm_cols]
        return other_cols, treat_cols

    def _design(self, Z):
        O = Z[self.other_cols_].to_numpy(dtype=float)
        A = Z[self.treat_cols_].to_numpy(dtype=float)
        inter = np.hstack([A[:, [i]] * O for i in range(A.shape[1])])
        return np.hstack([O, A, inter])

    def fit(self, X, y):
        self.prep_ = prep_for_linear()
        Z = self.prep_.fit_transform(X)
        self.other_cols_, self.treat_cols_ = self._split(Z)
        self.clf_ = LogisticRegression(C=self.C, max_iter=3000)
        self.clf_.fit(self._design(Z), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._design(self.prep_.transform(X)))

    def predict(self, X):
        return self.clf_.predict(self._design(self.prep_.transform(X)))


# ----------------------------------------------------------------
# 6. Out-of-fold probabilities for every arm
# ----------------------------------------------------------------
def oof_arm_probabilities(model, X, y, arms=ARMS, n_splits=5, seed=42):
    """Score every training customer with a model that has not seen them.

    For each fold the model is fitted once and asked for its probability under
    all three arms, so the policy can be evaluated out of fold. The fold split is
    stratified by visit x arm, so every fold contains all three arms.
    """
    probs = {a: np.zeros(len(X)) for a in arms}
    strat = (y.astype(str) + "|" + X["email_segment"].astype(str)).values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, strat):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        for a in arms:
            Xa = X.iloc[te].copy()
            Xa["email_segment"] = a
            probs[a][te] = m.predict_proba(Xa)[:, 1]
    # keep the customer index on every score so that actions and outcomes align
    return {a: pd.Series(v, index=X.index) for a, v in probs.items()}


def predict_all_arms(model, X, arms=ARMS):
    probs = {}
    for a in arms:
        Xa = X.copy()
        Xa["email_segment"] = a
        probs[a] = pd.Series(model.predict_proba(Xa)[:, 1], index=X.index)
    return probs


def averaged_probability(probs):
    """P(visit) under random assignment: the outcome a random arm would reveal.

    A prediction for one arm can only be scored against customers who happened
    to receive that arm, so any single-score discrimination measure has to be
    averaged over the three arms first. This is the score behind every AUC,
    average precision and calibration number below.
    """
    return (probs["Mens E-Mail"] + probs["Womens E-Mail"] + probs[CONTROL]) / 3


def gain_table(model_probs, y, shares=(0.1, 0.2, 0.3)):
    """Share of visits captured when the top x% by predicted increment is e-mailed."""
    n = len(y)
    total = float(y.sum())
    rows = []
    for name, p in model_probs.items():
        tau = np.maximum(p["Mens E-Mail"].values, p["Womens E-Mail"].values) - p[CONTROL].values
        yv = y.values[np.argsort(-tau)]
        cum = np.cumsum(yv) / total
        row = {"model": name}
        for s in shares:
            k = max(int(s * n) - 1, 0)
            row[f"gain {int(s * 100)}%"] = round(cum[k] * 100, 1)
            row[f"lift {int(s * 100)}%"] = round(cum[k] / s, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def uplift_curve(tau, y, arm_observed, control=CONTROL):
    """Cumulative uplift curve of a ranking, and the Qini area under it.

    Walking down a ranking, the gain curve counts the visits it contains. This
    curve counts only the visits the e-mail caused: at every depth k it compares
    the visits observed among treated customers with the visits that would have
    happened among the same number of customers had none been treated. A customer
    who would have visited anyway therefore contributes to neither numerator,
    which is what makes the curve a targeting measure rather than a demand measure.

    The control group is reweighted by N_t(k)/N_c(k) because the design is 2:1
    treated to control; without the reweighting the curve would drift with the arm
    mix inside the ranked prefix instead of with the ranking itself.

    Q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k)   extra visits caused by treating
    Qini = mean over k of Q(k) / N            extra visits per customer, 0 = random
    """
    yv = np.asarray(y, dtype=float)
    treated = (np.asarray(arm_observed) != control).astype(float)
    order = np.argsort(-np.asarray(tau, dtype=float))
    yv, treated = yv[order], treated[order]
    y_t = np.cumsum(yv * treated)
    y_c = np.cumsum(yv * (1.0 - treated))
    n_t = np.cumsum(treated)
    n_c = np.cumsum(1.0 - treated)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(n_c > 0, y_t - y_c * n_t / np.where(n_c > 0, n_c, 1.0), 0.0)
    rate_t = y_t / np.maximum(n_t, 1.0)
    rate_c = y_c / np.maximum(n_c, 1.0)
    total = float(rate_t[-1] - rate_c[-1]) if len(q) else 0.0
    return {"q": q, "rate_t": rate_t, "rate_c": rate_c,
            "qini": float(np.mean(q)) / len(yv), "total_uplift": total}


def uplift_at(u, shares):
    """Uplift over control, as a probability fraction, at given coverage shares."""
    n = len(u["rate_t"])
    return [float(u["rate_t"][max(int(s * n) - 1, 0)] - u["rate_c"][max(int(s * n) - 1, 0)])
            for s in shares]


# ----------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------
def save_fig(fig, name):
    """Write one diagnostic figure and close it, so later plots stay separate."""
    fig_dir = os.path.join(OUT_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, name), dpi=150)
    plt.close(fig)


def pretty_name(name):
    """Drop the column-transformer prefix so rules read as business rules."""
    text = name.replace("num__", "").replace("cat__", "")
    text = text.replace("email_segment_", "arm: ")
    return text.replace("_", " ")


def main():
    check_data_dir()
    os.makedirs(OUT_DIR, exist_ok=True)

    section("0. Load and prepare")
    raw_train = load(TRAIN_FILE)
    raw_deploy = load(DEPLOY_FILE)
    train, _ = prepare(raw_train, True)
    deploy, deploy_ids = prepare(raw_deploy, False)
    print(f"training frame {train.shape}   deployment frame {deploy.shape}")
    print(f"positive rate {train['visit'].mean() * 100:.2f}%   "
          f"break-even increment {BREAKEVEN_PP:.1f}pp   "
          f"value per visit GBP {VALUE_PER_VISIT:.2f}")

    print("\nvariable types used by the models (readme.txt):")
    print("  continuous      recency, purchase, age, satisfaction_score -> median impute + scale")
    print("  binary 0/1      mens, womens, new_customer, dependent, employed, phone,")
    print("                  payment_card, *_missing -> numeric (same matrix as a dummy)")
    print("  nominal         zip_area, channel, delivery (1 home/2 work/3 multiple),")
    print("                  marriage (0 other/1 married/2 single), email_segment -> one-hot")
    print("                  the integer codes of delivery and marriage are labels, not quantities")
    print("  dropped         account (constant), spend (post-outcome),")
    print("                  purchase_segment (a band of purchase)")

    print(f"\naccount is constant at {raw_train['account'].nunique()} level(s) in the "
          f"training file and {raw_deploy['account'].nunique()} in the deployment file "
          f"-> no information, dropped.")
    agree, na = segment_agreement(raw_train)
    print(f"purchase_segment agrees with the band rebuilt from purchase for {agree:.2f}% "
          f"of rows ({na} unparseable) -> redundant with the continuous amount, dropped.")

    # Leakage check on the raw file, kept as evidence for the decision log.
    spend = pd.to_numeric(raw_train["spend"], errors="coerce").fillna(0)
    y_all = train["visit"].values
    print(f"\nLeakage check: spend>0 as a single predictor gives AUC "
          f"{roc_auc_score(y_all, (spend > 0).astype(int)):.4f} "
          f"and accuracy {((spend > 0).astype(int) == y_all).mean() * 100:.2f}%.")
    both = ((spend > 0) & (y_all == 0)).sum()
    print(f"  rows with spend>0 but visit=0: {both} -> spend>0 is equivalent to visit=1, "
          f"so spend is a post-outcome column and is excluded from every model.")
    print(f"  spend is still the source of the board's GBP {SPEND_PER_VISIT:.0f} figure: "
          f"mean spend among visitors is GBP {spend[y_all == 1].mean():.2f}.")

    print("\ndeployment-domain check (feature ranges, train vs next campaign):")
    for c in ["recency", "purchase", "age", "satisfaction_score"]:
        print(f"  {c:18s} train [{train[c].min():7.2f}, {train[c].max():7.2f}]   "
              f"deploy [{deploy[c].min():7.2f}, {deploy[c].max():7.2f}]")
    print(f"  satisfaction_score: {int(train['satisfaction_score'].min())} is the lowest "
          f"value observed in training but {int(deploy['satisfaction_score'].min())} "
          f"occurs in the deployment file -> keeps its numeric treatment, so an unseen")
    print("  low score is an extrapolation rather than a silently zeroed dummy.")

    # ---------------- split ----------------
    section("1. Split: 70/30, stratified by visit x arm")
    X = train[FEATURES]
    y = train["visit"]
    strat_key = y.astype(str) + "|" + X["email_segment"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=strat_key)
    print(f"train {X_train.shape}   test {X_test.shape}")
    print("\nshare of visits inside each arm (train / test):")
    for a in ARMS:
        tr = y_train[X_train["email_segment"] == a].mean() * 100
        te = y_test[X_test["email_segment"] == a].mean() * 100
        print(f"  {a:14s} {tr:5.2f}%  {te:5.2f}%")

    # ---------------- baselines ----------------
    section("2. Business baselines (design-based, from the randomised arms)")
    arm_rate = {a: float(y[X["email_segment"] == a].mean()) for a in ARMS}
    print("visit rate by arm:", {a: round(v * 100, 2) for a, v in arm_rate.items()})
    base = pd.DataFrame([
        {"policy": "no e-mail to anyone",
         "value": VALUE_PER_VISIT * arm_rate[CONTROL], "cost": 0.0},
        {"policy": "random three-way assignment",
         "value": VALUE_PER_VISIT * np.mean(list(arm_rate.values())),
         "cost": COST_PER_EMAIL * 2 / 3},
        {"policy": "best single creative to everyone (Mens)",
         "value": VALUE_PER_VISIT * arm_rate["Mens E-Mail"], "cost": COST_PER_EMAIL},
        {"policy": "best single creative to everyone (Womens)",
         "value": VALUE_PER_VISIT * arm_rate["Womens E-Mail"], "cost": COST_PER_EMAIL},
    ])
    base["net_per_customer"] = base["value"] - base["cost"]
    print(base.round(2).to_string(index=False))
    print("\narm-level increment against the control arm:")
    for a in ["Mens E-Mail", "Womens E-Mail"]:
        print(f"  {a:14s} {(arm_rate[a] - arm_rate[CONTROL]) * 100:+5.2f}pp "
              f"vs break-even {BREAKEVEN_PP:.1f}pp")

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    print(f"\nDummy (predict 'no visit'): accuracy {dummy.score(X_test, y_test) * 100:.2f}% "
          f"- {y_test.mean() * 100:.2f}% of customers do visit, so accuracy says nothing.")

    # ---------------- models ----------------
    section("3. Five models, tuned on the training set only")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    logreg = Pipeline([("prep", prep_for_linear()),
                       ("clf", LogisticRegression(max_iter=3000))])
    logreg_grid = GridSearchCV(
        logreg, {"clf__C": [0.1, 1.0, 10.0]},
        cv=cv, scoring="roc_auc", n_jobs=-1, error_score="raise")
    logreg_grid.fit(X_train, y_train)
    best_C = logreg_grid.best_params_["clf__C"]
    print(f"\nLogistic regression          best C={best_C}, "
          f"CV AUC {logreg_grid.best_score_:.4f}")

    tree = Pipeline([("prep", prep_for_trees()),
                     ("clf", DecisionTreeClassifier(random_state=SEED))])
    tree_grid = GridSearchCV(
        tree, {"clf__max_depth": [3, 4, 5, 6, 7], "clf__min_samples_leaf": [20, 50, 100]},
        cv=cv, scoring="roc_auc", n_jobs=-1, error_score="raise")
    tree_grid.fit(X_train, y_train)
    print(f"Decision tree                best {tree_grid.best_params_}, "
          f"CV AUC {tree_grid.best_score_:.4f}")

    # default settings first: the overfitting story the course asks for
    xgb_default = Pipeline([("prep", prep_for_trees()),
                            ("clf", XGBClassifier(
                                n_estimators=100, random_state=SEED, n_jobs=-1,
                                eval_metric="logloss", tree_method="hist"))])
    xgb_default.fit(X_train, y_train)

    xgb = Pipeline([("prep", prep_for_trees()),
                    ("clf", XGBClassifier(
                        n_estimators=100, random_state=SEED, n_jobs=-1,
                        eval_metric="logloss", tree_method="hist"))])
    xgb_grid = GridSearchCV(
        xgb, {"clf__max_depth": [2, 3, 4, 6], "clf__learning_rate": [0.05, 0.1, 0.3]},
        cv=cv, scoring="roc_auc", n_jobs=-1, error_score="raise")
    xgb_grid.fit(X_train, y_train)
    print(f"XGBoost                      best {xgb_grid.best_params_}, "
          f"CV AUC {xgb_grid.best_score_:.4f}")
    print(f"  default XGBoost CV AUC {cross_val_auc(xgb_default, X_train, y_train, cv):.4f} "
          f"(depth 6, learning rate 0.3)")

    rf = Pipeline([("prep", prep_for_trees()),
                   ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED,
                                                  n_jobs=-1))])
    rf_grid = GridSearchCV(
        rf, {"clf__min_samples_leaf": [10, 50], "clf__max_features": ["sqrt", 0.5]},
        cv=cv, scoring="roc_auc", n_jobs=-1, error_score="raise")
    rf_grid.fit(X_train, y_train)
    print(f"Random forest (check)        best {rf_grid.best_params_}, "
          f"CV AUC {rf_grid.best_score_:.4f}")

    # Plain main effects cannot express heterogeneity; the interaction block can,
    # and every term is still a readable coefficient.
    best_C_int, cv_int, grid_int = cv_auc_interacted(X_train, y_train, [0.05, 0.1, 0.3])
    print(f"Logistic + arm interactions  best C={best_C_int}, CV AUC {cv_int:.4f}")
    lin_int = ArmInteractedLogit(C=best_C_int).fit(X_train, y_train)

    models = {
        "Logistic regression": logreg_grid.best_estimator_,
        "Logistic + interactions": lin_int,
        "Decision tree": tree_grid.best_estimator_,
        "XGBoost": xgb_grid.best_estimator_,
        "Random forest": rf_grid.best_estimator_,
    }

    # The workshop's warning: a flexible model can score far better on the rows it
    # was fitted on than on rows it has never seen. Reported for every model, plus
    # the untuned XGBoost, so the size of the gap can be compared rather than assumed.
    print("\ntrain vs test discrimination (score = P(visit) under random assignment):")
    print(f"{'model':26s} {'train AUC':>10s} {'test AUC':>9s} {'gap':>7s}")
    for name, m in models.items():
        tr = roc_auc_score(y_train, averaged_probability(predict_all_arms(m, X_train)))
        te = roc_auc_score(y_test, averaged_probability(predict_all_arms(m, X_test)))
        print(f"{name:26s} {tr:10.4f} {te:9.4f} {tr - te:+7.4f}")
    tr_d = roc_auc_score(y_train, averaged_probability(predict_all_arms(xgb_default, X_train)))
    te_d = roc_auc_score(y_test, averaged_probability(predict_all_arms(xgb_default, X_test)))
    print(f"{'XGBoost (default)':26s} {tr_d:10.4f} {te_d:9.4f} {tr_d - te_d:+7.4f}")

    print("\nhow much heterogeneity does the linear model actually allow?")
    print("(correlation between the predicted Mens increment and the baseline probability)")
    for name in ["Logistic regression", "Logistic + interactions"]:
        p = predict_all_arms(models[name], X_test)
        tau_m = (p["Mens E-Mail"] - p[CONTROL]).values
        corr = float(np.corrcoef(tau_m, p[CONTROL].values)[0, 1])
        lo, hi = np.percentile(tau_m, [5, 95]) * 100
        print(f"  {name:26s} corr {corr:+.3f}   increment p5-p95 [{lo:+.1f}, {hi:+.1f}]pp")
    print(f"  the randomised arm difference is {(arm_rate['Mens E-Mail'] - arm_rate[CONTROL]) * 100:+.2f}pp")

    print("\ncriterion check: gini against entropy (depth 4, leaf 50)")
    crit_actions = {}
    for crit in ["gini", "entropy"]:
        t = Pipeline([("prep", prep_for_trees()),
                      ("clf", DecisionTreeClassifier(criterion=crit, max_depth=4,
                                                     min_samples_leaf=50,
                                                     random_state=SEED))]).fit(X_train, y_train)
        p = predict_all_arms(t, X_test)
        a_, e_, _ = decide({"Mens E-Mail": p["Mens E-Mail"],
                            "Womens E-Mail": p["Womens E-Mail"]}, p[CONTROL])
        crit_actions[crit] = a_
        print(f"  {crit:8s} test AUC {roc_auc_score(y_test, averaged_probability(p)):.4f}   "
              f"send rate {(a_ != CONTROL).mean() * 100:5.1f}%   "
              f"value GBP {policy_value_model_implied(e_):.2f}")
    print(f"  actions that differ between the two criteria: "
          f"{(crit_actions['gini'].values != crit_actions['entropy'].values).mean() * 100:.2f}%")
    print("  the two criteria rank candidate splits almost identically here, so the")
    print("  choice of impurity measure is not what limits a single tree - the limit is")
    print("  that the tree optimises the purity of visit, not the increment.")

    # ---------------- inside each model ----------------
    # Section 3 chose the models. This section opens them up, one parameter path
    # and one picture at a time, so that every choice above can be traced back to
    # something visible rather than to a single number in a grid result.
    section("3b. Inside each model: the tuning path, the rules, the weights")

    print("\ndecision tree: depth against training and cross-validated AUC")
    print("(min_samples_leaf held at 50 so that only depth moves)")
    depths = list(range(1, 16))
    tr_path, cv_path = [], []
    for d in depths:
        p = clone(tree_grid.best_estimator_).set_params(
            clf__max_depth=d, clf__min_samples_leaf=50)
        tr_path.append(roc_auc_score(
            y_train, p.fit(X_train, y_train).predict_proba(X_train)[:, 1]))
        cv_path.append(cross_val_auc(p, X_train, y_train, cv))
    best_d = depths[int(np.argmax(cv_path))]
    chosen_d = int(tree_grid.best_params_["clf__max_depth"])
    print(f"{'depth':>5s} {'train AUC':>10s} {'CV AUC':>8s}")
    for d, tr, cvv in zip(depths, tr_path, cv_path):
        mark = ""
        if d == chosen_d:
            mark += "  <- chosen by the grid"
        if d == best_d and d != chosen_d:
            mark += "  <- highest CV"
        print(f"{d:5d} {tr:10.3f} {cvv:8.3f}{mark}")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(depths, tr_path, marker="o", color="#c0392b", label="training set")
    ax.plot(depths, cv_path, marker="o", color="#2471a3", label="5-fold cross-validation")
    ax.axhline(0.5, ls="--", color="grey", lw=1, label="random guessing (AUC 0.5)")
    ax.axvline(chosen_d, ls=":", color="grey", lw=1.2, label=f"depth chosen ({chosen_d})")
    ax.set_xlabel("maximum depth of the tree")
    ax.set_ylabel("AUC")
    ax.set_title("Decision tree: where depth stops buying generalisation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "tree_depth_curve.png")
    print("  the two curves separate after the marked depth: the extra depth is")
    print("  memory of the training rows, not a better ranking of new ones.")

    print("\nthe tree's first three levels: rules, not coefficients")
    tree_pipe = tree_grid.best_estimator_
    tree_names = [str(x) for x in tree_pipe.named_steps["prep"].get_feature_names_out()]
    tree_disp = [pretty_name(n) for n in tree_names]
    print(export_text(tree_pipe.named_steps["clf"], feature_names=tree_disp,
                      max_depth=3, decimals=2))

    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(tree_pipe.named_steps["clf"], max_depth=3, feature_names=tree_disp,
              class_names=["no visit", "visit"], filled=True, rounded=True,
              proportion=True, fontsize=8, ax=ax)
    fig.tight_layout()
    save_fig(fig, "tree_top3.png")
    print("  read the root split, not the leaves: it separates 'who visits at all',")
    print("  which is the same question the e-mail already answers for the whole arm.")

    print("\nwhich column wins the top box? (best single split, entropy gain)")
    prep_t = clone(tree_pipe.named_steps["prep"]).fit(X_train)
    Z_t = prep_t.transform(X_train)
    Z_t = np.asarray(Z_t, dtype=float)
    rows = []
    for j, nm in enumerate(tree_disp):
        stump = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=SEED)
        stump.fit(Z_t[:, [j]], y_train)
        t = stump.tree_
        if t.node_count == 1:
            rows.append({"feature": nm, "cut": np.nan, "info_gain": 0.0})
        else:
            n = t.n_node_samples
            gain = t.impurity[0] - (n[1] * t.impurity[1] + n[2] * t.impurity[2]) / n[0]
            rows.append({"feature": nm, "cut": float(t.threshold[0]),
                         "info_gain": float(gain)})
    ig = pd.DataFrame(rows).sort_values("info_gain", ascending=False)
    print(ig.head(10).round(4).to_string(index=False))
    print("  a stump only sees one column at a time, so this is the value of the very")
    print("  first split - which is why the root is a customer attribute, not the arm.")

    print("\nlogistic regression: C against training and cross-validated AUC")
    print(f"{'C':>8s} {'train AUC':>10s} {'CV AUC':>8s}")
    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        p = clone(logreg_grid.best_estimator_).set_params(clf__C=C)
        tr = roc_auc_score(y_train, p.fit(X_train, y_train).predict_proba(X_train)[:, 1])
        cvv = cross_val_auc(p, X_train, y_train, cv)
        mark = "  <- chosen" if abs(C - best_C) < 1e-12 else ""
        print(f"{C:8.3f} {tr:10.3f} {cvv:8.3f}{mark}")
    print("  C only trades bias for variance; no value of C lets a main-effects")
    print("  model give the same customer a different increment per arm.")

    print("\nXGBoost: learning rate against depth (5-fold mean AUC)")
    res_x = pd.DataFrame(xgb_grid.cv_results_)
    tab_x = res_x.pivot_table(index="param_clf__learning_rate",
                              columns="param_clf__max_depth",
                              values="mean_test_score").round(4)
    tab_x.index.name, tab_x.columns.name = "learning rate", "max depth"
    print(tab_x.to_string())

    print("\nrandom forest: leaf size against features per split (5-fold mean AUC)")
    res_r = pd.DataFrame(rf_grid.cv_results_)
    tab_r = res_r.pivot_table(index="param_clf__min_samples_leaf",
                              columns="param_clf__max_features",
                              values="mean_test_score").round(4)
    tab_r.index.name, tab_r.columns.name = "min samples leaf", "max features"
    print(tab_r.to_string())

    # ---------------- read the linear model ----------------
    section("4. What the linear model says (reference coding, control arm as baseline)")
    cats = explicit_categories(train)
    lin_prep = prep_for_linear(drop="first", categories=cats)
    Z_lin = lin_prep.fit_transform(X_train)
    lin = LogisticRegression(C=best_C, max_iter=3000).fit(Z_lin, y_train)
    coef = pd.Series(lin.coef_[0], index=list(Z_lin.columns))
    print("arm coefficients, probability scale: log-odds relative to No E-Mail")
    for a in ["Mens E-Mail", "Womens E-Mail"]:
        k = "cat__email_segment_" + a
        print(f"  {a:14s} beta {coef[k]:+.4f}   odds ratio {np.exp(coef[k]):.2f}   "
              f"(odds of a visit vs the no-e-mail arm)")
    print("  a coefficient is one number for the whole arm, which is exactly the")
    print("  limitation: it says the campaign works on average, not on whom.")
    print("\nlargest standardised coefficients among the customer attributes:")
    attrs = coef.drop([c for c in coef.index if c.startswith("cat__email_segment_")])
    for k, v in attrs.abs().sort_values(ascending=False).head(8).items():
        print(f"  {k:44s} {attrs[k]:+.4f}")
    print("  continuous columns are scaled, so these are per standard deviation;")
    print("  0/1 columns are scaled too, so a coefficient is not a per-unit change.")

    # The same numbers as a picture. Left panel: the arm moves everyone by one
    # amount. Right panel: the attributes decide who starts high. That asymmetry
    # is the visual version of "a main-effects model cannot personalise an arm".
    arm_vals = [coef["cat__email_segment_Mens E-Mail"],
                coef["cat__email_segment_Womens E-Mail"]]
    attrs_c = coef.drop([c for c in coef.index if c.startswith("cat__email_segment_")])
    attrs_top = attrs_c.reindex(attrs_c.abs().sort_values(ascending=False).index)[:12][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6),
                             gridspec_kw={"width_ratios": [1, 3.2]})
    axes[0].barh(["Mens", "Womens"], arm_vals, color="#7d3c98", height=0.45)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_title("one coefficient per arm")
    axes[0].set_xlabel("log-odds vs No E-Mail")
    axes[0].tick_params(labelsize=9)

    axes[1].barh(attrs_top.index, attrs_top.values,
                 color=["#c0392b" if v > 0 else "#2471a3" for v in attrs_top.values])
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_title("customer attributes: who is already likely to visit")
    axes[1].set_xlabel("coefficient (standardised where continuous)")
    axes[1].tick_params(labelsize=8)
    fig.tight_layout()
    save_fig(fig, "logreg_coefs.png")

    # ---------------- out-of-fold policy on the training set ----------------
    section("5. Choose the model on out-of-fold predictions (training set only)")
    oof = {}
    for name, m in models.items():
        print(f"  scoring out of fold: {name}")
        p = oof_arm_probabilities(m, X_train, y_train)
        action, ev = decide({"Mens E-Mail": p["Mens E-Mail"],
                             "Womens E-Mail": p["Womens E-Mail"]},
                            p[CONTROL])[0:2]
        reward_oof = policy_value_ips(action, y_train, X_train["email_segment"])
        _, ips_lo, ips_hi = bootstrap_ci(reward_oof)
        oof[name] = {"probs": p, "action": action, "ev": ev,
                     "implied": policy_value_model_implied(ev),
                     "ips": float(reward_oof.mean()),
                     "ips_lo": ips_lo, "ips_hi": ips_hi}

    print("\nout-of-fold policy value on the training set, by model:")
    print(f"{'model':26s} {'send rate':>10s} {'model-implied':>14s} {'design-based':>13s}")
    for name, d in oof.items():
        print(f"{name:26s} {(d['action'] != CONTROL).mean() * 100:9.1f}% "
              f"GBP {d['implied']:10.2f} GBP {d['ips']:10.2f}")

    print("\ncost sensitivity (XGBoost, out of fold): break-even shifts with the price of an e-mail")
    for c in [2.0, 3.5, 5.0, 7.0]:
        action_c, ev_c = decide({"Mens E-Mail": oof["XGBoost"]["probs"]["Mens E-Mail"],
                                "Womens E-Mail": oof["XGBoost"]["probs"]["Womens E-Mail"]},
                                oof["XGBoost"]["probs"][CONTROL], cost=c)[0:2]
        print(f"  cost GBP {c:.2f}  send rate {(action_c != CONTROL).mean() * 100:5.1f}%   "
              f"value GBP {policy_value_model_implied(ev_c):.2f} per customer")

    # selected on the design-based estimate: unlike the model-implied value,
    # it does not reward a model for being overconfident
    best_name = max(oof, key=lambda k: oof[k]["ips"])
    print(f"\nselected on the design-based estimate: {best_name}")

    # ---------------- final fit and the single test check ----------------
    section("6. Final fit, then the test set is used once")
    final = models[best_name]
    probs_te = predict_all_arms(final, X_test)
    action_te, ev_te, _ = decide(
        {"Mens E-Mail": probs_te["Mens E-Mail"],
         "Womens E-Mail": probs_te["Womens E-Mail"]}, probs_te[CONTROL])

    reward = policy_value_ips(action_te, y_test, X_test["email_segment"])
    ips_mean, ips_lo, ips_hi = bootstrap_ci(reward)
    implied = policy_value_model_implied(ev_te)
    print(f"\n{best_name} on the test set")
    print(f"  model-implied value   GBP {implied:.2f} per customer")
    print(f"  design-based (IPS)    GBP {ips_mean:.2f}  "
          f"95% CI [{ips_lo:.2f}, {ips_hi:.2f}] per customer")
    print(f"  send rate             {(action_te != CONTROL).mean() * 100:.1f}% of customers")
    print(f"  action mix            {action_te.value_counts().to_dict()}")

    print("\nthe other models under the same estimator, and the same test rows:")
    rows = []
    test_probs = {best_name: probs_te}
    for name, m in models.items():
        p = predict_all_arms(m, X_test)
        test_probs[name] = p
        a, e, _ = decide({"Mens E-Mail": p["Mens E-Mail"],
                          "Womens E-Mail": p["Womens E-Mail"]}, p[CONTROL])
        r = policy_value_ips(a, y_test, X_test["email_segment"])
        mean, lo, hi = bootstrap_ci(r)
        p_bar_m = (p["Mens E-Mail"] + p["Womens E-Mail"] + p[CONTROL]) / 3
        rows.append({"model": name,
                     "send_rate": round((a != CONTROL).mean() * 100, 1),
                     "implied": round(policy_value_model_implied(e), 2),
                     "ips": round(mean, 2), "ips_lo": round(lo, 2), "ips_hi": round(hi, 2),
                     "auc": round(roc_auc_score(y_test, p_bar_m), 4),
                     "brier": round(brier_score_loss(y_test, p_bar_m), 4)})
    comparison = pd.DataFrame(rows).sort_values("ips", ascending=False)
    print(comparison.to_string(index=False))
    print("  the spread in AUC is small while the spread in value is large: ranking")
    print("  the outcome and choosing whom to e-mail are different problems.")

    # ---------------- discrimination, calibration, gain ----------------
    section("7. How well does the score separate visitors?")
    # score that drives the decision (kept for the ledger)
    score_te = pd.Series(
        np.where(action_te == "Mens E-Mail", probs_te["Mens E-Mail"],
                 np.where(action_te == "Womens E-Mail", probs_te["Womens E-Mail"],
                          probs_te[CONTROL])), index=X_test.index)

    # A model can only be calibrated against outcomes observed under a random arm,
    # so the honest comparison is the prediction under random assignment.
    p_bar = (probs_te["Mens E-Mail"] + probs_te["Womens E-Mail"] + probs_te[CONTROL]) / 3
    print(f"AUC (random-assignment prediction)   {roc_auc_score(y_test, p_bar):.4f}")
    print(f"average precision                    {average_precision_score(y_test, p_bar):.4f} "
          f"(baseline {y_test.mean():.4f})")
    print(f"Brier score                          {brier_score_loss(y_test, p_bar):.4f}")
    print("  AUC and AP answer 'who visits', not 'who visits because of the e-mail'.")
    print("  They are reported for comparability with the workshop; the decision is")
    print("  judged below on the increment and on money.")

    print("\ncalibration by arm (predicted vs observed, same arm):")
    for a in ARMS:
        m = (X_test["email_segment"] == a).values
        print(f"  {a:14s} predicted {probs_te[a][m].mean() * 100:5.2f}%   "
              f"observed {y_test[m].mean() * 100:5.2f}%   n {m.sum():,}")

    fop, mpv = calibration_curve(y_test, p_bar, n_bins=10, strategy="quantile")
    print("\ncalibration (random-assignment prediction, deciles):")
    for a_, b_ in zip(mpv, fop):
        print(f"  predicted {a_ * 100:5.1f}%   observed {b_ * 100:5.1f}%")
    print("  calibration matters here because the rule multiplies a probability by")
    print(f"  GBP {VALUE_PER_VISIT:.2f}: a systematic bias moves the {BREAKEVEN_PP:.1f}pp "
          f"break-even and flips the decision.")

    print("\ncumulative gain and lift, ranked by predicted increment (max arm minus control):")
    tau = pd.Series(np.maximum(probs_te["Mens E-Mail"].values,
                               probs_te["Womens E-Mail"].values) - probs_te[CONTROL].values,
                    index=X_test.index)
    order = np.argsort(-tau.values)
    yv = y_test.values[order]
    cum = np.cumsum(yv) / yv.sum()
    for share in [0.1, 0.2, 0.3, float((action_te != CONTROL).mean())]:
        k = max(int(share * len(yv)) - 1, 0)
        print(f"  top {share * 100:5.1f}%  visits captured {cum[k] * 100:5.1f}%  "
              f"lift {cum[k] / share:4.2f}")

    # Same ranking exercise for every model, so the curves can be compared the way
    # the workshop compares them, rather than only reporting the winner.
    print("\nthe same three cut-offs across all models:")
    print(gain_table(test_probs, y_test).to_string(index=False))

    # The gain table above counts every visitor. This block counts only the
    # visitors the e-mail caused, which is the quantity a targeting decision buys;
    # the two tables together are the evidence for the design note in the header.
    print("\nuplift curve: ranked by predicted increment, any e-mail versus no e-mail")
    s_best = float((action_te != CONTROL).mean())
    uplift_scores = {}
    for name, p in test_probs.items():
        t_p = (np.maximum(p["Mens E-Mail"].values, p["Womens E-Mail"].values)
               - p[CONTROL].values)
        u = uplift_curve(t_p, y_test, X_test["email_segment"])
        uplift_scores[name] = (u, uplift_at(u, [0.1, 0.2, 0.3, s_best]))
    print(f"{'model':26s} {'Qini':>8s} {'@10%':>8s} {'@20%':>8s} {'@30%':>8s} {'@send':>8s}")
    for name in test_probs:
        q_, v_ = uplift_scores[name]
        print(f"{name:26s} {q_['qini']:8.4f} "
              + " ".join(f"{x * 100:6.1f}pp" for x in v_))
    u_best = uplift_scores[best_name][0]
    print("  Qini = average height of the cumulative-uplift curve divided by the number")
    print("  of customers, so it reads as extra visits per customer; 0.0000 means the")
    print(f"  ranking is no better than random. Sending to everyone gives "
          f"{u_best['total_uplift'] * 100:.2f}pp")
    print("  at full coverage, which is the same endpoint for every model - only the")
    print("  shape differs, and that shape is what the ranking is being judged on.")
    print("  the gain curve above answers 'how many visits', this answers 'do we find the")
    print("  customers the e-mail changes'; only the second is evidence of targeting.")

    print("\nvalidation in the segment the policy most wants to e-mail (top decile of predicted visit rate):")
    top = p_bar >= p_bar.quantile(0.90)
    for a in ARMS:
        m = (top & (X_test["email_segment"] == a)).values
        if m.sum():
            print(f"  {a:14s} predicted {probs_te[a][m].mean() * 100:5.1f}%   "
                  f"observed {y_test[m].mean() * 100:5.1f}%   n {m.sum():,}")

    sent_uplift = (np.maximum(probs_te["Mens E-Mail"], probs_te["Womens E-Mail"])
                   - probs_te[CONTROL])[action_te != CONTROL]
    print(f"\nsmallest-20% increment among the customers we e-mail: "
          f"{np.percentile(sent_uplift, 20) * 100:.1f}pp "
          f"(break-even {BREAKEVEN_PP:.1f}pp)")

    # ---------------- the two-by-two view at the operating point ----------------
    section("8. The two-by-two view: 'e-mail this customer' treated as the positive call")
    # The workshop reads the decision off a confusion matrix at a threshold. Two
    # things have to change here. First, the positive call is not "predicted to
    # visit" but "predicted to visit *because of* the e-mail", i.e. an increment
    # above break-even - exactly the rule decide() applies. Second, and less
    # obvious: the matrix can only be filled in for customers whose outcome was
    # observed under the action the policy chose. Everyone else received a
    # different arm, so their visit says nothing about the e-mail we recommended.
    sent_all = (action_te != CONTROL).values
    visited = y_test.values.astype(int)
    arm_test_v = X_test["email_segment"].values

    tn0, fp0, fn0, tp0 = confusion_matrix(visited, sent_all.astype(int), labels=[0, 1]).ravel()
    print("  computed naively over all customers, the matrix would read:")
    print(f"    TP {tp0:,}   FP {fp0:,}   FN {fn0:,}   TN {tn0:,}   "
          f"-> precision {tp0 / (tp0 + fp0) * 100:.1f}%")
    print("  but precision there is not a property of the policy: roughly two thirds of")
    print("  the customers it would e-mail were randomised into another arm, so their")
    print("  outcome cannot confirm or contradict the recommendation. The matrix is")
    print("  therefore built on the matched subsample only.")

    matched = action_te.values == arm_test_v
    y_m, s_m = visited[matched], sent_all[matched].astype(int)
    tn, fp, fn, tp = confusion_matrix(y_m, s_m, labels=[0, 1]).ravel()
    print(f"\n  matched subsample {matched.sum():,} of {len(visited):,} customers "
          f"({matched.mean() * 100:.1f}%) - the recommended action is the arm received")
    print(f"  true positive    e-mailed, visited          {tp:6,}")
    print(f"  false positive   e-mailed, did not visit    {fp:6,}")
    print(f"  false negative   not e-mailed, visited      {fn:6,}")
    print(f"  true negative    not e-mailed, no visit     {tn:6,}")
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    rec = tp / (tp + fn) if (tp + fn) else np.nan
    print(f"\n  precision {prec * 100:5.1f}%   recall {rec * 100:5.1f}%   "
          f"accuracy {(tp + tn) / len(y_m) * 100:5.1f}%")
    print(f"  the do-nothing classifier would score {(y_m == 0).mean() * 100:.1f}% accuracy "
          f"and capture none of the {y_m.sum():,} visits, so accuracy is not used to choose.")
    print("  recall is high because the positive call is 'the e-mail is worth sending',")
    print("  which is true for most visitors; the informative number is precision.")
    gross = VALUE_PER_VISIT * tp - COST_PER_EMAIL * (tp + fp)
    print(f"\n  gross contribution on this subsample GBP {gross:,.0f} = "
          f"{tp:,} visits x {VALUE_PER_VISIT:.2f} - {tp + fp:,} e-mails x {COST_PER_EMAIL:.2f}")
    print("  false positives are not pure waste - a share of them would have visited")
    print("  anyway; this figure therefore overstates the gain, and the incremental")
    print("  ledger in the next section removes those free riders. The design-based")
    print("  estimate in section 6 also charges for every e-mail, including the ones")
    print("  this subsample cannot see, so it is the conservative number to quote.")

    print("\nwhere the operating point sits (sweep on out-of-fold predictions, training set only):")
    print(f"{'threshold':>11s} {'send rate':>10s} {'TP':>6s} {'FP':>6s} {'FN':>6s} "
          f"{'design-based value':>20s}")
    p_sel = oof[best_name]["probs"]
    y_tr_v = y_train.values.astype(int)
    arm_tr_v = X_train["email_segment"].values
    for k in [0.4, 0.7, 1.0, 1.3, 1.6, 2.0]:
        a_k = decide({"Mens E-Mail": p_sel["Mens E-Mail"],
                      "Womens E-Mail": p_sel["Womens E-Mail"]},
                     p_sel[CONTROL], cost=COST_PER_EMAIL * k)[0]
        s_k = (a_k != CONTROL).values
        m_k = a_k.values == arm_tr_v
        _, fp_k, fn_k, tp_k = confusion_matrix(
            y_tr_v[m_k], s_k[m_k].astype(int), labels=[0, 1]).ravel()
        val_k = policy_value_ips(a_k, y_train, X_train["email_segment"]).mean()
        print(f"{BREAKEVEN_PP * k:9.1f}pp {s_k.mean() * 100:9.1f}% {tp_k:6,} {fp_k:6,} "
              f"{fn_k:6,}   GBP {val_k:6.2f}")
    print(f"\n  break-even = GBP {COST_PER_EMAIL:.2f} / GBP {VALUE_PER_VISIT:.2f} = "
          f"{BREAKEVEN_PP:.1f}pp. Value falls on both sides of 1.0x, so the rule was")
    print("  not tuned on the test set to flatter the selected model.")

    # ---------------- the three-by-two ledger ----------------
    section("9. The decision ledger: what the policy spends and earns")
    ledger_rows = []
    raw_cost, raw_rev, raw_inc, raw_free = [], [], [], []
    for a in ["Mens E-Mail", "Womens E-Mail", CONTROL]:
        m = action_te == a
        n = int(m.sum())
        pa = float(score_te[m].mean()) if n else np.nan
        p0 = float(probs_te[CONTROL][m].mean()) if n else np.nan
        cost = COST_PER_EMAIL * n if a != CONTROL else 0.0
        rev = VALUE_PER_VISIT * pa * n
        inc = VALUE_PER_VISIT * (pa - p0) * n if a != CONTROL else 0.0
        free = VALUE_PER_VISIT * p0 * n if a != CONTROL else 0.0
        # display rounded, totals taken from the unrounded values so that the
        # columns and the total agree to the pound
        ledger_rows.append({"action": a, "customers": n,
                            "predicted visit rate": round(pa * 100, 2) if n else None,
                            "predicted baseline": round(p0 * 100, 2) if n else None,
                            "cost GBP": round(cost, 0),
                            "revenue GBP": round(rev, 0),
                            "incremental GBP": round(inc, 0)})
        raw_cost.append(cost)
        raw_rev.append(rev)
        raw_inc.append(inc)
        raw_free.append(free)
    ledger = pd.DataFrame(ledger_rows)
    print(ledger.to_string(index=False))
    tot_cost, tot_rev, tot_inc = sum(raw_cost), sum(raw_rev), sum(raw_inc)
    print(f"\ntotal: cost GBP {tot_cost:,.0f}  revenue GBP {tot_rev:,.0f}  "
          f"incremental GBP {tot_inc:,.0f}")
    # revenue from the e-mailed customers that the control arm says would have
    # arrived unprompted: the free riders, valued at the same GBP 27.90 per visit
    sent_rev = sum(r for r, f in zip(raw_rev, raw_free) if f > 0)
    free_rider_share = sum(raw_free) / sent_rev if sent_rev else np.nan
    print(f"share of the revenue from e-mailed customers that would have happened anyway: "
          f"{free_rider_share * 100:.1f}%")

    # ---------------- stability ----------------
    section("10. Stability: does the recommendation move when the data move?")
    print("a) every model, refitted on a random 90% of the training rows:")
    print(f"   {'model':26s} {'actions changed':>16s} {'value before':>13s} {'after':>8s}")
    sub = X_train.sample(frac=0.90, random_state=7)
    for name, m in models.items():
        p_full = predict_all_arms(m, X_test)
        p_sub = predict_all_arms(clone(m).fit(sub, y_train.loc[sub.index]), X_test)
        a_full, e_full, _ = decide({"Mens E-Mail": p_full["Mens E-Mail"],
                                    "Womens E-Mail": p_full["Womens E-Mail"]}, p_full[CONTROL])
        a_sub, e_sub, _ = decide({"Mens E-Mail": p_sub["Mens E-Mail"],
                                  "Womens E-Mail": p_sub["Womens E-Mail"]}, p_sub[CONTROL])
        changed = (a_full.values != a_sub.values).mean() * 100
        print(f"   {name:26s} {changed:15.1f}% "
              f"GBP {policy_value_model_implied(e_full):8.2f} "
              f"GBP {policy_value_model_implied(e_sub):7.2f}")
    print("   a model whose actions do not move is stable; a model whose actions move")
    print("   is a model whose recommendation depends on which rows it happened to see.")
    print("   XGBoost subsamples columns and rows at 100% by default, so a seed change")
    print("   alone would not test it - the sample has to change, which is what this does.")

    print("\nb) single tree, retrained without 2% of the training rows:")
    sub2 = X_train.sample(frac=0.98, random_state=3)
    tree_alt = clone(tree_grid.best_estimator_).fit(sub2, y_train.loc[sub2.index])
    p_full = predict_all_arms(tree_grid.best_estimator_, X_test)
    a1, e1, _ = decide({"Mens E-Mail": p_full["Mens E-Mail"],
                        "Womens E-Mail": p_full["Womens E-Mail"]}, p_full[CONTROL])
    p_alt = predict_all_arms(tree_alt, X_test)
    a2, e2, _ = decide({"Mens E-Mail": p_alt["Mens E-Mail"],
                        "Womens E-Mail": p_alt["Womens E-Mail"]}, p_alt[CONTROL])
    changed = (a1.values != a2.values).mean() * 100
    print(f"   tuned tree: actions that change {changed:.1f}%; "
          f"value {policy_value_model_implied(e1):.2f} -> "
          f"{policy_value_model_implied(e2):.2f} GBP per customer")

    # the instability appears once the tree is allowed to grow until the leaves are pure
    deep = Pipeline([("prep", prep_for_trees()),
                     ("clf", DecisionTreeClassifier(random_state=SEED))])
    deep.fit(X_train, y_train)
    deep_alt = clone(deep).fit(sub2, y_train.loc[sub2.index])
    pd_full = predict_all_arms(deep, X_test)
    pd_alt = predict_all_arms(deep_alt, X_test)
    ad1 = decide({"Mens E-Mail": pd_full["Mens E-Mail"],
                  "Womens E-Mail": pd_full["Womens E-Mail"]}, pd_full[CONTROL])[0]
    ad2 = decide({"Mens E-Mail": pd_alt["Mens E-Mail"],
                  "Womens E-Mail": pd_alt["Womens E-Mail"]}, pd_alt[CONTROL])[0]
    print(f"   fully grown tree: {(ad1.values != ad2.values).mean() * 100:.1f}% of actions change")
    print("   the tuned tree is stable because of the depth limit; the depth limit is")
    print("   therefore a business control, not just a variance knob.")

    print("\nc) model-predicted arm increments vs the randomised difference:")
    for a in ["Mens E-Mail", "Womens E-Mail"]:
        pred_inc = float((probs_te[a] - probs_te[CONTROL]).mean() * 100)
        obs_inc = (arm_rate[a] - arm_rate[CONTROL]) * 100
        print(f"  {a:14s} predicted {pred_inc:+5.2f}pp   observed {obs_inc:+5.2f}pp")

    print("\nd) bootstrap 95% CI of the arm increment (is the arm average above break-even?):")
    for a in ["Mens E-Mail", "Womens E-Mail"]:
        mask_a = (X["email_segment"] == a).values
        mask_c = (X["email_segment"] == CONTROL).values
        ya, yc = y.values[mask_a], y.values[mask_c]
        rng = np.random.default_rng(SEED)
        diffs = np.array([rng.choice(ya, len(ya)).mean() - rng.choice(yc, len(yc)).mean()
                          for _ in range(N_BOOT)])
        lo, hi = np.percentile(diffs, [2.5, 97.5]) * 100
        print(f"  {a:14s} {(ya.mean() - yc.mean()) * 100:+5.2f}pp  "
              f"CI [{lo:+.2f}, {hi:+.2f}]  break-even {BREAKEVEN_PP:.1f}pp")
    print("  an interval that straddles break-even means the arm works on average but")
    print("  not enough to pay for itself on average - only targeted mailing does.")

    # ---------------- feature importance ----------------
    section("11. What the selected model relies on")
    if isinstance(final, Pipeline) and hasattr(final.named_steps["clf"], "feature_importances_"):
        names = final.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(final.named_steps["clf"].feature_importances_, index=names)
        print(imp.sort_values(ascending=False).head(12).round(3).to_string())
        print("\nIf a post-outcome or identifier column appears here, suspect a leak.")
    elif isinstance(final, ArmInteractedLogit):
        names = list(final.prep_.get_feature_names_out())
        O = len(final.other_cols_)
        labels = names[:O] + final.treat_cols_ + \
                 [f"{n} x {t}" for t in final.treat_cols_ for n in names[:O]]
        imp = pd.Series(final.clf_.coef_[0][:len(labels)], index=labels)
        print("largest |coefficient| (standardised features):")
        print(imp.abs().sort_values(ascending=False).head(12).to_string())
        print("\nThe interaction terms carry the targeting signal; on their own the")
        print("attribute terms only describe who visits, which is the free-rider problem.")
    elif isinstance(final, Pipeline) and hasattr(final.named_steps["clf"], "coef_"):
        names = final.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(final.named_steps["clf"].coef_[0], index=names)
        print("largest |coefficient| (standardised features):")
        print(imp.abs().sort_values(ascending=False).head(12).to_string())
    else:
        print("no impurity-based importance available for this model")

    # ---------------- deployment ----------------
    section("12. Recommendation for the 12,000 next-campaign customers")
    print("note: next_campaign.csv carries email_segment and spend because its schema is")
    print("copied from the test campaign; at decision time neither is known for these")
    print("customers, so the recommendation does not condition on them. The file is not")
    print("used to evaluate the model - visit is withheld there by design.")
    probs_dep = predict_all_arms(final, deploy[FEATURES])
    action_dep, ev_dep, _ = decide(
        {"Mens E-Mail": probs_dep["Mens E-Mail"],
         "Womens E-Mail": probs_dep["Womens E-Mail"]}, probs_dep[CONTROL])

    tau_dep = np.maximum(probs_dep["Mens E-Mail"].values,
                         probs_dep["Womens E-Mail"].values) - probs_dep[CONTROL].values
    rec = pd.DataFrame({
        "Customer_ID": deploy_ids.values,
        "p_visit_mens": probs_dep["Mens E-Mail"].values.round(4),
        "p_visit_womens": probs_dep["Womens E-Mail"].values.round(4),
        "p_visit_none": probs_dep[CONTROL].values.round(4),
        "predicted_increment_pp": (tau_dep * 100).round(2),
        "recommended_action": action_dep.values,
        "expected_profit_gbp": ev_dep.values.round(4),
    })
    print("\n" + rec["recommended_action"].value_counts().to_string())
    print(f"\nsend rate {(action_dep != CONTROL).mean() * 100:.1f}%")
    print(f"expected profit GBP {ev_dep.mean():.2f} per customer, "
          f"GBP {ev_dep.sum():,.0f} for the whole batch")
    rand_val = VALUE_PER_VISIT * np.mean(list(arm_rate.values())) - COST_PER_EMAIL * 2 / 3
    none_val = VALUE_PER_VISIT * arm_rate[CONTROL]
    print(f"compared with random three-way assignment: GBP {rand_val:.2f} per customer")
    print(f"compared with no e-mail: GBP {none_val:.2f} per customer")

    quota_action = quota_policy(probs_dep)
    quota_val, _ = value_of_actions(quota_action, probs_dep)
    print(f"\nif the client keeps the 1:1:1 allocation (4,000 e-mails per creative):")
    print(f"  expected profit GBP {quota_val:.2f} per customer "
          f"(GBP {quota_val - rand_val:+.2f} vs random, GBP {ev_dep.mean() - quota_val:.2f} less than free assignment)")
    print("  this is a scenario, not a claim about the file: it prices the design constraint.")

    out_csv = os.path.join(OUT_DIR, "next_campaign_recommendation.csv")
    rec.to_csv(out_csv, index=False)
    print(f"\nwritten: {out_csv}")

    # ---------------- figures ----------------
    section("13. Figures")
    write_figures(y_test, p_bar, probs_te, oof, X_test["email_segment"],
                  test_probs, best_name)

    return comparison


def cross_val_auc(model, X, y, cv):
    from sklearn.model_selection import cross_val_score
    return float(cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1).mean())


def cv_auc_interacted(X, y, Cs, n_splits=5, seed=42):
    """Manual cross-validation for the interacted model.

    scikit-learn's roc_auc scorer chooses its own column from predict_proba and
    does not recognise the custom estimator, so the folds are run by hand and the
    positive-class column is selected explicitly.
    """
    strat = (y.astype(str) + "|" + X["email_segment"].astype(str)).values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X, strat))
    scores = {}
    for C in Cs:
        aucs = []
        for tr, te in folds:
            m = ArmInteractedLogit(C=C).fit(X.iloc[tr], y.iloc[tr])
            aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
        scores[C] = float(np.mean(aucs))
    best = max(scores, key=scores.get)
    return best, scores[best], scores


def write_figures(y_test, p_bar, probs_te, oof, arm_test, test_probs, best_name):
    fig_dir = os.path.join(OUT_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 1. ROC and precision-recall
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fpr, tpr, _ = roc_curve(y_test, p_bar)
    axes[0].plot(fpr, tpr, label=f"AUC {roc_auc_score(y_test, p_bar):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC")
    axes[0].legend()
    prec, rec, _ = precision_recall_curve(y_test, p_bar)
    axes[1].plot(rec, prec, label=f"AP {average_precision_score(y_test, p_bar):.3f}")
    axes[1].axhline(y_test.mean(), ls="--", color="grey",
                    label=f"baseline {y_test.mean():.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "roc_pr.png"), dpi=150)
    plt.close(fig)

    # 2. targeting efficiency (visits captured) and cumulative uplift (persuadables)
    #    Left: how many visits the ranking captures - an operational KPI that mixes
    #    sure things with persuadables. Right: the treated-versus-control uplift at
    #    the same coverage - the only curve that shows whether the ranking finds the
    #    customers the e-mail actually changes.
    share = np.arange(1, len(y_test) + 1) / len(y_test)
    ref_uplift = float(y_test.values[(arm_test.values != CONTROL)].mean() -
                       y_test.values[(arm_test.values == CONTROL)].mean()) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    for name, p in test_probs.items():
        t = np.maximum(p["Mens E-Mail"].values, p["Womens E-Mail"].values) - p[CONTROL].values
        yv = y_test.values[np.argsort(-t)]
        cum = np.cumsum(yv) / yv.sum()
        axes[0].plot(share, cum, label=name, lw=1.9 if name == best_name else 1.2)
    axes[0].plot([0, 1], [0, 1], "--", color="grey", label="random targeting")
    axes[0].set_xlabel("Share of customers e-mailed (highest predicted increment first)")
    axes[0].set_ylabel("Share of all visits captured")
    axes[0].set_title("Cumulative visits captured (targeting efficiency)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    #    below ~5% coverage only a few hundred treated customers remain, so the
    #    running difference is dominated by small-sample noise; the panel therefore
    #    starts at 5% and lets the axis scale to the data.
    grid = np.searchsorted(share, np.linspace(0.05, 1.0, 60))
    for name, p in test_probs.items():
        t = np.maximum(p["Mens E-Mail"].values, p["Womens E-Mail"].values) - p[CONTROL].values
        u = uplift_curve(t, y_test, arm_test)
        axes[1].plot(share[grid], (u["rate_t"] - u["rate_c"])[grid] * 100,
                     label=name, lw=1.9 if name == best_name else 1.2)
    axes[1].plot([0, 1], [0, ref_uplift], "--", color="grey",
                 label="no targeting (flat uplift)")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Share of customers e-mailed (highest predicted increment first)")
    axes[1].set_ylabel("Uplift over control (percentage points)")
    axes[1].set_title("Cumulative uplift (who is persuadable)")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "uplift_and_gain.png"), dpi=150)
    plt.close(fig)

    # 3. expected profit against the cost of an e-mail
    costs = np.linspace(1.0, 8.0, 29)
    vals = []
    p = oof[best_name]["probs"]
    for c in costs:
        a_, e_ = decide({"Mens E-Mail": p["Mens E-Mail"],
                         "Womens E-Mail": p["Womens E-Mail"]}, p[CONTROL], cost=c)[0:2]
        vals.append(policy_value_model_implied(e_))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(costs, vals, marker="o", ms=3)
    ax.axvline(COST_PER_EMAIL, ls="--", color="grey")
    ax.set_xlabel("Cost of one e-mail (GBP)")
    ax.set_ylabel("Expected profit per customer (GBP)")
    ax.set_title("The decision survives a price rise")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "profit_vs_cost.png"), dpi=150)
    plt.close(fig)

    # 4. calibration
    fop, mpv = calibration_curve(y_test, p_bar, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.plot(mpv, fop, marker="o", label="averaged over arms")
    for a, mk in zip(ARMS, ["s", "^", "v"]):
        m_a = (arm_test == a).values
        f_a, p_a = calibration_curve(y_test[m_a], probs_te[a][m_a],
                                     n_bins=10, strategy="quantile")
        ax.plot(p_a, f_a, marker=mk, ls="none", alpha=0.75, label=f"within {a}")
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.02, 1.0)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_xlabel("Predicted probability of a visit")
    ax.set_ylabel("Observed share")
    ax.set_title("Calibration, including the segment we target")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "calibration.png"), dpi=150)
    plt.close(fig)

    print(f"figures written to {fig_dir}")


if __name__ == "__main__":
    # joblib can emit thousands of harmless "delayed should be used with Parallel"
    # notices from worker threads; the audit below is the output that matters.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comparison = main()
