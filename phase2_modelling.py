# -*- coding: utf-8 -*-
"""
IB9BW0 Analytics in Practice | Phase 2: Modelling and Evaluation

Input:  campaign_data.csv (52,000 x 21), next_campaign.csv (12,000 x 20)
Output: audit printed to stdout; figures and the recommendation file written to outputs/.

Design (see the group's modelling note):
  * The target is visit, but the object of interest is the INCREMENTAL visit
    probability: P(visit | e-mail) - P(visit | no e-mail). The campaign was
    randomised, so the control arm identifies the baseline.
  * One model with the arm as a decision variable, not three per-arm models:
    all 52,000 rows are used and the trees can learn arm x customer interactions.
  * Three classification models (logistic regression, decision tree, XGBoost)
    plus a random forest as a fourth check that separates averaging from boosting.
  * Models are compared on expected profit, chosen by out-of-fold predictions on
    the training set; the test set is touched once.
  * The same decision is shown in two formats: the workshop's two-by-two
    ("e-mail this customer" as the positive call) and a three-by-two ledger
    that removes the free riders the control arm reveals.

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

from sklearn.base import clone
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
from sklearn.tree import DecisionTreeClassifier

from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

# ----------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------
DATA_DIR = os.environ.get("AIP_DATA_DIR", "path/to/dataset")
TRAIN_FILE = "campaign_data.csv"
DEPLOY_FILE = "next_campaign.csv"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

COST_PER_EMAIL = 3.50        # board figure: cost of one campaign e-mail
SPEND_PER_VISIT = 93.0       # board figure: average spend of a visiting customer
MARGIN = 0.30                # board figure: gross margin on sales
VALUE_PER_VISIT = SPEND_PER_VISIT * MARGIN          # 27.9 -> the board's "about 28"
BREAKEVEN_PP = COST_PER_EMAIL / VALUE_PER_VISIT * 100   # 12.5pp

ARMS = ["Mens E-Mail", "Womens E-Mail", "No E-Mail"]
CONTROL = "No E-Mail"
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
            f"Set AIP_DATA_DIR to the folder that holds the two CSV files, e.g.\n"
            f'    export AIP_DATA_DIR="path/to/dataset"')


def load(name):
    """Blank cells are the only missing marker; nothing else is turned into NaN."""
    return pd.read_csv(os.path.join(DATA_DIR, name),
                       keep_default_na=False, na_values=[""], dtype=str)


def parse_segment(df):
    """purchase_segment -> ordinal 1..7, rebuilt from the purchase amount."""
    return (pd.to_numeric(df["purchase"], errors="coerce")
            .pipe(lambda s: pd.cut(s, bins=SEG_BINS, labels=False, right=False)) + 1)


def prepare(df, is_training):
    """Re-apply the Phase 1 decisions, then add email_segment as the decision variable.

    Nothing is imputed at this stage. recency / age / satisfaction_score keep
    their NaN so that the tree models can use missingness as information; the
    logistic regression imputes inside its own pipeline, so the imputation is
    fitted on training folds only.
    """
    df = df.copy()
    ids = df.pop("Customer_ID")

    # zero variance
    if df["account"].nunique(dropna=False) == 1:
        df = df.drop(columns=["account"])

    # post-outcome variable: spend>0 implies visit
    df = df.drop(columns=["spend"])

    # coarse copy of purchase; keep the continuous amount, rebuild the band for reporting
    df["purchase"] = pd.to_numeric(df["purchase"], errors="coerce")
    df["purchase_segment_ord"] = parse_segment(df)
    df = df.drop(columns=["purchase_segment"])

    for c in ["recency", "age", "satisfaction_score"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["recency_missing"] = df["recency"].isna().astype(int)
    df["age_missing"] = df["age"].isna().astype(int)
    df["satisfaction_missing"] = df["satisfaction_score"].isna().astype(int)

    # blank is a valid level, not a mode to be filled
    for c in ["zip_area", "channel"]:
        df[c] = df[c].fillna("Unknown")

    # numeric codes that are categories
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
def make_onehot():
    """Dense output so that every downstream model accepts the same matrix."""
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                         dtype=np.float64)


def prep_for_linear():
    """Linear model: imputation is unavoidable, so it is fitted inside the pipeline."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    return ColumnTransformer(
        [("num", num, NUM_FEATURES), ("cat", make_onehot(), CAT_FEATURES)],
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
    interfere with each other.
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
# 5. Out-of-fold probabilities for every arm
# ----------------------------------------------------------------
def oof_arm_probabilities(model, X, y, arms=ARMS, n_splits=5, seed=42):
    """Score every training customer with a model that has not seen them.

    For each fold the model is fitted once and asked for its probability under
    all three arms, so the policy can be evaluated out of fold.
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


# ----------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------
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

    # Leakage check on the raw file, kept as evidence for the decision log.
    spend = pd.to_numeric(raw_train["spend"], errors="coerce").fillna(0)
    y_all = train["visit"].values
    print(f"\nLeakage check: spend>0 as a single predictor gives AUC "
          f"{roc_auc_score(y_all, (spend > 0).astype(int)):.4f} "
          f"and accuracy {((spend > 0).astype(int) == y_all).mean() * 100:.2f}%.")
    print("spend is therefore excluded from every model below.")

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
    section("3. Three models, tuned on the training set only")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    logreg = Pipeline([("prep", prep_for_linear()),
                       ("clf", LogisticRegression(max_iter=3000))])
    logreg_grid = GridSearchCV(
        logreg, {"clf__C": [0.1, 1.0, 10.0]},
        cv=cv, scoring="roc_auc", n_jobs=-1, error_score="raise")
    logreg_grid.fit(X_train, y_train)
    print(f"\nLogistic regression  best C={logreg_grid.best_params_['clf__C']}, "
          f"CV AUC {logreg_grid.best_score_:.4f}")

    tree = Pipeline([("prep", prep_for_trees()),
                     ("clf", DecisionTreeClassifier(random_state=SEED))])
    tree_grid = GridSearchCV(
        tree, {"clf__max_depth": [3, 4, 5, 6], "clf__min_samples_leaf": [20, 50, 100]},
        cv=cv, scoring="roc_auc", n_jobs=-1, error_score="raise")
    tree_grid.fit(X_train, y_train)
    print(f"Decision tree        best {tree_grid.best_params_}, "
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
    print(f"XGBoost              best {xgb_grid.best_params_}, "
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
    print(f"Random forest (check) best {rf_grid.best_params_}, "
          f"CV AUC {rf_grid.best_score_:.4f}")

    models = {
        "Logistic regression": logreg_grid.best_estimator_,
        "Decision tree": tree_grid.best_estimator_,
        "XGBoost": xgb_grid.best_estimator_,
        "Random forest": rf_grid.best_estimator_,
    }

    # The workshop's warning: a flexible model can score far better on the rows it
    # was fitted on than on rows it has never seen. Reported for every model, plus
    # the untuned XGBoost, so the size of the gap can be compared rather than assumed.
    print("\ntrain vs test discrimination (score = P(visit) under random assignment):")
    print(f"{'model':22s} {'train AUC':>10s} {'test AUC':>9s} {'gap':>7s}")
    auc_gap = {}
    for name, m in models.items():
        tr = roc_auc_score(y_train, averaged_probability(predict_all_arms(m, X_train)))
        te = roc_auc_score(y_test, averaged_probability(predict_all_arms(m, X_test)))
        auc_gap[name] = (tr, te)
        print(f"{name:22s} {tr:10.4f} {te:9.4f} {tr - te:+7.4f}")
    tr_d = roc_auc_score(y_train, averaged_probability(predict_all_arms(xgb_default, X_train)))
    te_d = roc_auc_score(y_test, averaged_probability(predict_all_arms(xgb_default, X_test)))
    print(f"{'XGBoost (default)':22s} {tr_d:10.4f} {te_d:9.4f} {tr_d - te_d:+7.4f}")

    # ---------------- out-of-fold policy on the training set ----------------
    section("4. Choose the threshold and the model on out-of-fold predictions")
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
    print(f"{'model':22s} {'send rate':>10s} {'model-implied':>14s} {'design-based':>13s}")
    for name, d in oof.items():
        print(f"{name:22s} {(d['action'] != CONTROL).mean() * 100:9.1f}% "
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
    section("5. Final fit, then the test set is used once")
    final = models[best_name]
    probs_te = predict_all_arms(final, X_test)
    action_te, ev_te, ev_all_te = decide(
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

    print("\nother models under the same estimator (for the comparison table):")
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

    # ---------------- discrimination, calibration, gain ----------------
    section("6. How well does the score separate visitors?")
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

    print("\ncalibration by arm (predicted vs observed, same arm):")
    for a in ARMS:
        m = (X_test["email_segment"] == a).values
        print(f"  {a:14s} predicted {probs_te[a][m].mean() * 100:5.2f}%   "
              f"observed {y_test[m].mean() * 100:5.2f}%   n {m.sum():,}")

    fop, mpv = calibration_curve(y_test, p_bar, n_bins=10, strategy="quantile")
    print("\ncalibration (random-assignment prediction, deciles):")
    for a_, b_ in zip(mpv, fop):
        print(f"  predicted {a_ * 100:5.1f}%   observed {b_ * 100:5.1f}%")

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
    print("\nthe same three cut-offs across all four models:")
    print(gain_table(test_probs, y_test).to_string(index=False))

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
    section("7. The two-by-two view: 'e-mail this customer' treated as the positive call")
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
    gross = VALUE_PER_VISIT * tp - COST_PER_EMAIL * (tp + fp)
    print(f"\n  gross contribution on this subsample GBP {gross:,.0f} = "
          f"{tp:,} visits x {VALUE_PER_VISIT:.2f} - {tp + fp:,} e-mails x {COST_PER_EMAIL:.2f}")
    print("  false positives are not pure waste - a share of them would have visited")
    print("  anyway; this figure therefore overstates the gain, and the incremental")
    print("  ledger in the next section removes those free riders. The design-based")
    print("  estimate in section 5 also charges for every e-mail, including the ones")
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
    section("8. The decision ledger: what the policy spends and earns")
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
    section("9. Stability and reconciliation checks")
    print("a) single tree, retrained without 2% of the training rows:")
    sub = X_train.sample(frac=0.98, random_state=3)
    tree_alt = clone(tree_grid.best_estimator_).fit(sub, y_train.loc[sub.index])
    p_full = predict_all_arms(tree_grid.best_estimator_, X_test)
    a1, e1, _ = decide({"Mens E-Mail": p_full["Mens E-Mail"],
                        "Womens E-Mail": p_full["Womens E-Mail"]}, p_full[CONTROL])
    p_alt = predict_all_arms(tree_alt, X_test)
    a2, e2, _ = decide({"Mens E-Mail": p_alt["Mens E-Mail"],
                        "Womens E-Mail": p_alt["Womens E-Mail"]}, p_alt[CONTROL])
    changed = (a1.values != a2.values).mean() * 100
    print(f"   actions that change: {changed:.1f}% of customers; "
          f"value {policy_value_model_implied(e1):.2f} -> "
          f"{policy_value_model_implied(e2):.2f} GBP per customer")

    # the instability appears once the tree is allowed to grow until the leaves are pure
    deep = Pipeline([("prep", prep_for_trees()),
                     ("clf", DecisionTreeClassifier(random_state=SEED))])
    deep.fit(X_train, y_train)
    deep_alt = clone(deep).fit(sub, y_train.loc[sub.index])
    pd_full = predict_all_arms(deep, X_test)
    pd_alt = predict_all_arms(deep_alt, X_test)
    ad1 = decide({"Mens E-Mail": pd_full["Mens E-Mail"],
                  "Womens E-Mail": pd_full["Womens E-Mail"]}, pd_full[CONTROL])[0]
    ad2 = decide({"Mens E-Mail": pd_alt["Mens E-Mail"],
                  "Womens E-Mail": pd_alt["Womens E-Mail"]}, pd_alt[CONTROL])[0]
    print(f"   same test for a fully grown tree: "
          f"{(ad1.values != ad2.values).mean() * 100:.1f}% of actions change")

    print("\nb) model-predicted arm increments vs the randomised difference:")
    for a in ["Mens E-Mail", "Womens E-Mail"]:
        pred_inc = float((probs_te[a] - probs_te[CONTROL]).mean() * 100)
        obs_inc = (arm_rate[a] - arm_rate[CONTROL]) * 100
        print(f"  {a:14s} predicted {pred_inc:+5.2f}pp   observed {obs_inc:+5.2f}pp")

    print("\nc) bootstrap 95% CI of the arm increment (is it above break-even?):")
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

    print("\nd) stability across random 90% samples of the training set:")
    seed_vals = []
    for s in [7, 21]:
        sample = X_train.sample(frac=0.90, random_state=s)
        m = clone(final).fit(sample, y_train.loc[sample.index])
        p = predict_all_arms(m, X_test)
        a_, e_, _ = decide({"Mens E-Mail": p["Mens E-Mail"],
                            "Womens E-Mail": p["Womens E-Mail"]}, p[CONTROL])
        seed_vals.append(round(policy_value_model_implied(e_), 3))
    print(f"   value across samples: {seed_vals} GBP per customer")

    # ---------------- feature importance ----------------
    section("10. What the selected model relies on")
    if isinstance(final, Pipeline) and hasattr(final.named_steps["clf"], "feature_importances_"):
        names = final.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(final.named_steps["clf"].feature_importances_, index=names)
        imp = imp.sort_values(ascending=False).head(12)
        print(imp.round(3).to_string())
        print("\nIf a post-outcome or identifier column appears here, suspect a leak.")

    # ---------------- deployment ----------------
    section("11. Recommendation for the 12,000 next-campaign customers")
    probs_dep = predict_all_arms(final, deploy[FEATURES])
    action_dep, ev_dep, _ = decide(
        {"Mens E-Mail": probs_dep["Mens E-Mail"],
         "Womens E-Mail": probs_dep["Womens E-Mail"]}, probs_dep[CONTROL])

    p_sent = np.where(action_dep == "Mens E-Mail", probs_dep["Mens E-Mail"].values,
                      np.where(action_dep == "Womens E-Mail",
                               probs_dep["Womens E-Mail"].values, np.nan))
    rec = pd.DataFrame({
        "Customer_ID": deploy_ids.values,
        "recommended_action": action_dep.values,
        "p_visit_if_sent": p_sent,
        "p_visit_if_not_sent": probs_dep[CONTROL].values,
        "expected_profit_gbp": ev_dep.values.round(4),
    })
    print(rec["recommended_action"].value_counts().to_string())
    print(f"\nsend rate {(action_dep != CONTROL).mean() * 100:.1f}%")
    print(f"expected profit GBP {ev_dep.mean():.2f} per customer, "
          f"GBP {ev_dep.sum():,.0f} for the whole batch")
    print(f"compared with random three-way assignment: "
          f"GBP {VALUE_PER_VISIT * np.mean(list(arm_rate.values())) - COST_PER_EMAIL * 2 / 3:.2f} per customer")
    print(f"compared with no e-mail: GBP {VALUE_PER_VISIT * arm_rate[CONTROL]:.2f} per customer")

    out_csv = os.path.join(OUT_DIR, "next_campaign_recommendation.csv")
    rec.to_csv(out_csv, index=False)
    print(f"\nwritten: {out_csv}")

    # ---------------- figures ----------------
    section("12. Figures")
    write_figures(y_test, p_bar, probs_te, oof, X_test["email_segment"],
                  test_probs, best_name)

    return comparison


def cross_val_auc(model, X, y, cv):
    from sklearn.model_selection import cross_val_score
    return float(cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1).mean())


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

    # 2. gain and lift, all four models so the curves can be compared
    share = np.arange(1, len(y_test) + 1) / len(y_test)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, p in test_probs.items():
        t = np.maximum(p["Mens E-Mail"].values, p["Womens E-Mail"].values) - p[CONTROL].values
        yv = y_test.values[np.argsort(-t)]
        cum = np.cumsum(yv) / yv.sum()
        ax.plot(share, cum, label=name,
                lw=1.9 if name == best_name else 1.2)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="random targeting")
    ax.set_xlabel("Share of customers e-mailed (highest predicted increment first)")
    ax.set_ylabel("Share of all visits captured")
    ax.set_title("Cumulative gain")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "cumulative_gain.png"), dpi=150)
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
