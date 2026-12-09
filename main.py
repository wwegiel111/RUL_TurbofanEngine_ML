"""
Remaining Useful Life (RUL) on NASA C-MAPSS - stage 3.

Same cleaning + feature pipeline as the mid-term version (main_midterm.py), now with:
  * only the three methods worth keeping: Ridge, random forest, gradient boosting (30-cycle window features)
  * hyperparameter search with engine-grouped cross-validation (training data only)
  * the RUL cap chosen by validation instead of by the test set
  * a comparison with published results on the same C-MAPSS test sets (literature baseline)

Run:  python main.py              full run (~10-15 min on a laptop)
      python main.py --quick      small search budget, for checking that everything runs
      python main.py --skip-tuning   reuse outputs/stage3/best_params.json
"""

# %% ------------------------------------------------------------------ 0. Setup
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser()
parser.add_argument("data_dir", nargs="?", default=str(Path(__file__).resolve().parent))
parser.add_argument("--quick", action="store_true", help="small search budget (smoke test)")
parser.add_argument("--skip-tuning", action="store_true", help="reuse outputs/stage3/best_params.json")
args, _ = parser.parse_known_args()

DATA_DIR = Path(args.data_dir)
OUT_DIR = Path(__file__).resolve().parent / "outputs" / "stage3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
N_REGIMES = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
ALL_SENSORS = [f"s{i}" for i in range(1, 22)]
RUL_CAP = 125  # piecewise-linear target: early life is treated as "healthy"
WINDOW = 30  # cycles of history summarised per prediction
SEED = 0

if not (DATA_DIR / "train_FD001.txt").exists():
    sys.exit(f"C-MAPSS files not found in {DATA_DIR}. Pass the CMAPSSData folder as an argument.")


# %% ------------------------------------------------------------------ 1. Loading
def load_subset(subset):
    """Read train/test/RUL files and attach the true RUL to every row."""
    read = lambda name, cols: pd.read_csv(DATA_DIR / name, sep=r"\s+", header=None, names=cols)
    train = read(f"train_{subset}.txt", COLS)
    test = read(f"test_{subset}.txt", COLS)
    rul_last = read(f"RUL_{subset}.txt", ["rul"])["rul"].values

    # Train engines run to failure: RUL = last cycle - current cycle
    train["rul"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    # Test engines stop early: RUL = (RUL at last cycle) + (last cycle - current cycle)
    last_cycle = test.groupby("unit")["cycle"].transform("max")
    test["rul"] = rul_last[test["unit"].values - 1] + (last_cycle - test["cycle"])
    return train, test


raw = {s: load_subset(s) for s in SUBSETS}


# %% ------------------------------------------------------------------ 2. Data cleaning checks
def data_quality_report(df, name):
    return {
        "subset": name,
        "rows": len(df),
        "engines": df["unit"].nunique(),
        "missing values": int(df.isna().sum().sum()),
        "duplicate rows": int(df.duplicated().sum()),
        "non-consecutive cycles": int((df.groupby("unit")["cycle"].diff().dropna() != 1).sum()),
    }


report = []
for s, (tr, te) in raw.items():
    report += [data_quality_report(tr, f"train_{s}"), data_quality_report(te, f"test_{s}")]
print("\n=== Data quality ===")
print(pd.DataFrame(report).to_string(index=False))


def find_flat_sensors(df, max_unique=2):
    """Sensors that carry no information: constant, or only 1-2 distinct values over the whole set.
    (A relative-std threshold is NOT used: s8 and s13 have tiny relative variation but a clear trend.)"""
    return [s for s in ALL_SENSORS if df[s].nunique() <= max_unique]


# Flat sensors are found on the single-regime subsets (in FD002/FD004 every sensor
# moves with the flight regime, so nothing looks constant before normalisation).
flat_fd001 = find_flat_sensors(raw["FD001"][0])
flat_fd003 = find_flat_sensors(raw["FD003"][0])
DROP_SENSORS = sorted(set(flat_fd001), key=lambda s: int(s[1:]))
SENSORS = [s for s in ALL_SENSORS if s not in DROP_SENSORS]
print(f"\nFlat sensors FD001: {flat_fd001}")
print(f"Flat sensors FD003: {flat_fd003}")
print(f"Dropped everywhere: {DROP_SENSORS}  ->  {len(SENSORS)} sensors kept: {SENSORS}")

# Test trajectories can be short: this limits how much history a model can use.
print("\nShortest test history per subset:",
      {s: int(te.groupby('unit')['cycle'].max().min()) for s, (tr, te) in raw.items()})


# %% ------------------------------------------------------------------ 3. Operating regimes + normalisation
def add_regimes(train, test, n_regimes):
    """Cluster the 3 operational settings into flight regimes (k-means), fitted on train only."""
    train, test = train.copy(), test.copy()
    if n_regimes == 1:
        train["regime"], test["regime"] = 0, 0
        return train, test
    km = KMeans(n_clusters=n_regimes, n_init=10, random_state=SEED)
    settings = ["op1", "op2", "op3"]
    train["regime"] = km.fit_predict(train[settings].round(2))
    test["regime"] = km.predict(test[settings].round(2))
    return train, test


def normalise(train, test, per_regime=True):
    """z-score every sensor; mean/std come from the TRAIN set only (per regime if requested)."""
    train, test = train.copy(), test.copy()
    if per_regime:
        stats = train.groupby("regime")[SENSORS].agg(["mean", "std"])
        for s in SENSORS:
            mu, sd = stats[(s, "mean")], stats[(s, "std")].replace(0, 1)
            for df in (train, test):
                df[s] = (df[s] - df["regime"].map(mu)) / df["regime"].map(sd)
    else:
        mu, sd = train[SENSORS].mean(), train[SENSORS].std().replace(0, 1)
        train[SENSORS] = (train[SENSORS] - mu) / sd
        test[SENSORS] = (test[SENSORS] - mu) / sd
    return train, test


# %% ------------------------------------------------------------------ 4. Degradation-history features
def window_features(df, w=WINDOW):
    """For every row: mean, std, slope and exponentially smoothed value of each sensor
    over the last `w` cycles of that engine. Uses only past data (no look-ahead)."""
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    by_unit = df["unit"]
    t = df["cycle"].astype(float)

    def roll_mean(x):
        return x.groupby(by_unit).rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)

    feats = {"unit": df["unit"], "cycle": df["cycle"], "rul": df["rul"]}
    mean_t, mean_tt = roll_mean(t), roll_mean(t * t)
    var_t = (mean_tt - mean_t ** 2).replace(0, np.nan)
    for s in SENSORS:
        x = df[s]
        mean_x = roll_mean(x)
        feats[f"{s}_mean"] = mean_x
        feats[f"{s}_std"] = x.groupby(by_unit).rolling(w, min_periods=1).std() \
            .reset_index(level=0, drop=True).fillna(0)
        feats[f"{s}_slope"] = ((roll_mean(x * t) - mean_t * mean_x) / var_t).fillna(0)
        feats[f"{s}_ewm"] = x.groupby(by_unit).transform(lambda v: v.ewm(alpha=0.1).mean())
    return pd.DataFrame(feats)


def prepare(subset, per_regime=True, w=WINDOW):
    """Full cleaning + feature pipeline for one subset."""
    train, test = raw[subset]
    train, test = add_regimes(train, test, N_REGIMES[subset])
    train, test = normalise(train, test, per_regime=per_regime)
    return train, test, window_features(train, w), window_features(test, w)


def feature_cols(f):
    return [c for c in f.columns if c not in ("unit", "rul", "subset")]


def last_cycle(df):
    """Test evaluation uses only the last recorded cycle of every engine."""
    return df.sort_values(["unit", "cycle"]).groupby("unit").tail(1)


# %% ------------------------------------------------------------------ 5. Sanity tests of the pipeline
def run_sanity_tests():
    tr, te, ftr, fte = prepare("FD001")
    # RUL label: 0 at the last training cycle, decreasing by 1 per cycle
    assert (tr.groupby("unit")["rul"].min() == 0).all()
    assert (tr.sort_values(["unit", "cycle"]).groupby("unit")["rul"].diff().dropna() == -1).all()
    # Test RUL at last cycle must equal RUL_FD001.txt
    rul_file = pd.read_csv(DATA_DIR / "RUL_FD001.txt", header=None)[0].values
    assert np.array_equal(last_cycle(te)["rul"].values, rul_file)
    # Normalisation fitted on train only: train sensors have mean 0 / std 1, test does not have to
    assert np.allclose(tr[SENSORS].mean(), 0, atol=1e-8) and np.allclose(tr[SENSORS].std(), 1, atol=1e-6)
    # Features use no future data: a feature at cycle k must not change if later cycles are removed
    unit = ftr[ftr["unit"] == 1]
    cut = window_features(tr[(tr["unit"] == 1) & (tr["cycle"] <= 50)].copy())
    assert np.allclose(unit.iloc[:50][feature_cols(unit)].values, cut[feature_cols(cut)].values)
    # No NaNs in features, one test row per engine
    assert not ftr[feature_cols(ftr)].isna().any().any()
    assert len(last_cycle(fte)) == fte["unit"].nunique()
    # Regimes: FD002 must split into exactly 6 clean clusters
    tr2, _ = add_regimes(*raw["FD002"], 6)
    assert tr2.groupby("regime")[["op1", "op2", "op3"]].std().max().max() < 0.01
    print("\nAll sanity tests passed.")


run_sanity_tests()


# %% ------------------------------------------------------------------ 6. Metrics and the three models
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def nasa_score(y_true, y_pred):
    """Asymmetric PHM08 score: late predictions (pred > true) are punished harder."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


MODELS = {"linear": "Ridge regression", "random_forest": "Random forest", "gradient_boosting": "Gradient boosting"}

# Mid-term settings = the "default" we tune away from.
DEFAULTS = {
    "linear": {"ridge__alpha": 1.0},
    "random_forest": dict(n_estimators=150, min_samples_leaf=5, max_features=0.3, max_depth=None, max_samples=None),
    "gradient_boosting": dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                              l2_regularization=1.0),
}

SEARCH_SPACE = {
    "linear": {"ridge__alpha": loguniform(1e-3, 1e3)},
    "random_forest": {  # number of trees fixed at 100 during the search (more trees only reduce variance)
        "max_depth": [None, 10, 15, 20],
        "min_samples_leaf": randint(1, 31),
        "max_features": uniform(0.2, 0.5),  # 0.2 - 0.7
        "max_samples": [0.5, 0.8, None],  # bootstrap sample size (None = all rows)
    },
    "gradient_boosting": {
        "learning_rate": loguniform(0.01, 0.2),
        "max_iter": randint(200, 1001),
        "max_leaf_nodes": randint(15, 64),
        "min_samples_leaf": randint(20, 151),
        "l2_regularization": uniform(0, 5),
    },
}
N_ITER = {"linear": 20, "random_forest": 15, "gradient_boosting": 30}
RF_TREES_SEARCH, RF_TREES_FINAL = 100, 300
if args.quick:
    N_ITER = {m: 4 for m in N_ITER}

CV = GroupKFold(n_splits=5)  # split BY ENGINE: rows of one engine never in train and validation
SCORING = "neg_root_mean_squared_error"


def make_model(name, params=None, n_jobs=-1):
    p = {**DEFAULTS[name], **(params or {})}
    if name == "linear":
        model = make_pipeline(StandardScaler(), Ridge())
    elif name == "random_forest":
        model = RandomForestRegressor(n_jobs=n_jobs, random_state=SEED)
    elif name == "gradient_boosting":
        model = HistGradientBoostingRegressor(random_state=SEED)
    else:
        raise ValueError(name)
    return model.set_params(**p)


def fit_predict(name, X_train, y_train, X_test, cap=RUL_CAP, params=None):
    model = make_model(name, params)
    model.fit(X_train, np.minimum(y_train, cap) if cap else y_train)
    return np.clip(model.predict(X_test), 0, None)


def to_builtin(v):
    """numpy scalars -> plain Python, so the parameters can be saved as JSON."""
    return v.item() if hasattr(v, "item") else v


# %% ------------------------------------------------------------------ 7. Hyperparameter search (training data only)
def tune(name, f):
    """Randomized search, 5-fold CV grouped by engine, target capped at 125.
    Returns best params, CV RMSE of the default settings and CV RMSE of the best settings."""
    X, y, groups = f[feature_cols(f)], np.minimum(f["rul"], RUL_CAP), f["unit"]
    default_cv = -cross_val_score(make_model(name, n_jobs=1), X, y, groups=groups, cv=CV,
                                  scoring=SCORING, n_jobs=-1).mean()
    estimator = make_model(name, {"n_estimators": RF_TREES_SEARCH} if name == "random_forest" else None, n_jobs=1)
    search = RandomizedSearchCV(estimator, SEARCH_SPACE[name], n_iter=N_ITER[name], cv=CV,
                                scoring=SCORING, n_jobs=-1, random_state=SEED, refit=False)
    search.fit(X, y, groups=groups)
    if -search.best_score_ >= default_cv:  # the defaults are a candidate too: keep them if nothing beat them
        return {}, float(default_cv), float(default_cv)
    best = {k: to_builtin(v) for k, v in search.best_params_.items()}
    if name == "random_forest":
        best["n_estimators"] = RF_TREES_FINAL
    return best, float(default_cv), float(-search.best_score_)


t0 = time.time()
prepared = {s: prepare(s) for s in SUBSETS}
print(f"\nFeatures ready ({time.time() - t0:.0f}s)")

params_file = OUT_DIR / "best_params.json"
if args.skip_tuning and params_file.exists():
    saved = json.loads(params_file.read_text())
    best_params, cv_rows = saved["best_params"], saved["cv_rows"]
    print(f"Loaded tuned parameters from {params_file}")
else:
    best_params, cv_rows = {s: {} for s in SUBSETS}, []
    for s in SUBSETS:
        for m in MODELS:
            t1 = time.time()
            best, cv_default, cv_tuned = tune(m, prepared[s][2])
            best_params[s][m] = best
            cv_rows.append({"subset": s, "model": MODELS[m], "CV RMSE default": cv_default,
                            "CV RMSE tuned": cv_tuned})
            print(f"  {s} {MODELS[m]:<18} CV RMSE {cv_default:5.2f} -> {cv_tuned:5.2f}  "
                  f"({time.time() - t1:.0f}s)  {best}")
    params_file.write_text(json.dumps({"best_params": best_params, "cv_rows": cv_rows}, indent=2))

cv_table = pd.DataFrame(cv_rows).round(2)
print("\n=== Engine-grouped 5-fold CV RMSE (capped target), default vs tuned ===")
print(cv_table.to_string(index=False))


# %% ------------------------------------------------------------------ 8. RUL cap chosen by validation
CAP_GRID = [100, 115, 125, 135, 150]


EVAL_HORIZON = 150  # validation scores engines in their last 150 cycles: the window maintenance planning acts on
MIN_HISTORY = 30  # every test engine has at least 31 cycles of history


def test_like_rows(f, rng, per_engine=5):
    """Mimic the test set inside a validation fold: cut each validation engine at random points
    inside its last EVAL_HORIZON cycles (with >= MIN_HISTORY cycles seen) and score against the
    TRUE, uncapped RUL. Without the horizon, long-lived training engines (up to 500+ cycles) add
    RULs of 300+ that a maintenance decision never needs, and the validation always picks the
    highest cap."""
    eligible = f[(f["rul"] <= EVAL_HORIZON) & (f["cycle"] >= MIN_HISTORY)]
    picks = [rng.choice(ix, size=min(per_engine, len(ix)), replace=False)
             for ix in eligible.groupby("unit").groups.values()]
    return f.loc[np.concatenate(picks)]


def choose_cap(f, params, name="gradient_boosting"):
    """For each candidate cap: train on the training folds, predict the test-like validation rows.
    Training engines only: no test RUL label plays any part in this choice."""
    X, groups = f[feature_cols(f)], f["unit"]
    rng = np.random.default_rng(SEED)
    folds = [(tr, test_like_rows(f.iloc[va], rng)) for tr, va in CV.split(X, f["rul"], groups)]

    def one(cap, tr_idx, va_rows):
        p = fit_predict(name, X.iloc[tr_idx], f["rul"].iloc[tr_idx], va_rows[feature_cols(f)], cap, params)
        return cap, va_rows["rul"].values, p

    out = Parallel(n_jobs=-1)(delayed(one)(c, tr, va) for c in CAP_GRID for tr, va in folds)
    res = {}
    for cap in CAP_GRID:
        y = np.concatenate([o[1] for o in out if o[0] == cap])
        p = np.concatenate([o[2] for o in out if o[0] == cap])
        res[cap] = {"CV RMSE (true RUL)": rmse(y, p), "CV NASA score / engine-cut": nasa_score(y, p) / len(y)}
    return pd.DataFrame(res).T


t1 = time.time()
cap_curves = {s: choose_cap(prepared[s][2], best_params[s]["gradient_boosting"]) for s in SUBSETS}
chosen_cap = {s: int(c["CV RMSE (true RUL)"].idxmin()) for s, c in cap_curves.items()}
cap_table = pd.DataFrame({s: c["CV RMSE (true RUL)"] for s, c in cap_curves.items()}).round(2)
cap_table.index.name = "cap"
print(f"\n=== RUL cap by validation (tuned GB, test-like CV vs true RUL) ({time.time() - t1:.0f}s) ===")
print(cap_table.to_string())
print("Chosen cap per subset:", chosen_cap)


# %% ------------------------------------------------------------------ 9. Final evaluation on the test set
rows, predictions = [], []
for s in SUBSETS:
    tr, te, ftr, fte = prepared[s]
    lte = last_cycle(fte)
    y_te, win = lte["rul"].values, feature_cols(ftr)
    p0 = np.full(len(y_te), np.minimum(ftr["rul"], RUL_CAP).mean())
    rows.append({"subset": s, "model": "Mean RUL (naive)", "variant": "-", "RMSE": rmse(y_te, p0),
                 "NASA score": nasa_score(y_te, p0)})
    for m in MODELS:
        variants = {"default (cap 125)": (None, RUL_CAP),
                    "tuned (cap 125)": (best_params[s][m], RUL_CAP),
                    "tuned + CV cap": (best_params[s][m], chosen_cap[s])}
        for v, (params, cap) in variants.items():
            p = fit_predict(m, ftr[win], ftr["rul"], lte[win], cap, params)
            rows.append({"subset": s, "model": MODELS[m], "variant": v, "RMSE": rmse(y_te, p),
                         "NASA score": nasa_score(y_te, p)})
            if v == "tuned + CV cap":
                predictions.append(pd.DataFrame({"subset": s, "model": MODELS[m], "unit": lte["unit"].values,
                                                 "true_rul": y_te, "pred_rul": p,
                                                 "cycles_seen": lte["cycle"].values}))
    print(f"{s} test evaluation done ({time.time() - t0:.0f}s)")

results = pd.DataFrame(rows)
predictions = pd.concat(predictions, ignore_index=True)
row_order = ["Mean RUL (naive)"] + [f"{MODELS[m]} | {v}" for m in MODELS
                                    for v in ("default (cap 125)", "tuned (cap 125)", "tuned + CV cap")]
results["method"] = np.where(results["variant"] == "-", results["model"], results["model"] + " | " + results["variant"])
rmse_table = results.pivot(index="method", columns="subset", values="RMSE").loc[row_order].round(1)
score_table = results.pivot(index="method", columns="subset", values="NASA score").loc[row_order].round(0)
print("\n=== Test RMSE (cycles), last cycle of each test engine ===")
print(rmse_table.to_string())
print("\n=== NASA score (lower is better) ===")
print(score_table.to_string())


def err_stats(g):
    e = g["pred_rul"] - g["true_rul"]
    lo, hi = g["true_rul"] <= RUL_CAP, g["true_rul"] > RUL_CAP
    return pd.Series({
        f"RMSE true<= {RUL_CAP}": np.sqrt((e[lo] ** 2).mean()),
        f"RMSE true> {RUL_CAP}": np.sqrt((e[hi] ** 2).mean()) if hi.any() else np.nan,
        f"% engines > {RUL_CAP}": 100 * hi.mean(),
        "% late predictions": 100 * (e > 0).mean(),
        "RMSE (<50 cycles seen)": np.sqrt((e[g["cycles_seen"] < 50] ** 2).mean()),
    })


gb_pred = predictions[predictions.model == MODELS["gradient_boosting"]]
error_table = gb_pred.groupby("subset")[["true_rul", "pred_rul", "cycles_seen"]].apply(err_stats).round(1)
print("\n=== Where the error remains (tuned gradient boosting, CV cap) ===")
print(error_table.to_string())

# %% ------------------------------------------------------------------ 10. Literature baseline
# Published test RMSE on the SAME C-MAPSS test sets (one prediction per test engine, last cycle).
# Papers use a piecewise-linear target with cap 125-130, so the numbers are directly comparable.
#  - SVR, RVR, CNN: Babu, Zhao & Li, "Deep convolutional neural network based regression approach
#    for estimation of remaining useful life", DASFAA 2016 (SVR/RVR rounded as reported in
#    Serradilla et al., arXiv:2010.03207).
#  - LSTM: Zheng, Ristovski, Farahat & Gupta, "Long short-term memory network for remaining useful
#    life estimation", IEEE ICPHM 2017.
#  - DCNN: Li, Ding & Sun, "Remaining useful life estimation in prognostics using deep convolution
#    neural networks", Reliability Engineering & System Safety 172, 2018.
LITERATURE = pd.DataFrame(
    [["SVR (Babu et al., 2016)", 21.0, 42.0, 21.0, 45.3],
     ["RVR (Babu et al., 2016)", 23.8, 31.3, 22.4, 34.3],
     ["CNN (Babu et al., 2016)", 18.45, 30.29, 19.82, 29.16],
     ["LSTM (Zheng et al., 2017)", 16.14, 24.49, 16.18, 28.17],
     ["DCNN (Li et al., 2018)", 12.61, 22.36, 12.64, 23.31]],
    columns=["method"] + SUBSETS).set_index("method")

ours = rmse_table.loc[["Mean RUL (naive)"] + [f"{MODELS[m]} | tuned + CV cap" for m in MODELS]]
ours.index = ["Ours: mean RUL (naive)"] + [f"Ours: {MODELS[m]} (tuned)" for m in MODELS]
comparison = pd.concat([LITERATURE, ours]).round(1)
comparison = comparison.loc[comparison.mean(axis=1).sort_values(ascending=False).index]
print("\n=== Literature baseline vs ours (test RMSE) ===")
print(comparison.to_string())
best_ours = ours.drop("Ours: mean RUL (naive)").min()
rank = {s: int((comparison[s] < best_ours[s]).sum()) + 1 for s in SUBSETS}
print("Rank of our best model per subset (1 = best of", len(comparison), "rows):", rank)

# %% ------------------------------------------------------------------ 11. Save results
cv_table.to_csv(OUT_DIR / "cv_default_vs_tuned.csv", index=False)
cap_table.to_csv(OUT_DIR / "cap_selection_cv.csv")
pd.Series(chosen_cap, name="chosen cap").to_csv(OUT_DIR / "chosen_cap.csv")
rmse_table.to_csv(OUT_DIR / "test_rmse.csv")
score_table.to_csv(OUT_DIR / "test_nasa_score.csv")
error_table.to_csv(OUT_DIR / "error_analysis.csv")
predictions.to_csv(OUT_DIR / "test_predictions.csv", index=False)
comparison.to_csv(OUT_DIR / "literature_comparison.csv")
print(f"\nSaved CSV files to {OUT_DIR}  (total {time.time() - t0:.0f}s)")

# %% ------------------------------------------------------------------ 12. Charts
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, GREY = "#2B6CD4", "#C8641E", "#1B2330", "#9AA3AF"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})

    # a) default vs tuned (+ CV cap), test RMSE per model and subset
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=False)
    for ax, s in zip(axes, SUBSETS):
        x = np.arange(len(MODELS))
        d = [rmse_table.loc[f"{MODELS[m]} | default (cap 125)", s] for m in MODELS]
        t = [rmse_table.loc[f"{MODELS[m]} | tuned + CV cap", s] for m in MODELS]
        ax.bar(x - 0.2, d, 0.4, color=GREY, label="mid-term defaults")
        ax.bar(x + 0.2, t, 0.4, color=BLUE, label="tuned + CV cap")
        ax.set_xticks(x, ["Ridge", "RF", "GB"])
        ax.set_title(s)
    axes[0].set_ylabel("test RMSE (cycles)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "tuning_effect.png", dpi=150)
    plt.close(fig)

    # b) cap selection curves
    fig, ax = plt.subplots(figsize=(6, 4))
    for s, c in zip(SUBSETS, [BLUE, ORANGE, INK, GREY]):
        ax.plot(cap_table.index, cap_table[s], "o-", color=c, label=s)
        ax.scatter([chosen_cap[s]], [cap_table.loc[chosen_cap[s], s]], s=120, facecolors="none", edgecolors=c)
    ax.set(xlabel="RUL cap used for training", ylabel="CV RMSE vs true RUL (cycles)", xticks=CAP_GRID)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "cap_selection.png", dpi=150)
    plt.close(fig)

    # c) ours vs literature
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), sharey=True)
    lit_order = comparison.index.tolist()
    for ax, s in zip(axes, SUBSETS):
        vals = comparison[s]
        colors = [BLUE if i.startswith("Ours") else GREY for i in lit_order]
        ax.barh(range(len(vals)), vals.values, color=colors)
        ax.set_yticks(range(len(vals)), lit_order)
        ax.set_title(s)
        ax.set_xlabel("test RMSE")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "literature_comparison.png", dpi=150)
    plt.close(fig)

    # d) predicted vs true, tuned GB
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharex=True, sharey=True)
    for ax, s in zip(axes, SUBSETS):
        g = gb_pred[gb_pred.subset == s]
        ax.plot([0, 200], [0, 200], "--", color="gray")
        ax.scatter(g.true_rul, g.pred_rul, s=14, color=BLUE)
        ax.set_title(f"{s} (cap {chosen_cap[s]})")
        ax.set_xlabel("true RUL")
    axes[0].set_ylabel("predicted RUL")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pred_vs_true_gb.png", dpi=150)
    plt.close(fig)
    print("Saved charts.")
except ImportError:
    print("matplotlib not installed - charts skipped.")
