"""
Remaining Useful Life (RUL) on NASA C-MAPSS: data cleaning, features and model comparison.
"""

# %% ------------------------------------------------------------------ 0. Setup
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

parser = argparse.ArgumentParser()
parser.add_argument("data_dir", nargs="?", default=str(Path(__file__).resolve().parent))
parser.add_argument("--quick", action="store_true", help="skip ablation experiments")
args, _ = parser.parse_known_args()

DATA_DIR = Path(args.data_dir)
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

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


# %% ------------------------------------------------------------------ 6. Metrics and validation
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def nasa_score(y_true, y_pred):
    """Asymmetric PHM08 score: late predictions (pred > true) are punished harder."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def make_model(name):
    if name == "linear":
        return Ridge(alpha=1.0)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.3,
                                     n_jobs=-1, random_state=SEED)
    if name == "gradient_boosting":
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             random_state=SEED)
    raise ValueError(name)


def fit_predict(model_name, X_train, y_train, X_test, cap=RUL_CAP):
    model = make_model(model_name)
    model.fit(X_train, np.minimum(y_train, cap) if cap else y_train)
    return np.clip(model.predict(X_test), 0, None)


def grouped_cv_rmse(model_name, f, k=5, cap=RUL_CAP):
    """5-fold CV split BY ENGINE (rows of one engine never end up in train and validation)."""
    X, y, groups = f[feature_cols(f)], f["rul"], f["unit"]
    errors = []
    for tr_idx, va_idx in GroupKFold(n_splits=k).split(X, y, groups):
        assert not set(groups.iloc[tr_idx]) & set(groups.iloc[va_idx])  # no leakage
        p = fit_predict(model_name, X.iloc[tr_idx], y.iloc[tr_idx], X.iloc[va_idx], cap)
        errors.append((np.minimum(y.iloc[va_idx].values, cap) - p) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(errors))))


# %% ------------------------------------------------------------------ 7. Method comparison (main results)
t0 = time.time()
prepared = {s: prepare(s) for s in SUBSETS}
rows, predictions = [], []

for s in SUBSETS:
    tr, te, ftr, fte = prepared[s]
    lte = last_cycle(fte)
    y_te = lte["rul"].values
    win = feature_cols(ftr)
    cur = ["cycle"] + SENSORS
    tr_cur, te_cur = tr.sort_values(["unit", "cycle"]), last_cycle(te)

    methods = {
        "Mean RUL (constant)": np.full(len(y_te), np.minimum(ftr["rul"], RUL_CAP).mean()),
        "Linear - current cycle": fit_predict("linear", tr_cur[cur], tr_cur["rul"], te_cur[cur]),
        "Linear - 30-cycle window": fit_predict("linear", ftr[win], ftr["rul"], lte[win]),
        "Random forest - window": fit_predict("random_forest", ftr[win], ftr["rul"], lte[win]),
        "Gradient boosting - window": fit_predict("gradient_boosting", ftr[win], ftr["rul"], lte[win]),
    }
    for name, p in methods.items():
        rows.append({"subset": s, "method": name, "RMSE": rmse(y_te, p), "NASA score": nasa_score(y_te, p)})
    predictions.append(pd.DataFrame({"subset": s, "unit": lte["unit"].values, "true_rul": y_te,
                                     "pred_rul": methods["Gradient boosting - window"],
                                     "cycles_seen": lte["cycle"].values}))
    print(f"{s} done ({time.time() - t0:.0f}s)")

results = pd.DataFrame(rows)
predictions = pd.concat(predictions, ignore_index=True)
order = list(dict.fromkeys(results["method"]))
rmse_table = results.pivot(index="method", columns="subset", values="RMSE").loc[order].round(1)
score_table = results.pivot(index="method", columns="subset", values="NASA score").loc[order].round(0)
print("\n=== Test RMSE (cycles), last cycle of each test engine ===")
print(rmse_table.to_string())
print("\n=== NASA score (lower is better) ===")
print(score_table.to_string())

cv = pd.DataFrame({s: {m: grouped_cv_rmse(m, prepared[s][2]) for m in ("linear", "gradient_boosting")}
                   for s in SUBSETS}).round(1)
print("\n=== Engine-grouped 5-fold CV RMSE (vs capped target) ===")
print(cv.to_string())


# %% ------------------------------------------------------------------ 8. Error analysis: effect of the RUL cap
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


error_table = predictions.groupby("subset").apply(err_stats).round(1)
print("\n=== Where the error comes from (gradient boosting) ===")
print(error_table.to_string())

# %% ------------------------------------------------------------------ 9. Ablations (design decisions)
ablations = {}
if not args.quick:
    def gb_test(ftr, fte, cap=RUL_CAP):
        lte = last_cycle(fte)
        p = fit_predict("gradient_boosting", ftr[feature_cols(ftr)], ftr["rul"], lte[feature_cols(ftr)], cap)
        return rmse(lte["rul"], p)


    # a) RUL cap
    ablations["cap"] = pd.DataFrame({s: {str(c): gb_test(prepared[s][2], prepared[s][3], c)
                                         for c in (None, 100, 125, 150)} for s in SUBSETS}).round(1)
    # b) global vs per-regime normalisation
    ablations["normalisation"] = pd.DataFrame({s: {
        "global": gb_test(*prepare(s, per_regime=False)[2:]),
        "per-regime": gb_test(*prepared[s][2:])} for s in ("FD002", "FD004")}).round(1)
    # c) window length
    ablations["window"] = pd.DataFrame({s: {w: gb_test(*prepare(s, w=w)[2:]) for w in (1, 5, 10, 20, 30, 50)}
                                        for s in ("FD001", "FD003")}).round(1)
    # d) one joint model for all subsets vs one model per subset
    ftr_all = pd.concat([prepared[s][2].assign(unit=lambda d, s=s: s + "_" + d["unit"].astype(str))
                         for s in SUBSETS], ignore_index=True)
    fte_all = pd.concat([last_cycle(prepared[s][3]).assign(subset=s) for s in SUBSETS], ignore_index=True)
    p = fit_predict("gradient_boosting", ftr_all[feature_cols(ftr_all)], ftr_all["rul"], fte_all[feature_cols(ftr_all)])
    ablations["joint_vs_per_subset"] = pd.DataFrame({s: {
        "per-subset": rmse_table.loc["Gradient boosting - window", s],
        "joint": rmse(fte_all.loc[fte_all.subset == s, "rul"], p[fte_all.subset.values == s])}
        for s in SUBSETS}).round(1)

    for name, table in ablations.items():
        print(f"\n=== Ablation: {name} (gradient boosting, test RMSE) ===")
        print(table.to_string())

# %% ------------------------------------------------------------------ 10. Save results (CSV, readable in Excel)
rmse_table.to_csv(OUT_DIR / "results_rmse.csv")
score_table.to_csv(OUT_DIR / "results_nasa_score.csv")
cv.to_csv(OUT_DIR / "results_cv_rmse.csv")
error_table.to_csv(OUT_DIR / "error_analysis.csv")
predictions.to_csv(OUT_DIR / "test_predictions.csv", index=False)
for name, table in ablations.items():
    table.to_csv(OUT_DIR / f"ablation_{name}.csv")
print(f"\nSaved CSV files to {OUT_DIR}  (total {time.time() - t0:.0f}s)")

# %% ------------------------------------------------------------------ 11. Charts
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = predictions[predictions.subset == "FD001"].sort_values("true_rul").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(g.index, g.true_rul, color="#1B2330", lw=2.5, label="true RUL")
    ax.scatter(g.index, g.pred_rul, color="#2B6CD4", s=25, label="predicted RUL")
    ax.set(xlabel="FD001 test engines, sorted by true RUL", ylabel="RUL (cycles)", xticks=[])
    ax.legend(frameon=False)
    fig.tight_layout();
    fig.savefig(OUT_DIR / "fd001_predictions.png", dpi=150);
    plt.close(fig)

    g = predictions[predictions.subset.isin(["FD002", "FD004"])]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 200], [0, 200], "--", color="gray")
    ax.axvline(RUL_CAP, color="#C8641E", alpha=.6)
    for mask, c, lab in ((g.true_rul <= RUL_CAP, "#2B6CD4", f"true RUL <= {RUL_CAP}"),
                         (g.true_rul > RUL_CAP, "#C8641E", f"true RUL > {RUL_CAP}")):
        ax.scatter(g.true_rul[mask], g.pred_rul[mask], s=18, color=c, label=lab)
    ax.set(xlabel="true RUL", ylabel="predicted RUL", title="FD002 + FD004: effect of the RUL cap")
    ax.legend(frameon=False)
    fig.tight_layout();
    fig.savefig(OUT_DIR / "cap_effect.png", dpi=150);
    plt.close(fig)
    print("Saved charts.")
except ImportError:
    print("matplotlib not installed - charts skipped.")
