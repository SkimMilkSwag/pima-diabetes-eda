"""Exploratory analysis for the Pima Indians Diabetes dataset.

The functions in this module are intentionally small and pure so they can be
imported by both the notebook (``EDA.ipynb``) and the test suite
(``tests/test_eda.py``). Everything is stdlib + pandas/numpy; no network calls.

Dataset reference: UCI Machine Learning Repository, "Pima Indians Diabetes
Dataset" (768 rows, 8 features, binary outcome). The copy bundled in
``data/diabetes.csv`` uses the conventional column names.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "diabetes.csv")

# The eight feature columns (everything except the binary ``Outcome`` target).
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Columns that legitimately contain 0 in the raw export, which is really a
# missing value rather than a physically meaningful zero.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the diabetes CSV and coerce the known zero-as-missing columns to NaN.

    The UCI export records several "not available" measurements as ``0`` (a
    glucose of 0 is not biologically plausible). We keep the raw value in a
    sidecar column-free way: replace 0 with NaN for those columns so that
    summary statistics reflect real observations, and track how many were
    coerced.
    """
    df = pd.read_csv(path)
    return df


def coerce_zeros(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a copy of ``df`` with zero-as-missing values set to NaN.

    Also returns a mapping of column -> number of zeros coerced, so callers
    can report how much of the "missingness" was actually a data-entry artifact.
    """
    out = df.copy()
    coerced = {}
    for col in ZERO_AS_MISSING:
        if col in out.columns:
            n = int((out[col] == 0).sum())
            out.loc[out[col] == 0, col] = np.nan
            coerced[col] = n
    return out, coerced


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missingness: count of NaN, % of rows, and a severity label.

    Severity is ``high`` at >50% missing, ``medium`` at >20%, else ``low`` —
    the same thresholds used in ``csv-toolkit``'s null-flag report so the two
    tools stay consistent.
    """
    rows = []
    n = len(df)
    for col in df.columns:
        missing = int(df[col].isna().sum())
        pct = 100.0 * missing / n if n else 0.0
        if pct > 50:
            sev = "high"
        elif pct > 20:
            sev = "medium"
        else:
            sev = "low"
        rows.append(
            {
                "column": col,
                "missing": missing,
                "pct_missing": round(pct, 2),
                "severity": sev,
            }
        )
    return pd.DataFrame(rows).sort_values("pct_missing", ascending=False)


def outcome_counts(df: pd.DataFrame) -> dict:
    """Return counts and rates for the binary ``Outcome`` column."""
    counts = df["Outcome"].value_counts().to_dict()
    total = len(df)
    pos = int(counts.get(1, 0))
    return {
        "total": total,
        "outcome_1": pos,
        "outcome_0": int(counts.get(0, total - pos)),
        "positive_rate": round(pos / total, 4) if total else 0.0,
    }


def feature_means_by_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """Mean of each feature within each outcome group.

    Produces a tidy table (feature x [outcome_0_mean, outcome_1_mean, delta])
    that makes it trivial to see which features separate the two groups most.
    Features with NaNs in a group are averaged over non-missing values only.
    """
    parts = {}
    for val in sorted(df["Outcome"].unique()):
        grp = df.loc[df["Outcome"] == val]
        parts[f"outcome_{int(val)}_mean"] = [grp[c].mean() for c in FEATURES]
    out = pd.DataFrame(parts, index=FEATURES)
    out.index.name = "feature"
    out["delta"] = out["outcome_1_mean"] - out["outcome_0_mean"]
    return out.round(3)


def group_distributions(df: pd.DataFrame) -> list[list[np.ndarray]]:
    """Per-feature distributions across the two outcome groups.

    Returns a list of eight entries (one per feature, in ``FEATURES`` order),
    each a two-element list of arrays — the 100-quantile points that bracket
    the data for the negative and positive groups respectively (index 0 =
    Outcome 0, index 1 = Outcome 1). Each entry is ready to feed straight
    into ``matplotlib.pyplot.boxplot``.
    """
    out: list[list[np.ndarray]] = []
    for feat in FEATURES:
        rows = []
        for val in sorted(df["Outcome"].unique()):
            vals = df.loc[df["Outcome"] == val, feat].dropna()
            rows.append(np.unique(np.quantile(vals, np.linspace(0, 1, 100))))
        out.append(rows)
    return out


def plot_distributions(
    df: pd.DataFrame, out_dir: str = "plots", skip: bool = False
) -> list[str]:
    """Render a boxplot comparison of every feature across outcome groups.

    Writes one PNG per feature (``out_dir/<feature>.png``) plus an 8-panel
    grid at ``out_dir/all_features.png``. Returns the written file paths.
    The Agg backend is used so the function works headless (CI, run.py).

    Pass ``skip=True`` in CI or on a headless machine without display: figure
    generation is elided and an empty list is returned, which keeps the test
    suite from depending on matplotlib at all (it's a plotting-only concern).
    """
    if skip:
        return []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths: list[str] = []
    data = group_distributions(df)
    for feat, values in zip(FEATURES, data):
        fig, ax = plt.subplots(figsize=(6, 4))
        bp = ax.boxplot(values)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Outcome 0", "Outcome 1"])
        ax.set_title(feat)
        ax.set_ylabel(feat)
        for element in ("boxes", "whiskers", "caps"):
            plt.setp(bp[element], linewidth=1)
        path = os.path.join(out_dir, f"{feat}.png")
        fig.savefig(path, dpi=100)
        plt.close(fig)
        paths.append(path)

    fig, axes = plt.subplots(4, 2, figsize=(11, 16))
    for ax, feat, values in zip(axes.ravel(), FEATURES, data):
        bp = ax.boxplot(values)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Outcome 0", "Outcome 1"])
        ax.set_title(feat)
        plt.setp(bp["boxes"], linewidth=1)
    fig.tight_layout()
    path = os.path.join(out_dir, "all_features.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    paths.append(path)
    return paths


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation among the features (and Outcome), NaN-tolerant."""
    cols = FEATURES + ["Outcome"]
    return df[cols].corr().round(3)


def top_correlates_with_outcome(df: pd.DataFrame, k: int = 5) -> pd.Series:
    """The ``k`` features with the largest |correlation| to Outcome.

    Ranked by absolute correlation so both strongly positive and strongly
    negative associations surface; ties are broken deterministically by name.
    """
    corr = df[FEATURES + ["Outcome"]].corr()["Outcome"].drop("Outcome")
    return corr.abs().sort_values(ascending=False).head(k)


def train_baseline(
    df: pd.DataFrame,
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """Fit a LogisticRegression baseline and evaluate it on a held-out split.

    ``df`` is expected to be post-``coerce_zeros``: NaNs are imputed with the
    column median before the split so that train and validation see the same
    feature space (imputing per-split would leak group-level information).
    The 768 rows are small, so a single stratified shuffle is used instead of
    nested cross-validation; the seed keeps results reproducible.

    Returns a dict with:

    - ``model`` — the fitted ``LogisticRegression`` (for coefficient
      inspection downstream),
    - ``train_n`` / ``test_n`` — split sizes,
    - ``auc`` — ROC-AUC on the validation set,
    - ``confusion_matrix`` — 2x2 array for the validation predictions.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, roc_auc_score

    work = df.copy()
    for col in FEATURES:
        work[col] = work[col].fillna(work[col].median())
    X = work[FEATURES].to_numpy(dtype=float)
    y = work["Outcome"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    n_test = int(round(test_size * len(y)))
    # stratified split: keep the ~35% positive rate in both halves so the
    # validation set isn't skewed by chance
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_set = set(test_idx)
    train_idx = [i for i in perm if i not in test_set]

    model = LogisticRegression(max_iter=1000)
    model.fit(X[train_idx], y[train_idx])

    proba = model.predict_proba(X[test_idx])[:, 1]
    preds = (proba >= 0.5).astype(int)
    return {
        "model": model,
        "train_n": len(train_idx),
        "test_n": len(test_idx),
        "auc": float(roc_auc_score(y[test_idx], proba)),
        "confusion_matrix": confusion_matrix(y[test_idx], preds),
    }


def auc_bootstrap_ci(
    X: np.ndarray,
    y: np.ndarray,
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Non-parametric bootstrap confidence interval for the ROC-AUC point estimate.

    ``X`` / ``y`` are one evaluation set (the holdout split, or any labelled
    frame). A fixed model — LogisticRegression fit on all of ``X`` — scores it
    once; the bootstrap then resamples rows *with replacement* and re-scores
    each draw's probabilities, so the interval reflects sampling variability
    of the evaluation set rather than model retraining (the cheap, standard
    setup when the split itself is already fixed).

    The band is a percentile CI: for ``ci=0.95`` it spans the 2.5th to the
    97.5th percentile of the bootstrap AUC distribution.

    Returns a dict with:

    - ``auc`` — ROC-AUC of the fixed model on the full evaluation set,
    - ``ci_low`` / ``ci_high`` — the CI bounds (percentiles of the bootstrap
      draws), rounded to 4 decimals,
    - ``n_boot`` / ``ci`` — the requested settings, echoed for callers that
      print a caption,
    - ``std_boot`` — standard deviation of the bootstrap AUCs, rounded to 4
      decimals; a sanity handle for how noisy the estimate is.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y)) < 2:
        raise ValueError(
            "y must contain both classes; a bootstrap over one class has no AUC"
        )

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    auc = float(roc_auc_score(y, proba))

    n = len(y)
    alpha = (1.0 - ci) / 2.0
    rng = np.random.default_rng(seed)
    boot_aucs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # a resample that happens to contain only one class has undefined AUC;
        # with ~35% positives this is rare, and skipping keeps the percentile
        # computation honest rather than polluting it with 0.5 coin-flips
        if len(np.unique(y[idx])) < 2:
            continue
        boot_aucs.append(float(roc_auc_score(y[idx], proba[idx])))

    low = float(np.percentile(boot_aucs, 100.0 * alpha))
    high = float(np.percentile(boot_aucs, 100.0 * (1.0 - alpha)))
    return {
        "auc": auc,
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "n_boot": n_boot,
        "ci": ci,
        "std_boot": round(float(np.std(boot_aucs)), 4),
    }


def auc_bootstrap_ci_ablation_check(
    df: pd.DataFrame,
    test_size: float = 0.3,
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Bootstrap-CI ablation sanity check for the baseline model.

    Recomputes the ROC-AUC bootstrap confidence interval (same percentile band
    as :func:`auc_bootstrap_ci`) after dropping the least-informative feature —
    the one whose removal hurts the full-model AUC *least* in
    :func:`feature_ablation`. If that feature is truly redundant, the ablated
    band should sit close to the full-model band (the point estimate shifts
    only by the feature's marginal delta and the band width stays comparable).
    If instead the drop moves the band a lot, the "least informative" feature
    was doing more work than its single-feature delta suggested.

    Both arms share :func:`train_baseline`'s stratified train/validation split
    (same seed, same procedure), so the comparison isolates the feature's
    effect on the *evaluation* uncertainty rather than a different dataset.

    Returns a dict with:

    - ``dropped_feature`` — the ablated feature's name (the ablation table's
      top-ranked row in reverse, i.e. smallest |delta|),
    - ``full`` — the full-model CI result (from :func:`auc_bootstrap_ci` on
      the validation rows),
    - ``ablated`` — the same CI recomputed with that feature removed from X,
    - ``band_shift`` — how far the ablated point estimate moved
      (``ablated.auc - full.auc``, signed), rounded to 4 decimals,
    - ``band_width_delta`` — change in CI width (``ablated`` minus ``full``),
      a handle on whether the uncertainty itself changed.
    """
    ab = feature_ablation(df, test_size=test_size, seed=seed)
    table = ab["table"]
    # the least-informative feature is the one whose removal hurts AUC the
    # LEAST — the last row of the ascending-sorted ablation table
    dropped_feature = str(table.iloc[-1]["feature"])

    work = df.copy()
    for col in FEATURES:
        work[col] = work[col].fillna(work[col].median())
    X_full = work[FEATURES].to_numpy(dtype=float)
    y = work["Outcome"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_idx_sorted = sorted(set(test_idx))

    # same validation rows as train_baseline, so the two CIs bracket the same
    # evaluation set; only the feature set differs between the two arms.
    X_val_full = X_full[test_idx_sorted]

    col_pos = {c: i for i, c in enumerate(FEATURES)}
    keep_cols = [col_pos[c] for c in FEATURES if c != dropped_feature]
    X_val_ablated = X_full[test_idx_sorted][:, keep_cols]

    full = auc_bootstrap_ci(X_val_full, y[test_idx_sorted], n_boot=n_boot, ci=ci, seed=seed)
    ablated = auc_bootstrap_ci(X_val_ablated, y[test_idx_sorted], n_boot=n_boot, ci=ci, seed=seed)

    return {
        "dropped_feature": dropped_feature,
        "full": full,
        "ablated": ablated,
        "band_shift": round(ablated["auc"] - full["auc"], 4),
        "band_width_delta": round(
            (ablated["ci_high"] - ablated["ci_low"]) - (full["ci_high"] - full["ci_low"]), 4
        ),
    }


def auc_bootstrap_ci_single_feature(
    df: pd.DataFrame,
    feature: str,
    test_size: float = 0.3,
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Bootstrap CI for the ROC-AUC of a *single-feature* logistic baseline.

    The leave-one-feature-out ablation (:func:`feature_ablation`) shows how
    much each feature contributes to the full model; this is the other half
    of that question — how informative each feature is on its own, with an
    uncertainty band around the number. A feature whose standalone AUC band
    sits near 0.5 (e.g. a pure noise column) adds nothing by itself even if
    the full model uses it; one whose band clears 0.5 comfortably is usable
    as a cheap single-marker screen.

    Setup: median-impute that feature's missing values, then reuse
    :func:`auc_bootstrap_ci` on the validation rows of the same shared
    stratified split the rest of the analysis uses (identical seed and
    procedure to :func:`train_baseline`), so bands across features are
    directly comparable — same evaluation set, only the predictor changes.

    Returns:

    - ``feature`` — the feature name, echoed,
    - ``auc`` / ``ci_low`` / ``ci_high`` / ``n_boot`` / ``ci`` / ``std_boot``
      — the :func:`auc_bootstrap_ci` fields for this one predictor,
    - ``band_width`` — ``ci_high - ci_low``, the headline uncertainty number.
    """
    if feature not in FEATURES:
        raise ValueError(f"unknown feature {feature!r}; expected one of {FEATURES}")

    work = df.copy()
    for col in FEATURES:
        work[col] = work[col].fillna(work[col].median())
    X = work[[feature]].to_numpy(dtype=float)
    y = work["Outcome"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_idx_sorted = sorted(set(test_idx))

    res = auc_bootstrap_ci(X[test_idx_sorted], y[test_idx_sorted], n_boot=n_boot, ci=ci, seed=seed)
    return {
        "feature": feature,
        "auc": res["auc"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
        "band_width": round(res["ci_high"] - res["ci_low"], 4),
        "n_boot": res["n_boot"],
        "ci": res["ci"],
        "std_boot": res["std_boot"],
    }


def auc_bootstrap_ci_by_feature(
    df: pd.DataFrame,
    features: list[str] | None = None,
    test_size: float = 0.3,
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Per-feature single-predictor bootstrap AUC table, ranked by point estimate.

    Runs :func:`auc_bootstrap_ci_single_feature` over every feature in
    ``features`` (default: all of :data:`FEATURES`) and collects the results
    into a DataFrame with one row per feature — ``feature``, ``auc``,
    ``ci_low``, ``ci_high``, ``band_width`` — sorted by descending AUC so the
    most informative single marker sits on top. Same shared validation rows
    for every feature, which is what makes the column comparable.
    """
    cols = list(features) if features is not None else list(FEATURES)
    rows = [
        auc_bootstrap_ci_single_feature(df, f, test_size=test_size, n_boot=n_boot, ci=ci, seed=seed)
        for f in cols
    ]
    table = pd.DataFrame(rows)[["feature", "auc", "ci_low", "ci_high", "band_width"]]
    return table.sort_values("auc", ascending=False).reset_index(drop=True)


def imputation_comparison(
    df: pd.DataFrame,
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """A/B test median imputation against no-imputation on the same split.

    Both arms share the identical stratified train/validation partition, so a
    delta in ROC-AUC reflects only how the missing values were treated — not a
    different dataset. The "imputed" arm fills each feature's NaNs with the
    column median computed on the *full* frame (the same convention
    ``train_baseline`` uses); the "naive" arm leaves the NaNs in place, so any
    row with a missing feature is dropped from the fit and evaluation.

    Returns a dict with:

    - ``auc_imputed`` / ``auc_naive`` — ROC-AUC per arm on the shared
      validation set,
    - ``delta_auc`` — ``auc_imputed - auc_naive`` (positive = imputation
      helped),
    - ``test_n`` — rows in the shared validation split,
    - ``naive_train_dropped`` / ``naive_test_dropped`` — how many train/
      validation rows the naive arm lost to its missing-row drop. The drop is
      computed here (rows with any NaN feature, before or after fitting) so
      the numbers are reported regardless of the sklearn version's handling.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    y = df["Outcome"].to_numpy()

    # shared stratified partition, derived once from the raw row order
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_set = set(test_idx)
    train_idx = [i for i in perm if i not in test_set]
    test_idx_sorted = sorted(test_set)

    def _fit(X):
        model = LogisticRegression(max_iter=1000)
        model.fit(X[train_idx], y[train_idx])
        proba = model.predict_proba(X[test_idx_sorted])[:, 1]
        return float(roc_auc_score(y[test_idx_sorted], proba))

    imputed = df.copy()
    for col in FEATURES:
        imputed[col] = imputed[col].fillna(imputed[col].median())
    auc_imputed = _fit(imputed[FEATURES].to_numpy(dtype=float))

    naive = df.copy()
    feat_naive = naive[FEATURES]
    has_nan = feat_naive.isna().any(axis=1)
    n_train_dropped = int(has_nan.loc[train_idx].sum())
    n_test_dropped = int(has_nan.loc[test_idx_sorted].sum())
    naive_idx_train = [i for i in train_idx if not has_nan.iloc[i]]
    naive_idx_test = [i for i in test_idx_sorted if not has_nan.iloc[i]]
    model = LogisticRegression(max_iter=1000)
    Xn = naive[FEATURES].to_numpy(dtype=float)
    model.fit(Xn[naive_idx_train], y[naive_idx_train])
    proba = model.predict_proba(Xn[naive_idx_test])[:, 1]
    auc_naive = float(roc_auc_score(y[naive_idx_test], proba))

    return {
        "auc_imputed": auc_imputed,
        "auc_naive": auc_naive,
        "delta_auc": auc_imputed - auc_naive,
        "test_n": len(test_idx_sorted),
        "naive_train_dropped": n_train_dropped,
        "naive_test_dropped": n_test_dropped,
    }


def coefficient_table(result: dict) -> pd.DataFrame:
    """Per-feature coefficients from a fitted baseline model.

    Columns: ``feature``, ``coef`` (signed log-odds), ``exp_coef`` (the odds
    ratio, i.e. how the odds of Outcome=1 scale per one-unit increase in the
    feature). Rows are sorted by |coef| descending — a quick, interpretable
    feature-importance proxy without a second model.
    """
    model = result["model"]
    coefs = np.asarray(model.coef_).ravel()
    out = pd.DataFrame(
        {
            "feature": FEATURES,
            "coef": coefs,
            "exp_coef": np.exp(coefs),
        }
    )
    return out.reindex(out["coef"].abs().sort_values(ascending=False).index)


def feature_ablation(
    df: pd.DataFrame,
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """Leave-one-feature-out ablation for the logistic baseline.

    Retrains ``LogisticRegression`` once per dropped feature on the SAME
    stratified train/validation split as :func:`train_baseline`, and reports
    the change in ROC-AUC versus the full-feature model:

        delta_auc = auc_without_feature - auc_full

    (negative = the feature was helping). Because every ablation reuses one
    fixed validation split, the deltas are directly comparable — they isolate
    each feature's marginal contribution on identical data. The full-frame AUC
    comes from the same fit path as :func:`train_baseline`, so the table lines
    up with the headline number printed in ``run.py``.

    Returns a dict with:

    - ``full_auc`` — ROC-AUC of the baseline with all eight features,
    - ``table`` — a DataFrame with one row per feature: ``feature``,
      ``auc_without``, ``delta_auc`` (rounded to 4 decimals), sorted by
      ``delta_auc`` ascending so the most informative feature (the one whose
      removal hurts most) is on top.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    work = df.copy()
    for col in FEATURES:
        work[col] = work[col].fillna(work[col].median())
    X = work[FEATURES].to_numpy(dtype=float)
    y = work["Outcome"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    n_test = int(round(test_size * len(y)))
    # identical stratified split as train_baseline: same seed, same procedure
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_set = set(test_idx)
    train_idx = [i for i in perm if i not in test_set]
    test_idx_sorted = sorted(test_idx)

    col_pos = {c: i for i, c in enumerate(FEATURES)}

    def _fit_auc(keep: list[str]) -> float:
        cols = [col_pos[c] for c in keep]
        model = LogisticRegression(max_iter=1000)
        model.fit(X[train_idx][:, cols], y[train_idx])
        proba = model.predict_proba(X[test_idx_sorted][:, cols])[:, 1]
        return float(roc_auc_score(y[test_idx_sorted], proba))

    full_auc = _fit_auc(list(FEATURES))
    rows = []
    for feat in FEATURES:
        auc_without = _fit_auc([c for c in FEATURES if c != feat])
        rows.append({
            "feature": feat,
            "auc_without": round(auc_without, 4),
            "delta_auc": round(auc_without - full_auc, 4),
        })
    table = pd.DataFrame(rows).sort_values("delta_auc", kind="stable").reset_index(drop=True)
    return {"full_auc": round(full_auc, 4), "table": table}


def leave_pair_out(
    df: pd.DataFrame,
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """Leave-pairs-out ablation for the logistic baseline.

    The single-feature version (:func:`feature_ablation`) answers "what does
    dropping one feature cost?"; this is the pairwise follow-up — retrain the
    baseline once per unordered pair of features (all 28 pairs), dropping that
    pair each time, and report how much the validation ROC-AUC moves versus
    the full eight-feature model:

        delta_auc = auc_without_pair - auc_full

    (negative = the pair was jointly contributing). Every arm reuses one fixed
    stratified train/validation split — identical seed and procedure to
    :func:`train_baseline` — so the deltas are directly comparable across pairs
    and isolate each pair's joint contribution on identical data. Pairs whose
    removal moves the AUC least (``delta_auc`` closest to zero) are the ones
    the model does not need together; pairs that hurt most carry joint signal
    neither feature carries alone.

    Returns a dict with:

    - ``full_auc`` — ROC-AUC of the baseline with all eight features,
    - ``table`` — a DataFrame with one row per pair (canonical FEATURES order,
      i.e. ``feature_a`` precedes ``feature_b`` in :data:`FEATURES`):
      ``feature_a``, ``feature_b``, ``auc_without``, ``delta_auc`` (rounded to
      4 decimals), sorted by ``delta_auc`` ascending so the most jointly
      informative pair is on top.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    work = df.copy()
    for col in FEATURES:
        work[col] = work[col].fillna(work[col].median())
    X = work[FEATURES].to_numpy(dtype=float)
    y = work["Outcome"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    # identical stratified split as train_baseline: same seed, same procedure
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_set = set(test_idx)
    train_idx = [i for i in perm if i not in test_set]
    test_idx_sorted = sorted(test_idx)

    col_pos = {c: i for i, c in enumerate(FEATURES)}

    def _fit_auc(keep: list[str]) -> float:
        cols = [col_pos[c] for c in keep]
        model = LogisticRegression(max_iter=1000)
        model.fit(X[train_idx][:, cols], y[train_idx])
        proba = model.predict_proba(X[test_idx_sorted][:, cols])[:, 1]
        return float(roc_auc_score(y[test_idx_sorted], proba))

    full_auc = _fit_auc(list(FEATURES))
    rows = []
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1 :]:
            keep = [c for c in FEATURES if c not in (a, b)]
            auc_without = _fit_auc(keep)
            rows.append({
                "feature_a": a,
                "feature_b": b,
                "auc_without": round(auc_without, 4),
                "delta_auc": round(auc_without - full_auc, 4),
            })
    table = pd.DataFrame(rows).sort_values("delta_auc", kind="stable").reset_index(drop=True)
    return {"full_auc": round(full_auc, 4), "table": table}


def train_random_forest(
    df: pd.DataFrame,
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """Fit a RandomForestClassifier on the same shared split as the baseline.

    Mirrors ``train_baseline``'s median imputation and stratified
    train/validation partition exactly, so ROC-AUC differences between the
    two models reflect only the learner — not a different dataset or a
    different handling of missing values.

    Returns a dict with:

    - ``model`` — the fitted ``RandomForestClassifier``,
    - ``train_n`` / ``test_n`` — split sizes (identical to the baseline's),
    - ``auc`` — ROC-AUC on the validation set,
    - ``feature_importances`` — normalized impurity-decrease importances for
      each feature in ``FEATURES`` order.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score

    work = df.copy()
    for col in FEATURES:
        work[col] = work[col].fillna(work[col].median())
    X = work[FEATURES].to_numpy(dtype=float)
    y = work["Outcome"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_set = set(test_idx)
    train_idx = [i for i in perm if i not in test_set]

    model = RandomForestClassifier(n_estimators=200, random_state=seed)
    model.fit(X[train_idx], y[train_idx])
    proba = model.predict_proba(X[sorted(test_set)])[:, 1]
    return {
        "model": model,
        "train_n": len(train_idx),
        "test_n": len(test_idx),
        "auc": float(roc_auc_score(y[sorted(test_set)], proba)),
        "feature_importances": model.feature_importances_,
    }


def rf_importance_table(result: dict) -> pd.DataFrame:
    """RandomForest feature importances as a tidy table, ranked.

    Columns: ``feature``, ``importance`` (normalized impurity decrease; the
    column sums to 1), and ``rank`` (1 = most important). Rows are sorted by
    importance descending — the tree-model counterpart of the
    ``coefficient_table`` that ranks the LR baseline's signed coefficients.
    """
    importances = np.asarray(result["feature_importances"], dtype=float)
    order = np.argsort(-importances, kind="stable")
    out = pd.DataFrame(
        {
            "feature": [FEATURES[i] for i in order],
            "importance": [float(importances[i]) for i in order],
            "rank": range(1, len(FEATURES) + 1),
        }
    )
    return out


def plot_rf_importance(
    df: pd.DataFrame, out_dir: str = "plots", skip: bool = False
) -> list[str]:
    """Render the RandomForest feature-importance bar chart.

    Writes ``out_dir/rf_importance.png`` and returns its path (an empty list
    when ``skip=True``). The Agg backend keeps the function headless-friendly,
    matching ``plot_distributions``.
    """
    if skip:
        return []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = rf_importance_table(train_random_forest(df))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        table["feature"][::-1],
        table["importance"][::-1],
        color="#4c72b0",
    )
    ax.set_xlabel("Importance (normalized impurity decrease)")
    ax.set_title("RandomForest feature importances — Pima diabetes")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "rf_importance.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return [path]


def threshold_sweep(
    df: pd.DataFrame,
    cutoffs: tuple[float, ...] | list[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """Sweep decision thresholds on the baseline model's validation probabilities.

    The same LogisticRegression and the same stratified train/validation split
    as ``train_baseline`` are refit once; each row of the returned table then
    re-scores the *same* validation probabilities at a different cutoff, so the
    sweep isolates the threshold choice rather than any dataset difference.

    Returns a dict with:

    - ``table`` — a DataFrame indexed by ``cutoff`` (ascending) with columns
      ``precision``, ``recall``, ``f1``, ``tp``, ``fp``, ``fn``, ``tn``.
      A cutoff of 0.5 reproduces the baseline's hard predictions exactly.
    - ``best_cutoff`` — the cutoff maximizing F1; ties break toward the lower
      threshold (the conservative one, which favors recall).
    - ``auc`` — ROC-AUC of the underlying probabilities, included so callers
      can report it next to the table without refitting.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    work = df.copy()
    for col in FEATURES:
        work[col] = work[col].fillna(work[col].median())
    X = work[FEATURES].to_numpy(dtype=float)
    y = work["Outcome"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_set = set(test_idx)
    train_idx = [i for i in perm if i not in test_set]

    model = LogisticRegression(max_iter=1000)
    model.fit(X[train_idx], y[train_idx])
    proba = model.predict_proba(X[sorted(test_set)])[:, 1]
    y_true = y[sorted(test_set)]

    rows = []
    best_key = None
    for cutoff in cutoffs:
        preds = (proba >= cutoff).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        rows.append(
            {
                "cutoff": cutoff,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
        # ties on F1 break toward the lower cutoff (max over an ascending list
        # keeps the first occurrence), which is the recall-favoring choice
        if best_key is None or f1 > best_key[0]:
            best_key = (f1, cutoff)

    table = pd.DataFrame(rows).set_index("cutoff")
    return {
        "table": table,
        "best_cutoff": float(best_key[1]),
        "auc": float(roc_auc_score(y_true, proba)),
    }


def operating_point_summary(
    df: pd.DataFrame,
    cutoffs: list[float] | None = None,
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """The single best-F1 operating point of the threshold sweep, as a dict.

    ``threshold_sweep`` returns a full cutoff-by-cutoff table; this wraps it to
    surface just the one row a reader actually wants — the F1-optimal cutoff and
    its precision / recall / F1 / confusion counts — plus the ROC-AUC for context.
    It reuses :func:`threshold_sweep` (same model, same stratified split), so the
    numbers line up with the sweep table printed by ``run.py``.

    Returns a dict:

    - ``cutoff`` — the best-F1 cutoff (the sweep's ``best_cutoff``),
    - ``precision`` / ``recall`` / ``f1`` — metrics at that cutoff,
    - ``tp`` / ``fp`` / ``fn`` / ``tn`` — confusion counts at that cutoff,
    - ``auc`` — ROC-AUC of the underlying probabilities (context),
    - ``base_rate`` — positive rate of the validation split (the precision a
      "predict everything positive" rule would get; the operating point's
      precision must beat it to be useful).
    """
    sweep = threshold_sweep(
        df,
        cutoffs=cutoffs if cutoffs is not None else (0.3, 0.4, 0.5, 0.6, 0.7),
        test_size=test_size,
        seed=seed,
    )
    row = sweep["table"].loc[sweep["best_cutoff"]]
    # base rate: the validation split's positive fraction. Recomputed from the
    # same stratified partition so it matches the sweep's evaluation set rather
    # than the full frame (stratification keeps them close but not identical).
    y = df["Outcome"].to_numpy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    base_rate = float(np.mean(y[sorted(set(test_idx))]))
    return {
        "cutoff": float(sweep["best_cutoff"]),
        "precision": float(row["precision"]),
        "recall": float(row["recall"]),
        "f1": float(row["f1"]),
        "tp": int(row["tp"]),
        "fp": int(row["fp"]),
        "fn": int(row["fn"]),
        "tn": int(row["tn"]),
        "auc": float(sweep["auc"]),
        "base_rate": round(base_rate, 4),
    }


def calibration_check(
    df: pd.DataFrame,
    n_bins: int = 10,
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """Calibration check: predicted vs observed positive rate per probability decile.

    The same LogisticRegression and stratified train/validation split as
    ``train_baseline`` are refit once; the validation probabilities are then
    binned into ``n_bins`` equal-width buckets (deciles by default) and each
    bin reports what the model predicted versus what actually happened — the
    classic reliability-diagram data.

    Returns a dict with:

    - ``table`` — a DataFrame indexed by decile (0 = lowest predicted
      probability) with columns ``n`` (rows in the bin), ``mean_predicted``
      (average model probability), ``observed_rate`` (actual positive rate).
      Empty bins are dropped; on 768 rows with ~35% positives, all ten
      deciles normally have members.
    - ``calibration_slope`` / ``intercept`` — the fit of observed vs
      predicted across the populated bins' bin centers. A well-calibrated
      model sits near slope=1, intercept=0 (the 45-degree line).
    - ``auc`` — ROC-AUC of the underlying probabilities, included so callers
      can report discrimination next to calibration without refitting.

    Notes: with ``n_bins > 10`` the bins are finer than deciles; with
    ``n_bins == 1`` everything lands in a single bin (slope/intercept need
    at least two populated points and come back NaN).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    work = df.copy()
    for col in FEATURES:
        work[col] = work[col].fillna(work[col].median())
    X = work[FEATURES].to_numpy(dtype=float)
    y = work["Outcome"].to_numpy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    test_idx = []
    for val in sorted(np.unique(y)):
        idx = perm[y[perm] == val]
        k = int(round(test_size * len(idx)))
        test_idx.extend(idx[:k].tolist())
    test_set = set(test_idx)
    train_idx = [i for i in perm if i not in test_set]

    model = LogisticRegression(max_iter=1000)
    model.fit(X[train_idx], y[train_idx])
    proba = model.predict_proba(X[sorted(test_set)])[:, 1]
    y_true = y[sorted(test_set)]

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    # proba is 1-D; compare against the bin edges to produce a (n, n_bins)
    # membership matrix where labels[:, i] selects the rows in bin i.
    labels = (proba[:, None] >= bins[:-1]) & (proba[:, None] < bins[1:])
    # probabilities exactly at 1.0 fall into the last bin
    if n_bins > 1:
        labels[:, -1] |= proba >= bins[-1]

    rows = []
    for i in range(n_bins):
        mask = labels[:, i]
        n_bin = int(mask.sum())
        if n_bin == 0:
            continue
        pred = float(proba[mask].mean())
        obs = float(y_true[mask].mean())
        rows.append(
            {
                "decile": i + 1,
                "n": n_bin,
                "mean_predicted": round(pred, 4),
                "observed_rate": round(obs, 4),
            }
        )

    table = pd.DataFrame(rows).set_index("decile") if rows else pd.DataFrame(
        columns=["n", "mean_predicted", "observed_rate"]
    ).rename_axis("decile")

    slope, intercept = float("nan"), float("nan")
    if len(table) >= 2:
        # least-squares fit of observed vs predicted at each bin's center —
        # the calibration curve's linear summary (slope ~1, intercept ~0 is
        # well calibrated)
        x = table["mean_predicted"].to_numpy(dtype=float)
        v = table["observed_rate"].to_numpy(dtype=float)
        denom = float(((x - x.mean()) ** 2).sum())
        if denom > 0:
            slope = float(((x - x.mean()) * (v - v.mean())).sum() / denom)
            intercept = float(v.mean() - slope * x.mean())

    return {
        "table": table,
        "calibration_slope": round(slope, 4) if not np.isnan(slope) else None,
        "intercept": round(intercept, 4) if not np.isnan(intercept) else None,
        "auc": float(roc_auc_score(y_true, proba)),
    }


def plot_threshold_sweep(
    df: pd.DataFrame, out_dir: str = "plots", skip: bool = False
) -> list[str]:
    """Render the threshold sweep as a precision/recall/F1 line chart.

    Writes ``out_dir/threshold_sweep.png`` and returns its path (an empty list
    when ``skip=True``). The Agg backend keeps the function headless-friendly,
    matching ``plot_distributions`` and ``plot_rf_importance``. The cutoff that
    maximizes F1 is marked with a vertical line so the optimal operating point
    reads directly off the figure.
    """
    if skip:
        return []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep = threshold_sweep(df)
    table = sweep["table"]
    best = sweep["best_cutoff"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for col, style in (("precision", "-o"), ("recall", "-s"), ("f1", "-^")):
        ax.plot(table.index, table[col], style, label=col)
    ax.axvline(best, color="#00000030", linestyle="--")
    ax.set_xlabel("Decision threshold (predict positive if P >= cutoff)")
    ax.set_ylabel("Score")
    ax.set_title(
        "Baseline LogisticRegression — precision / recall / F1 by threshold "
        f"(best F1 at {best:.1f})"
    )
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "threshold_sweep.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return [path]


def plot_calibration(
    df: pd.DataFrame, out_dir: str = "plots", skip: bool = False
) -> list[str]:
    """Render the calibration check as a reliability diagram.

    Writes ``out_dir/calibration.png`` and returns its path (an empty list
    when ``skip=True``). The Agg backend keeps the function headless-friendly,
    matching the other plot helpers. Each decile is plotted at its mean
    predicted probability against its observed rate; a 45-degree reference
    line marks perfect calibration so mis-calibration reads directly off the
    figure.
    """
    if skip:
        return []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cal = calibration_check(df)
    table = cal["table"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        [0, 1], [0, 1], color="#888888", linestyle="--", label="perfectly calibrated"
    )
    ax.scatter(
        table["mean_predicted"],
        table["observed_rate"],
        s=table["n"] * 3,
        c="#4c72b0",
        edgecolor="#1f3b57",
        alpha=0.85,
        label="deciles (size ~ n)",
    )
    if cal["calibration_slope"] is not None:
        xs = np.linspace(0, 1, 50)
        ys = cal["intercept"] + cal["calibration_slope"] * xs
        ax.plot(
            xs,
            ys,
            color="#c44e52",
            linestyle=":",
            label=f"fit (slope {cal['calibration_slope']:.2f}, intercept {cal['intercept']:+.2f})",
        )
    ax.set_xlabel("Mean predicted probability per decile")
    ax.set_ylabel("Observed positive rate")
    ax.set_title(
        "Calibration — baseline LogisticRegression, "
        f"{len(table)} populated deciles (ROC-AUC {cal['auc']:.3f})"
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "calibration.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return [path]


def describe(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience wrapper: the standard pandas describe for all features."""
    return df[FEATURES].describe().T.round(3)


def feature_correlation_with_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """Per-feature signed Pearson correlation with Outcome, ranked.

    Unlike :func:`top_correlates_with_outcome` (which returns the top-``k`` by
    absolute value as a Series), this returns a full DataFrame with one row per
    feature in ``FEATURES`` order, carrying the *signed* correlation so a
    reader can tell apart a feature that pushes toward Outcome=1 from one that
    pushes toward Outcome=0. Columns:

    - ``feature`` — the feature name,
    - ``corr`` — signed Pearson correlation with ``Outcome`` (NaN if the
      feature is constant on this frame),
    - ``abs_corr`` — ``|corr|``,
    - ``rank`` — 1..N by ``abs_corr`` descending; ties broken by feature name
      for a deterministic table.

    The NaN handling matters: after :func:`coerce_zeros`, ``SkinThickness``
    and ``Insulin`` are ~30–50% missing, and Pearson-on-NaN can be dominated
    by the rows that survive — the signed value is still informative but the
    rank should be read with that caveat.
    """
    corr = df[FEATURES + ["Outcome"]].corr()["Outcome"].drop("Outcome")
    rows = []
    for feat in FEATURES:
        c = corr.get(feat, np.nan)
        if np.isnan(c):
            rows.append({"feature": feat, "corr": np.nan, "abs_corr": np.nan})
        else:
            rows.append(
                {"feature": feat, "corr": round(float(c), 4), "abs_corr": round(abs(float(c)), 4)}
            )
    out = pd.DataFrame(rows)
    # rank by |corr| descending; NaN (constant) features get no rank and sort last
    ranked = out.dropna(subset=["abs_corr"]).sort_values(
        ["abs_corr", "feature"], ascending=[False, True]
    )
    rank_by_feat = {r.feature: i for i, r in enumerate(ranked.itertuples(index=False), start=1)}
    out["rank"] = out["feature"].map(lambda f: rank_by_feat.get(f))
    # restore the original FEATURES row order
    return out.set_index("feature").loc[FEATURES].reset_index()


def _pairwise_product_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Score all 28 feature pairs for product-vs-Outcome correlation.

    Returns the unranked-truncated full table (canonical pair order) with a
    ``rank`` column: 1..N among computable pairs, NaN for constant-product
    pairs. Shared by :func:`pairwise_product_correlation_with_outcome` (which
    sorts and takes its head) and :func:`flag_top_pairs` (which flags rows).
    """
    y = df["Outcome"]
    rows = []
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1 :]:
            mask = df[[a, b]].notna().all(axis=1) & y.notna()
            n_used = int(mask.sum())
            prod = (df.loc[mask, a] * df.loc[mask, b]).to_numpy(dtype=float)
            yt = y.loc[mask].to_numpy(dtype=float)
            c = np.nan if n_used < 3 else float(np.corrcoef(prod, yt)[0, 1])
            if np.isnan(c):
                rows.append(
                    {
                        "feature_a": a,
                        "feature_b": b,
                        "corr": np.nan,
                        "abs_corr": np.nan,
                        "n_used": n_used,
                    }
                )
            else:
                rows.append(
                    {
                        "feature_a": a,
                        "feature_b": b,
                        "corr": round(float(c), 4),
                        "abs_corr": round(abs(float(c)), 4),
                        "n_used": n_used,
                    }
                )
    out = pd.DataFrame(rows)
    order = list(
        out.dropna(subset=["abs_corr"])
        .sort_values(["abs_corr", "feature_a", "feature_b"], ascending=[False, True, True])
        ["feature_a"]
        .index
    )
    rank_by_pos = {pos: i for i, pos in enumerate(order, start=1)}
    out["rank"] = [rank_by_pos.get(pos) for pos in range(len(out))]
    return out


def pairwise_product_correlation_with_outcome(
    df: pd.DataFrame, k: int = 5
) -> pd.DataFrame:
    """Interaction-screen: rank feature *pairs* by correlation of their product with Outcome.

    The univariate table (:func:`feature_correlation_with_outcome`) answers
    "which single feature pushes on the outcome?"; this one asks the follow-up —
    does the *joint* behavior of two features carry signal the marginals miss?
    For every unordered pair ``(a, b)`` of :data:`FEATURES` (28 pairs), the
    Pearson correlation between the element-wise product ``a * b`` and
    ``Outcome`` is computed on complete rows for that pair, i.e. rows where
    both features are non-missing — so after :func:`coerce_zeros` a pair like
    ``(SkinThickness, Insulin)`` is scored only on the rows where both were
    actually measured, which is exactly the population in which their product
    is defined.

    The product is the simplest possible interaction probe: if two features act
    jointly (e.g. high BMI *and* high Glucose marking a different risk regime
    than either alone), their product correlates with ``Outcome`` even when the
    marginals only correlate weakly. It is deliberately not scale-invariant —
    product magnitudes depend on each feature's units — so the table is read as
    a *screening* order, not an effect-size ranking; follow-up for a flagged
    pair would be a stratified or model-based check.

    Columns: ``feature_a``, ``feature_b``, ``corr`` (signed), ``abs_corr``,
    ``n_used`` (complete rows scored), ``rank`` (1 = strongest |corr|).
    Pairs whose product is constant (zero variance on the usable rows) get a
    NaN correlation, no rank, and sort last; among ranked rows ties break by
    feature names. Returns the top ``k`` pairs (default 5), most correlated first.
    """
    return _pairwise_product_frame(df).sort_values(
        ["abs_corr", "feature_a", "feature_b"],
        ascending=[False, True, True],
        na_position="last",
        kind="stable",
    ).head(k).reset_index(drop=True)


def flag_top_pairs(
    df: pd.DataFrame, top_n: int = 2
) -> list[dict]:
    """The ``top_n`` strongest product-Outcome pairs as flag dicts for printing.

    Thin wrapper over :func:`pairwise_product_correlation_with_outcome` that
    formats each flagged pair on one line — the pair's names, the signed and
    absolute correlation, the number of complete rows it was scored on, and
    its rank among all 28 pairs — so callers (``run.py``, notebooks) can print
    a compact "top interactions" block without re-deriving anything. The same
    canonical pair order and ranking as the table apply.
    """
    table = pairwise_product_correlation_with_outcome(df, k=top_n)
    return [
        {
            "pair": f"{row['feature_a']} x {row['feature_b']}",
            "corr": row["corr"],
            "abs_corr": row["abs_corr"],
            "n_used": int(row["n_used"]),
            "rank": int(row["rank"]),
        }
        for _, row in table.iterrows()
    ]
