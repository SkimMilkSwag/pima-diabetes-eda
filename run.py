#!/usr/bin/env python3
"""Run the Pima Indians Diabetes EDA and print the key tables to stdout.

A headless stand-in for the notebook — useful in CI or on a machine without
Jupyter. The same analysis lives in ``eda.py``; this just wires the prints.
"""

from __future__ import annotations

import os

import eda


def main() -> None:
    raw = eda.load()
    df, coerced = eda.coerce_zeros(raw)

    print(f"Loaded {len(df)} rows, {df.shape[1]} columns.")
    print("\nZero-as-missing values coerced to NaN:")
    for col, n in sorted(coerced.items()):
        if n:
            print(f"  {col}: {n}")

    print("\nMissingness report (post-coercion):")
    print(eda.missing_report(df).to_string(index=False))

    # skip figure rendering in CI: matplotlib is a plotting-only concern and
    # its render cost dominates the run time with no analysis value there
    ci = os.environ.get("CI", "").strip() not in ("", "0")

    oc = eda.outcome_counts(raw)
    print(
        f"\nOutcome: {oc['outcome_1']} positive / {oc['outcome_0']} negative "
        f"({oc['positive_rate']:.1%} positive)"
    )

    print("\nFeature means by outcome (delta = pos - neg):")
    print(eda.feature_means_by_outcome(df).to_string())

    print("\nTop features by |correlation| with Outcome:")
    top = eda.top_correlates_with_outcome(df, k=5)
    for feat, val in top.items():
        sign = "+" if eda.correlation_matrix(df).loc[feat, "Outcome"] >= 0 else "-"
        print(f"  {feat}: {sign}{val:.3f}")

    print("\nFull correlation matrix:")
    print(eda.correlation_matrix(df).to_string())

    print("\nPairwise product-vs-Outcome screen (top 5 of 28 feature pairs):")
    pair_table = eda.pairwise_product_correlation_with_outcome(df, k=5)
    for row in pair_table.itertuples(index=False):
        print(
            f"  {row.rank:2d}  {row.feature_a:26s} x {row.feature_b:24s} "
            f"corr={row.corr:+.3f}  (n={int(row.n_used)})"
        )
    flags = eda.flag_top_pairs(df)
    print(
        f"  flagged top-2: "
        + ", ".join(
            f"{f['pair']} ({f['corr']:+.3f})" for f in flags
        )
    )

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
    paths = eda.plot_distributions(df, out_dir=out_dir, skip=ci)
    if ci:
        print("\nSkipped boxplot figure rendering (CI mode).")
    else:
        print(f"\nWrote {len(paths)} boxplot comparison figures to {out_dir}/")

    result = eda.train_baseline(df)
    cm = result["confusion_matrix"]
    print(
        f"\nLogisticRegression baseline: ROC-AUC {result['auc']:.3f} "
        f"(train {result['train_n']} / validation {result['test_n']})"
    )
    print("Validation confusion matrix:")
    print(f"  TN {cm[0,0]:4d}  FP {cm[0,1]:4d}")
    print(f"  FN {cm[1,0]:4d}  TP {cm[1,1]:4d}")

    ci = eda.auc_bootstrap_ci(
        df[eda.FEATURES].fillna(df[eda.FEATURES].median()).to_numpy(dtype=float),
        df["Outcome"].to_numpy(),
    )
    print(
        f"ROC-AUC 95% CI (bootstrap, {ci['n_boot']} resamples): "
        f"{ci['ci_low']:.3f} - {ci['ci_high']:.3f} "
        f"(sd {ci['std_boot']:.3f})"
    )

    print(
        f"\nFeature coefficients (sorted by |coef|; exp_coef = odds ratio):"
    )
    table = eda.coefficient_table(result)
    for row in table.itertuples(index=False):
        print(f"  {row.feature:28s} coef={row.coef:+.3f}  odds_ratio={row.exp_coef:.3f}")

    ab = eda.feature_ablation(df)
    at = ab["table"]
    print(
        f"\nFeature ablation (retrain baseline on the same split, one feature "
        f"dropped per row; full-feature ROC-AUC {ab['full_auc']:.3f}):"
    )
    print("  rank  feature                    auc_without   delta_auc")
    for i, row in enumerate(at.itertuples(index=False), start=1):
        print(
            f"  {i:4d}  {row.feature:28s} {row.auc_without:.3f}     "
            f"{row.delta_auc:+.4f}"
        )

    # leave-pairs-out: does any feature PAIR carry joint signal the single-
    # feature ablation misses? (the pairwise follow-up to the table above)
    lpo = eda.leave_pair_out(df)
    lt = lpo["table"]
    print(
        f"\nLeave-pairs-out ablation (retrain baseline per dropped pair; "
        f"full-feature ROC-AUC {lpo['full_auc']:.3f}, top 5 of {len(lt)} pairs):"
    )
    for i, row in enumerate(lt.head(5).itertuples(index=False), start=1):
        print(
            f"  {i:4d}  {row.feature_a:26s} x {row.feature_b:24s} "
            f"auc_without={row.auc_without:.3f}  delta={row.delta_auc:+.4f}"
        )

    # bootstrap-CI ablation sanity check: does dropping the least-informative
    # feature (per the ablation table) actually move the uncertainty band?
    ciab = eda.auc_bootstrap_ci_ablation_check(df, n_boot=200)
    print(
        f"\nBootstrap-CI ablation check (drop {ciab['dropped_feature']}, "
        f"{ciab['full']['n_boot']} resamples each arm): full AUC {ciab['full']['auc']:.3f} "
        f"[{ciab['full']['ci_low']:.3f}-{ciab['full']['ci_high']:.3f}] vs. ablated "
        f"{ciab['ablated']['auc']:.3f} [{ciab['ablated']['ci_low']:.3f}-"
        f"{ciab['ablated']['ci_high']:.3f}] (band shift {ciab['band_shift']:+.4f}, "
        f"width delta {ciab['band_width_delta']:+.4f})"
    )

    # per-feature single-predictor bootstrap CIs: how informative is each
    # marker on its own, with an uncertainty band? (the other half of the
    # leave-one-out ablation above)
    per_feat = eda.auc_bootstrap_ci_by_feature(df, n_boot=200)
    print("\nSingle-feature ROC-AUC with bootstrap 95% CI (ranked):")
    for row in per_feat.itertuples(index=False):
        print(
            f"  {row.feature:28s} AUC {row.auc:.3f} "
            f"[{row.ci_low:.3f}-{row.ci_high:.3f}]  width {row.band_width:.4f}"
        )

    rf = eda.train_random_forest(df)
    rf_table = eda.rf_importance_table(rf)
    print(
        f"\nRandomForest (200 trees, same shared split): ROC-AUC {rf['auc']:.3f} "
        f"vs. logistic baseline {result['auc']:.3f}"
    )
    print("Feature importances (normalized impurity decrease, ranked):")
    for row in rf_table.itertuples(index=False):
        bar = "#" * int(round(row.importance * 40))
        print(f"  {row.rank:2d} {row.feature:28s} {row.importance:.3f}  {bar}")
    rf_paths = eda.plot_rf_importance(df, out_dir=out_dir, skip=ci)
    if not ci and rf_paths:
        print(f"Wrote RF importance chart to {rf_paths[0]}")

    ab = eda.imputation_comparison(df)
    verdict = "imputation helps" if ab["delta_auc"] >= 0 else "imputation hurts"
    print(
        f"\nImputation A/B (median vs. no imputation, shared split of {ab['test_n']} validation rows): "
        f"imputed ROC-AUC {ab['auc_imputed']:.3f} vs. naive {ab['auc_naive']:.3f} "
        f"(delta {ab['delta_auc']:+.3f}; the naive arm drops "
        f"{ab['naive_train_dropped']} train / {ab['naive_test_dropped']} validation rows) — {verdict}"
    )

    sweep = eda.threshold_sweep(df)
    table = sweep["table"]
    print(
        f"\nThreshold sweep on the baseline's validation probabilities "
        f"(ROC-AUC {sweep['auc']:.3f}):"
    )
    print("  cutoff  precision   recall      f1      TP   FP   FN   TN")
    for cutoff, row in table.iterrows():
        print(
            f"  {cutoff:.1f}   {row['precision']:8.3f}   {row['recall']:8.3f}   "
            f"{row['f1']:6.3f}   {int(row['tp']):4d}  {int(row['fp']):3d}  "
            f"{int(row['fn']):3d}  {int(row['tn']):4d}"
        )
    print(f"  best cutoff by F1: {sweep['best_cutoff']:.1f}")
    op = eda.operating_point_summary(df)
    print(
        f"  best-F1 operating point: cutoff {op['cutoff']:.1f} "
        f"(precision {op['precision']:.3f} vs. base rate {op['base_rate']:.3f}, "
        f"recall {op['recall']:.3f}, F1 {op['f1']:.3f})"
    )
    ts_paths = eda.plot_threshold_sweep(df, out_dir=out_dir, skip=ci)
    if not ci and ts_paths:
        print(f"Wrote threshold sweep chart to {ts_paths[0]}")

    cal = eda.calibration_check(df)
    ctable = cal["table"]
    slope_str = f"{cal['calibration_slope']:.2f}" if cal["calibration_slope"] is not None else "n/a"
    intercept_str = (
        f"{cal['intercept']:+.2f}" if cal["intercept"] is not None else "n/a"
    )
    print(
        f"\nCalibration check (predicted vs observed positive rate per decile, "
        f"ROC-AUC {cal['auc']:.3f}; fit slope {slope_str}, intercept {intercept_str}):"
    )
    print("  decile   n   mean_predicted   observed_rate")
    for decile, row in ctable.iterrows():
        print(
            f"  {int(decile):6d}  {int(row['n']):3d}   "
            f"{row['mean_predicted']:14.3f}   {row['observed_rate']:15.3f}"
        )
    cal_paths = eda.plot_calibration(df, out_dir=out_dir, skip=ci)
    if not ci and cal_paths:
        print(f"Wrote reliability diagram to {cal_paths[0]}")


if __name__ == "__main__":
    main()
