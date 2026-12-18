"""Full experiment: Next-day rain prediction in Australia.

    python run_experiment.py            # full run
    python run_experiment.py --no-mlp-c # skip the optional MLP-C

Outputs go to results/ (CSV tables) and results/figures/ (PNG figures).
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import data as D
from src import evaluate as E
from src import models as M

SEASON_ORDER = ["Summer", "Autumn", "Winter", "Spring"]


def main(args):
    C.RESULTS_DIR.mkdir(exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    M.set_seeds()
    t0 = time.time()

    # ---------------------------------------------------------------- data
    df = D.engineer(D.load_raw())
    d = D.prepare(use_location=True, df=df)
    fr = d["frames"]
    Xtr, ytr, Xva, yva, Xte, yte = (d["X_train"], d["y_train"], d["X_val"],
                                    d["y_val"], d["X_test"], d["y_test"])
    cw = D.class_weights(ytr)

    split_info = pd.DataFrame([{
        "split": k, "rows": len(f), "start": f["Date"].min().date(),
        "end": f["Date"].max().date(), "locations": f["Location"].nunique(),
        "rain_rate": f[C.TARGET].mean()} for k, f in fr.items()])
    split_info.to_csv(C.RESULTS_DIR / "split_summary.csv", index=False)
    print(split_info.to_string(index=False))
    print(f"Features after preprocessing: {Xtr.shape[1]}")
    print(f"Class weights (from training labels): {cw}")

    probs_val, probs_test, histories, params, tuning_log = {}, {}, {}, {}, []

    # ---------------------------------------------------------------- ANNs
    for name, builder in [("MLP-A", M.build_mlp_a), ("MLP-B", M.build_mlp_b)]:
        print(f"\n=== Training {name} ===")
        M.set_seeds()
        model = builder(Xtr.shape[1])
        histories[name] = M.train_mlp(model, Xtr, ytr, Xva, yva, cw)
        probs_val[name] = model.predict(Xva, verbose=0).ravel()
        probs_test[name] = model.predict(Xte, verbose=0).ravel()
        params[name] = M.count_params(model)

    if not args.no_mlp_c:
        print("\n=== Training MLP-C (MLP-B without Location) ===")
        dn = D.prepare(use_location=False, df=df)
        M.set_seeds()
        model = M.build_mlp_b(dn["X_train"].shape[1], name="MLP_C")
        histories["MLP-C"] = M.train_mlp(model, dn["X_train"], dn["y_train"],
                                         dn["X_val"], dn["y_val"], cw)
        probs_val["MLP-C"] = model.predict(dn["X_val"], verbose=0).ravel()
        probs_test["MLP-C"] = model.predict(dn["X_test"], verbose=0).ravel()
        params["MLP-C"] = M.count_params(model)

    # ------------------------------------------------------ conventional ML
    print("\n=== Logistic Regression ===")
    lr, log = M.fit_logistic_regression(Xtr, ytr, Xva, yva)
    tuning_log += log
    probs_val["LogReg"] = lr.predict_proba(Xva)[:, 1]
    probs_test["LogReg"] = lr.predict_proba(Xte)[:, 1]
    params["LogReg"] = M.count_params(lr)

    print("=== Random Forest ===")
    rf, log = M.fit_random_forest(Xtr, ytr, Xva, yva)
    tuning_log += log
    probs_val["RandomForest"] = rf.predict_proba(Xva)[:, 1]
    probs_test["RandomForest"] = rf.predict_proba(Xte)[:, 1]
    params["RandomForest"] = M.count_params(rf)
    pd.DataFrame(tuning_log).to_csv(C.RESULTS_DIR / "ml_tuning_validation.csv",
                                    index=False)

    # ------------------------------------------------------------ baselines
    for name, fn in [("Persistence", M.persistence_scores),
                     ("Majority", M.majority_scores)]:
        probs_val[name] = fn(fr["val"])
        probs_test[name] = fn(fr["test"])
        params[name] = 0

    # ----------------------------------------- thresholds (validation only)
    thresholds = {k: (0.5 if k in ("Persistence", "Majority")
                      else E.tune_threshold(yva, probs_val[k]))
                  for k in probs_val}

    rows_val, rows_test = [], []
    for k in probs_val:
        for rows, y, p in [(rows_val, yva, probs_val[k]),
                           (rows_test, yte, probs_test[k])]:
            m = E.compute_metrics(y, p, thresholds[k])
            # also report the untuned 0.5 threshold for transparency
            m["macro_F1@0.5"] = E.compute_metrics(y, p, 0.5)["macro_F1"]
            m["recall_rain@0.5"] = E.compute_metrics(y, p, 0.5)["recall_rain"]
            m.update(model=k, params=params[k])
            rows.append(m)
    cols_first = ["model", "params", "threshold", "ROC_AUC", "PR_AUC",
                  "macro_F1", "precision_rain", "recall_rain", "accuracy",
                  "macro_F1@0.5", "recall_rain@0.5"]
    for rows, name in [(rows_val, "metrics_validation.csv"),
                       (rows_test, "metrics_test.csv")]:
        t = pd.DataFrame(rows)
        t = t[cols_first + [c for c in t.columns if c not in cols_first]]
        t.to_csv(C.RESULTS_DIR / name, index=False, float_format="%.4f")
    test_table = pd.DataFrame(rows_test)[cols_first]
    print("\n=== TEST RESULTS (thresholds tuned on validation) ===")
    print(test_table.to_string(index=False, float_format="%.4f"))

    # ---------------------------------------- per-location and per-season
    learned = [k for k in probs_test if k not in ("Majority",)]
    by_loc, by_season = [], []
    for k in learned:
        g = E.grouped_metrics(fr["test"], yte, probs_test[k], thresholds[k], "Location")
        g["model"] = k
        by_loc.append(g)
        g = E.grouped_metrics(fr["test"], yte, probs_test[k], thresholds[k], "Season")
        g["model"] = k
        by_season.append(g)
    by_loc = pd.concat(by_loc)
    by_season = pd.concat(by_season)
    by_loc.to_csv(C.RESULTS_DIR / "test_by_location.csv", index=False,
                  float_format="%.4f")
    by_season.to_csv(C.RESULTS_DIR / "test_by_season.csv", index=False,
                     float_format="%.4f")

    # ----------------------------------------- false-negative analysis
    # Missed rain days of the best ANN by test PR-AUC: how do they differ
    # from correctly caught rain days?
    ann_names = [k for k in probs_test if k.startswith("MLP")]
    best_ann = max(ann_names, key=lambda k: E.compute_metrics(
        yva, probs_val[k], thresholds[k])["PR_AUC"])
    te = fr["test"].copy()
    te["pred"] = (probs_test[best_ann] >= thresholds[best_ann]).astype(int)
    te["prob"] = probs_test[best_ann]
    rainy = te[te[C.TARGET] == 1]
    fn_cols = ["Rainfall", "Humidity3pm", "Pressure3pm", "Cloud3pm",
               "Sunshine", "WindGustSpeed", "RainToday", "prob"]
    fn_summary = rainy.groupby(rainy["pred"].map({0: "missed (FN)", 1: "caught (TP)"}))[
        fn_cols].median().T
    fn_summary.to_csv(C.RESULTS_DIR / f"false_negatives_{best_ann}.csv",
                      float_format="%.3f")
    print(f"\nMedian conditions on rainy test days, {best_ann}:")
    print(fn_summary.to_string(float_format="%.2f"))

    # -------------------------------------------- feature importance (RF)
    imp = pd.Series(rf.feature_importances_, index=d["feature_names"]) \
        .sort_values(ascending=False)
    imp.to_csv(C.RESULTS_DIR / "rf_feature_importance.csv", header=["importance"])

    # -------------------------------------------------------------- figures
    E.plot_loss_curves(histories, C.FIG_DIR / "loss_curves.png")
    scored = {k: v for k, v in probs_test.items() if k not in ("Persistence", "Majority")}
    E.plot_roc_pr(yte, scored, C.FIG_DIR / "roc_pr_test.png")
    E.plot_confusion_matrices(
        yte, {f"{k} (t={thresholds[k]:.2f})": (probs_test[k] >= thresholds[k]).astype(int)
              for k in probs_test if k != "Majority"},
        C.FIG_DIR / "confusion_matrices_test.png")
    focus = by_loc[by_loc["Location"].isin(C.FOCUS_LOCATIONS)]
    E.plot_grouped_bar(focus, "Location", "recall_rain",
                       C.FIG_DIR / "recall_by_location.png", order=C.FOCUS_LOCATIONS)
    E.plot_grouped_bar(by_season, "Season", "macro_F1",
                       C.FIG_DIR / "macroF1_by_season.png", order=SEASON_ORDER)
    E.plot_grouped_bar(by_season, "Season", "recall_rain",
                       C.FIG_DIR / "recall_by_season.png", order=SEASON_ORDER)
    ax = imp.head(15)[::-1].plot(kind="barh", figsize=(7, 5))
    ax.set_title("Random Forest - top 15 feature importances")
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "rf_feature_importance.png", dpi=150)
    plt.close()

    with open(C.RESULTS_DIR / "run_info.json", "w") as f:
        json.dump({"seed": C.SEED, "class_weights": cw, "thresholds": thresholds,
                   "epochs_trained": {k: len(h["loss"]) for k, h in histories.items()},
                   "n_features": int(Xtr.shape[1]), "best_ann": best_ann,
                   "runtime_sec": round(time.time() - t0, 1)}, f, indent=2)
    print(f"\nDone in {time.time() - t0:.0f}s. Results in {C.RESULTS_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlp-c", action="store_true",
                    help="skip the optional MLP-C (no Location) experiment")
    main(ap.parse_args())
