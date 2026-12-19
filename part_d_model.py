"""Part D: Churn model, leakage check, 16-model CV comparison, imbalance strategies,
rupee-based threshold tuning, LR coefficients, and out-of-fold scoring."""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CAT_CANDIDATES = ["line", "contract"]
CANDIDATES = NUMERIC_CANDIDATES + CAT_CANDIDATES


def build_models():
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "knn_k3": KNeighborsClassifier(n_neighbors=3, p=2),
        "knn_k5": KNeighborsClassifier(n_neighbors=5, p=2),
        "knn_k7": KNeighborsClassifier(n_neighbors=7, p=2),
        "knn_k9": KNeighborsClassifier(n_neighbors=9, p=2),
        "knn_k11": KNeighborsClassifier(n_neighbors=11, p=2),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=RANDOM_STATE),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        ),
    }


def main():
    os.makedirs("outputs", exist_ok=True)

    # Read in exact file order (by subscriber_id); do NOT sort or shuffle
    df = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=True)
    y = df["churned"].astype(int).to_numpy()

    # Fill empty ticket counts with 0 before anything else
    work = df[CANDIDATES].copy()
    work["tickets_90d"] = work["tickets_90d"].fillna(0)
    work["high_priority_tickets"] = work["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(work, columns=CAT_CANDIDATES, drop_first=True).astype(float)

    # Task 1: Split and baseline
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    lazy_pred = np.zeros_like(y_test)
    split_info = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": 0,
    }

    # Task 2: Leakage scan (11 features on all 2,388 rows)
    leak_cols = NUMERIC_CANDIDATES + ["retention_offer_declined", "cancellation_reason"]
    scan_rows = []
    for col in leak_cols:
        if col == "cancellation_reason":
            vals = df[col].fillna("").astype(str).str.strip().ne("").astype(float).to_numpy()
        else:
            s = df[col].astype(float)
            vals = s.fillna(s.median()).to_numpy()
        auc_raw = roc_auc_score(y, vals)
        auc_dir = float(max(auc_raw, 1.0 - auc_raw))
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(auc_dir, 4),
            "flagged": bool(auc_dir >= 0.90),
        })
    pd.DataFrame(scan_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # Leakage model comparison: clean vs with_leaks
    leak_train_df = pd.DataFrame({
        "retention_offer_declined": df.loc[X_train.index, "retention_offer_declined"].astype(float),
        "cancellation_reason_present": (
            df.loc[X_train.index, "cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
        ),
    }, index=X_train.index)
    leak_test_df = pd.DataFrame({
        "retention_offer_declined": df.loc[X_test.index, "retention_offer_declined"].astype(float),
        "cancellation_reason_present": (
            df.loc[X_test.index, "cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
        ),
    }, index=X_test.index)

    X_train_leak = pd.concat([X_train, leak_train_df], axis=1)
    X_test_leak = pd.concat([X_test, leak_test_df], axis=1)

    leak_comp_rows = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", X_train_leak, X_test_leak)]:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        )
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        coefs = np.abs(pipe[-1].coef_[0])
        largest = float(np.max(coefs))
        others = np.sort(coefs)[:-1]
        med_other = float(np.median(others)) if len(others) else 0.0
        leak_comp_rows.append({
            "variant": variant,
            "test_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(med_other, 4),
        })
    pd.DataFrame(leak_comp_rows).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Task 3: 16-model cross-validation comparison
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_rows = []
    for name, est in build_models().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        t0 = time.perf_counter()
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        fit_sec = (time.perf_counter() - t0) / 5.0
        auc_mean = float(np.mean(scores["test_roc_auc"]))
        auc_std = float(np.std(scores["test_roc_auc"], ddof=1))
        model_rows.append({
            "model": name,
            "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(scores["test_f1"], ddof=1)), 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
            "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(scores["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(fit_sec), 6),
        })
    pd.DataFrame(model_rows).to_csv("outputs/model_comparison.csv", index=False)

    # Task 4: Imbalance comparison (none, class_weight_balanced, smote)
    imp_prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_train_proc = imp_prep.fit_transform(X_train)
    X_test_proc = imp_prep.transform(X_test)

    # (a) none
    lr_none = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X_train_proc, y_train)
    # (b) class_weight="balanced"
    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE).fit(
        X_train_proc, y_train
    )
    # (c) SMOTE on scaled training rows only
    smote = SMOTE(random_state=RANDOM_STATE)
    X_sm, y_sm = smote.fit_resample(X_train_proc, y_train)
    lr_sm = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X_sm, y_sm)

    split_info["smote_train_rows"] = int(len(y_sm))
    split_info["smote_train_churners"] = int(y_sm.sum())
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    imb_rows = []
    for label, clf in [("none", lr_none), ("class_weight_balanced", lr_bal), ("smote", lr_sm)]:
        probs = clf.predict_proba(X_test_proc)[:, 1]
        preds = (probs >= 0.5).astype(int)
        imb_rows.append({
            "strategy": label,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # Task 5: Threshold table by rupee value (plain LR on training split)
    test_probs = lr_none.predict_proba(X_test_proc)[:, 1]
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    thresh_rows = []
    best_net_val = None
    best_thresh = None
    best_f1 = -1.0
    f1_opt_thresh = None
    net_at_f1_opt = None

    for th in thresholds:
        pred = (test_probs >= th).astype(int)
        tp = int(((pred == 1) & (y_test == 1)).sum())
        fp = int(((pred == 1) & (y_test == 0)).sum())
        fn = int(((pred == 0) & (y_test == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        net_val = tp * 0.35 * 4800.0 - (tp + fp) * 500.0

        thresh_rows.append({
            "threshold": th,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": round(net_val, 2),
        })

        if best_net_val is None or net_val > best_net_val:
            best_net_val = net_val
            best_thresh = th

        if f1 > best_f1:
            best_f1 = f1
            f1_opt_thresh = th
            net_at_f1_opt = net_val

    pd.DataFrame(thresh_rows).to_csv("outputs/threshold_table.csv", index=False)
    chosen_info = {
        "threshold": best_thresh,
        "net_value_inr": round(float(best_net_val), 2),
        "f1_optimal_threshold": f1_opt_thresh,
        "net_value_at_f1_optimal_inr": round(float(net_at_f1_opt), 2),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_info, f, indent=2)

    # Task 6: LR coefficients & out-of-fold scores for all 2,388 subscribers
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": np.round(lr_none.coef_[0], 4),
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )
    oof_probs = cross_val_predict(oof_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_auc = float(roc_auc_score(y, oof_probs))

    T = float(best_thresh)
    bands = []
    for p in oof_probs:
        if p >= T:
            bands.append("High")
        elif p >= T / 2.0:
            bands.append("Medium")
        else:
            bands.append("Low")

    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(oof_probs, 4),
        "risk_band": bands,
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    rows_per_band = {
        b: int((scores_df["risk_band"] == b).sum()) for b in ("High", "Medium", "Low")
    }
    churn_rate_per_band = {
        b: round(float(df.loc[scores_df["risk_band"] == b, "churned"].mean()), 4)
        if rows_per_band[b] > 0
        else 0.0
        for b in ("High", "Medium", "Low")
    }
    summary = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": T,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Part D complete.")
    print("Split & baseline:", split_info)
    print("Chosen threshold:", chosen_info)
    print("OOF summary:", summary)


if __name__ == "__main__":
    main()
