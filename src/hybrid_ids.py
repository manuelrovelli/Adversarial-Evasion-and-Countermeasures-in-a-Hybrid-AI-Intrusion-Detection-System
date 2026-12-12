"""
Hybrid Intrusion Detection System (Supervised + Unsupervised) Evaluation.

Combines a supervised Random Forest classifier (for known attack signatures)
with an unsupervised Isolation Forest anomaly detector (trained exclusively on
benign flows) to close the zero-day detection gap while preserving high recall
on known threats.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(r"C:\YOURPATH")
FEATURE_COLS = [
    "duration",
    "pkt_rate",
    "bytes_sent",
    "bytes_recv",
    "dst_port",
    "syn_ratio",
    "failed_auth",
]
KNOWN_CLASSES = ["benign", "dos_syn", "port_scan", "brute_force"]
ZERO_DAY_CLASS = "zero_day_exfil"


def main() -> None:
    """Train both IDS layers and compare standalone vs. hybrid detection rates."""
    df = pd.read_csv(DATA_FILE)

    known_df = df[df["label"].isin(KNOWN_CLASSES)].copy()
    zero_day_df = df[df["label"] == ZERO_DAY_CLASS].copy()

    # Stratified split on known traffic
    train_df, test_known_df = train_test_split(
        known_df,
        test_size=0.25,
        random_state=42,
        stratify=known_df["label"],
    )

    # 1. Layer 1: Supervised Random Forest (trained on benign + known attacks)
    rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(train_df[FEATURE_COLS], train_df["is_attack"])

    # 2. Layer 2: Unsupervised Isolation Forest (trained strictly on benign flows)
    benign_train = train_df[train_df["label"] == "benign"][FEATURE_COLS]
    scaler = StandardScaler()
    X_benign_train = scaler.fit_transform(benign_train)

    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    iso.fit(X_benign_train)

    # Calibrate anomaly threshold on benign validation split (95th percentile)
    benign_test = test_known_df[test_known_df["label"] == "benign"][FEATURE_COLS]
    benign_val_scores = -iso.decision_function(scaler.transform(benign_test))
    anomaly_threshold = float(np.percentile(benign_val_scores, 95))

    # Build combined evaluation set (held-out known traffic + unseen zero-day flows)
    eval_df = pd.concat([test_known_df, zero_day_df], ignore_index=True)
    X_eval = eval_df[FEATURE_COLS]

    rf_pred = rf.predict(X_eval)
    iso_scores = -iso.decision_function(scaler.transform(X_eval))
    iso_pred = (iso_scores >= anomaly_threshold).astype(int)
    hybrid_pred = np.maximum(rf_pred, iso_pred)  # Alert if either layer triggers

    eval_df["rf_alert"] = rf_pred
    eval_df["iso_alert"] = iso_pred
    eval_df["hybrid_alert"] = hybrid_pred

    print(f"Anomaly Threshold (95th pct benign): {anomaly_threshold:.4f}\n")
    print(f"{'Traffic Class':<18} | {'Count':>5} | {'Supervised':>10} | {'Anomaly':>10} | {'Hybrid IDS':>10}")
    print("-" * 66)

    for label in ["benign", "dos_syn", "port_scan", "brute_force", "zero_day_exfil"]:
        sub = eval_df[eval_df["label"] == label]
        rf_rate = sub["rf_alert"].mean()
        iso_rate = sub["iso_alert"].mean()
        hyb_rate = sub["hybrid_alert"].mean()
        print(f"{label:<18} | {len(sub):>5} | {rf_rate:>9.2%} | {iso_rate:>9.2%} | {hyb_rate:>9.2%}")


if __name__ == "__main__":
    main()