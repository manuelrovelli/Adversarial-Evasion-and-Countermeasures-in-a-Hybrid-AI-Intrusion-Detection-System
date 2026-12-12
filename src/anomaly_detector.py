"""
Unsupervised Anomaly Detection Layer for Zero-Day Traffic Evaluation.

Trains an Isolation Forest model exclusively on benign network flows and
evaluates how effectively anomaly scoring flags held-out 'zero_day_exfil'
traffic compared to known attacks and benign baselines.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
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
KNOWN_ATTACKS = ["dos_syn", "port_scan", "brute_force"]
ZERO_DAY_CLASS = "zero_day_exfil"


def main() -> None:
    """Train Isolation Forest on benign traffic and evaluate anomaly detection rates."""
    df = pd.read_csv(DATA_FILE)

    benign_df = df[df["label"] == "benign"].copy()
    benign_train, benign_val = train_test_split(
        benign_df[FEATURE_COLS],
        test_size=0.30,
        random_state=42,
    )

    # Fit scaler and Isolation Forest strictly on benign training flows
    scaler = StandardScaler()
    X_benign_train = scaler.fit_transform(benign_train)
    X_benign_val = scaler.transform(benign_val)

    iso = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_benign_train)

    # Higher anomaly_score means more anomalous (invert decision_function)
    val_scores = -iso.decision_function(X_benign_val)
    threshold = float(np.percentile(val_scores, 95))

    val_flagged = (val_scores >= threshold).mean()
    print(f"Anomaly threshold (95th percentile of benign val): {threshold:.4f}")
    print(f"Benign validation false-positive rate: {val_flagged:.2%}")

    for attack_label in KNOWN_ATTACKS + [ZERO_DAY_CLASS]:
        sub = df[df["label"] == attack_label]
        if sub.empty:
            continue
        X_sub = scaler.transform(sub[FEATURE_COLS])
        scores = -iso.decision_function(X_sub)
        flagged_rate = (scores >= threshold).mean()
        tag = "[ZERO-DAY]" if attack_label == ZERO_DAY_CLASS else "[KNOWN]   "
        print(f"{tag} {attack_label:<15} -> flagged as anomaly: {flagged_rate:.2%} (n={len(sub)})")


if __name__ == "__main__":
    main()