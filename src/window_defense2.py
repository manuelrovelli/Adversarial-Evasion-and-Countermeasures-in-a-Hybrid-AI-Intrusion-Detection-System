"""
Defense 2: Adversarial Retraining + Windowed Calibration.

Evaluates whether including a held-in split of adversarially shaped
zero-day flows during model retraining/calibration improves detection on the
held-out evasive flows while keeping benign false positives controlled.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from adversarial_red_team import simulate_adaptive_evasion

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
    """Compare baseline Hybrid IDS vs. adversarially retrained Hybrid IDS."""
    df = pd.read_csv(DATA_FILE)

    known_df = df[df["label"].isin(KNOWN_CLASSES)].copy()
    zero_day_df = df[df["label"] == ZERO_DAY_CLASS].copy()

    train_df, test_known_df = train_test_split(
        known_df,
        test_size=0.25,
        random_state=42,
        stratify=known_df["label"],
    )

    benign_train = train_df[train_df["label"] == "benign"][FEATURE_COLS]
    benign_test = test_known_df[test_known_df["label"] == "benign"][FEATURE_COLS]

    # Baseline Hybrid IDS (trained on known attacks + benign only)
    base_rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    base_rf.fit(train_df[FEATURE_COLS], train_df["is_attack"])

    base_scaler = StandardScaler()
    base_iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    base_iso.fit(base_scaler.fit_transform(benign_train))

    base_benign_scores = -base_iso.decision_function(base_scaler.transform(benign_test))
    base_thresh = float(np.percentile(base_benign_scores, 95))

    # Generate evasive flows from baseline IDS and split 50/50 (no leakage)
    adv_df, _ = simulate_adaptive_evasion(
        zday_df=zero_day_df,
        benign_stats=benign_train,
        rf=base_rf,
        iso=base_iso,
        scaler=base_scaler,
        threshold=base_thresh,
    )
    adv_train_half, adv_test_half = train_test_split(
        adv_df,
        test_size=0.5,
        random_state=42,
    )

    # Defense 2: Retrain RF with held-in evasive flows; keep IF on benign flows
    adv_rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    X_adv_train = pd.concat([train_df[FEATURE_COLS], adv_train_half[FEATURE_COLS]], ignore_index=True)
    y_adv_train = pd.concat(
        [
            train_df["is_attack"],
            pd.Series(np.ones(len(adv_train_half), dtype=int)),
        ],
        ignore_index=True,
    )
    adv_rf.fit(X_adv_train, y_adv_train)

    base_det_heldout = float(
        (
            (base_rf.predict(adv_test_half[FEATURE_COLS]) == 1)
            | (-base_iso.decision_function(base_scaler.transform(adv_test_half[FEATURE_COLS])) >= base_thresh)
        ).mean()
    )
    def2_det_heldout = float(
        (
            (adv_rf.predict(adv_test_half[FEATURE_COLS]) == 1)
            | (-base_iso.decision_function(base_scaler.transform(adv_test_half[FEATURE_COLS])) >= base_thresh)
        ).mean()
    )

    base_benign_fpr = float(
        ((base_rf.predict(benign_test) == 1) | (base_benign_scores >= base_thresh)).mean()
    )
    def2_benign_fpr = float(
        ((adv_rf.predict(benign_test) == 1) | (base_benign_scores >= base_thresh)).mean()
    )

    print("=== Defense 2: Adversarial Retraining Evaluation (Held-Out Evasive Split) ===")
    print(f"Held-out evasive flows evaluated : {len(adv_test_half)}")
    print(f"Baseline Hybrid Detection (evasive): {base_det_heldout:.2%}")
    print(f"Defense 2 Detection (evasive)    : {def2_det_heldout:.2%}")
    print(f"Benign FPR (Baseline -> Defense2): {base_benign_fpr:.2%} -> {def2_benign_fpr:.2%}")


if __name__ == "__main__":
    main()