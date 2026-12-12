"""
Windowed / Aggregated Defense Countermeasure Against Adversarial Evasion.

Evaluates whether aggregating flows into fixed-size windows (e.g., W=10 flows)
and monitoring cumulative volume and mean anomaly score recovers detection on
adversarially shaped 'zero_day_exfil' traffic while keeping benign false
positives controlled.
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


def evaluate_windows(
    flow_scores: np.ndarray,
    flow_bytes_sent: np.ndarray,
    flow_rf_preds: np.ndarray,
    flow_threshold: float,
    window_size: int,
    cum_bytes_threshold: float,
    mean_score_threshold: float,
) -> dict:
    """Group flows into contiguous windows and evaluate single-flow vs. windowed alerts."""
    n = len(flow_scores)
    n_windows = n // window_size
    if n_windows == 0:
        return {"windows": 0, "single_flow_rate": 0.0, "window_rate": 0.0, "combined_rate": 0.0}

    trimmed = n_windows * window_size
    scores_w = flow_scores[:trimmed].reshape(n_windows, window_size)
    bytes_w = flow_bytes_sent[:trimmed].reshape(n_windows, window_size)
    rf_w = flow_rf_preds[:trimmed].reshape(n_windows, window_size)

    # Single-flow Hybrid IDS alert rate averaged per window
    single_alert_flow = (flow_scores[:trimmed] >= flow_threshold) | (flow_rf_preds[:trimmed] == 1)
    single_flow_rate = float(single_alert_flow.reshape(n_windows, window_size).mean())

    # Window-level trigger: high cumulative outbound bytes OR elevated mean anomaly score
    win_cum_bytes = bytes_w.sum(axis=1)
    win_mean_score = scores_w.mean(axis=1)
    win_rf_any = (rf_w == 1).any(axis=1)

    win_alert = win_rf_any | (win_cum_bytes >= cum_bytes_threshold) | (win_mean_score >= mean_score_threshold)
    combined_alert = single_alert_flow.reshape(n_windows, window_size).any(axis=1) | win_alert

    return {
        "windows": int(n_windows),
        "single_flow_rate": single_flow_rate,
        "window_rate": float(win_alert.mean()),
        "combined_rate": float(combined_alert.mean()),
    }


def main() -> None:
    """Compare single-flow and windowed Hybrid IDS on benign and evasive zero-day flows."""
    df = pd.read_csv(DATA_FILE)

    known_df = df[df["label"].isin(KNOWN_CLASSES)].copy()
    zero_day_df = df[df["label"] == ZERO_DAY_CLASS].copy()

    train_df, test_known_df = train_test_split(
        known_df,
        test_size=0.25,
        random_state=42,
        stratify=known_df["label"],
    )

    rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(train_df[FEATURE_COLS], train_df["is_attack"])

    benign_train = train_df[train_df["label"] == "benign"][FEATURE_COLS]
    scaler = StandardScaler()
    X_benign_train = scaler.fit_transform(benign_train)

    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    iso.fit(X_benign_train)

    benign_test = test_known_df[test_known_df["label"] == "benign"][FEATURE_COLS]
    benign_val_scores = -iso.decision_function(scaler.transform(benign_test))
    flow_threshold = float(np.percentile(benign_val_scores, 95))

    # Generate evasive zero-day flows
    adv_df, _ = simulate_adaptive_evasion(
        zday_df=zero_day_df,
        benign_stats=benign_train,
        rf=rf,
        iso=iso,
        scaler=scaler,
        threshold=flow_threshold,
    )

    # Calibrate window thresholds on benign validation windows (W=10)
    window_size = 10
    benign_scores = -iso.decision_function(scaler.transform(benign_test))
    benign_bytes = benign_test["bytes_sent"].to_numpy()
    n_b_win = len(benign_scores) // window_size
    b_trimmed = n_b_win * window_size
    cum_bytes_thresh = float(np.percentile(benign_bytes[:b_trimmed].reshape(n_b_win, window_size).sum(axis=1), 95))
    mean_score_thresh = float(np.percentile(benign_scores[:b_trimmed].reshape(n_b_win, window_size).mean(axis=1), 95))

    benign_res = evaluate_windows(
        flow_scores=benign_scores,
        flow_bytes_sent=benign_bytes,
        flow_rf_preds=rf.predict(benign_test),
        flow_threshold=flow_threshold,
        window_size=window_size,
        cum_bytes_threshold=cum_bytes_thresh,
        mean_score_threshold=mean_score_thresh,
    )

    adv_scores = -iso.decision_function(scaler.transform(adv_df[FEATURE_COLS]))
    adv_res = evaluate_windows(
        flow_scores=adv_scores,
        flow_bytes_sent=adv_df["bytes_sent"].to_numpy(),
        flow_rf_preds=rf.predict(adv_df[FEATURE_COLS]),
        flow_threshold=flow_threshold,
        window_size=window_size,
        cum_bytes_threshold=cum_bytes_thresh,
        mean_score_threshold=mean_score_thresh,
    )

    print(f"=== Windowed Defense Evaluation (W={window_size} flows) ===")
    print(f"Cum Bytes Threshold (95th pct benign win): {cum_bytes_thresh:.0f} bytes")
    print(f"Mean Score Threshold (95th pct benign win): {mean_score_thresh:.4f}\n")
    print(f"{'Group':<22} | {'Wins':>4} | {'Single-Flow':>11} | {'Win-Trigger':>11} | {'Combined':>10}")
    print("-" * 70)
    print(
        f"{'benign (test)':<22} | {benign_res['windows']:>4} | "
        f"{benign_res['single_flow_rate']:>10.2%} | {benign_res['window_rate']:>10.2%} | {benign_res['combined_rate']:>9.2%}"
    )
    print(
        f"{'evasive zero_day_exfil':<22} | {adv_res['windows']:>4} | "
        f"{adv_res['single_flow_rate']:>10.2%} | {adv_res['window_rate']:>10.2%} | {adv_res['combined_rate']:>9.2%}"
    )


if __name__ == "__main__":
    main()