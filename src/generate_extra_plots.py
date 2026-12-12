"""
Generate Additional Publication-Grade Charts (300 DPI) for Defense Trade-Offs.

Produces a two-panel comparison chart saved to reports/fig3_defenses_tradeoff.png:
- Left panel: Evasive zero_day_exfil detection rate across approaches.
- Right panel: Benign false positive rate (FPR) trade-off across approaches.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from adversarial_red_team import simulate_adaptive_evasion

DATA_FILE = Path(r"C:\YOURPATH")
OUT_FILE = Path(r"C:\YOURPATH")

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


def _window_stats(
    flow_scores: np.ndarray,
    flow_bytes_sent: np.ndarray,
    flow_rf_preds: np.ndarray,
    flow_threshold: float,
    window_size: int,
) -> dict[str, np.ndarray]:
    """Compute per-window summary metrics on trimmed contiguous windows."""
    n_windows = len(flow_scores) // window_size
    trimmed = n_windows * window_size

    scores_w = flow_scores[:trimmed].reshape(n_windows, window_size)
    bytes_w = flow_bytes_sent[:trimmed].reshape(n_windows, window_size)
    rf_w = flow_rf_preds[:trimmed].reshape(n_windows, window_size)

    single_alert = (flow_scores[:trimmed] >= flow_threshold) | (flow_rf_preds[:trimmed] == 1)
    alert_ratio = single_alert.reshape(n_windows, window_size).mean(axis=1)

    return {
        "mean_score": scores_w.mean(axis=1),
        "cum_bytes": bytes_w.sum(axis=1),
        "alert_ratio": alert_ratio,
        "rf_ratio": (rf_w == 1).mean(axis=1),
    }


def _composite_score(stats: dict[str, np.ndarray], score_scale: float, bytes_scale: float) -> np.ndarray:
    """Combine normalized anomaly score, cumulative bytes, and alert ratio."""
    norm_score = stats["mean_score"] / max(score_scale, 1e-6)
    norm_bytes = stats["cum_bytes"] / max(bytes_scale, 1.0)
    return 0.45 * norm_score + 0.35 * norm_bytes + 0.20 * stats["alert_ratio"]


def main() -> None:
    """Compute defense trade-off metrics and save a 300 DPI comparison chart."""
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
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

    # 1. Baseline Hybrid IDS
    base_rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    base_rf.fit(train_df[FEATURE_COLS], train_df["is_attack"])

    scaler = StandardScaler()
    X_benign_train = scaler.fit_transform(benign_train)

    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    iso.fit(X_benign_train)

    benign_val_scores = -iso.decision_function(scaler.transform(benign_test))
    flow_thresh = float(np.percentile(benign_val_scores, 95))

    base_benign_fpr = float(
        ((base_rf.predict(benign_test) == 1) | (benign_val_scores >= flow_thresh)).mean()
    )

    # Generate evasive zero-day flows & split 50/50 (no leakage)
    adv_df, _ = simulate_adaptive_evasion(
        zday_df=zero_day_df,
        benign_stats=benign_train,
        rf=base_rf,
        iso=iso,
        scaler=scaler,
        threshold=flow_thresh,
    )
    adv_train_half, adv_test_half = train_test_split(adv_df, test_size=0.5, random_state=42)

    adv_scores_heldout = -iso.decision_function(scaler.transform(adv_test_half[FEATURE_COLS]))
    base_evasive_det = float(
        ((base_rf.predict(adv_test_half[FEATURE_COLS]) == 1) | (adv_scores_heldout >= flow_thresh)).mean()
    )

    # 2. Windowed Defense (W=10, target FPR=5%)
    window_size = 10
    target_fpr = 0.05
    b_win_stats = _window_stats(
        flow_scores=benign_val_scores,
        flow_bytes_sent=benign_test["bytes_sent"].to_numpy(),
        flow_rf_preds=base_rf.predict(benign_test),
        flow_threshold=flow_thresh,
        window_size=window_size,
    )
    score_scale = max(float(np.percentile(b_win_stats["mean_score"], 95)), 1e-4)
    bytes_scale = max(float(np.percentile(b_win_stats["cum_bytes"], 95)), 1.0)
    b_comp = _composite_score(b_win_stats, score_scale, bytes_scale)
    win_thresh = float(np.percentile(b_comp, (1.0 - target_fpr) * 100.0))
    win_benign_fpr = float((b_comp >= win_thresh).mean())

    adv_all_scores = -iso.decision_function(scaler.transform(adv_df[FEATURE_COLS]))
    a_win_stats = _window_stats(
        flow_scores=adv_all_scores,
        flow_bytes_sent=adv_df["bytes_sent"].to_numpy(),
        flow_rf_preds=base_rf.predict(adv_df[FEATURE_COLS]),
        flow_threshold=flow_thresh,
        window_size=window_size,
    )
    a_comp = _composite_score(a_win_stats, score_scale, bytes_scale)
    win_evasive_det = float((a_comp >= win_thresh).mean())

    # 3. Adversarial Retraining on held-in split
    adv_rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    X_adv_train = pd.concat([train_df[FEATURE_COLS], adv_train_half[FEATURE_COLS]], ignore_index=True)
    y_adv_train = pd.concat(
        [train_df["is_attack"], pd.Series(np.ones(len(adv_train_half), dtype=int))],
        ignore_index=True,
    )
    adv_rf.fit(X_adv_train, y_adv_train)

    def2_evasive_det = float(
        ((adv_rf.predict(adv_test_half[FEATURE_COLS]) == 1) | (adv_scores_heldout >= flow_thresh)).mean()
    )
    def2_benign_fpr = float(
        ((adv_rf.predict(benign_test) == 1) | (benign_val_scores >= flow_thresh)).mean()
    )

    labels = [
        "Baseline\n(Single-Flow)",
        "Windowed Def.\n(W=10)",
        "Adversarial\nRetraining",
    ]
    det_vals = [base_evasive_det * 100.0, win_evasive_det * 100.0, def2_evasive_det * 100.0]
    fpr_vals = [base_benign_fpr * 100.0, win_benign_fpr * 100.0, def2_benign_fpr * 100.0]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    x = np.arange(len(labels))
    bar_colors_det = ["#C0392B", "#2980B9", "#1E8449"]
    bars_det = axes[0].bar(x, det_vals, color=bar_colors_det, width=0.55, edgecolor="black", linewidth=0.6)
    axes[0].set_title("Evasive Zero-Day Detection Rate (%)", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9.5)
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Detection Rate (%)")
    for bar, val in zip(bars_det, det_vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.5,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    bar_colors_fpr = ["#7F8C8D", "#5DADE2", "#52BE80"]
    bars_fpr = axes[1].bar(x, fpr_vals, color=bar_colors_fpr, width=0.55, edgecolor="black", linewidth=0.6)
    axes[1].set_title("Benign False Positive Rate Trade-Off (%)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9.5)
    axes[1].set_ylim(0, max(fpr_vals + [10.0]) * 1.25)
    axes[1].set_ylabel("False Positive Rate (%)")
    for bar, val in zip(bars_fpr, fpr_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(fpr_vals + [10.0]) * 0.03,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "AI vs. AI IDS Countermeasures: Evasion Recovery vs. Benign False Positives",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.03,
        "Synthetic flows (seed=42); Retraining evaluated on 50% held-out evasive split; Windowed calibrated at 5% target FPR.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )

    plt.tight_layout()
    plt.savefig(OUT_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart to: {OUT_FILE}")


if __name__ == "__main__":
    main()