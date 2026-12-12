"""
Adversarial Red Team Simulation Against Hybrid AI-IDS.

Simulates an adaptive attacker modifying held-out 'zero_day_exfil' network
flows (via destination port mimicry and low-and-slow traffic shaping) to push
anomaly scores below the Isolation Forest detection threshold while preserving
a minimum viable exfiltration payload per flow.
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


def simulate_adaptive_evasion(
    zday_df: pd.DataFrame,
    benign_stats: pd.DataFrame,
    rf: RandomForestClassifier,
    iso: IsolationForest,
    scaler: StandardScaler,
    threshold: float,
    max_steps: int = 12,
    min_payload_bytes: int = 1500,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Iteratively shape zero-day flows toward benign traffic profiles to evade detection."""
    rng = np.random.default_rng(seed)
    adv_df = zday_df[FEATURE_COLS].copy().reset_index(drop=True)

    # Target benign medians used as mimicry anchors
    target_duration = float(benign_stats["duration"].median())
    target_pkt_rate = float(benign_stats["pkt_rate"].median())
    target_bytes_recv = float(benign_stats["bytes_recv"].median())
    target_syn_ratio = float(benign_stats["syn_ratio"].median())

    # Step 0: Port mimicry (blend exfiltration into standard HTTPS/HTTP ports)
    adv_df["dst_port"] = rng.choice([443, 80], size=len(adv_df), p=[0.75, 0.25])

    evaded_mask = np.zeros(len(adv_df), dtype=bool)
    steps_taken = np.full(len(adv_df), max_steps, dtype=int)

    for step in range(1, max_steps + 1):
        X_scaled = scaler.transform(adv_df[FEATURE_COLS])
        iso_scores = -iso.decision_function(X_scaled)
        rf_preds = rf.predict(adv_df[FEATURE_COLS])

        # A flow successfully evades the Hybrid IDS only if BOTH layers remain silent
        currently_evaded = (iso_scores < threshold) & (rf_preds == 0)
        newly_evaded = currently_evaded & (~evaded_mask)
        steps_taken[newly_evaded] = step
        evaded_mask |= currently_evaded

        if evaded_mask.all():
            break

        # Adapt only flows still flagged by the detector
        active = ~evaded_mask
        alpha = 0.28  # Blending factor toward benign behavioral baseline

        adv_df.loc[active, "duration"] = (
            (1 - alpha) * adv_df.loc[active, "duration"] + alpha * target_duration
        ).round(4)

        adv_df.loc[active, "pkt_rate"] = (
            (1 - alpha) * adv_df.loc[active, "pkt_rate"] + alpha * target_pkt_rate
        ).round(2)

        # Reduce per-flow exfiltration chunk size, subject to minimum viable payload
        reduced_bytes = (adv_df.loc[active, "bytes_sent"] * 0.82).astype(int)
        adv_df.loc[active, "bytes_sent"] = np.maximum(min_payload_bytes, reduced_bytes)

        # Simulate realistic server response padding to avoid asymmetric flow flags
        adv_df.loc[active, "bytes_recv"] = (
            (1 - alpha) * adv_df.loc[active, "bytes_recv"] + alpha * target_bytes_recv
        ).astype(int)

        adv_df.loc[active, "syn_ratio"] = (
            (1 - alpha) * adv_df.loc[active, "syn_ratio"] + alpha * target_syn_ratio
        ).round(4)

    # Final evaluation after adaptation budget is exhausted
    final_scores = -iso.decision_function(scaler.transform(adv_df[FEATURE_COLS]))
    final_rf = rf.predict(adv_df[FEATURE_COLS])
    final_evaded = (final_scores < threshold) & (final_rf == 0)

    orig_total_bytes = float(zday_df["bytes_sent"].sum())
    adv_total_bytes = float(adv_df["bytes_sent"].sum())
    fragmentation_factor = orig_total_bytes / max(1.0, adv_total_bytes)

    metrics = {
        "total_flows": len(adv_df),
        "evaded_count": int(final_evaded.sum()),
        "evasion_rate": float(final_evaded.mean()),
        "detected_rate": float(1.0 - final_evaded.mean()),
        "mean_steps_evaded": float(steps_taken[final_evaded].mean()) if final_evaded.any() else 0.0,
        "orig_avg_bytes": float(zday_df["bytes_sent"].mean()),
        "adv_avg_bytes": float(adv_df["bytes_sent"].mean()),
        "fragmentation_overhead": fragmentation_factor,
    }
    return adv_df, metrics


def main() -> None:
    """Train Hybrid IDS and benchmark adversarial evasion resilience."""
    df = pd.read_csv(DATA_FILE)

    known_df = df[df["label"].isin(KNOWN_CLASSES)].copy()
    zero_day_df = df[df["label"] == ZERO_DAY_CLASS].copy()

    train_df, test_known_df = train_test_split(
        known_df,
        test_size=0.25,
        random_state=42,
        stratify=known_df["label"],
    )

    # Layer 1: Supervised Random Forest
    rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(train_df[FEATURE_COLS], train_df["is_attack"])

    # Layer 2: Unsupervised Isolation Forest trained on benign traffic
    benign_train = train_df[train_df["label"] == "benign"][FEATURE_COLS]
    scaler = StandardScaler()
    X_benign_train = scaler.fit_transform(benign_train)

    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    iso.fit(X_benign_train)

    # Threshold calibrated at 95th percentile of benign validation scores
    benign_test = test_known_df[test_known_df["label"] == "benign"][FEATURE_COLS]
    benign_val_scores = -iso.decision_function(scaler.transform(benign_test))
    threshold = float(np.percentile(benign_val_scores, 95))

    # Baseline zero-day detection before adversarial adaptation
    base_scores = -iso.decision_function(scaler.transform(zero_day_df[FEATURE_COLS]))
    base_rf = rf.predict(zero_day_df[FEATURE_COLS])
    base_detected = ((base_scores >= threshold) | (base_rf == 1)).mean()

    # Run Red Team adaptive evasion
    _, metrics = simulate_adaptive_evasion(
        zday_df=zero_day_df,
        benign_stats=benign_train,
        rf=rf,
        iso=iso,
        scaler=scaler,
        threshold=threshold,
    )

    print("=== Adversarial Red Team Evaluation (Adaptive Zero-Day Evasion) ===")
    print(f"Hybrid IDS Anomaly Threshold : {threshold:.4f}")
    print(f"Baseline Zero-Day Detection  : {base_detected:.2%} (n={metrics['total_flows']})")
    print("-" * 64)
    print(f"Post-Evasion Detection Rate  : {metrics['detected_rate']:.2%}")
    print(f"Adversarial Evasion Success  : {metrics['evasion_rate']:.2%} ({metrics['evaded_count']}/{metrics['total_flows']} flows)")
    print(f"Avg Adaptation Steps (Evaded): {metrics['mean_steps_evaded']:.2f}")
    print(f"Avg Payload / Flow (Before)  : {metrics['orig_avg_bytes']:.0f} bytes")
    print(f"Avg Payload / Flow (After)   : {metrics['adv_avg_bytes']:.0f} bytes")
    print(f"Attacker Flow Overhead       : {metrics['fragmentation_overhead']:.2f}x more flows required")


if __name__ == "__main__":
    main()