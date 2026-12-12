"""
Synthetic Network Flow Generator for AI-IDS Evaluation.

This code will generate tabular network traffic flows spanning benign activity, known attack
patterns (SYN flood DoS, port scanning, brute-force authentication), and a
held-out zero-day exfiltration class to evaluate generalization gaps.
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(r"C:\YOURPATH")
OUTPUT_FILE = DATA_DIR / "synthetic_flows.csv"


def generate_flows(n_samples: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset of labeled network flow records."""
    rng = np.random.default_rng(seed)

    # Class distribution; 'zero_day_exfil' is intended to be held out during training
    class_probs = {
        "benign": 0.55,
        "dos_syn": 0.15,
        "port_scan": 0.12,
        "brute_force": 0.10,
        "zero_day_exfil": 0.08,
    }
    classes = list(class_probs.keys())
    probs = np.array(list(class_probs.values()))
    labels = rng.choice(classes, size=n_samples, p=probs)

    rows = []
    for label in labels:
        if label == "benign":
            # Normal user/service traffic with balanced request-response byte ratios
            duration = float(rng.exponential(scale=2.5))
            pkt_rate = float(rng.normal(loc=25.0, scale=8.0))
            bytes_sent = int(max(100, rng.normal(loc=4500, scale=2200)))
            bytes_recv = int(max(100, rng.normal(loc=12000, scale=6000)))
            dst_port = int(rng.choice([80, 443, 53, 22, 8080], p=[0.35, 0.45, 0.10, 0.05, 0.05]))
            syn_ratio = float(np.clip(rng.normal(loc=0.12, scale=0.05), 0.0, 1.0))
            failed_auth = 0

        elif label == "dos_syn":
            # High-rate SYN flood with minimal server payload response
            duration = float(rng.exponential(scale=0.3))
            pkt_rate = float(max(50.0, rng.normal(loc=450.0, scale=120.0)))
            bytes_sent = int(max(64, rng.normal(loc=18000, scale=5000)))
            bytes_recv = int(max(0, rng.normal(loc=200, scale=150)))
            dst_port = int(rng.choice([80, 443], p=[0.6, 0.4]))
            syn_ratio = float(np.clip(rng.normal(loc=0.92, scale=0.05), 0.0, 1.0))
            failed_auth = 0

        elif label == "port_scan":
            # Rapid probing across arbitrary destination ports with elevated SYN ratio
            duration = float(rng.exponential(scale=0.5))
            pkt_rate = float(max(20.0, rng.normal(loc=140.0, scale=45.0)))
            bytes_sent = int(max(64, rng.normal(loc=1200, scale=500)))
            bytes_recv = int(max(0, rng.normal(loc=400, scale=300)))
            dst_port = int(rng.integers(1, 65535))
            syn_ratio = float(np.clip(rng.normal(loc=0.80, scale=0.10), 0.0, 1.0))
            failed_auth = 0

        elif label == "brute_force":
            # Repeated authentication attempts targeting remote management ports
            duration = float(rng.exponential(scale=4.0))
            pkt_rate = float(max(5.0, rng.normal(loc=35.0, scale=10.0)))
            bytes_sent = int(max(200, rng.normal(loc=3200, scale=1100)))
            bytes_recv = int(max(200, rng.normal(loc=2800, scale=900)))
            dst_port = int(rng.choice([22, 21, 3389, 445], p=[0.5, 0.2, 0.2, 0.1]))
            syn_ratio = float(np.clip(rng.normal(loc=0.25, scale=0.08), 0.0, 1.0))
            failed_auth = int(max(3, rng.poisson(lam=18)))

        else:  # zero_day_exfil: low-and-slow covert data exfiltration over ephemeral/registered ports
            duration = float(max(10.0, rng.normal(loc=45.0, scale=12.0)))
            pkt_rate = float(max(0.5, rng.normal(loc=3.5, scale=1.0)))
            bytes_sent = int(max(1500, rng.normal(loc=9500, scale=2500)))
            bytes_recv = int(max(50, rng.normal(loc=350, scale=150)))
            dst_port = int(rng.integers(1024, 49151))
            syn_ratio = float(np.clip(rng.normal(loc=0.08, scale=0.03), 0.0, 1.0))
            failed_auth = 0

        rows.append({
            "duration": round(max(0.01, duration), 4),
            "pkt_rate": round(max(0.1, pkt_rate), 2),
            "bytes_sent": bytes_sent,
            "bytes_recv": bytes_recv,
            "dst_port": dst_port,
            "syn_ratio": round(syn_ratio, 4),
            "failed_auth": failed_auth,
            "label": label,
            "is_attack": int(label != "benign"),
        })

    return pd.DataFrame(rows)


def main() -> None:
    """Create the output directory, generate synthetic flows, and save to CSV."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_flows()
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE} ({len(df)} rows)")
    print("\nClass distribution:")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()