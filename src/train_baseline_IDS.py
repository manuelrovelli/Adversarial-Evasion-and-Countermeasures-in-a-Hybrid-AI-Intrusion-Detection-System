"""
Baseline Intrusion Detection System (IDS) Training and Zero-Day Evaluation.

Trains a supervised Random Forest classifier on benign traffic and known attack
classes ('dos_syn', 'port_scan', 'brute_force'), then evaluates detection
performance on both known attacks and a held-out 'zero_day_exfil' class.
"""

from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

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
    """Load synthetic flows, train the baseline IDS, and report zero-day gaps."""
    df = pd.read_csv(DATA_FILE)

    # Separate held-out zero-day flows from known traffic classes
    known_df = df[df["label"].isin(KNOWN_CLASSES)].copy()
    zero_day_df = df[df["label"] == ZERO_DAY_CLASS].copy()

    X_known = known_df[FEATURE_COLS]
    y_known = known_df["is_attack"]

    # Stratified split for known traffic
    X_train, X_test_known, y_train, y_test_known = train_test_split(
        X_known,
        y_known,
        test_size=0.25,
        random_state=42,
        stratify=y_known,
    )

    # Train baseline Random Forest IDS
    clf = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Evaluate on known test split
    known_preds = clf.predict(X_test_known)
    print("=== Evaluation on Known Traffic (Test Split) ===")
    print(classification_report(y_test_known, known_preds, target_names=["benign", "attack"], digits=4))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_test_known, known_preds))

    # Evaluate on held-out zero-day exfiltration flows
    if not zero_day_df.empty:
        X_zday = zero_day_df[FEATURE_COLS]
        y_zday_pred = clf.predict(X_zday)
        detected_rate = (y_zday_pred == 1).mean()
        missed_rate = (y_zday_pred == 0).mean()

        print("\n=== Evaluation on Held-Out Zero-Day Class ('zero_day_exfil') ===")
        print(f"Total zero-day flows: {len(zero_day_df)}")
        print(f"Detected as attack (1): {detected_rate:.2%}")
        print(f"Missed / classified as benign (0): {missed_rate:.2%}")


if __name__ == "__main__":
    main()