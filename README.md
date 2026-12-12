# Adversarial Evasion and Countermeasures in a Hybrid AI Intrusion Detection System

A modular Proof-of-Concept (PoC) investigating **"AI vs. AI"** adversarial dynamics at the network flow level. This repository evaluates a hybrid Intrusion Detection System (IDS) combining supervised classification (**Random Forest**) and unsupervised anomaly detection (**Isolation Forest**) against an adaptive zero-day evasion agent, and benchmarks two defensive countermeasures along with their operational trade-offs.

---

## Table of Contents

- [Executive Summary](#executive-summary)
- [The "AI vs. AI" Arms Race: Why There Is No Static Winner](#the-ai-vs-ai-arms-race-why-there-is-no-static-winner)
- [Experimental Benchmarks & Trade-Offs](#experimental-benchmarks--trade-offs)
- [System Architecture & Module Overview](#system-architecture--module-overview)
- [Visual Analysis](#visual-analysis)
- [Reproducibility & Execution Guide](#reproducibility--execution-guide)
- [Methodology, Scope & Future Work](#methodology-scope--future-work)
- [Usage & Rights](#usage--rights)

---

## Executive Summary

Deploying machine learning inside a network Intrusion Detection System is not a static finish line. When an adversary adapts flow-level features (`duration`, `pkt_rate`, `bytes_sent`, `bytes_recv`, `dst_port`, `syn_ratio`, `failed_auth`) to resemble benign network activity, single-flow detection can drop to **0.00%** on evasive traffic.

At the same time, evasion in this PoC is **not free**: reshaping and splitting exfiltration flows introduces measurable operational overhead (**2.17x** flow count and reduced average payload size from **9,202 bytes** to **4,235 bytes**). Defensive countermeasures—specifically **windowed flow aggregation (`W=10`)** and **adversarial retraining** on a held-out split—recover high detection rates while keeping benign false positives controlled.

---

## The "AI vs. AI" Arms Race: Why There Is No Static Winner

Rather than framing the experiment around a single "winning" algorithm, this PoC models an iterative adversarial cycle:

1. **Single-Flow Evasion Round:** An adaptive attacker (`src/adversarial_red_team.py`) shapes `zero_day_exfil` traffic so individual flows stay below detection thresholds, achieving **100%** single-flow evasion against the baseline hybrid detector while incurring flow inflation and smaller per-flow payloads.
2. **Temporal Aggregation Round (`src/window_defense2.py`):** Because exfiltration still moves volume over time, aggregating flows into windows (`W=10`) brings cumulative patterns back into view, recovering **100.00%** detection on evasive windows with a **6.02%** benign false positive rate under calibration.
3. **Adversarial Retraining Round:** Incorporating evasive training flows (with a strict 50/50 split to prevent data leakage) strengthens direct flow-level classification, reaching **96.10%** detection on **231 held-out evasive flows** (~9 flows remaining undetected) while keeping benign false positives around **5.14%**.

If a defender adapts to a given shaping pattern, a real-world adversary can shift strategies—altering timing, splitting across destinations, or modifying other behavioral dimensions—reopening the cycle. The core insight for security teams and technical readers is managing **visibility, latency, and false-positive trade-offs** continuously.

---

## Experimental Benchmarks & Trade-Offs

Summary of key metrics observed in the PoC (`seed=42`):

| Approach / Layer | Evasive `zero_day_exfil` Detection | Benign False Positive Rate (FPR) | Key Operational Notes |
| :--- | :---: | :---: | :--- |
| **Baseline Hybrid IDS** (Single-Flow) | **0.00%** | **5.02%** | 100% single-flow evasion via adaptive shaping; **2.17x** flow overhead; avg. payload drops from 9,202 B to 4,235 B. |
| **Windowed Defense** (`window_defense2.py`, `W=10`) | **100.00%** | **6.02%** | Evaluates aggregated 10-flow windows; uncalibrated composite triggers can push benign window FPR much higher (up to 49.40%). |
| **Adversarial Retraining** (Held-Out Split) | **96.10%** | **5.14%** | Tested on 231 held-out evasive flows (50/50 split, zero leakage); ~3.90% (~9 flows) slip past flow-level detection. |

---

## System Architecture & Module Overview

```text
Adversarial-Evasion-and-Countermeasures-in-a-Hybrid-AI-Intrusion-Detection-System/
├── data/
│   └── synthetic_flows.csv               # Flow telemetry dataset (benign, known attacks, zero_day_exfil)
├── src/
│   ├── check_env.py                      # Environment & dependency verification script
│   ├── synthetic_data.py                 # Synthetic network flow dataset generator
│   ├── anomaly_detector.py               # Unsupervised anomaly detection module (Isolation Forest)
│   ├── hybrid_ids.py                     # Hybrid IDS orchestration (supervised + unsupervised)
│   ├── train_baseline_IDS.py             # Baseline hybrid IDS training & evaluation pipeline
│   ├── adversarial_red_team.py           # Adaptive traffic-shaping attacker & overhead metrics
│   ├── window_defense.py                 # Initial windowed flow aggregation experiment
│   ├── window_defense2.py                # Refined windowed defense & threshold calibration (W=10)
│   ├── generate_plots.py                 # Primary 300 DPI visualization script
│   └── generate_extra_plots.py           # Comparative defense trade-off chart generator (300 DPI)
├── reports/
│   ├── fig1_detection_cmparison.png      # Detection comparison across traffic classes & models
│   ├── fig1_detection_cmparison.svg      # Vector version of Figure 1
│   ├── fig2_adversarial_evasion.png      # Evasion effectiveness & payload fragmentation overhead
│   ├── fig2_adversarial_evasion.svg      # Vector version of Figure 2
│   └── fig3_defenses_tradeoff.png        # Detection recovery vs. benign FPR trade-off chart
└── README.md
