# Product Requirements Document (PRD)

## Project: Agentic NBA Shot Success Prediction
**Course**: CMSC473 – Capstone / Advanced Project  
**Team Members**: Praharsh Nanduri, Kiran Manoj, Prannav Chettipalayam, Varun Kota\
**Repository**: [agentic-NBA-prediction-CMSC473](https://github.com/Programlog/agentic-NBA-prediction-CMSC473)  
**Status**: Active Development  
**Version**: 1.0.0  

---

## 1. Problem and research questions

Predicting whether an NBA shot will go in is difficult. Shot distance, defender proximity,
game context, and player history all matter, but traditional NBA statistics leave out parts
of the shooting motion. Our project asks whether we can get useful information from video
and whether specialized LLM agents can make better use of the same inputs.

### Core Research Objective

We investigate two questions from our proposal:

1. Can computer-vision features help predict NBA shot success better than traditional NBA statistics alone?
2. Given the same information and features, does a multi-agent LLM pipeline predict shot success better than a single LLM?

We compare XGBoost with and without video features, then compare the single LLM and multi-agent
system with XGBoost using controlled inputs. Our goal is better-calibrated shot success probabilities.

This document records the original requirements and schedule. For what we actually completed,
including BasketEvent box features and later hosted-LLM studies, see the
[proposal review](proposal_completion_audit.md) and [results](../README.md).

---

## 2. Who this could help

| Audience | Possible use |
|---|---|
| **Basketball Analytics Teams** | Study shot quality, defensive performance, and player decision-making. |
| **Player Development Coaches** | Explore how shooting motion and defensive pressure relate to shot quality. |
| **Academic & ML Researchers** | Test whether video features and LLM agents add value beyond traditional prediction models. |

---

## 3. Scope & Requirements

### 3.1 In-Scope Requirements
1. **Tabular Machine Learning Baselines**:
   - Clean and audit Kaggle 2014–15 shot logs.
   - Strict chronological splitting (whole dates together) to prevent temporal and game-level data leakage.
   - Train and evaluate Constant Base-Rate, Logistic Regression, and XGBoost baselines.
2. **Video & Computer Vision Pipeline**:
   - Retrieve official NBA broadcast video clips using `nba_api` (`VideoEventsAsset`).
   - Sample shots using hash-seeded selection without outcome bias.
   - Isolate the release frame (the exact instant the ball leaves the shooter's fingers) to eliminate trajectory and outcome leakage.
   - Run YOLO-Pose (`yolo11n-pose.pt`) to extract scale-invariant, torso-normalized geometric proxies:
     - Shooter elbow release angle (`elbow_angle_deg`)
     - Shooter wrist height relative to torso (`wrist_height_torso`)
     - Defender contest distance (`defender_distance_torso`)
     - Defender contest hand height (`defender_wrist_height_torso`)
   - Interactive annotation tool to bookmark release frames and click-assign player boxes.
3. **Agentic LLM Framework**:
   - Local, deterministic, free LLM inference via Ollama (`qwen3:4b-instruct`, temperature 0).
   - Strict budget controls to ensure fair ablations:
     - `llm_single` (1 call): Single general analyst.
     - `llm_single_budget` (4 calls): Single analyst iterated 4 times with prior rationales.
     - `llm_multi` (4 calls): CrewAI multi-agent system composed of:
       - *Game Context Analyst*
       - *Player History Analyst*
       - *Shot Mechanics & Defense Analyst*
       - *Shot Probability Aggregator*
   - Strict JSON output schema (`p_make` $\in [0, 1]$, string `rationale`).
4. **Statistical Evaluation & Calibration**:
   - Primary metric: Brier Score (mean squared error of predicted probabilities).
   - Secondary metrics: Log Loss (cross-entropy), ROC-AUC, Accuracy (threshold = 0.50).
   - Reliability diagrams (10-bin calibration curves).
   - Clustered game-level bootstrap hypothesis testing (1,000 resamples) computing 95% confidence intervals on $\Delta \text{Brier}$.
   - Validation permutation feature importance for XGBoost.

### 3.2 Out-of-Scope (Non-Goals)
- **Predicting ball trajectory after release**: Models must predict shot success *at or before* the release instant. Decoded frames after release are strictly prohibited.
- **Physical 3D court homography**: Broadcast camera angles lack calibrated intrinsic matrices; 3D coordinates are not reconstructed. Torso-normalized 2D image coordinates are used instead.
- **Commercial API dependence**: The system must run completely free of charge (no OpenAI or paid API tokens required).
- **In-game live streaming latency**: Real-time broadcast inference is not required; the pipeline operates on batch-collected clips.

---

## 4. Original evaluation targets

| Metric | Target / Benchmark | Rationale |
|---|---|---|
| **Brier Score** | $< 0.245$ | Baseline constant make-rate yields $\approx 0.248$. Good models lower Brier score toward 0. |
| **Probability Calibration** | Close alignment to 45° line on Reliability Diagram | Avoid overconfident predictions common in uncalibrated LLMs. |
| **Log Loss** | $< 0.670$ | Measures penalty on confident incorrect predictions. |
| **Prediction Coverage** | $100\%$ on registered cohort | Failures must be explicitly recorded and penalized rather than silently discarded. |
| **Execution Cost** | $\$0.00$ | 100% free open-source stack (local Ollama, PyTorch/YOLO, scikit-learn, XGBoost). |

---

## 5. Timeline & Milestone Deliverables

```mermaid
gantt
    title Project Timeline & Milestones
    dateFormat  YYYY-MM-DD
    section Phase 1: Setup & Baselines
    Collect NBA API shot tracking logs       :done, p1_1, 2026-09-01, 14d
    Train baseline ML models (LR, XGBoost)   :done, p1_2, 2026-09-15, 14d
    section Phase 2: Vision & Annotation
    Build video download & CV pipeline       :done, p2_1, 2026-09-29, 14d
    Interactive Video Annotation Tool        :done, p2_2, 2026-10-13, 10d
    section Phase 3: Multi-Agent System
    Implement CrewAI / Ollama agents         :done, p3_1, 2026-10-15, 14d
    Run agent inference & caching            :active, p3_2, 2026-10-24, 14d
    section Phase 4: Benchmarking & Reporting
    Paired bootstrap evaluation & ablation   :p4_1, 2026-11-07, 10d
    Failure analysis & final report/demo     :p4_2, 2026-11-17, 14d
```
