# AgriRL: Master Documentation Library

**AgriRL** is an end-to-end, vision-integrated multi-algorithm Reinforcement Learning system designed for precision agriculture and Integrated Pest Management (IPM). It couples a **Lightweight Residual CNN** perception branch with **PPO (Proximal Policy Optimization)**, **TRPO (Trust Region Policy Optimization)**, and **DDQN (Double Deep Q-Network)** decision policies in a simulated agro-ecosystem over configurable sequential horizons.

---

## 📚 Documentation Chapters

| Chapter | Document | Core Topics Covered |
| :--- | :--- | :--- |
| **01** | [01_SYSTEM_ARCHITECTURE.md](file:///c:/Users/kmvig/Downloads/AgriRL/docs/01_SYSTEM_ARCHITECTURE.md) | Dual-branch perception-decision framework, Gymnasium environment (`AgGymWrapperEnv`), 9-D & 16-D state spaces, 4 discrete actions, environmental state transition dynamics. |
| **02** | [02_COMPUTER_VISION_AND_DATASET.md](file:///c:/Users/kmvig/Downloads/AgriRL/docs/02_COMPUTER_VISION_AND_DATASET.md) | 7-class pest dataset, 70:15:15 stratified split, `LightweightPestCNN` architecture, confusion matrix, precision/recall, Grad-CAM saliency, and initial pest severity calculation. |
| **03** | [03_REINFORCEMENT_LEARNING_ALGORITHMS.md](file:///c:/Users/kmvig/Downloads/AgriRL/docs/03_REINFORCEMENT_LEARNING_ALGORITHMS.md) | MDP formulation, multi-objective reward function, mathematical formulations of PPO, TRPO, and DDQN, actor-critic networks, trust regions, Q-learning updates. |
| **04** | [04_HYPERPARAMETER_EXPERIMENTS.md](file:///c:/Users/kmvig/Downloads/AgriRL/docs/04_HYPERPARAMETER_EXPERIMENTS.md) | Full hyperparameter grid sweeps (LR, batch size, $\gamma$, network widths), ablation studies, champion checkpoints, and 3-seed statistical significance (seeds 42, 123, 2026). |
| **05** | [05_RESULTS_AND_BENCHMARKS.md](file:///c:/Users/kmvig/Downloads/AgriRL/docs/05_RESULTS_AND_BENCHMARKS.md) | Quantitative evaluation tables, benchmark comparisons against agricultural heuristics (No Treatment, Fixed Schedule, Reactive Spray), economic return, violation rates. |
| **06** | [06_VISUAL_GRAPHS_AND_PLOTS.md](file:///c:/Users/kmvig/Downloads/AgriRL/docs/06_VISUAL_GRAPHS_AND_PLOTS.md) | Complete visual directory of all training curves, boxplots, exploration schedules, baseline comparisons, confusion matrices, and system posters. |
| **07** | [07_WEB_SIMULATOR_MANUAL.md](file:///c:/Users/kmvig/Downloads/AgriRL/docs/07_WEB_SIMULATOR_MANUAL.md) | Operational guide for the interactive web simulator (`http://localhost:8501`), image upload, biological severity derivation, custom feature inputs, algorithm selector, and custom step horizons. |

---

## ⚡ Quick Project Highlights

```
                                  +------------------------------------+
                                  |    Uploaded Leaf Pest Image        |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |  Lightweight Residual CNN (1.2M)   |
                                  |   (7 Pest Classes + Confidence)    |
                                  +--------+------------------+--------+
                                           |                  |
                       7-Class Probability |                  | Derived Initial
                       Distribution Vector |                  | Severity (%)
                                           v                  v
+------------------------+        +--------+--------+   +-----+----------------+
| Agro-Climatic Telemetry |------->| Observation    |   | Field Micro-         |
| (9 Continuous Features)|        | Fusion (16-D)   |   | Ecosystem State      |
+------------------------+        +--------+--------+   +-----+----------------+
                                           |                  ^
                                           v                  |
                                  +-----------------+         |
                                  |  RL Policy      |         |
                                  |  PPO/TRPO/DDQN  |         |
                                  +--------+--------+         |
                                           | Treatment Action |
                                           v                  |
                                  +-----------------+         |
                                  | Environmental   |---------+
                                  | Transition Step |
                                  +-----------------+
```

* **Observation Space:** 9-D continuous tabular agro-telemetry (pest damage, crop health, crop stress, temperature, humidity, soil moisture, NDVI, growth stage, pest hotspots) or 16-D multimodal fusion (9 tabular + 7 CNN probabilities).
* **Action Space:** Discrete(4): `0: No Treatment`, `1: Low Treatment (Bio-Control / Spot Spray)`, `2: Medium Treatment (Targeted Chemical)`, `3: High Treatment (Broad-Spectrum Chemical)`.
* **Algorithms:** PPO (Multimodal Dual-Branch), TRPO (Tabular Policy Gradient with KL constraint), DDQN (Tabular Double Q-Learning).
* **Interactive Web Simulator:** Live browser interface with CNN inference, Grad-CAM, custom telemetry inputs, algorithm switching, and configurable episode horizons (5–200 steps).
