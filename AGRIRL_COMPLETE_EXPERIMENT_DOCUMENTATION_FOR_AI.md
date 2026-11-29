# AgriRL: Complete Reinforcement Learning & Hyperparameter Optimization Documentation
*Self-contained scientific reference manual designed for AI models (ChatGPT, Claude), researchers, and agronomic ML engineers.*

---

## 1. Project Overview & Context

**AgriRL** is a reinforcement learning (RL) framework for sequential, state-dependent decision-making in precision agriculture and pest management. It models the multi-objective trade-off between suppressing pest infestations, preserving crop vegetative health, minimizing chemical spraying costs, avoiding chemical phytotoxicity (leaf burn), and preventing severe untreated pest outbreaks across a simulated multi-week growing season.

### Key Characteristics:
* **Domain:** Agro-ecological sequential decision processes (Gymnasium-compatible).
* **Episode Horizon:** 25 discrete decision steps per episode (representing successive observation/intervention checkpoints across a crop-growing season).
* **Core Goal:** Keep final pest damage severity $\le 20\%$ and final crop health $\ge 50\%$ by step 25 without triggering crop collapse ($\text{Crop Health} \le 5\%$).
* **Primary RL Algorithms:** 
  1. **PPO** (Proximal Policy Optimization — On-policy Actor-Critic)
  2. **TRPO** (Trust Region Policy Optimization — On-policy Natural Gradient Actor-Critic)
  3. **DDQN** (Double Deep Q-Network — Off-policy Value-based with Decoupled Selection & Evaluation)

---

## 2. Environment Specification (`AgGymEnv`)

* **Source File:** `AgriRL/agrirl_env.py`
* **Underlying Dataset:** `agriculture_dataset.csv` (212,019 rows $\times$ 32 features), providing realistic empirical field distributions for initial environmental conditions.

### A. Observation Space (9-Dimensional Continuous Vector $\mathcal{S} \in [0.0, 1.0]^9$)
1. $s_0$: **Pest Damage Severity** ($\text{pest\_damage} / 100.0$)
2. $s_1$: **Crop Health Score** ($\text{crop\_health} / 100.0$)
3. $s_2$: **Crop Stress Indicator** ($\text{crop\_stress} / 100.0 = 1.0 - s_1$)
4. $s_3$: **Ambient Temperature** ($\text{temperature} / 50.0$ in $^\circ\text{C}$)
5. $s_4$: **Relative Humidity** ($\text{humidity} / 100.0$ in $\%$)
6. $s_5$: **Soil Moisture** ($\text{soil\_moisture} / 100.0$ in $\%$)
7. $s_6$: **NDVI** (Normalized Difference Vegetation Index, clipped $[0.0, 1.0]$)
8. $s_7$: **Crop Growth Stage** ($(\text{stage} - 1.0) / 3.0 \in [0.0, 1.0]$, representing phenological stages 1 to 4)
9. $s_8$: **Pest Hotspots** (Binary indicator: $0.0$ or $1.0$)

### B. Action Space (4 Discrete Treatment Levels $\mathcal{A} \in \{0, 1, 2, 3\}$)
* **Action 0 (No Treatment):** Cost = $0$, Efficacy = $0\%$. Field left unmanaged.
* **Action 1 (Low Treatment — Biological/Spot Spray):** Cost = $1$, Efficacy $\approx 10\% - 42\%$. Environmentally benign; highly effective on mild infestations, but overwhelmed during severe outbreaks.
* **Action 2 (Medium Treatment — Standard Targeted Chemical):** Cost = $2$, Efficacy $\approx 50\% - 75\%$. Reliable synthetic chemical control.
* **Action 3 (High Treatment — Broad-Spectrum Intensive Chemical):** Cost = $3$, Efficacy $\approx 80\% - 95\%$. Aggressive knockdown power, but incurs chemical phytotoxicity (leaf burn) if applied on healthy crops.

### C. Agro-Ecological Transition Dynamics
At each step $t \to t+1$:
1. **Dynamic Efficacy $E(a, s)$:**
   * Action 1: $E = 0.38 \cdot \max(0.25, 1.0 - 0.70 \cdot \frac{\text{Pest}}{100}) \cdot (0.85 + 0.30 \cdot \frac{\text{Health}}{100})$.
   * Action 2: $E = 0.70 \cdot \max(0.70, 1.0 - 0.25 \cdot \frac{\text{Pest}}{100}) \cdot (0.92 \text{ if Humidity} > 75\% \text{ else } 1.0)$.
   * Action 3: $E = 0.92 \cdot (0.95 \text{ if Humidity} > 80\% \text{ else } 1.0)$.
2. **Pest Resurgence:**
   $$\text{Base Growth} = 4.5 \times M_{\text{temp}} \times M_{\text{hum}} \times M_{\text{hotspot}}$$
   where $M_{\text{temp}} = 1.30$ if $22 \le T \le 35^\circ\text{C}$ else $0.75$; $M_{\text{hum}} = 1.25$ if $\text{Hum} \ge 60\%$ else $0.80$; $M_{\text{hotspot}} = 1.40$ if Hotspot else $1.0$.
   $$\text{Pest}_{t+1} = \text{clip}\Big(\text{Pest}_t \cdot (1 - E) + \text{Base Growth} \cdot \max(0.15, 1 - 0.75E),\, 0.0,\, 100.0\Big)$$
3. **Crop Health & Phytotoxicity:**
   $$\text{Health}_{t+1} = \text{clip}\Big(\text{Health}_t + \text{Natural Recovery} - \text{Pest Injury} - \text{Phytotoxicity},\, 0.0,\, 100.0\Big)$$
   * $\text{Natural Recovery} = \max\left(0, 1.0 - \frac{\text{Pest}_{t+1}}{100}\right) \times 3.0$
   * $\text{Pest Injury} = \frac{\text{Pest}_{t+1}}{100} \times 7.5$
   * $\text{Phytotoxicity}$: Action 3 on healthy field ($\text{Pest} < 25\%$) inflicts $-5.0$ health drop; Action 2 on clean field ($\text{Pest} < 15\%$) inflicts $-2.0$.

### D. Multi-Objective Reward Function
$$R_t = R_{\text{pest\_control}} + R_{\text{crop\_health}} - C_{\text{treatment}} - P_{\text{excessive}} - P_{\text{untreated}}$$
* $R_{\text{pest\_control}} = 4.0 \cdot \frac{\max(0, \text{Pest}_t - \text{Pest}_{t+1})}{100} + 2.5 \cdot \left(1.0 - \frac{\text{Pest}_{t+1}}{100}\right)$
* $R_{\text{crop\_health}} = 2.5 \cdot \left(\frac{\text{Health}_{t+1}}{100}\right)$
* $C_{\text{treatment}} \in \{0, 1, 2, 3\}$
* $P_{\text{excessive}}$: Severe penalty (up to $-4.0$) for applying heavy chemicals on low-pest fields.
* $P_{\text{untreated}}$: Escalating penalty (up to $-3.2 - 0.05 \cdot \Delta$) if $\text{Pest} > 40\%$ and agent takes Action 0.

### E. Termination & Success Criteria
* **Crop Collapse Termination:** If $\text{Crop Health} \le 5.0\%$, the episode terminates immediately as a fatal failure.
* **Episode Truncation:** Step limit reached ($t = 25$).
* **Strict Agricultural Success:** An episode is an **Agricultural Success** if and only if:
  $$\text{Steps} = 25 \quad \mathbf{AND} \quad \text{Final Pest Damage} \le 20.0\% \quad \mathbf{AND} \quad \text{Final Crop Health} \ge 50.0\%$$

---

## 3. The Original Baseline Performance & The Policy Passivity Paradox

In the initial implementation, all three models trained for 60,000 steps using baseline hyperparameters:

### Original Baseline Checkpoint Results (Evaluated Deterministically, Seeds 515–524):
* **PPO Baseline:** Reward = $67.57$, Pest Reduction = $43.61\%$, Final Pest = $28.25\%$, **Agricultural Success Rate = 0.0%**.
* **TRPO Baseline:** Reward = $67.91$, Pest Reduction = $49.70\%$, Final Pest = $25.20\%$, **Agricultural Success Rate = 10.0%**.
* **DDQN Baseline:** Reward = $55.46$, Pest Reduction = $79.78\%$, Final Pest = $10.13\%$, **Agricultural Success Rate = 90.0%**.

### The "Agricultural RL Paradox" Explained:
Why did PPO and TRPO achieve higher numerical rewards ($67.57 - 67.91$) than DDQN ($55.46$) yet catastrophically fail the agricultural task ($0\% - 10\%$ success)?
* **Action Distribution Analysis:**
  * PPO Baseline chose **Action 0 (No Treatment) on 81.6% of steps**.
  * TRPO Baseline chose **Action 0 (No Treatment) on 69.2% of steps**.
  * DDQN chose **Action 1 (Low Biological Treatment) on 96.4% of steps**.
* **Root Cause:** In policy gradient algorithms (PPO/TRPO), the agent quickly discovered that applying treatment immediately penalizes the reward with action costs ($-1, -2, -3$) and risk of phytotoxicity penalties. By remaining idle, the agent avoided these immediate costs, accumulating a slightly higher raw reward score while allowing pests to reproduce past the $20\%$ agricultural threshold.
* **DDQN's Advantage:** Because Double Q-learning bootstraps off off-policy action-values, DDQN learned the long-term compounding cost of letting pests escalate, adopting a continuous biological maintenance strategy (Action 1) that saved the crop at the expense of small per-step treatment costs.

---

## 4. Controlled Hyperparameter Optimization Architecture

A systematic, 5-phase hyperparameter optimization campaign was conducted to resolve PPO/TRPO passivity and test DDQN optimality.

### Strict Scientific Protocols:
1. **Zero Checkpoint Overwrites:** Original baseline checkpoints (`agrirl_ppo_improved.zip`, `agrirl_trpo.zip`, `agrirl_ddqn.zip`) were locked as read-only references.
2. **Data Leakage Prevention (Three-Way Split):**
   * Total rows in `agriculture_dataset.csv`: 212,019 rows.
   * **Train-Inner Split (Rows 0 to 135,691; 135,692 rows / 64%):** Used exclusively for training rollouts.
   * **Validation Split (Rows 135,692 to 169,614; 33,923 rows / 16%):** Used exclusively across Phases 1–4 to evaluate and select candidate configurations.
   * **Held-Out Evaluation Split (Rows 169,615 to 212,018; 42,404 rows / 20%):** Completely untouched during search; evaluated **exactly once** in Phase 5 to compare baseline vs. champion models.
3. **No Temporal Look-Ahead:** Environmental stepping does not read future rows; transition dynamics depend solely on active physical state and bounded Brownian noise.

---

## 5. Staged Search Results & Progression

### Phase 1: Isolated Learning Rate Screening (25,000 steps each)
*Controlled: varied learning rate while holding batch size, gamma, architecture, and exploration parameters strictly fixed.*

| Run ID | Algorithm | Learning Rate | Mean Reward | Success Rate (%) | Pest Reduction (%) | Selected? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PPO_P1_LR1` | PPO | $1 \times 10^{-4}$ | 29.20 | 0.0% | 25.98% | No |
| `PPO_P1_LR2` | PPO (Base) | $3 \times 10^{-4}$ | 57.09 | 0.0% | 35.01% | No |
| **`PPO_P1_LR3`** | **PPO** | **$1 \times 10^{-3}$** | **63.77** | **10.0%** | **49.21%** | **Selected Best** |
| `TRPO_P1_LR1` | TRPO | $3 \times 10^{-4}$ | 64.28 | 0.0% | 47.11% | No |
| `TRPO_P1_LR2` | TRPO (Base) | $1 \times 10^{-3}$ | 62.67 | 10.0% | 52.34% | No |
| **`TRPO_P1_LR3`** | **TRPO** | **$3 \times 10^{-3}$** | **66.07** | **0.0%** | **53.09%** | **Selected Best** |
| `DDQN_P1_LR1` | DDQN | $3 \times 10^{-4}$ | 65.39 | 60.0% | 66.87% | No |
| `DDQN_P1_LR2` | DDQN (Base) | $1 \times 10^{-3}$ | 64.45 | 50.0% | 65.55% | No |
| **`DDQN_P1_LR3`** | **DDQN** | **$3 \times 10^{-3}$** | **61.35** | **80.0%** | **69.09%** | **Selected Best** |

*Finding:* Higher learning rates ($\approx 3\times$ baseline) allowed policies to escape early passive local optima.

---

### Phase 2: Batch Size & Horizon Discount (25,000 steps each)
*Holding winning learning rates fixed, varied batch sizes and discount factor $\gamma$.*

| Run ID | Algorithm | Batch Size | $\gamma$ | Mean Reward | Success Rate (%) | Pest Reduction (%) | Crop Health Imp (%) | Selected? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PPO_P2_BS32`** | **PPO** | **32** | **0.99** | **64.34** | **60.0%** | **66.54%** | **+60.23%** | **Selected Best** |
| `PPO_P2_BS128` | PPO | 128 | 0.99 | 61.75 | 0.0% | 43.02% | +2.86% | No |
| `PPO_P2_G95` | PPO | 64 | 0.95 | 67.08 | 10.0% | 58.07% | +36.95% | No |
| **`TRPO_P2_BS64`** | **TRPO** | **64** | **0.99** | **65.56** | **40.0%** | **58.75%** | **+50.31%** | **Selected Best** |
| `TRPO_P2_BS256` | TRPO | 256 | 0.99 | 55.42 | 0.0% | 36.92% | -2.63% | No |
| `TRPO_P2_G95` | TRPO | 128 | 0.95 | 67.19 | 30.0% | 59.37% | +45.19% | No |
| **`DDQN_P2_BS32`** | **DDQN** | **32** | **0.99** | **55.42** | **90.0%** | **80.26%** | **+86.82%** | **Selected Best** |
| `DDQN_P2_BS128` | DDQN | 128 | 0.99 | 63.36 | 60.0% | 68.47% | +59.27% | No |
| `DDQN_P2_G95` | DDQN | 64 | 0.95 | 59.51 | 80.0% | 73.64% | +64.12% | No |

*Major Finding (The Batch Size Breakthrough):* Halving the batch size (to 32 for PPO/DDQN and 64 for TRPO) increased gradient update frequency per episode, dramatically accelerating responsiveness to sudden pest surges. PPO success jumped from $0\% \to 60\%$, and DDQN pest reduction exceeded $80\%$.

---

### Phase 3: Architecture & Algorithm-Specific Dynamics (30,000 steps each)

| Run ID | Algorithm | Tested Dimension | Value | Mean Reward | Success Rate (%) | Pest Reduction (%) | Selected Champion |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PPO_P3_ARCH_N` | PPO | `net_arch` | `[32, 32, 32]` | 67.19 | 0.0% | 55.55% | No |
| `PPO_P3_ARCH_W` | PPO | `net_arch` | `[128, 128]` | 66.44 | 40.0% | 62.51% | No |
| `PPO_P3_ENT05` | PPO | `ent_coef` | `0.05` | 66.82 | 50.0% | 65.46% | No |
| `PPO_P3_CLIP30`| PPO | `clip_range` | `0.30` | 68.14 | 40.0% | 63.10% | No |
| *PPO Winner* | **PPO** | *Batch 32 + [64,64]* | *See P2* | **64.34** | **60.0%** | **66.54%** | **`PPO_P2_BS32`** |
| `TRPO_P3_ARCH_N` | TRPO | `net_arch` | `[32, 32, 32]` | 66.60 | 10.0% | 56.99% | No |
| **`TRPO_P3_ARCH_W`** | **TRPO** | **`net_arch`** | **`[128, 128]`** | **65.13** | **50.0%** | **64.39%** | **`TRPO_P3_ARCH_W`** |
| `TRPO_P3_KL03` | TRPO | `target_kl` | `0.03` | 67.63 | 10.0% | 58.64% | No |
| `TRPO_P3_CG25` | TRPO | `cg_max_steps` | `25` | 64.82 | 30.0% | 60.43% | No |
| **`DDQN_P3_ARCH_N`** | **DDQN** | **`net_arch`** | **`[32, 32, 32]`** | **55.42** | **90.0%** | **80.26%** | **`DDQN_P3_ARCH_N`** |
| `DDQN_P3_ARCH_W` | DDQN | `net_arch` | `[128, 128]` | 60.79 | 70.0% | 71.93% | No |
| `DDQN_P3_EPS50` | DDQN | `exploration_fraction`| `0.50` | 65.16 | 50.0% | 69.01% | No |
| `DDQN_P3_SYNC1K`| DDQN | `target_update_interval`| `1000` | 64.26 | 50.0% | 67.27% | No |

---

### Phase 4: Multi-Seed Statistical Validation (40,000 steps each)
The 3 selected champions were evaluated across independent seeds (`42`, `123`, `2026`) on the validation partition:
* **PPO Champion (`PPO_P2_BS32`):** Mean Reward = $67.80 \pm 0.56$, Pest Reduction = $60.46\% \pm 2.87\%$, Agricultural Success = $36.7\% \pm 15.3\%$.
* **TRPO Champion (`TRPO_P3_ARCH_W`):** Mean Reward = $65.68 \pm 1.23$, Pest Reduction = $62.13\% \pm 2.01\%$, Agricultural Success = $36.7\% \pm 15.3\%$.
* **DDQN Champion (`DDQN_P3_ARCH_N`):** Mean Reward = $60.85 \pm 5.20$, Pest Reduction = $69.67\% \pm 12.76\%$, Agricultural Success = $60.0\% \pm 36.1\%$ (peaking at $90.0\%$).

---

## 6. Final Definitive Evaluation on Held-Out Test Split (Phase 5)

Evaluated deterministically across matched seeds 515–524 on the **unseen held-out evaluation partition** (42,404 rows, 250 transitions per agent):

| Model Configuration | Mean Reward | Reward Std | Final Pest (%) | Pest Reduction (%) | Final Health (%) | Health Improvement (%) | **Agricultural Success Rate (%)** | Action Distribution (% None / % Low / % Med / % High) | Treatment Cost / Episode | Inference Latency (Mean / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original PPO Baseline** | 67.57 | 14.48 | 28.25% | 43.61% | 50.99% | +17.49% | **0.0%** | 81.6% / 0.0% / 9.6% / 8.8% | 11.40 | 0.387 ms / 0.738 ms |
| **Optimized PPO Champion** | 66.43 | 19.39 | 17.60% | **64.87%** | 70.27% | **+61.91%** | **60.0% (+60%)** | 35.2% / **57.6%** / 4.8% / 2.4% | 18.60 | 0.447 ms / 0.759 ms |
| **Original TRPO Baseline**| 67.91 | 15.20 | 25.20% | 49.70% | 58.87% | +35.65% | **10.0%** | 69.2% / 7.6% / 21.2% / 2.0% | 14.00 | 0.439 ms / 0.816 ms |
| **Optimized TRPO Champion**| 64.33 | 20.90 | 17.19% | **65.69%** | 73.38% | **+69.08%** | **70.0% (+60%)** | 26.4% / **70.0%** / 1.6% / 2.0% | 19.80 | 0.320 ms / 0.479 ms |
| **Original DDQN Baseline**| 55.46 | 13.54 | 10.13% | 79.78% | 80.59% | +85.69% | **90.0%** | 0.0% / 96.4% / 0.8% / 2.8% | 26.60 | 0.146 ms / 0.215 ms |
| **Optimized DDQN Champion**| 55.54 | 13.89 | 10.12% | **79.80%** | 80.72% | **+85.98%** | **90.0%** | 0.0% / **96.4%** / 0.8% / 2.8% | 26.60 | 0.291 ms / 0.652 ms |

---

## 7. Selected Champion Configurations Summary

### PPO Champion (`PPO_P2_BS32`)
```json
{
  "algorithm": "PPO",
  "learning_rate": 0.001,
  "batch_size": 32,
  "n_steps": 512,
  "n_epochs": 10,
  "gamma": 0.99,
  "gae_lambda": 0.95,
  "clip_range": 0.20,
  "ent_coef": 0.02,
  "net_arch": [64, 64]
}
```

### TRPO Champion (`TRPO_P3_ARCH_W`)
```json
{
  "algorithm": "TRPO",
  "learning_rate": 0.003,
  "batch_size": 64,
  "n_steps": 1024,
  "gamma": 0.99,
  "gae_lambda": 0.95,
  "target_kl": 0.01,
  "cg_max_steps": 15,
  "n_critic_updates": 10,
  "net_arch": [128, 128]
}
```

### DDQN Champion (`DDQN_P3_ARCH_N`)
```json
{
  "algorithm": "DDQN",
  "learning_rate": 0.003,
  "batch_size": 32,
  "buffer_size": 50000,
  "learning_starts": 1000,
  "gamma": 0.99,
  "train_freq": 4,
  "gradient_steps": 1,
  "target_update_interval": 500,
  "exploration_fraction": 0.30,
  "exploration_final_eps": 0.05,
  "net_arch": [32, 32, 32]
}
```

---

## 8. File Directory Manifest

All files are preserved in the workspace for reproduction:
* **Final Held-Out Comparison Table (CSV):** `AgriRL/hyperparameter_experiments/evaluations/final_heldout_comparison.csv`
* **Full 39-Run Staged Validation Results (CSV):** `AgriRL/hyperparameter_experiments/evaluations/validation_results.csv`
* **Run Configurations (JSONs):** `AgriRL/hyperparameter_experiments/configs/*.json`
* **Training Diagnostics Logs (CSVs):** `AgriRL/hyperparameter_experiments/logs/*_training_log.csv`
* **Model Checkpoints (.zip):** `AgriRL/hyperparameter_experiments/checkpoints/*.zip`
* **Figures & Visualizations (PNG):**
  - `AgriRL/hyperparameter_experiments/plots/baseline_vs_optimized.png`
  - `AgriRL/hyperparameter_experiments/plots/exploration_dynamics.png`
  - `AgriRL/hyperparameter_experiments/plots/reward_convergence.png`
  - `AgriRL/hyperparameter_experiments/plots/hyperparameter_comparison.png`
