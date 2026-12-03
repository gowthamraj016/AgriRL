# Explainable Reward Formulation & Multi-Objective Decision Logic

AgriRL rejects black-box scoring. Every step reward $R_t$ is an explicit, additive linear combination of agronomic, economic, and environmental components:

$$R_t = R_{\text{pest\_suppression}} + R_{\text{crop\_health}} - C_{\text{treatment}} - P_{\text{misuse}} - P_{\text{inaction}} + R_{\text{terminal}}$$

---

## 1. Mathematical Reward Components

### 1.1 Pest Suppression Reward ($R_{\text{pest\_suppression}}$)
Rewards both active pest reduction and maintaining the pest population safely below economic injury thresholds:
$$R_{\text{pest\_suppression}} = 4.0 \times \max\left(0, \frac{\text{pest}_t - \text{pest}_{t+1}}{100}\right) + 2.5 \times \left(1.0 - \frac{\text{pest}_{t+1}}{100}\right)$$
* If the agent suppresses pest damage by $20\%$ ($0.20$), it receives $4.0 \times 0.20 = +0.80$ plus an ongoing maintenance credit.

### 1.2 Crop Health Maintenance ($R_{\text{crop\_health}}$)
Incentivizes maximizing vegetative vigor, photosynthetic leaf area, and NDVI:
$$R_{\text{crop\_health}} = 2.5 \times \left(\frac{\text{health}_{t+1}}{100}\right)$$
* For a crop maintained at $80\%$ health, yields $+2.00$ per timestep.

### 1.3 Treatment Cost ($C_{\text{treatment}}$)
Direct economic expenditure for chemical purchases, biological agents, and spray operations:
$$C_{\text{treatment}}(a_t) = [0.0, 1.0, 2.0, 3.0][a_t]$$
* `Action 0 (No Treatment)`: $\$0.0$
* `Action 1 (Low / Bio-Control / Spot Spray)`: $\$1.0$
* `Action 2 (Medium / Targeted Chemical)`: $\$2.0$
* `Action 3 (High / Broad-Spectrum Knockdown)`: $\$3.0$

### 1.4 Chemical Misuse Penalty ($P_{\text{misuse}}$)
Severely penalizes prophylactic chemical spraying on clean or minimally infested crops, preventing unnecessary chemical runoff, operator exposure, and phytotoxic drag:
$$P_{\text{misuse}}(a_t, s_t) = \begin{cases} 5.0 & \text{if } a_t \in \{2, 3\} \text{ and } \text{pest}_t < 25.0\% \\ 0.0 & \text{otherwise} \end{cases}$$

### 1.5 Inaction Penalty during Outbreaks ($P_{\text{inaction}}$)
Penalizes passive neglect when infestation levels breach dangerous outbreak levels:
$$P_{\text{inaction}}(a_t, s_t) = \begin{cases} 3.0 & \text{if } a_t = 0 \text{ and } \text{pest}_t > 60.0\% \\ 0.0 & \text{otherwise} \end{cases}$$

### 1.6 Harvest Terminal Bonus ($R_{\text{terminal}}$)
Awarded on the final timestep ($t = T$) to reward successful season completion:
$$R_{\text{terminal}} = \begin{cases} +20.0 & \text{if } \text{pest}_T \le 20.0\% \text{ and } \text{health}_T \ge 70.0\% \\ 0.0 & \text{otherwise} \end{cases}$$

---

## 2. Scientific Task Success Criteria

An episode (configured from 5 to 200 sequential days, default 25) is evaluated as a **Task Success** if and only if both conditions hold at the final harvest timestep:
1. **Pest Infestation Suppressed:** $\text{pest}_T \le 20.0\%$
2. **Crop Canopy Health Preserved:** $\text{health}_T \ge 70.0\%$
