# Explainable Reward Formulation & Agricultural Decision Logic

## 1. Mathematical Reward Decomposition

AgriRL rejects black-box scoring. Every step reward $R_t$ is an explicit, additive linear combination of five agronomic components:

$$R_t = B_{\text{pest}}(a_t) + B_{\text{health}}(a_t) - C_{\text{treat}}(a_t) - P_{\text{excess}}(a_t, s_t) - P_{\text{untreated}}(a_t, s_t)$$

---

## 2. Component Formulations

### 2.1 Pest Control Benefit ($B_{\text{pest}}$)
Rewards the physical reduction in pest damage achieved by the action:
$$B_{\text{pest}}(a_t) = 10.0 \times \max\left(0, \text{pest\_damage}_{t} - \text{pest\_damage}_{t+1}\right)$$
Where the efficacy of the treatment is modified by real-time environmental factors (humidity and temperature).

### 2.2 Crop Health Benefit ($B_{\text{health}}$)
Rewards positive growth and vitality gains in the crop:
$$B_{\text{health}}(a_t) = 12.0 \times \left(\text{crop\_health}_{t+1} - \text{crop\_health}_{t}\right)$$

### 2.3 Direct Treatment Cost ($C_{\text{treat}}$)
Accounts for economic expense and chemical input costs:
* `Action 0 (No Action)`: $\$0.0$
* `Action 1 (Targeted Biological Control)`: $\$1.0$
* `Action 2 (Moderate Chemical Treatment)`: $\$2.5$
* `Action 3 (Intensive Chemical Treatment)`: $\$5.0$

### 2.4 Excessive Treatment Penalty ($P_{\text{excess}}$)
Penalizes agrochemical overuse when pest levels are low, preventing phytotoxicity and environmental contamination:
$$P_{\text{excess}}(a_t, s_t) = \begin{cases} 4.0 & \text{if } a_t \ge 2 \text{ and } \text{pest\_damage}_t < 0.15 \\ 0.0 & \text{otherwise} \end{cases}$$

### 2.5 Untreated Pest Penalty ($P_{\text{untreated}}$)
Penalizes passive neglect when infestation levels exceed the economic injury threshold:
$$P_{\text{untreated}}(a_t, s_t) = \begin{cases} 5.0 \times \text{pest\_damage}_t & \text{if } a_t = 0 \text{ and } \text{pest\_damage}_t > 0.40 \\ 0.0 & \text{otherwise} \end{cases}$$

---

## 3. Agricultural Success Criterion
An episode (25 timesteps) is deemed **Scientifically Successful** if and only if both conditions are met at harvest ($t=25$):
1. **$\text{pest\_damage} \le 0.20$** (Infestation suppressed below economic threshold)
2. **$\text{crop\_health} \ge 0.70$** (Crop vigor preserved for high economic yield)
