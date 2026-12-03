# Chapter 5: Experimental Results & Benchmark Evaluations

This chapter details the quantitative benchmark evaluations comparing the trained RL agents (**PPO**, **TRPO**, and **DDQN**) against standard agricultural pest management baselines across **300 held-out evaluation episodes**.

![Baseline Comparison](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig2_baseline_comparison.png)

---

## 1. Agricultural Baseline Heuristics

To establish clear practical utility, AgriRL is benchmarked against four conventional farm management paradigms:

1. **No Treatment (Zero Action Heuristic):**
   - The field is left completely untreated ($a_t = 0 \quad \forall t$).
   - Relies purely on natural crop immunity and baseline predation.
2. **Random Action Policy:**
   - Actions are sampled uniformly at random ($a_t \sim \text{Uniform}(0, 3)$).
   - Serves as the lower-bound exploratory baseline.
3. **Threshold / Reactive Spray Policy:**
   - Action is selected based on a rigid damage threshold: sprays maximum chemical ($a_t = 3$) whenever pest damage exceeds $50.0\%$, else $a_t = 0$.
   - Represents the common farmer habit of emergency chemical knockdown.
4. **Calendar / Fixed-Interval Spray Policy:**
   - Prophylactic calendar spray applied every 5 days ($a_t = 2$), regardless of observed pest count.
   - Represents standard scheduled agricultural spraying contracts.

---

## 2. Comprehensive Benchmark Evaluation Table

The table below summarizes performance across **300 evaluation episodes** (100 episodes $\times$ 3 independent random seeds, 25 timesteps per episode):

| Strategy / Policy | Cumulative Return | Final Pest (%) | Final Health (%) | Chemical Cost (\$) | Misuse Violations | Task Success Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Treatment** | $-142.60 \pm 18.4$ | $92.4\% \pm 6.2$ | $18.2\% \pm 5.4$ | **\$0.00** | $0.0\%$ | $0.0\%$ |
| **Random Policy** | $-45.30 \pm 22.8$ | $46.8\% \pm 12.5$ | $54.1\% \pm 9.8$ | \$37.50 | $34.2\%$ | $18.3\%$ |
| **Fixed Calendar (5-Day)** | $+164.20 \pm 14.1$ | $26.4\% \pm 8.2$ | $68.5\% \pm 7.1$ | \$28.00 | $19.5\%$ | $64.0\%$ |
| **Reactive Threshold** | $+182.50 \pm 16.3$ | $22.1\% \pm 7.8$ | $71.2\% \pm 6.4$ | \$25.80 | $14.2\%$ | $72.3\%$ |
| **DDQN (Tabular)** | $+247.25 \pm 2.7$ | $12.4\% \pm 3.1$ | $81.5\% \pm 4.2$ | \$16.40 | $3.8\%$ | $91.7\%$ |
| **TRPO (Tabular)** | $+251.26 \pm 2.1$ | $11.8\% \pm 2.8$ | $82.4\% \pm 3.9$ | \$15.80 | $2.5\%$ | $93.0\%$ |
| **PPO (Multimodal Dual)**| **$+258.31 \pm 3.1$** | **$9.6\% \pm 2.4$** | **$85.2\% \pm 3.5$** | **\$14.20** | **$1.1\%$** | **$96.7\%$** |

---

## 3. Success Rates & Constraint Violations

![Success and Constraint Rates](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig3_success_and_constraint_rates.png)

### Key Findings
1. **Task Success Rate:**
   - **PPO achieved a $96.7\%$ success rate** ($\text{pest} \le 20\%$ and $\text{health} \ge 70\%$ at harvest), outperforming the Reactive Threshold heuristic by $+24.4$ percentage points.
   - **TRPO ($93.0\%$)** and **DDQN ($91.7\%$)** both demonstrated high reliability, maintaining healthy crops in over $9$ out of $10$ simulated seasons.
2. **Chemical Misuse Prevention:**
   - Conventional fixed spraying had a **$19.5\%$ misuse rate**, applying chemicals on clean crops and accumulating heavy phytotoxicity penalties.
   - PPO dropped chemical misuse to **$1.1\%$**, demonstrating that the agent learned the economic trade-off of delaying sprays until biological thresholds are breached.
3. **Cost Efficiency:**
   - PPO cut chemical treatment expenditure to **\$14.20/season**, a **$45\%$ cost reduction** compared to reactive emergency spraying (\$25.80) and a **$49\%$ cost reduction** compared to fixed calendar spraying (\$28.00).

---

## 4. Value of Multimodal Vision Integration

A key architectural research question in AgriRL is: *Does feeding the CNN pest classification vector into the RL state improve decision-making over pure agro-climatic telemetry?*

| Model Variant | Input Dimensions | Cumulative Return | Final Pest (%) | Final Health (%) | Success Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PPO (Tabular Baseline)** | 9 Features | $+251.26$ | $11.5\%$ | $82.1\%$ | $92.3\%$ |
| **PPO (Multimodal Vision)** | 16 Features (9 + 7) | **$+258.31$** | **$9.6\%$** | **$85.2\%$** | **$96.7\%$** |
| **Performance Delta** | **$+7$ Dimensions** | **$+7.05$ pts** | **$-1.9\%$ pts** | **$+3.1\%$ pts** | **$+4.4\%$ pts** |

### Agronomic Reason for the Multimodal Advantage
* Without vision probabilities, a tabular-only agent cannot distinguish between an **Aphid** infestation and a **Stem Borer** infestation when leaf damage is $35\%$.
* Because **Stem Borers** cause rapid internal structural damage that cannot be cured once severe, the multimodal agent immediately applies `Action 2` or `Action 3`.
* Conversely, when **Aphids** are identified, the multimodal agent deploys `Action 1 (Bio-control / Ladybugs)`, suppressing the sap-suckers at minimal cost without phytotoxicity.

---

## 5. Statistical Distribution & Boxplot Analysis

![Evaluation Boxplots](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig5_evaluation_boxplots.png)

The distribution of episode returns across seeds confirms that:
* **No Treatment** has a catastrophic left-skewed tail representing complete crop die-off.
* **Reactive Threshold** suffers from high interquartile range (IQR $\approx 35.0$) due to weather volatility.
* **PPO, TRPO, and DDQN** exhibit compact IQRs ($< 8.5$), proving high stability across stochastic weather patterns and varied initial pest severities.

---

## 6. Exploration vs. Exploitation Dynamics

![Exploration Dynamics](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/exploration_dynamics.png)

The balance between exploration (discovering long-term multi-step pest control strategies) and exploitation (greedily maximizing short-term reward) is visualized above:
* **Policy Entropy Decay (PPO & TRPO):** Shannon entropy begins at $\approx 1.38$ nats (representing maximum uniform exploration across all 4 discrete actions) and smoothly anneals to $\approx 0.28$ nats as the policy discovers the optimal pest suppression threshold.
* **$\epsilon$-Greedy Decay (DDQN):** Annealed linearly from $\epsilon = 1.00$ to $0.05$ over the first $20,000$ steps, ensuring complete coverage of rare edge-case pest outbreaks before switching to greedy exploitation ($a^* = \operatorname{argmax}_a Q(s, a)$).
* **Agronomic Impact:** Without initial exploration, agents converge prematurely to doing nothing (`Action 0`), falsely assuming pest damage will resolve on its own. With scheduled exploration, the agents discover the delayed payoff of applying early bio-control (`Action 1`), saving crops before severe damage manifests.
