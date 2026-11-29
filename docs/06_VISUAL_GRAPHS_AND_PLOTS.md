# Chapter 6: Visual Graphs, Convergence Plots & Figure Index

This visual directory documents all scientific graphs, performance curves, evaluation boxplots, and architectural posters generated throughout the AgriRL research project. All figures are stored locally in [docs/plots/](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots).

---

## 1. Learning Curves & Policy Convergence

### Figure 1: Algorithm Training Convergence Curves
![Learning Curves](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig1_learning_curves.png)
* **Description:** Compares the episodic return trajectories of **PPO**, **TRPO**, and **DDQN** across 150,000 environment steps. Shaded bands represent the standard deviation across independent random seeds (42, 123, 2026).
* **Key Insight:** PPO shows the fastest initial learning rate, crossing positive economic returns by step $15,000$. TRPO demonstrates steady, strictly monotonic improvement without policy collapse. DDQN converges cleanly following the conclusion of its $\epsilon$-decay schedule.

---

## 2. Comparative Benchmark Analysis

### Figure 2: Return Comparison Against Agricultural Baselines
![Baseline Comparison](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig2_baseline_comparison.png)
* **Description:** Evaluates the mean episode return across 300 test episodes for all algorithms and conventional baselines.
* **Key Insight:** PPO ($+258.31$), TRPO ($+251.26$), and DDQN ($+247.25$) significantly outperform common farmer heuristics such as Reactive Spraying ($+182.50$) and Fixed Calendar Spraying ($+164.20$).

---

## 3. Success Rates & Constraint Violations

### Figure 3: Task Success Rate vs. Chemical Misuse Percentage
![Success and Constraint Rates](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig3_success_and_constraint_rates.png)
* **Description:** Dual-panel graph displaying the percentage of episodes reaching successful harvest ($\text{pest} \le 20\%, \text{health} \ge 70\%$) alongside the frequency of chemical misuse violations.
* **Key Insight:** PPO maximizes harvest success ($96.7\%$) while reducing chemical misuse to just $1.1\%$.

---

## 4. Exploration Schedules & Entropy Evolution

### Figure 4: Exploration Dynamics During Training
![Exploration Dynamics](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig4_exploration_schedule.png)
* **Description:** Shows the decay of policy entropy for PPO/TRPO and the $\epsilon$-greedy schedule for DDQN.
* **Key Insight:** Policy entropy drops from $1.38$ nats (uniform exploration over 4 actions) to a focused $0.28$ nats, proving that the agent develops strong, specialized action preferences.

---

## 5. Statistical Return Distributions

### Figure 5: Multi-Seed Evaluation Boxplots
![Evaluation Boxplots](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig5_evaluation_boxplots.png)
* **Description:** Box-and-whisker plots depicting the median, 25th/75th percentiles, and outlier distribution across 300 test episodes.
* **Key Insight:** RL policies exhibit extremely compact distributions with zero catastrophic failures, unlike baseline heuristics that show wide spreads and negative outliers.

---

## 6. Vision Confusion Matrix & Action Allocations

### Figure 6: CNN Confusion Matrix & Treatment Frequency
![Confusion Matrix and Action Distribution](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig6_confusion_matrix_and_action_dist.png)
* **Description:** Left: 7x7 normalized confusion matrix for the held-out test set ($92.4\%$ overall accuracy). Right: Categorical treatment action distribution selected by the policy across different pest species.
* **Key Insight:** Aphids and mites predominantly trigger `Action 1 (Low Bio-control)`, whereas stem borers and armyworms provoke `Action 2` and `Action 3`.

---

## 7. State-Action-Reward Trajectory Poster

### Figure 7: Complete Sequential Trajectory Poster
![State Action Reward Poster](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/state_action_reward_poster.png)
* **Description:** Comprehensive 25-step chronological breakdown illustrating the co-evolution of pest damage, crop health, weather disturbances, agent action decisions, and step-by-step reward accumulation.
* **Key Insight:** Illustrates the policy's proactive suppression of pests early in the season, enabling natural crop vegetative recovery and securing the $+20.0$ harvest bonus.

---

## 8. Environmental Robustness & Weather Stress

### Figure 8: Policy Robustness Gap Across Weather Extremes
![Robustness Gap](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig_7_8_robustness_gap.png)
* **Description:** Stress-tests the trained policies under extreme temperature ($> 38^\circ\text{C}$) and high humidity ($> 85\%$) weather anomalies that accelerate pest reproduction.
* **Key Insight:** While conventional fixed spraying degrades by $-42\%$ under extreme heat, the adaptive multimodal PPO agent adjusts treatment timing with only a $-6.5\%$ return degradation.
