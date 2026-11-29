# Chapter 3: Reinforcement Learning Algorithms & Policy Formulations

AgriRL frames Integrated Pest Management as an episodic, finite-horizon **Markov Decision Process (MDP)** defined by the tuple $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$. Three distinct algorithm families are implemented and benchmarked: **PPO**, **TRPO**, and **DDQN**.

![PPO Clipped Objective](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig_4_2_ppo_clipped_objective.png)

---

## 1. Multi-Objective Reward Decomposition

The reward function enforces agronomic objectives while penalizing financial cost and chemical overuse:

$$R_t = R_{\text{pest\_suppression}} + R_{\text{crop\_health}} - C_{\text{treatment}} - P_{\text{misuse}} - P_{\text{inaction}} + R_{\text{terminal}}$$

| Component | Mathematical Formulation | Weight | Agronomic Objective |
| :--- | :--- | :---: | :--- |
| **Pest Suppression** | $4.0 \times \max\left(0, \frac{\text{pest}_t - \text{pest}_{t+1}}{100}\right) + 2.5 \times \left(1 - \frac{\text{pest}_{t+1}}{100}\right)$ | $w_1 = 4.0$ | Rewards rapid population reduction and keeping pest pressure below threshold. |
| **Crop Health Maintenance** | $2.5 \times \left(\frac{\text{health}_{t+1}}{100}\right)$ | $w_2 = 2.5$ | Encourages canopy vigor and photosynthetic capacity. |
| **Treatment Cost** | $- [0.0, 1.0, 2.0, 3.0][a_t]$ | $w_3 = 1.0$ | Penalizes chemical and labor expenditure ($C(a)$). |
| **Chemical Misuse Penalty** | $-5.0 \text{ if } a_t \in \{2, 3\} \text{ and } \text{pest}_t < 25\%$ | $w_4 = 5.0$ | Discourages toxic prophylactic spraying on clean fields. |
| **Inaction Penalty** | $-3.0 \text{ if } a_t = 0 \text{ and } \text{pest}_t > 60\%$ | $w_5 = 3.0$ | Penalizes neglect during critical pest outbreaks. |
| **Harvest Terminal Bonus** | $+20.0 \text{ if } \text{pest}_T \le 20\% \text{ and } \text{health}_T \ge 70\%$ | $R_T = 20.0$ | Major economic incentive for achieving successful crop harvest. |

---

## 2. Proximal Policy Optimization (PPO)

PPO is an on-policy stochastic actor-critic algorithm that balances policy optimization with stability through a clipped surrogate objective.

### Clipped Surrogate Loss
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\Big( r_t(\theta) \hat{A}_t, \; \text{clip}\big(r_t(\theta), \, 1 - \epsilon, \, 1 + \epsilon\big) \hat{A}_t \Big) \right]$$
where $r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)}$ is the probability ratio and $\epsilon = 0.2$ is the clipping parameter.

### Generalized Advantage Estimation (GAE)
Advantages $\hat{A}_t$ are estimated using GAE($\gamma, \lambda$) with $\gamma = 0.99$ and $\lambda = 0.95$:
$$\hat{A}_t^{\text{GAE}} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^V, \quad \delta_t^V = R_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$$

### Total Loss Function
$$L^{\text{PPO}}(\theta, \phi) = - L^{\text{CLIP}}(\theta) + c_1 L^{\text{VF}}(\phi) - c_2 \mathcal{H}\big(\pi_\theta(\cdot | s_t)\big)$$
* Value function loss: $L^{\text{VF}}(\phi) = \frac{1}{2} \hat{\mathbb{E}}_t \big[ (V_\phi(s_t) - V_t^{\text{targ}})^2 \big]$ ($c_1 = 0.5$)
* Policy entropy bonus: $\mathcal{H}\big(\pi_\theta(\cdot | s_t)\big) = - \sum_a \pi_\theta(a | s_t) \log \pi_\theta(a | s_t)$ ($c_2 = 0.01$)

---

## 3. Trust Region Policy Optimization (TRPO)

TRPO guarantees monotonic policy improvement by enforcing a hard constraint on the Kullback-Leibler (KL) divergence between consecutive policy updates:

$$\max_\theta \hat{\mathbb{E}}_t \left[ \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)} \hat{A}_t \right] \quad \text{subject to} \quad \hat{\mathbb{E}}_t \big[ D_{\text{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot | s_t) \,\|\, \pi_\theta(\cdot | s_t)\big) \big] \le \delta_{\text{KL}}$$

* **Constraint Bound:** $\delta_{\text{KL}} = 0.01$.
* **Conjugate Gradient Solver:** Instead of storing the full Fisher Information Matrix $\mathbf{F}$, TRPO computes Hessian-vector products $\mathbf{F} x$ using 10 conjugate gradient iterations to compute search direction $x \approx \mathbf{F}^{-1} g$.
* **Backtracking Line Search:** Verifies that the surrogate objective improves and the KL constraint is satisfied before committing step $\theta = \theta_{\text{old}} + \alpha^j \sqrt{\frac{2\delta}{x^T \mathbf{F} x}} x$.

---

## 4. Double Deep Q-Network (DDQN)

DDQN is an off-policy, value-based algorithm designed for discrete action spaces. Standard DQN suffers from severe overestimation bias of Q-values due to the maximization operator $\max_a Q(s', a)$. DDQN mitigates this by decoupling action selection from action evaluation.

### Target Q-Value Formulation
$$Y_t^{\text{DoubleQ}} = R_{t+1} + \gamma Q\Big(S_{t+1}, \; \operatorname{argmax}_a Q(S_{t+1}, a; \, \theta_t); \; \theta_t^-\Big)$$
* The **online network** $\theta_t$ selects the greedy action: $a^* = \operatorname{argmax}_a Q(S_{t+1}, a; \, \theta_t)$.
* The **target network** $\theta_t^-$ evaluates the Q-value of that selected action.

### Loss Function & Experience Replay
$$L^{\text{DDQN}}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \left[ \left( Y_t^{\text{DoubleQ}} - Q(s, a; \, \theta) \right)^2 \right]$$
* **Replay Buffer:** Holds $50,000$ transitions $\langle s, a, r, s', d \rangle$.
* **Target Network Update:** Polyak soft update $\theta^- \leftarrow \tau \theta + (1 - \tau) \theta^-$ with $\tau = 0.005$ every step.
* **Exploration Schedule:** $\epsilon$-greedy decaying from $\epsilon_0 = 1.0$ to $\epsilon_{\text{min}} = 0.05$ over $20,000$ steps.

---

## 5. Comparative Algorithmic Summary

| Parameter / Feature | PPO | TRPO | DDQN |
| :--- | :---: | :---: | :---: |
| **Algorithm Family** | On-Policy Actor-Critic | On-Policy Policy Gradient | Off-Policy Value-Based |
| **Observation Dimension** | 16-D (Multimodal) or 9-D | 9-D (Tabular) | 9-D (Tabular) |
| **Action Output** | Probability Distribution $\pi(a\|s)$ | Probability Distribution $\pi(a\|s)$ | Q-Values $Q(s, a)$ |
| **Optimization Method** | First-Order Adam ($\epsilon$-clipped) | Second-Order Conjugate Gradient | First-Order Adam (Smooth L1 / MSE) |
| **Stability Mechanism** | Clipped surrogate objective | Exact KL divergence constraint | Decoupled target Q-network |
| **Exploration Strategy** | Entropy bonus ($c_2 = 0.01$) | Policy entropy | $\epsilon$-greedy decay ($1.0 \to 0.05$) |
| **Sample Efficiency** | Moderate | Moderate | High (Replay Buffer reuse) |
