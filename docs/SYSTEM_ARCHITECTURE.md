# System Architecture: AgriRL Multimodal Precision Agriculture

The **AgriRL** framework establishes an intelligent, closed-loop precision agriculture system for Integrated Pest Management (IPM). It bridges computer vision perception with sequential decision-making under uncertainty, balancing crop health preservation against pesticide costs and chemical drag.

![System Architecture](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig_5_1_system_architecture.png)

---

## 1. Dual-Branch Perception-Decision Architecture

The architecture decouples the problem into two complementary branches:

1. **Branch A (Visual Perception - CNN):**
   - Operates on RGB leaf photographs from the field ($3 \times 128 \times 128$).
   - Evaluates pest morphology using a lightweight residual convolutional network (`LightweightPestCNN`, ~1.2M parameters).
   - Outputs a 7-dimensional softmax probability distribution across pest species ($\vec{p}_{\text{pest}}$) and derives an initial field infestation severity estimate.
2. **Branch B (Agro-Climatic Telemetry & RL Decision):**
   - Tracks 9 continuous physical parameters representing micro-climatic and soil conditions.
   - Combines with the vision vector to form an observation vector for the RL policy.
   - Outputs one of four treatment actions to control pest spread while minimizing economic expenditure and environmental phytotoxicity.

---

## 2. State & Observation Space Definitions

The environment supports two observation modes configured via `AgGymWrapperEnv(mode="multimodal" | "tabular")`:

### A. 9-Dimensional Tabular State Vector ($s_{\text{tabular}} \in [0, 1]^9$)

| Index | Feature Name | Raw Range | Normalization Formula | Description |
| :---: | :--- | :---: | :---: | :--- |
| `0` | **Pest Damage** | $0 \dots 100\%$ | $\text{pest} / 100.0$ | Current percentage of leaf/canopy area damaged by pests. |
| `1` | **Crop Health** | $0 \dots 100\%$ | $\text{health} / 100.0$ | Overall plant vigor and photosynthetic capacity. |
| `2` | **Crop Stress** | $0 \dots 100\%$ | $\text{stress} / 100.0$ | Biotic and abiotic stress index ($100 - \text{health}$). |
| `3` | **Temperature** | $10 \dots 50^\circ\text{C}$ | $\text{temp} / 50.0$ | Ambient air temperature influencing pest metabolism. |
| `4` | **Humidity** | $20 \dots 100\%$ | $\text{hum} / 100.0$ | Relative air humidity affecting fungal/pest multiplication. |
| `5` | **Soil Moisture** | $10 \dots 100\%$ | $\text{soil} / 100.0$ | Volumetric root-zone moisture content. |
| `6` | **NDVI** | $0.0 \dots 1.0$ | $\text{clip}(\text{ndvi}, 0, 1)$ | Normalized Difference Vegetation Index (greenness). |
| `7` | **Growth Stage** | $1 \dots 4$ | $(\text{stage} - 1.0) / 3.0$ | Phenological stage: 1=Seedling, 2=Vegetative, 3=Flowering, 4=Maturity. |
| `8` | **Pest Hotspots** | $0 \text{ or } 1$ | $1.0 \text{ if pest} > 50\%$ | Binary spatial cluster indicator of acute localized infestation. |

### B. 16-Dimensional Multimodal State Vector ($s_{\text{multimodal}} \in [0, 1]^{16}$)

Formed by concatenating the 9 tabular agro-climatic features with the 7-class pest classification probability distribution:
$$s_{\text{multimodal}} = \big[ s_{\text{tabular}}[0 \dots 8], \; p_{\text{aphid}}, \; p_{\text{armyworm}}, \; p_{\text{beetle}}, \; p_{\text{mite}}, \; p_{\text{sawfly}}, \; p_{\text{stem\_borer}}, \; p_{\text{stem\_fly}} \big]$$

---

## 3. Action Space Definition

The agent selects from $A \in \{0, 1, 2, 3\}$ discrete treatment intensities:

| Action | Name | Financial Cost | Target Mechanism | Phytotoxicity Risk |
| :---: | :--- | :---: | :--- | :---: |
| `0` | **No Treatment** | \$0 | None; natural predators and crop defense only. | $0.00$ |
| `1` | **Low Treatment** | \$1 | Bio-control (parasitoids, entomopathogens, neem/spot spray). | $0.02$ |
| `2` | **Medium Treatment** | \$2 | Targeted chemical (translaminar / Bt formulations). | $0.08$ |
| `3` | **High Treatment** | \$3 | Broad-spectrum knockdown synthetic chemical. | $0.18$ |

### Agronomic Pest Efficacy Matrix

Efficacy represents the proportion of active pest population suppressed by a treatment action:

$$\mathbf{E} = \begin{pmatrix}
0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 \\
0.78 & 0.32 & 0.35 & 0.75 & 0.35 & 0.15 & 0.18 \\
0.72 & 0.82 & 0.75 & 0.68 & 0.80 & 0.65 & 0.68 \\
0.92 & 0.94 & 0.90 & 0.88 & 0.92 & 0.86 & 0.88
\end{pmatrix}$$

Columns correspond to: `[aphid, armyworm, beetle, mite, sawfly, stem_borer, stem_fly]`.

---

## 4. Environmental State Transition Dynamics

The micro-ecosystem updates at each discrete timestep $t \to t+1$ according to realistic agronomic differential rules:

### A. Pest Population Dynamics
$$\text{pest}_{t+1} = \text{clip}\Big(\text{pest}_t \cdot (1 - \text{eff}_t) + \Delta_{\text{reproduction}} \cdot (1 - 0.7 \cdot \text{eff}_t), \; 0.0, \; 100.0\Big)$$
where reproductive pressure $\Delta_{\text{reproduction}}$ accelerates in warm, humid conditions:
$$\Delta_{\text{reproduction}} = 6.5 \times \left(1.0 + 0.35 \times \frac{\text{temp}_t - 25.0}{15.0} + 0.25 \times \frac{\text{hum}_t - 60.0}{40.0}\right)$$

### B. Crop Health Dynamics
$$\text{health}_{t+1} = \text{clip}\Big(\text{health}_t + \Delta_{\text{recovery}} - \Delta_{\text{injury}} - \text{drag}_{\text{chemical}}, \; 0.0, \; 100.0\Big)$$
* **Vegetative Recovery:** $\Delta_{\text{recovery}} = 2.5 \times \max\left(0, 1 - \frac{\text{pest}_{t+1}}{100}\right) \times \left(\frac{\text{soil}_t}{60.0}\right)$
* **Biotic Injury:** $\Delta_{\text{injury}} = 6.5 \times \left(\frac{\text{pest}_{t+1}}{100}\right)$
* **Chemical Phytotoxicity (Drag):** $\text{drag}_{\text{chemical}} = [0.0, 0.2, 0.8, 1.8][a_t]$

### C. Weather & Soil Progression
* **Temperature:** $\text{temp}_{t+1} = \text{temp}_t + \mathcal{N}(0, 1.2)^\circ\text{C}$
* **Humidity:** $\text{hum}_{t+1} = \text{hum}_t + \mathcal{N}(0, 2.0)\%$
* **Soil Moisture:** $\text{soil}_{t+1} = \text{soil}_t - 1.2 + 0.1 \times \text{rainfall}_t$

---

## 5. Episode Horizons & Termination Criteria

* **Horizon:** Configurable from 5 to 200 sequential days (default: 25 days representing an active crop phenological cycle).
* **Early Termination Conditions:**
  1. Catastrophic crop collapse: $\text{health}_t \le 10.0\%$
  2. Complete pest defoliation outbreak: $\text{pest}_t \ge 95.0\%$
* **Task Success Criteria:** $\text{pest}_{T} \le 20.0\%$ AND $\text{health}_{T} \ge 70.0\%$ at harvest day $T$.
