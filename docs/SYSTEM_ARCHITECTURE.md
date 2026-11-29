# System Architecture: AgriRL Multimodal Precision Agriculture

## 1. High-Level Architecture Overview

The AgriRL system integrates **Computer Vision (CV)** with **Deep Reinforcement Learning (DRL)** and an **Explainable Agricultural Environment Simulation Engine** for closed-loop pest management.

```mermaid
graph TD
    A[Agricultural Image Upload] -->|RGB 224x224| B[Pest CNN: EfficientNet-B0]
    B -->|Softmax 102 Probs| C[Multimodal State Concatenator]
    D[Field Sensors & Agronomic State] -->|9-D Normalized Tabular| C
    
    C -->|111-D Observation| E[Multimodal RL Policy: PPO / TRPO / DDQN]
    D -->|9-D Observation| F[Tabular RL Policy: PPO / TRPO / DDQN]
    
    E -->|Action 0-3| G[Explainable Farm Simulation Engine]
    F -->|Action 0-3| G
    
    G -->|Transition Dynamics| H[Next Agricultural State & NDVI]
    G -->|Transparent Decomposition| I[Step Reward Breakdown]
    B -->|Gradient Hooks| J[Grad-CAM Saliency Visualizer]
    
    H --> K[Interactive Dashboard & Streamlit / FastAPI UI]
    I --> K
    J --> K
```

---

## 2. Component Specifications

### 2.1 Computer Vision Model (`models/pest_cnn.pt`)
* **Architecture:** `torchvision.models.efficientnet_b0` with linear classification head (`in_features=1280`, `out_features=102`).
* **Input:** RGB image resized to $256 \times 256$, center-cropped to $224 \times 224$, normalized with standard ImageNet statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
* **Output:** $(1, 102)$ softmax probability distribution representing pest species across the IP102 taxonomy.
* **Explainability:** Grad-CAM hooks attached to the final convolutional feature block (`features[-1]`) computing activation gradients with respect to the top predicted class.

### 2.2 Observation Spaces & Dimensional Isolation
* **Tabular Space ($S_{\text{tab}} \in [0, 1]^9$):**
  1. `crop_growth_stage` (0.0 to 1.0)
  2. `pest_damage` (0.0 to 1.0)
  3. `pest_pressure` (0.0 to 1.0)
  4. `crop_health` (0.0 to 1.0)
  5. `crop_stress` (0.0 to 1.0)
  6. `soil_moisture` (0.0 to 1.0)
  7. `temperature` (0.0 to 1.0)
  8. `humidity` (0.0 to 1.0)
  9. `ndvi` (0.0 to 1.0)
* **Multimodal Vision Space ($S_{\text{multi}} \in [0, 1]^{111}$):**
  $$S_{\text{multi}} = \left[ S_{\text{tab}}^{(1..9)}, \; P(\text{Pest}_0), P(\text{Pest}_1), \dots, P(\text{Pest}_{101}) \right]$$
* **Integrity Guarantee:** Tabular checkpoints accept only 9-D inputs. Multimodal checkpoints accept only 111-D inputs. Any cross-dimensional feeding is blocked by strict shape validation.

### 2.3 Reinforcement Learning Policies
1. **PPO (Proximal Policy Optimization):**
   * Actor-critic MLP `[256, 128]`, clipped surrogate loss ($\epsilon = 0.20$), GAE $\lambda = 0.95$, $\gamma = 0.99$.
2. **TRPO (Trust Region Policy Optimization):**
   * Actor-critic MLP `[256, 128]`, conjugate gradient updates with hard KL-divergence constraint ($\delta_{\text{target}} = 0.01$).
3. **DDQN (Double Deep Q-Network):**
   * Deep Q-network MLP `[256, 128]`, experience replay buffer ($20,000$ transitions), target network sync every 500 steps, $\epsilon$-greedy decay schedule.

### 2.4 Simulation Engine Dynamics & Efficacy
* **Treatment Actions:**
  * `0`: No Action (Cost: 0.0, Base Efficacy: 0.0)
  * `1`: Targeted Biological Control (Cost: 1.0, Base Efficacy: 0.35)
  * `2`: Moderate Chemical Treatment (Cost: 2.5, Base Efficacy: 0.65)
  * `3`: Intensive Chemical Treatment (Cost: 5.0, Base Efficacy: 0.90)
* **Weather & Resurgence Modifiers:** High humidity ($>0.7$) and high heat ($>0.8$) reduce residual chemical persistence.
* **Phytotoxicity:** Excessive intensive chemical treatment when pest damage is already low ($<0.20$) causes crop health penalties.
