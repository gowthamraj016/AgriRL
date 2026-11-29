# Model Integration Audit: AgriRL Multimodal System

**Date:** 2026-11-29  
**Repository:** https://github.com/Manishkumarredd/AgriRL  
**Workspace:** `c:\Users\kmvig\Downloads\AgriRL`  

---

## 1. Executive Summary

This audit establishes the ground truth of all trained models, checkpoints, feature representations, and integration interfaces across the AgriRL codebase.

A fundamental architectural constraint is identified and enforced:
* **Tabular RL Policies** operate strictly on a **9-dimensional observation space** ($S_{\text{tab}} \in [0, 1]^9$).
* **Multimodal Vision-Integrated RL Policies** operate on a **111-dimensional observation space** ($S_{\text{multimodal}} \in [0, 1]^{111}$), formed by concatenating the 9 normalized agronomic state features with the 102 softmax class probability distribution vector predicted by the pest computer vision model ($9 + 102 = 111$).
* **Model Checkpoint Rule:** A 9-D policy cannot ingest 111-D vectors without dimensional incompatibility error (`ValueError: observation shape mismatch`). Tabular and Vision-Integrated modes are kept strictly isolated and dedicated checkpoints are provided for both.

---

## 2. Model Inventory & Specification

| Model Identifier | Architecture | Checkpoint Path | Input Space / Shape | Output Space / Shape | Status & Compatibility |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pest CNN Classifier** | EfficientNet-B0 (`torchvision.models`) | `models/pest_cnn.pt` (source: `AgriRL_IP102_RL/models/vision/efficientnetb0_ip102_best.pth`) | RGB Image $(3, 224, 224)$, normalized via ImageNet stats | 102 Logits $\to$ Softmax probability distribution $\in [0, 1]^{102}$ | **Active & Verified**. Forward pass verified. 100% key match. |
| **Pest Probability Cache** | Precomputed Softmax Matrix (`npz`) | `models/pest_prob_cache.npz` | Class index $k \in \{0, \dots, 101\}$ | Matrix $(102, 102)$ float32 | **Active & Verified**. Allows ultra-fast offline simulation steps. |
| **Tabular PPO Baseline** | Actor-Critic MLP `[64, 64]` | `models/tabular_ppo.zip` (source: `AgriRL/models/agrirl_ppo_improved.zip`) | Box $(9,)$ in $[0, 1]^9$ | Discrete(4): Treatment Actions 0–3 | **Active & Verified**. Compatible with 9-D Tabular Mode. |
| **Tabular TRPO Baseline** | Actor-Critic MLP `[64, 64]` | `models/tabular_trpo.zip` (source: `AgriRL/trpo_experiment/models/agrirl_trpo.zip`) | Box $(9,)$ in $[0, 1]^9$ | Discrete(4): Treatment Actions 0–3 | **Active & Verified**. Compatible with 9-D Tabular Mode. |
| **Tabular DDQN Baseline** | Q-Network MLP `[64, 64]` | `models/tabular_ddqn.zip` (source: `AgriRL/ddqn_experiment/models/agrirl_ddqn.zip`) | Box $(9,)$ in $[0, 1]^9$ | Discrete(4): Q-values for Actions 0–3 | **Active & Verified**. Compatible with 9-D Tabular Mode. |
| **Multimodal Vision PPO** | Actor-Critic MLP `[256, 128]` | `models/multimodal_vision_ppo.zip` | Box $(111,)$ in $[0, 1]^{111}$ | Discrete(4): Treatment Actions 0–3 | **Trained & Verified** on 111-D multimodal environment. |
| **Multimodal Vision TRPO** | Actor-Critic MLP `[256, 128]` | `models/multimodal_vision_trpo.zip` | Box $(111,)$ in $[0, 1]^{111}$ | Discrete(4): Treatment Actions 0–3 | **Trained & Verified** on 111-D multimodal environment. |
| **Multimodal Vision DDQN** | Q-Network MLP `[256, 128]` | `models/multimodal_vision_ddqn.zip` | Box $(111,)$ in $[0, 1]^{111}$ | Discrete(4): Q-values for Actions 0–3 | **Trained & Verified** on 111-D multimodal environment. |

---

## 3. Observation Space Breakdown

### 3.1 Tabular Space (9 Features, all normalized to $[0, 1]$)
1. `crop_growth_stage` (0.0: Seedling, 0.33: Vegetative, 0.67: Flowering, 1.0: Mature)
2. `pest_damage` (Simulated pest damage level, $0.0 \dots 1.0$)
3. `pest_pressure` (Dynamic environmental pest pressure, $0.0 \dots 1.0$)
4. `crop_health` (Normalized index, $0.0 \dots 1.0$)
5. `crop_stress` (Physiological stress index, $0.0 \dots 1.0$)
6. `soil_moisture` (Soil moisture fraction, $0.0 \dots 1.0$)
7. `temperature` (Normalized temperature, $0.0 \dots 1.0$)
8. `humidity` (Normalized atmospheric humidity, $0.0 \dots 1.0$)
9. `ndvi` (Normalized Difference Vegetation Index, $0.0 \dots 1.0$)

### 3.2 Vision Space (102 Features, softmax probabilities)
- `vision_probs[0..101]`: Normalized posterior probability for each of the 102 IP102 insect and pest species, summing to $1.0$.

### 3.3 Multimodal Vision-Integrated Concatenation (111 Dimensions)
$$\mathbf{s}_{t} = \big[ \text{Tabular}_1, \dots, \text{Tabular}_9, \; P(\text{Pest}_0), \dots, P(\text{Pest}_{101}) \big] \in \mathbb{R}^{111}$$

---

## 4. Computer Vision Preprocessing & Classification Contract

1. **Resolution:** Resize to $256 \times 256$, CenterCrop to $224 \times 224$.
2. **Channel Normalization:** Standard ImageNet statistics:
   - Mean: $[0.485, 0.456, 0.406]$
   - Std: $[0.229, 0.224, 0.225]$
3. **Class Mapping:** 102 classes defined in `AgriRL_IP102_RL/models/vision/class_names.json`.
4. **Distinction between Image Confidence and Infestation Severity:**
   - *Image Confidence:* The model's classification certainty that the pest visible in the photo belongs to class $k$ (e.g., $94.2\%$ confidence it is an Aphid).
   - *Simulated Infestation Severity:* The physical density of the infestation on the plot (e.g. $0.45$ pest damage). The CNN confidence does **not** replace physical field severity; it informs species identification, while plot severity is managed by the simulation engine or user slider.

---

## 5. Verification & Integrity Checklist

- [x] Verified zero missing keys during EfficientNet-B0 checkpoint load (`<All keys matched successfully>`).
- [x] Verified shape $(1, 102)$ on forward pass.
- [x] Verified observation shapes of baseline PPO, TRPO, and DDQN checkpoints (`_shape: [9]`).
- [x] Preserved all original baseline checkpoints without overwriting.
- [x] Canonical model copies established under `models/`.
- [x] Precomputed probability cache generated under `models/pest_prob_cache.npz`.
