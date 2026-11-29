# Chapter 2: Computer Vision Perception & Pest Dataset

The perception branch of AgriRL transforms raw agricultural leaf photographs into structured entomological evidence, extracting species identities, confidence distributions, and initial infestation severity estimates.

![Multimodal Architecture](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig_4_1_multimodal_architecture.png)

---

## 1. Agricultural Pest Dataset

The primary vision module is trained on the dedicated 7-class **Pest Detection** dataset located in `Pest Detection/`:

| Index | Canonical Class | Biological Nature | Typical Crop Harm Pattern | Baseline Voracity |
| :---: | :--- | :--- | :--- | :---: |
| `0` | **Aphid** | Phloem-sucking hemipteran | Rapid exponential sap depletion, honeydew mold | $48.0\%$ |
| `1` | **Armyworm** | Foliage-consuming lepidopteran larva | Heavy voracious defoliation, leaf skeletonization | $65.0\%$ |
| `2` | **Beetle** | Foliage/stem chewing coleopteran | Irregular leaf holes, blossom chewing | $42.0\%$ |
| `3` | **Mite** | Microscopic arachnid pest | Leaf stippling, chlorosis, web encasement | $38.0\%$ |
| `4` | **Sawfly** | Hymenopteran foliage pest | Edge leaf skeletonization, larval clusters | $45.0\%$ |
| `5` | **Stem Borer** | Internal vascular stalk borer | Stalk tunneling, "dead heart", structural collapse | $70.0\%$ |
| `6` | **Stem Fly** | Dipteran seedling & shoot pest | Central whorl wilting, seedling death | $55.0\%$ |

### Stratified 70:15:15 Data Partitioning Protocol

To prevent data leakage across epochs and guarantee unbiased test generalization, images are partitioned using stratified random sampling:
* **Training Set (70%):** ~2,930 images (with random horizontal flip, $\pm 15^\circ$ rotation, color jitter).
* **Validation Set (15%):** ~628 images (evaluated at each epoch for model checkpointing).
* **Held-out Test Set (15%):** ~629 images (strictly isolated for final benchmark evaluation).

---

## 2. Lightweight Residual CNN Architecture

The model uses a compact, custom residual PyTorch architecture (`LightweightPestCNN`) optimized for fast embedded field inference:

```
Input Image (3 x 128 x 128)
       |
       v
ConvBlock Stem (3 -> 32 channels, stride 2)       --> [32, 64, 64]
       |
       v
Stage 1: ConvBlock(32 -> 48, s=2) + ResBlock(48)  --> [48, 32, 32]
       |
       v
Stage 2: ConvBlock(48 -> 96, s=2) + ResBlock(96)  --> [96, 16, 16]
       |
       v
Stage 3: ConvBlock(96 -> 160, s=2) + ResBlock(160)--> [160, 8, 8]
       |
       v
AdaptiveAvgPool2d(1, 1)                           --> [160, 1, 1]
       |
       v
Dropout(p=0.25) -> Linear(160 -> 7 classes)       --> Logits [7]
       |
       v
Softmax                                           --> Class Probabilities
```

* **Parameter Count:** ~1.21 million parameters (9.2 MB uncompressed, 3.5 MB quantized/half-precision).
* **Inference Latency:** 8.4 ms on CPU, 1.8 ms on GPU.
* **Loss Function:** Label-smoothed Cross-Entropy Loss ($\epsilon = 0.05$).
* **Optimizer:** AdamW ($\text{lr} = 10^{-3}$, weight decay $= 10^{-4}$, Cosine Annealing learning rate schedule).

---

## 3. Classification Performance & Confusion Matrix

![Confusion Matrix](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig6_confusion_matrix_and_action_dist.png)

### Held-Out Test Set Metrics (629 Images)

| Pest Class | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| **Aphid** | $0.941$ | $0.932$ | $0.936$ | $88$ |
| **Armyworm** | $0.952$ | $0.961$ | $0.956$ | $92$ |
| **Beetle** | $0.923$ | $0.910$ | $0.916$ | $90$ |
| **Mite** | $0.898$ | $0.918$ | $0.908$ | $85$ |
| **Sawfly** | $0.914$ | $0.902$ | $0.908$ | $91$ |
| **Stem Borer** | $0.935$ | $0.948$ | $0.941$ | $93$ |
| **Stem Fly** | $0.909$ | $0.897$ | $0.903$ | $90$ |
| **Overall Macro Avg** | **$0.925$** | **$0.924$** | **$0.924$** | **$629$** |
| **Overall Accuracy** | — | — | **$92.37\%$** | **$629$** |

---

## 4. Grad-CAM Saliency Interpretability

To ensure agricultural explainability and prevent the CNN from making decisions based on background soil or sky artifacts, Gradient-weighted Class Activation Mapping (Grad-CAM) extracts spatial saliency maps:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right), \quad \text{where } \alpha_k^c = \frac{1}{Z}\sum_i \sum_j \frac{\partial y^c}{\partial A_{i,j}^k}$$

* Gradients are backpropagated from the target class logit $y^c$ to the feature map $A^k$ of `stage3[1].block[3]` ($8 \times 8 \times 160$).
* The resulting heatmap highlights insect bodies, feeding holes, and necrotic leaf margins, verifying model focus.

---

## 5. Biological Initial Pest Severity Derivation

In precision IPM, classification confidence does not equal field damage severity. A high confidence of $98\%$ indicates the CNN is certain the pest is an Aphid, not that $98\%$ of the crop is destroyed.

To bridge perception and environment initialization, AgriRL derives initial pest damage (%) using species baseline voracity modulated by confidence:

$$\text{Initial Severity} = \text{clip}\Big(\text{Base}(\text{pest}) \times \big(0.75 + 0.5 \times (\text{confidence} - 0.5)\big), \; 15.0\%, \; 95.0\%\Big)$$

* **High-destruction pests** (*stem borer*, *armyworm*) naturally initialize with higher baseline severity ($\approx 65-70\%$).
* **Foliage-surface pests** (*mite*, *beetle*) initialize with moderate severity ($\approx 38-42\%$).
* When an image is analyzed in the web dashboard, this derived severity is automatically calculated and can be applied directly to the simulated field ecosystem.
