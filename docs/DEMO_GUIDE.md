# AgriRL Multimodal Precision Agriculture: Demo & Quickstart Guide

This guide walks you through running the complete vision-integrated reinforcement learning application.

---

## 1. Quickstart: Interactive Web Application

Launch the full interactive dashboard using Streamlit:

```bash
streamlit run app.py
```

The application opens at `http://localhost:8501` featuring 5 interactive tabs:
1. **📸 Vision Classifier & Grad-CAM**: Upload agricultural leaf/insect images or test synthetic inputs to view top-3 confidence scores and visual activation heatmaps.
2. **🚜 Interactive Farm Simulation**: Modify initial pest damage, crop health, soil moisture, and weather sliders; request recommendations from PPO, TRPO, or DDQN; and step the farm forward.
3. **📊 Step & Reward Explainability**: Inspect transparent reward breakdowns ($B_{\text{pest}}, B_{\text{health}}, C_{\text{treat}}, P_{\text{excess}}, P_{\text{untreated}}$) and export episode logs to CSV.
4. **⚖️ Algorithm Benchmark Comparison**: Run matched-seed head-to-head simulations of PPO vs TRPO vs DDQN under identical environmental conditions.
5. **ℹ️ System Architecture & Audit**: View model specifications, checkpoint dimensions, and verification logs.

---

## 2. Headless Backend API (FastAPI)

Launch the RESTful API server:

```bash
python -m uvicorn src.agrirl_api:app --host 0.0.0.0 --port 8000
```

### Key Endpoints:
* `GET /api/health`: System health and model availability.
* `POST /api/vision/classify`: Image classification with Grad-CAM base64 heatmap.
* `POST /api/simulation/reset`: Reset plot state with custom agronomic sliders.
* `POST /api/actions/recommend`: Recommend treatment action from PPO/TRPO/DDQN in 9-D Tabular or 111-D Vision mode.
* `POST /api/simulation/step`: Step simulation with chosen action and return reward decomposition.
* `POST /api/comparison/run`: Head-to-head algorithm evaluation under matched seeds.

---

## 3. Running Automated Tests

Run the automated test suite verifying CV preprocessing, 9-D & 111-D policy inferences, and simulation dynamics:

```bash
python -m pytest tests/test_multimodal_app.py -v
```
