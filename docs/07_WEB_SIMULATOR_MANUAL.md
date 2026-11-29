# Chapter 7: Web Application & Interactive Simulator Manual

The **AgriRL Interactive Web Simulator** provides an intuitive, real-time graphical interface for agronomists, researchers, and students to inspect computer vision inference, configure field telemetry, switch between reinforcement learning policies (**PPO**, **TRPO**, **DDQN**), and execute simulated crop seasons with configurable step horizons.

![Web Dashboard Overview](file:///c:/Users/kmvig/Downloads/AgriRL/docs/plots/fig_5_2_web_dashboard.png)

---

## 1. Quick Launch Guide

The simulator backend is implemented in `run_web_simulator.py` and serves the frontend dashboard from `web/`.

### Starting the Server
From the project directory:
```powershell
python -u AgriRL/AgriRL/run_web_simulator.py
```

* **Default URL:** `http://localhost:8501`
* **Dependencies:** PyTorch, Stable-Baselines3, SB3-Contrib, Pillow, NumPy.
* The server automatically loads the trained CNN checkpoint (`pest_cnn.pt`), the multimodal PPO policy, the tabular TRPO policy, and the tabular DDQN policy into memory on startup.

---

## 2. Dashboard Interface Tour

The dashboard is structured into two main operational panels:

### Left Panel: Field Canvas & Controls
1. **🌾 Simulated Field Micro-Ecosystem:** 48-tile dynamic visual field grid (6 rows $\times$ 8 columns) reflecting localized crop foliage health and pest infestation markers with real-time spray animations.
2. **📷 Branch A: Visual Pest Perception (CNN):**
   - File upload selector accepting JPG, PNG, and WebP leaf photographs.
   - **🎲 Sample Image Button:** Randomly selects a test leaf from the held-out dataset.
   - Predicted pest species name and classification confidence percentage.
   - **Derived Initial Pest Severity (%):** Calculated from pest biology and confidence.
   - **✓ Apply to Initial Field State Button:** Immediately updates the active field grid and gauges to match the detected pest severity.
3. **⚙️ Initial Telemetry & Feature Inputs:**
   - Sliders for Initial Pest Severity ($0-100\%$), Crop Health ($0-100\%$), Temperature ($10-50^\circ\text{C}$), Humidity ($20-100\%$), Soil Moisture ($10-100\%$), NDVI ($0.10-1.00$), and Growth Stage ($1-4$).
   - **Simulation Steps Slider (5 to 100 days):** Configures total episode duration.
   - **✓ Apply Telemetry Button:** Locks custom environmental conditions into the active ecosystem.
4. **Quick Presets & Playback Bar:**
   - Presets: Very Low ($8\%$), Low ($22\%$), Moderate ($45\%$), Severe ($68\%$), Outbreak ($88\%$).
   - Controls: **▶ Run Season**, **⏭ Step Day**, **⏮ Reset**.
   - **Speed Slider:** Adjusts animation speed from $0.1\text{s}$ to $1.5\text{s}$ per day.
   - **Total Steps Input:** Numeric input box to quickly set any custom horizon (5 to 200 days).

### Right Panel: Agent Decision Brain & Real-Time Telemetry
1. **Algorithm Selector (Navbar Header):**
   - Clickable buttons for **PPO**, **TRPO**, and **DDQN**.
   - Displays active policy architecture badges and updates decision mechanics.
2. **Field State Gauges:** Real-time percentage bars for Pest Severity, Crop Health, Weather conditions, and Cumulative Economic Return.
3. **Exploration vs. Exploitation Slider:**
   - Adjusts stochastic exploration rate from $0\%$ (pure exploitation) to $100\%$ (random exploration) with live policy entropy readouts.
4. **Action Distribution & Q-Values Card:**
   - For **PPO / TRPO**: Shows categorical policy probabilities $\pi(a|s)$ for all 4 discrete treatments.
   - For **DDQN**: Displays computed **Q-values ($Q(s, a)$)** alongside softmax probabilities.
5. **Real-Time Dynamic Canvas Chart:** Real-time dual-line trajectory tracking pest damage (red), crop health (green), and color-coded treatment markers, dynamically scaled to the chosen step horizon.
6. **Sequential Decision Log:** Chronological stream recording day number, active policy, decision mode (Exploration vs Exploitation), action taken, step reward, and remaining pest percentage.

---

## 3. End-to-End Workflow Walkthrough

```
Step 1: Upload or Sample Leaf Image
        |
        v
Step 2: Inspect CNN Classification (e.g., "ARMYWORM", 96.5% Conf)
        and Derived Initial Pest Severity (e.g., 62.0%)
        |
        v
Step 3: Click "Apply to Initial Field State"
        (Gauges and 48-tile field grid immediately reflect 62.0% damage)
        |
        v
Step 4: Adjust Total Steps (e.g., set to 50 Days) & Telemetry Sliders
        |
        v
Step 5: Select RL Policy: PPO, TRPO, or DDQN
        |
        v
Step 6: Click "▶ Run Season" (or "⏭ Step Day" to step chronologically)
        |
        v
Step 7: Monitor Spray Animations, Probabilities / Q-Values, and Trajectory
        |
        v
Step 8: Harvest Complete Summary on Final Step!
```

---

## 4. REST API Endpoint Reference

The simulator server exposes a lightweight JSON API for programmatic integration:

| Method | Endpoint | Description | Sample Request / Response |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/models_info` | Returns metadata on all 3 loaded RL policies. | `{"available_models": ["ppo", "trpo", "ddqn"]}` |
| `GET` | `/api/sample_leaf` | Samples an image from `Pest Detection/test/`, runs CNN inference, and calculates initial pest severity. | `{"predicted_class": "stem_borer", "confidence": 0.997, "initial_pest_severity": 69.9}` |
| `POST` | `/api/predict_image` | Accepts a base64-encoded leaf image and returns predicted class, confidence, probabilities, and initial severity. | **Payload:** `{"image_base64": "..."}` |
| `POST` | `/api/step` | Steps the environment using the selected algorithm (`"model": "ppo"\|"trpo"\|"ddqn"`) and environmental state. | **Payload:** `{"pest": 45, "health": 65, "model": "ddqn"}`<br>**Returns:** `{"action": 2, "probs": [...], "q_values": [...], "reward": 3.42}` |
| `POST` | `/api/reset` | Resets the simulation micro-ecosystem with user-specified field parameters. | **Payload:** `{"pest": 45, "health": 65, "temp": 30}` |
