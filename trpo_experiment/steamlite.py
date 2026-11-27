import streamlit as st
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Required for server-side rendering in Streamlit
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.patches import Circle, Ellipse, Rectangle
import tempfile
import os
from pathlib import Path
import sys

from sb3_contrib import TRPO

# ---------------------------------------------------------------------------
# 1. Path Setup
# ---------------------------------------------------------------------------
EXPERIMENT_DIR = Path(__file__).resolve().parent
ROOT = EXPERIMENT_DIR.parent
sys.path.insert(0, str(ROOT))

from agrirl_env import AgGymEnv

# ---------------------------------------------------------------------------
# 2. Constants & Helpers
# ---------------------------------------------------------------------------
ACTION_COLORS = ["#557b56", "#3f8290", "#bd8844", "#ad5442"]

@st.cache_resource
def load_model(model_path):
    if not Path(model_path).exists():
        st.error(f"Model not found at {model_path}.")
        return None
    return TRPO.load(str(model_path), device="cpu")

def _reset_with_overrides(env, seed, initial_state):
    observation, info = env.reset(seed=seed)
    if not initial_state:
        return observation, info
    state = env.state.copy()
    state.update(initial_state)
    return env.reset(seed=seed, options={"initial_state": state})

# ---------------------------------------------------------------------------
# 3. Matplotlib Scene & Rendering Functions
# ---------------------------------------------------------------------------
def _create_field_scene(axis, seed: int):
    rng = np.random.default_rng(seed)
    soil_colors = LinearSegmentedColormap.from_list("field_soil", ["#4e4636", "#756349", "#98805d", "#b09a70"])
    soil_texture = 0.54 + rng.normal(0.0, 0.08, (120, 220))
    soil_texture += np.sin(np.linspace(0, 9 * np.pi, 120))[:, None] * 0.035
    axis.imshow(np.clip(soil_texture, 0.0, 1.0), extent=(0, 100, 0, 64), origin="lower", cmap=soil_colors, interpolation="bilinear", zorder=0)
    axis.add_patch(Rectangle((1, 1), 98, 62, fill=False, edgecolor="#d2c3a0", linewidth=2, zorder=8))
    
    for row in range(6):
        row_y = 7.5 + row * 9.5
        axis.plot([3, 97], [row_y - 3.0, row_y - 3.0], color="#594a37", linewidth=1.6, alpha=0.65, zorder=1)
        axis.plot([3, 97], [row_y + 3.0, row_y + 3.0], color="#b29a6b", linewidth=1.0, alpha=0.6, zorder=1)

    plants, centers = [], []
    for row in range(6):
        row_y = 7.5 + row * 9.5
        for column in range(10):
            center_x = 7.0 + column * 9.5 + rng.uniform(-0.8, 0.8)
            center_y = row_y + rng.uniform(-0.55, 0.55)
            centers.append((center_x, center_y))
            leaves, veins = [], []
            for angle in (-90, -18, 54, 126, 198):
                radians = np.deg2rad(angle)
                leaf_center = (center_x + np.cos(radians) * 1.15, center_y + np.sin(radians) * 1.15)
                leaf = Ellipse(leaf_center, width=5.3, height=1.7, angle=angle, facecolor="#397b42", edgecolor="#244f32", linewidth=0.55, zorder=3)
                axis.add_patch(leaf)
                vein = axis.plot([center_x, leaf_center[0]], [center_y, leaf_center[1]], color="#a7ba79", linewidth=0.55, alpha=0.8, zorder=4)[0]
                leaves.append(leaf)
                veins.append(vein)
            axis.add_patch(Circle((center_x, center_y), radius=0.75, facecolor="#386c39", edgecolor="none", zorder=5))
            plants.append({"center": (center_x, center_y), "leaves": leaves, "veins": veins, "variation": rng.uniform(0.88, 1.08)})

    centers = np.asarray(centers)
    hotspot_centers = centers[[8, 17, 29, 43, 56]]
    hotspot_rings = [Circle(center, radius=9.0, fill=False, edgecolor="#d97b2b", linewidth=1.6, linestyle="--", alpha=0.0, zorder=6) for center in hotspot_centers]
    for ring in hotspot_rings:
        axis.add_patch(ring)

    bug_sources = centers[rng.integers(0, len(centers), size=150)]
    bug_positions = bug_sources + rng.normal(0.0, 1.2, size=(150, 2))
    spray_sources = centers[rng.integers(0, len(centers), size=120)]
    spray_positions = spray_sources + rng.normal(0.0, 2.5, size=(120, 2))
    bugs = axis.scatter([], [], s=11, c="#25271d", alpha=0.82, zorder=7)
    spray = axis.scatter([], [], s=20, c="#e4f4f1", alpha=0.0, edgecolors="none", zorder=8)

    axis.set_xlim(0, 100)
    axis.set_ylim(0, 64)
    axis.set_aspect("auto")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("CROP ROWS  /  OVERHEAD VIEW", loc="left", fontsize=11, fontweight="bold", color="#344236", pad=10)

    return {"axis": axis, "plants": plants, "centers": centers, "bugs": bugs, "bug_positions": bug_positions, "spray": spray, "spray_positions": spray_positions, "hotspot_rings": hotspot_rings}

def _render_field_state(scene, pest_damage_norm, crop_health_norm, action, pest_hotspots):
    healthy_green = np.array([0.24, 0.45, 0.22])
    stressed_ochre = np.array([0.68, 0.55, 0.24])
    dry_brown = np.array([0.50, 0.35, 0.21])

    crop_stress = 1.0 - np.clip(crop_health_norm, 0.0, 1.0)
    global_pressure = np.clip(pest_damage_norm, 0.0, 1.0)
    centers = scene["centers"]
    hotspot_centers = centers[[8, 17, 29, 43, 56]]
    distances = np.linalg.norm(centers[:, None, :] - hotspot_centers[None, :, :], axis=2)
    cluster_pressure = np.exp(-np.square(distances / 12.0)).max(axis=1)

    for index, plant in enumerate(scene["plants"]):
        local_pressure = np.clip(global_pressure * (0.52 + 0.48 * cluster_pressure[index]), 0.0, 1.0)
        damage = np.clip(local_pressure * 0.7 + crop_stress * 0.3, 0.0, 1.0)
        color = healthy_green * (1.0 - damage) + stressed_ochre * damage
        color = np.clip(color * plant["variation"], 0.0, 1.0)
        if local_pressure > 0.72:
            blend = (local_pressure - 0.72) * 0.38
            color = color * (1.0 - blend) + dry_brown * blend
        leaf_color = to_hex(np.clip(color, 0.0, 1.0))
        for leaf in plant["leaves"]:
            leaf.set_facecolor(leaf_color)

    bug_count = int(np.clip(round(global_pressure * 105 * (0.65 + 0.35 * pest_hotspots)), 0, 150))
    scene["bugs"].set_offsets(scene["bug_positions"][:bug_count])

    spray_count = (0, 24, 62, 105)[int(np.clip(action, 0, 3))]
    scene["spray"].set_offsets(scene["spray_positions"][:spray_count])
    scene["spray"].set_alpha(0.0 if action == 0 else 0.48)

    ring_alpha = 0.55 if pest_hotspots >= 0.5 else 0.0
    for ring in scene["hotspot_rings"]:
        ring.set_alpha(ring_alpha)

# ---------------------------------------------------------------------------
# 4. Streamlit UI
# ---------------------------------------------------------------------------
st.title("🌾 AgriRL: Adaptive Crop Protection")
st.markdown("Simulate a season of pest management using a trained **TRPO** agent (Matplotlib Animation).")

st.sidebar.header("🕹️ Simulation Controls")
seed = st.sidebar.number_input("Random Seed", min_value=1, max_value=99999, value=10001)
max_steps = st.sidebar.slider("Max Steps (Season Length)", min_value=5, max_value=50, value=25)
fps = st.sidebar.slider("Animation Speed (FPS)", min_value=1, max_value=10, value=2)

st.sidebar.markdown("---")
st.sidebar.header("🌱 Initial Field Conditions")
pest = st.sidebar.slider("Initial Pest Damage (%)", 0.0, 100.0, 50.0)
health = st.sidebar.slider("Initial Crop Health (%)", 0.0, 100.0, 60.0)
temperature = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 28.0)
humidity = st.sidebar.slider("Humidity (%)", 10.0, 100.0, 65.0)
soil_moisture = st.sidebar.slider("Soil Moisture (%)", 0.0, 100.0, 45.0)
ndvi = st.sidebar.slider("NDVI", 0.0, 1.0, 0.6)
growth_stage = st.sidebar.selectbox("Crop Growth Stage", [1, 2, 3, 4], index=1)
hotspots = st.sidebar.selectbox("Pest Hotspots Present?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

start_button = st.sidebar.button("▶️ Start Simulation", use_container_width=True, type="primary")

# ---------------------------------------------------------------------------
# 5. Main Animation Logic
# ---------------------------------------------------------------------------
if start_button:
    model_path = ROOT / "trpo_experiment" / "models" / "agrirl_trpo.zip"
    dataset_path = ROOT / "agriculture_dataset.csv"
    
    model = load_model(model_path)
    
    if model:
        with st.spinner("Generating animation... This takes a few seconds."):
            env = AgGymEnv(dataset_path=str(dataset_path), mode="eval", seed=seed, max_episode_steps=max_steps)
            
            initial_state = {
                "pest_damage": pest, "crop_health": health, "crop_stress": 100.0 - health,
                "temperature": temperature, "humidity": humidity, "soil_moisture": soil_moisture,
                "ndvi": ndvi, "crop_growth_stage": growth_stage, "pest_hotspots": hotspots
            }
            
            observation, _ = _reset_with_overrides(env, seed, initial_state)

            # Create Figure Layout
            figure = plt.figure(figsize=(15, 8.4), facecolor="#e9e7dc")
            grid = figure.add_gridspec(1, 2, width_ratios=(3.4, 1.15), wspace=0.05)
            
            field_axis = figure.add_subplot(grid[0, 0])
            field_axis.set_facecolor("#756349")
            scene = _create_field_scene(field_axis, seed)

            panel = figure.add_subplot(grid[0, 1])
            panel.set_facecolor("#f4f2e9")
            panel.set_xticks([])
            panel.set_yticks([])
            for spine in panel.spines.values(): spine.set_visible(False)

            panel.text(0.07, 0.955, "FIELD REPORT", transform=panel.transAxes, fontsize=14, weight="bold", color="#283c2e")
            panel.text(0.07, 0.918, "TRPO / SIMULATED SEASON", transform=panel.transAxes, fontsize=8, color="#77786d")
            panel.add_patch(Rectangle((0.07, 0.885), 0.86, 0.012, transform=panel.transAxes, facecolor="#dcdacd", edgecolor="none"))
            progress_fill = Rectangle((0.07, 0.885), 0.0, 0.012, transform=panel.transAxes, facecolor="#3f8290", edgecolor="none")
            panel.add_patch(progress_fill)
            step_text = panel.text(0.07, 0.845, "STEP 00 / 25", transform=panel.transAxes, fontsize=10, weight="bold", color="#39483a")

            def add_meter(label, y, color):
                panel.text(0.08, y + 0.055, label, transform=panel.transAxes, fontsize=8.5, color="#55594e", weight="bold")
                val = panel.text(0.91, y + 0.055, "0%", transform=panel.transAxes, fontsize=8.5, color="#33382f", ha="right")
                panel.add_patch(Rectangle((0.08, y), 0.84, 0.024, transform=panel.transAxes, facecolor="#d9d8cd", edgecolor="none"))
                fill = Rectangle((0.08, y), 0.0, 0.024, transform=panel.transAxes, facecolor=color, edgecolor="none")
                panel.add_patch(fill)
                return val, fill

            pest_value, pest_fill = add_meter("PEST PRESSURE", 0.745, "#c57b3a")
            health_value, health_fill = add_meter("CROP HEALTH", 0.645, "#4c8954")
            soil_value, soil_fill = add_meter("SOIL MOISTURE", 0.545, "#3f8290")
            ndvi_value, ndvi_fill = add_meter("NDVI", 0.445, "#8a9c4a")

            panel.text(0.07, 0.375, "AGENT RECOMMENDATION", transform=panel.transAxes, fontsize=8, weight="bold", color="#77786d")
            action_text = panel.text(0.07, 0.318, "Waiting...", transform=panel.transAxes, fontsize=10.5, weight="bold", color="#ffffff",
                                     bbox={"boxstyle": "round,pad=0.45", "facecolor": "#557b56", "edgecolor": "none"})

            def add_reward_row(label, y, color):
                panel.text(0.08, y, label, transform=panel.transAxes, fontsize=8, color="#66695e")
                return panel.text(0.91, y, "+0.00", transform=panel.transAxes, fontsize=8, color=color, ha="right", weight="bold")

            panel.text(0.07, 0.255, "REWARD BREAKDOWN", transform=panel.transAxes, fontsize=8, weight="bold", color="#77786d")
            reward_rows = {
                "pest": add_reward_row("Pest control benefit", 0.215, "#4c8954"),
                "health": add_reward_row("Crop health benefit", 0.185, "#4c8954"),
                "cost": add_reward_row("Treatment cost", 0.155, "#ad5442"),
                "excessive": add_reward_row("Excessive penalty", 0.125, "#ad5442"),
                "untreated": add_reward_row("Untreated penalty", 0.095, "#ad5442"),
            }
            step_reward_text = panel.text(0.07, 0.052, "STEP REWARD +0.00", transform=panel.transAxes, fontsize=9, color="#41443c", weight="bold")
            return_text = panel.text(0.55, 0.052, "RETURN +0.00", transform=panel.transAxes, fontsize=9, color="#41443c", weight="bold")

            figure.suptitle("AgriRL / ADAPTIVE CROP PROTECTION", x=0.035, y=0.975, ha="left", fontsize=17, weight="bold", color="#283c2e")
            figure.subplots_adjust(left=0.03, right=0.985, top=0.90, bottom=0.045)

            state = {"observation": observation, "step": 0, "reward": 0.0}
            final_pest = pest
            final_health = health

            def update(frame):
                action, _ = model.predict(state["observation"], deterministic=True)
                action = int(action)
                state["observation"], reward, terminated, truncated, info = env.step(action)
                state["step"] += 1
                state["reward"] += float(reward)

                state_dict = info.get("state", {})
                raw_pest = float(state_dict.get("pest_damage", 0.5))
                raw_health = float(state_dict.get("crop_health", 0.5))
                
                pest_norm = raw_pest if raw_pest <= 1.0 else raw_pest / 100.0
                health_norm = raw_health if raw_health <= 1.0 else raw_health / 100.0
                
                nonlocal_vars = globals() # Just to update external variables cleanly
                
                # We will store the final values in the state dict so we can access them outside
                state["final_pest"] = pest_norm * 100
                state["final_health"] = health_norm * 100

                hotspots_val = float(state_dict.get("pest_hotspots", 0))
                soil_norm = float(state_dict.get("soil_moisture", 0.5))
                ndvi_val = float(state_dict.get("ndvi", 0.5))

                _render_field_state(scene, pest_norm, health_norm, action, hotspots_val)

                step_text.set_text(f"STEP {state['step']:02d} / {max_steps}")
                progress_fill.set_width(0.86 * (state["step"] / max_steps))

                pest_value.set_text(f"{state['final_pest']:.1f}%")
                pest_fill.set_width(0.84 * np.clip(pest_norm, 0.0, 1.0))
                health_value.set_text(f"{state['final_health']:.1f}%")
                health_fill.set_width(0.84 * np.clip(health_norm, 0.0, 1.0))
                
                soil_display = soil_norm * 100 if soil_norm <= 1.0 else soil_norm
                soil_value.set_text(f"{soil_display:.0f}%")
                soil_fill.set_width(0.84 * np.clip(soil_norm, 0.0, 1.0))
                
                ndvi_value.set_text(f"{ndvi_val:.2f}")
                ndvi_fill.set_width(0.84 * np.clip(ndvi_val, 0.0, 1.0))

                action_text.set_text(info["action_name"])
                action_text.get_bbox_patch().set_facecolor(ACTION_COLORS[action])

                reward_rows["pest"].set_text(f"+{info['pest_control_benefit']:.2f}")
                reward_rows["health"].set_text(f"+{info['crop_health_benefit']:.2f}")
                reward_rows["cost"].set_text(f"-{info['treatment_cost']:.2f}")
                reward_rows["excessive"].set_text(f"-{info['excessive_penalty']:.2f}")
                reward_rows["untreated"].set_text(f"-{info['untreated_penalty']:.2f}")

                step_reward_text.set_text(f"STEP REWARD {reward:+.2f}")
                return_text.set_text(f"RETURN {state['reward']:+.2f}")

                if terminated or truncated:
                    animation.event_source.stop()

                # Return everything that changes to force redraw
                return (scene["bugs"], scene["spray"], step_text, progress_fill, pest_value, pest_fill, health_value, health_fill, soil_value, soil_fill, ndvi_value, ndvi_fill, action_text, step_reward_text, return_text)

            animation = FuncAnimation(figure, update, frames=max_steps, interval=int(1000/fps), blit=False, repeat=False)
            
            # Use PillowWriter (built into matplotlib, no extra installs needed)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".gif") as tmpfile:
                temp_path = tmpfile.name
                
            animation.save(temp_path, writer=PillowWriter(fps=fps))
            plt.close(figure)
            env.close()

        st.markdown("### 📽️ Simulation Playback")
        st.image(temp_path, use_container_width=True)
        
        if os.path.exists(temp_path):
            os.remove(temp_path)

        # Display Results block
        st.markdown("---")
        st.markdown("### 🏆 Season Results")
        
        start_pest = pest
        start_health = health
        final_p = state.get("final_pest", pest)
        final_h = state.get("final_health", health)
        
        is_success = (final_p <= 20.0) and (final_h >= 50.0)
        
        col1, col2 = st.columns(2)
        col1.metric("Final Pest Damage", f"{final_p:.1f}%", delta=f"{final_p - start_pest:.1f}%", delta_color="inverse")
        col2.metric("Final Crop Health", f"{final_h:.1f}%", delta=f"{final_h - start_health:.1f}%")
        
        if is_success:
            st.success("✅ **AGRICULTURAL SUCCESS ACHIEVED** - Final Pest Damage ≤ 20% AND Final Crop Health ≥ 50%")
        else:
            reasons = []
            if final_p > 20: reasons.append(f"Pest Damage > 20% ({final_p:.1f}%)")
            if final_h < 50: reasons.append(f"Crop Health < 50% ({final_h:.1f}%)")
            st.error(f"❌ **AGRICULTURAL FAILURE** - " + " and ".join(reasons))

else:
    st.info("👈 Adjust the initial conditions in the sidebar and click **Start Simulation**.")