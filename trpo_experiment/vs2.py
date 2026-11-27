"""Animate an illustrative overhead crop-field simulation controlled by TRPO.

Self-contained: does not import drawing helpers from the A2C experiment.
The rendered view is a stylized simulator, not field imagery.

Improvements:
- Interactive terminal input for initial parameters.
- Start, pause, resume, and replay controls.
- Live agricultural metrics and an end-of-episode results dashboard.
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.patches import Circle, Ellipse, Rectangle
from matplotlib.widgets import Button
from sb3_contrib import TRPO

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agrirl_env import AgGymEnv

# ---------------------------------------------------------------------------
# Shared color palette
# ---------------------------------------------------------------------------
ACTION_LABELS = ["No Treatment", "Low Treatment", "Medium Treatment", "High Treatment"]
ACTION_COLORS = ["#557b56", "#3f8290", "#bd8844", "#ad5442"]


# ---------------------------------------------------------------------------
# Field scene construction (overhead crop view)
# ---------------------------------------------------------------------------
def _create_field_scene(axis, seed: int):
    rng = np.random.default_rng(seed)

    soil_colors = LinearSegmentedColormap.from_list(
        "field_soil",
        ["#4e4636", "#756349", "#98805d", "#b09a70"],
    )
    soil_texture = 0.54 + rng.normal(0.0, 0.08, (120, 220))
    soil_texture += np.sin(np.linspace(0, 9 * np.pi, 120))[:, None] * 0.035
    axis.imshow(
        np.clip(soil_texture, 0.0, 1.0),
        extent=(0, 100, 0, 64),
        origin="lower",
        cmap=soil_colors,
        interpolation="bilinear",
        zorder=0,
    )

    axis.add_patch(Rectangle((1, 1), 98, 62, fill=False,
                             edgecolor="#d2c3a0", linewidth=2, zorder=8))
    for row in range(6):
        row_y = 7.5 + row * 9.5
        axis.plot([3, 97], [row_y - 3.0, row_y - 3.0],
                  color="#594a37", linewidth=1.6, alpha=0.65, zorder=1)
        axis.plot([3, 97], [row_y + 3.0, row_y + 3.0],
                  color="#b29a6b", linewidth=1.0, alpha=0.6, zorder=1)

    plants = []
    centers = []
    for row in range(6):
        row_y = 7.5 + row * 9.5
        for column in range(10):
            center_x = 7.0 + column * 9.5 + rng.uniform(-0.8, 0.8)
            center_y = row_y + rng.uniform(-0.55, 0.55)
            centers.append((center_x, center_y))

            leaves = []
            veins = []
            for angle in (-90, -18, 54, 126, 198):
                radians = np.deg2rad(angle)
                leaf_center = (center_x + np.cos(radians) * 1.15,
                               center_y + np.sin(radians) * 1.15)
                leaf = Ellipse(
                    leaf_center, width=5.3, height=1.7, angle=angle,
                    facecolor="#397b42", edgecolor="#244f32",
                    linewidth=0.55, zorder=3,
                )
                axis.add_patch(leaf)
                vein = axis.plot(
                    [center_x, leaf_center[0]],
                    [center_y, leaf_center[1]],
                    color="#a7ba79", linewidth=0.55, alpha=0.8, zorder=4,
                )[0]
                leaves.append(leaf)
                veins.append(vein)
            axis.add_patch(Circle((center_x, center_y), radius=0.75,
                                  facecolor="#386c39", edgecolor="none", zorder=5))
            plants.append({
                "center": (center_x, center_y),
                "leaves": leaves,
                "veins": veins,
                "variation": rng.uniform(0.88, 1.08),
            })

    centers = np.asarray(centers)

    # Hotspot rings (toggled on/off during playback)
    hotspot_centers = centers[[8, 17, 29, 43, 56]]
    hotspot_rings = [
        Circle(center, radius=9.0, fill=False, edgecolor="#d97b2b",
               linewidth=1.6, linestyle="--", alpha=0.0, zorder=6)
        for center in hotspot_centers
    ]
    for ring in hotspot_rings:
        axis.add_patch(ring)

    bug_sources = centers[rng.integers(0, len(centers), size=150)]
    bug_positions = bug_sources + rng.normal(0.0, 1.2, size=(150, 2))
    spray_sources = centers[rng.integers(0, len(centers), size=120)]
    spray_positions = spray_sources + rng.normal(0.0, 2.5, size=(120, 2))

    bugs = axis.scatter([], [], s=11, c="#25271d", alpha=0.82, zorder=7)
    spray = axis.scatter([], [], s=20, c="#e4f4f1", alpha=0.0,
                         edgecolors="none", zorder=8)

    # Small legend so the imagery is self-explanatory
    axis.scatter([6], [60], s=22, c="#25271d", alpha=0.85, zorder=9)
    axis.text(8.5, 59.4, "Pests", fontsize=7.5, color="#f4f2e9",
              weight="bold", zorder=9)
    axis.scatter([28], [60], s=30, c="#e4f4f1", alpha=0.85, zorder=9)
    axis.text(30.5, 59.4, "Spray", fontsize=7.5, color="#f4f2e9",
              weight="bold", zorder=9)
    axis.plot([50, 54], [60, 60], color="#d97b2b", linewidth=1.6,
              linestyle="--", zorder=9)
    axis.text(55, 59.4, "Hotspot", fontsize=7.5, color="#f4f2e9",
              weight="bold", zorder=9)

    axis.set_xlim(0, 100)
    axis.set_ylim(0, 64)
    axis.set_aspect("auto")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("CROP ROWS  /  OVERHEAD VIEW", loc="left",
                   fontsize=11, fontweight="bold", color="#344236", pad=10)

    return {
        "axis": axis,
        "plants": plants,
        "centers": centers,
        "bugs": bugs,
        "bug_positions": bug_positions,
        "spray": spray,
        "spray_positions": spray_positions,
        "hotspot_rings": hotspot_rings,
    }


def _render_field_state(scene, pest_damage, crop_health, action, pest_hotspots):
    healthy_green = np.array([0.24, 0.45, 0.22])
    stressed_ochre = np.array([0.68, 0.55, 0.24])
    dry_brown = np.array([0.50, 0.35, 0.21])

    crop_stress = 1.0 - np.clip(crop_health / 100.0, 0.0, 1.0)
    global_pressure = np.clip(pest_damage / 100.0, 0.0, 1.0)
    centers = scene["centers"]

    hotspot_centers = centers[[8, 17, 29, 43, 56]]
    distances = np.linalg.norm(
        centers[:, None, :] - hotspot_centers[None, :, :], axis=2
    )
    cluster_pressure = np.exp(-np.square(distances / 12.0)).max(axis=1)

    for index, plant in enumerate(scene["plants"]):
        local_pressure = np.clip(
            global_pressure * (0.52 + 0.48 * cluster_pressure[index]), 0.0, 1.0
        )
        damage = np.clip(local_pressure * 0.7 + crop_stress * 0.3, 0.0, 1.0)
        color = healthy_green * (1.0 - damage) + stressed_ochre * damage
        color = np.clip(color * plant["variation"], 0.0, 1.0)
        if local_pressure > 0.72:
            blend = (local_pressure - 0.72) * 0.38
            color = color * (1.0 - blend) + dry_brown * blend
        leaf_color = to_hex(np.clip(color, 0.0, 1.0))
        for leaf in plant["leaves"]:
            leaf.set_facecolor(leaf_color)

    bug_count = int(np.clip(
        round(global_pressure * 105 * (0.65 + 0.35 * pest_hotspots)), 0, 150
    ))
    scene["bugs"].set_offsets(scene["bug_positions"][:bug_count])

    spray_count = (0, 24, 62, 105)[int(np.clip(action, 0, 3))]
    scene["spray"].set_offsets(scene["spray_positions"][:spray_count])
    scene["spray"].set_alpha(0.0 if action == 0 else 0.48)

    ring_alpha = 0.55 if pest_hotspots >= 0.5 else 0.0
    for ring in scene["hotspot_rings"]:
        ring.set_alpha(ring_alpha)

    return scene["bugs"], scene["spray"]


# ---------------------------------------------------------------------------
# Panel widgets
# ---------------------------------------------------------------------------
def _add_meter(axis, label: str, y: float, color: str):
    """Draw a labeled horizontal meter; returns (value_text, fill_rect)."""
    axis.text(0.08, y + 0.055, label, transform=axis.transAxes,
              fontsize=8.5, color="#55594e", weight="bold")
    value = axis.text(0.91, y + 0.055, "0%", transform=axis.transAxes,
                      fontsize=8.5, color="#33382f", ha="right")
    axis.add_patch(Rectangle((0.08, y), 0.84, 0.024, transform=axis.transAxes,
                             facecolor="#d9d8cd", edgecolor="none"))
    fill = Rectangle((0.08, y), 0.0, 0.024, transform=axis.transAxes,
                     facecolor=color, edgecolor="none")
    axis.add_patch(fill)
    return value, fill


def _add_reward_row(axis, label: str, y: float, color: str):
    """Draw a label + value row for the reward breakdown."""
    axis.text(0.08, y, label, transform=axis.transAxes,
              fontsize=8, color="#66695e")
    value = axis.text(0.91, y, "+0.00", transform=axis.transAxes,
                      fontsize=8, color=color, ha="right", weight="bold")
    return value


# ---------------------------------------------------------------------------
# Interactive Input Helpers
# ---------------------------------------------------------------------------
def _prompt_float(name, default, min_val, max_val):
    prompt = f"  {name.replace('_', ' ').title()} ({min_val}-{max_val}) [default: {default}]: "
    try:
        val_str = input(prompt).strip()
        if not val_str:
            return default
        val = float(val_str)
        if not (min_val <= val <= max_val):
            print(f"    ⚠️  Value out of range. Using default {default}.")
            return default
        return val
    except ValueError:
        print(f"    ⚠️  Invalid number. Using default {default}.")
        return default

def _prompt_int(name, default, min_val, max_val):
    prompt = f"  {name.replace('_', ' ').title()} ({min_val}-{max_val}) [default: {default}]: "
    try:
        val_str = input(prompt).strip()
        if not val_str:
            return default
        val = int(val_str)
        if not (min_val <= val <= max_val):
            print(f"    ⚠️  Value out of range. Using default {default}.")
            return default
        return val
    except ValueError:
        print(f"    ⚠️  Invalid number. Using default {default}.")
        return default

def _interactive_input():
    print("\n" + "="*50)
    print("🌾 AGRIRL SIMULATION - INITIAL CONDITIONS")
    print("="*50)
    print("Press [Enter] to use the default value.\n")
    
    state = {}
    state['pest_damage'] = _prompt_float('pest_damage', 50.0, 0, 100)
    state['crop_health'] = _prompt_float('crop_health', 60.0, 0, 100)
    # Automatically derive stress
    state['crop_stress'] = 100.0 - state['crop_health']
    
    state['temperature'] = _prompt_float('temperature', 28.0, 0, 50)
    state['humidity'] = _prompt_float('humidity', 65.0, 10, 100)
    state['soil_moisture'] = _prompt_float('soil_moisture', 45.0, 0, 100)
    state['ndvi'] = _prompt_float('ndvi', 0.6, 0.0, 1.0)
    state['crop_growth_stage'] = _prompt_int('crop_growth_stage', 2, 1, 4)
    state['pest_hotspots'] = _prompt_int('pest_hotspots', 1, 0, 1)
    
    print("\nStarting simulation...\n")
    return state

# ---------------------------------------------------------------------------
# Reset helpers
# ---------------------------------------------------------------------------
def _reset_with_overrides(env, seed, initial_state):
    observation, info = env.reset(seed=seed)
    if not initial_state:
        return observation, info
    state = env.state.copy()
    state.update(initial_state)
    return env.reset(seed=seed, options={"initial_state": state})


def _make_initial_state(arguments, parser):
    # If no relevant CLI arguments are passed, trigger interactive mode
    if all(getattr(arguments, arg) is None for arg in ['pest', 'health', 'stress', 'temperature', 'humidity', 'soil_moisture', 'ndvi', 'growth_stage', 'hotspots']):
        return _interactive_input()

    state = {
        "pest_damage": arguments.pest,
        "crop_health": arguments.health,
        "crop_stress": arguments.stress,
        "temperature": arguments.temperature,
        "humidity": arguments.humidity,
        "soil_moisture": arguments.soil_moisture,
        "ndvi": arguments.ndvi,
        "crop_growth_stage": arguments.growth_stage,
        "pest_hotspots": arguments.hotspots,
    }
    state = {key: value for key, value in state.items() if value is not None}

    ranges = {
        "pest_damage": (0, 100),
        "crop_health": (0, 100),
        "crop_stress": (0, 100),
        "temperature": (0, 50),
        "humidity": (10, 100),
        "soil_moisture": (0, 100),
        "ndvi": (0, 1),
    }
    for name, value in state.items():
        if name in ranges:
            minimum, maximum = ranges[name]
            if not minimum <= value <= maximum:
                parser.error(f"--{name.replace('_', '-')} must be between {minimum} and {maximum}")

    if "crop_health" in state and "crop_stress" in state:
        if not np.isclose(state["crop_health"] + state["crop_stress"], 100.0):
            parser.error("--health and --stress must add up to 100")
    elif "crop_health" in state:
        state["crop_stress"] = 100.0 - state["crop_health"]
    elif "crop_stress" in state:
        state["crop_health"] = 100.0 - state["crop_stress"]

    return state or None


# ---------------------------------------------------------------------------
# Main animation
# ---------------------------------------------------------------------------
def run_simulation(seed: int = 10001, interval: int = 700, initial_state: dict | None = None):
    model_path = EXPERIMENT_DIR / "models" / "agrirl_trpo.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Train TRPO first; model not found: {model_path}")
    model = TRPO.load(str(model_path), device="cpu")

    env = AgGymEnv(
        dataset_path=str(ROOT / "agriculture_dataset.csv"),
        mode="eval",
        seed=seed,
        max_episode_steps=25,
    )
    observation, _ = _reset_with_overrides(env, seed, initial_state)
    
    # Store initial values for the final results comparison
    start_pest = float(observation[0] * 100) if observation[0] <= 1.0 else float(observation[0])
    start_health = float(observation[1] * 100) if observation[1] <= 1.0 else float(observation[1])
    
    # Extract true state from env if overrides were applied
    if initial_state:
        start_pest = initial_state.get('pest_damage', start_pest)
        start_health = initial_state.get('crop_health', start_health)
    initial_target_met = start_pest <= 20.0 and start_health >= 50.0

    figure = plt.figure(figsize=(15, 8.4), facecolor="#e9e7dc")
    grid = figure.add_gridspec(1, 2, width_ratios=(3.4, 1.15), wspace=0.05)

    # -- Left: field ---------------------------------------------------------
    field_axis = figure.add_subplot(grid[0, 0])
    field_axis.set_facecolor("#756349")
    scene = _create_field_scene(field_axis, seed)

    # -- Right: report panel -------------------------------------------------
    panel = figure.add_subplot(grid[0, 1])
    panel.set_facecolor("#f4f2e9")
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_visible(False)

    panel.text(0.07, 0.955, "FIELD REPORT", transform=panel.transAxes,
               fontsize=14, weight="bold", color="#283c2e")
    panel.text(0.07, 0.918, "TRPO  /  SIMULATED SEASON", transform=panel.transAxes,
               fontsize=8, color="#77786d")
    panel.text(0.93, 0.918, f"SEED {seed}", transform=panel.transAxes,
               fontsize=8, color="#77786d", ha="right")

    # Season progress bar
    panel.add_patch(Rectangle((0.07, 0.885), 0.86, 0.012, transform=panel.transAxes,
                              facecolor="#dcdacd", edgecolor="none"))
    progress_fill = Rectangle((0.07, 0.885), 0.0, 0.012, transform=panel.transAxes,
                              facecolor="#3f8290", edgecolor="none")
    panel.add_patch(progress_fill)

    step_text = panel.text(0.07, 0.845, "STEP 00 / 25", transform=panel.transAxes,
                           fontsize=10, weight="bold", color="#39483a")

    # Four meters
    pest_value, pest_fill = _add_meter(panel, "PEST PRESSURE", 0.745, "#c57b3a")
    health_value, health_fill = _add_meter(panel, "CROP HEALTH", 0.645, "#4c8954")
    soil_value, soil_fill = _add_meter(panel, "SOIL MOISTURE", 0.545, "#3f8290")
    ndvi_value, ndvi_fill = _add_meter(panel, "NDVI", 0.445, "#8a9c4a")

    # Action banner
    panel.text(0.07, 0.375, "AGENT RECOMMENDATION", transform=panel.transAxes,
               fontsize=8, weight="bold", color="#77786d")
    action_text = panel.text(
        0.07, 0.318, "Waiting for first action", transform=panel.transAxes,
        fontsize=10.5, weight="bold", color="#ffffff",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#557b56", "edgecolor": "none"},
    )

    live_metrics_text = panel.text(
        0.07, 0.258,
        "PEST REDUCTION  +0.0 pts  |  CROP HEALTH  +0.0 pts\n"
        "TREATMENT COST  0.0  |  AVG INTENSITY  0.00/3  |  TARGET  NOT MET",
        transform=panel.transAxes, fontsize=7, color="#41443c",
        linespacing=1.35,
    )
    run_status_text = panel.text(
        0.93, 0.845, "READY", transform=panel.transAxes,
        fontsize=8, weight="bold", color="#8a6d3b", ha="right",
    )

    # Reward breakdown
    panel.text(0.07, 0.195, "REWARD BREAKDOWN", transform=panel.transAxes,
               fontsize=8, weight="bold", color="#77786d")
    reward_rows = {
        "pest": _add_reward_row(panel, "Pest control benefit", 0.165, "#4c8954"),
        "health": _add_reward_row(panel, "Crop health benefit", 0.14, "#4c8954"),
        "cost": _add_reward_row(panel, "Treatment cost", 0.115, "#ad5442"),
        "excessive": _add_reward_row(panel, "Excessive penalty", 0.09, "#ad5442"),
        "untreated": _add_reward_row(panel, "Untreated penalty", 0.065, "#ad5442"),
    }
    step_reward_text = panel.text(0.07, 0.03, "STEP REWARD     +0.00",
                                  transform=panel.transAxes, fontsize=9,
                                  color="#41443c", weight="bold")
    return_text = panel.text(0.55, 0.03, "RETURN  +0.00",
                             transform=panel.transAxes, fontsize=9,
                             color="#41443c", weight="bold")

    panel.text(
        0.07, 0.005,
        "Illustrative simulator view.  Not field imagery or measurements.",
        transform=panel.transAxes, fontsize=7.5, color="#8a8b80",
    )

    figure.suptitle("AgriRL  /  ADAPTIVE CROP PROTECTION", x=0.035, y=0.975,
                    ha="left", fontsize=17, weight="bold", color="#283c2e")

    state = {
        "observation": observation,
        "step": 0,
        "reward": 0.0,
        "actions": [],
        "running": False,
        "finished": False,
    }
    total_cost = 0.0
    
    # UI elements for results (initially hidden)
    results_bg = Rectangle((0.02, 0.02), 0.96, 0.92, transform=panel.transAxes, 
                           facecolor="#f4f2e9", edgecolor="#3f8290", linewidth=2, 
                           zorder=10, alpha=0.0, visible=False)
    panel.add_patch(results_bg)
    
    results_title = panel.text(0.5, 0.88, "SEASON RESULTS", transform=panel.transAxes,
                               fontsize=16, weight="bold", color="#283c2e", ha="center",
                               zorder=11, alpha=0.0, visible=False)
    
    results_text = panel.text(0.1, 0.80, "", transform=panel.transAxes,
                              fontsize=10, color="#33382f", va="top", zorder=11,
                              alpha=0.0, visible=False, linespacing=1.6)

    def show_results_screen(step, reward, info, episode_completed):
        nonlocal total_cost
        final_pest = float(info["pest_damage_next"])
        final_health = float(info["crop_health_next"])
        pest_reduction = start_pest - final_pest
        health_improvement = final_health - start_health
        success = (
            episode_completed
            and final_pest <= 20.0
            and final_health >= 50.0
        )
        average_intensity = (
            sum(state["actions"]) / len(state["actions"])
            if state["actions"] else 0.0
        )
        run_status_text.set_text("COMPLETE")
        run_status_text.set_color("#2e7d32" if success else "#c62828")

        report = (
            f"EPISODE {'COMPLETED' if episode_completed else 'ENDED EARLY'} "
            f"- {step} / 25 steps\n\n"
            f"FINAL STATE\n"
            f"  Pest Damage:  {final_pest:.1f}%  (Start: {start_pest:.1f}%)\n"
            f"  Crop Health:  {final_health:.1f}%  (Start: {start_health:.1f}%)\n\n"
            f"OUTCOMES\n"
            f"  Pest Reduction:       {pest_reduction:+.1f} points\n"
            f"  Health Improvement:   {health_improvement:+.1f} points\n"
            f"  Treatment Cost:       {total_cost:.2f} units\n"
            f"  Mean Treatment Level: {average_intensity:.2f} / 3\n"
            f"  Treatments Applied:   {sum(action > 0 for action in state['actions'])}\n"
            f"  Cumulative Reward:    {reward:.2f}\n\n"
            f"AGRICULTURAL SUCCESS RATE: {'100%' if success else '0%'} (1 episode)\n"
        )

        if success:
            report += "  ACHIEVED (completed; pest <= 20 and health >= 50)"
            status_color = "#2e7d32"
        else:
            report += "  NOT ACHIEVED"
            if not episode_completed:
                report += "\n  Episode ended before the 25-step horizon."
            if final_pest > 20:
                report += "\n  Final pest damage is above 20%."
            if final_health < 50:
                report += "\n  Final crop health is below 50%."
            status_color = "#c62828"

        results_text.set_text(report)
        results_text.set_color("#33382f") # Reset color for text block
        
        # Reveal UI
        results_bg.set_visible(True)
        results_bg.set_alpha(0.95)
        results_title.set_visible(True)
        results_title.set_alpha(1.0)
        results_text.set_visible(True)
        results_text.set_alpha(1.0)
        
        # Dim the other elements
        for artist in [
            step_text, pest_value, health_value, soil_value, ndvi_value,
            action_text, step_reward_text, return_text, live_metrics_text,
        ]:
            artist.set_alpha(0.3)
        for row in reward_rows.values():
            row.set_alpha(0.3)

    def update(_frame=None):
        nonlocal total_cost
        if not state["running"] or state["finished"]:
            return

        action, _ = model.predict(state["observation"], deterministic=True)
        action = int(action)
        state["observation"], reward, terminated, truncated, info = env.step(action)
        state["step"] += 1
        state["reward"] += float(reward)
        state["actions"].append(action)
        total_cost += float(info.get("treatment_cost", 0.0))

        pest = float(info["pest_damage_next"])
        health = float(info["crop_health_next"])
        hotspots = float(info["state"]["pest_hotspots"])
        soil = float(info["state"]["soil_moisture"])
        ndvi = float(info["state"]["ndvi"])

        _render_field_state(scene, pest, health, action, hotspots)

        step_text.set_text(f"STEP {state['step']:02d} / 25")
        progress_fill.set_width(0.86 * (state["step"] / 25.0))

        pest_value.set_text(f"{pest:.1f}%")
        pest_fill.set_width(0.84 * np.clip(pest / 100.0, 0.0, 1.0))
        health_value.set_text(f"{health:.1f}%")
        health_fill.set_width(0.84 * np.clip(health / 100.0, 0.0, 1.0))
        soil_value.set_text(f"{soil:.0f}%")
        soil_fill.set_width(0.84 * np.clip(soil / 100.0, 0.0, 1.0))
        ndvi_value.set_text(f"{ndvi:.2f}")
        ndvi_fill.set_width(0.84 * np.clip(ndvi, 0.0, 1.0))

        action_text.set_text(info["action_name"])
        action_text.get_bbox_patch().set_facecolor(ACTION_COLORS[action])

        reward_rows["pest"].set_text(f"+{info['pest_control_benefit']:.2f}")
        reward_rows["health"].set_text(f"+{info['crop_health_benefit']:.2f}")
        reward_rows["cost"].set_text(f"-{info['treatment_cost']:.2f}")
        reward_rows["excessive"].set_text(f"-{info['excessive_penalty']:.2f}")
        reward_rows["untreated"].set_text(f"-{info['untreated_penalty']:.2f}")

        step_reward_text.set_text(f"STEP REWARD     {reward:+.2f}")
        return_text.set_text(f"RETURN  {state['reward']:+.2f}")
        average_intensity = sum(state["actions"]) / len(state["actions"])
        target_met = pest <= 20.0 and health >= 50.0
        live_metrics_text.set_text(
            f"PEST REDUCTION  {start_pest - pest:+.1f} pts  |  "
            f"CROP HEALTH  {health - start_health:+.1f} pts\n"
            f"TREATMENT COST  {total_cost:.1f}  |  "
            f"AVG INTENSITY  {average_intensity:.2f}/3  |  "
            f"TARGET  {'CURRENTLY MET' if target_met else 'NOT MET'}"
        )

        if terminated or truncated:
            state["running"] = False
            state["finished"] = True
            timer.stop()
            show_results_screen(
                state["step"], state["reward"], info,
                episode_completed=bool(truncated and not terminated),
            )
        figure.canvas.draw_idle()

    def reset_episode():
        nonlocal total_cost
        observation, _ = _reset_with_overrides(env, seed, initial_state)
        state.update({
            "observation": observation,
            "step": 0,
            "reward": 0.0,
            "actions": [],
            "running": False,
            "finished": False,
        })
        total_cost = 0.0

        progress_fill.set_width(0.0)
        step_text.set_text("STEP 00 / 25")
        pest_value.set_text(f"{start_pest:.1f}%")
        pest_fill.set_width(0.84 * np.clip(start_pest / 100.0, 0.0, 1.0))
        health_value.set_text(f"{start_health:.1f}%")
        health_fill.set_width(0.84 * np.clip(start_health / 100.0, 0.0, 1.0))
        soil = float(observation[5] * 100.0)
        ndvi = float(observation[6])
        soil_value.set_text(f"{soil:.0f}%")
        soil_fill.set_width(0.84 * np.clip(soil / 100.0, 0.0, 1.0))
        ndvi_value.set_text(f"{ndvi:.2f}")
        ndvi_fill.set_width(0.84 * np.clip(ndvi, 0.0, 1.0))
        action_text.set_text("Waiting for first action")
        action_text.get_bbox_patch().set_facecolor("#557b56")
        for name in reward_rows:
            reward_rows[name].set_text(
                "+0.00" if name in ("pest", "health") else "-0.00"
            )
        step_reward_text.set_text("STEP REWARD     +0.00")
        return_text.set_text("RETURN  +0.00")
        live_metrics_text.set_text(
            "PEST REDUCTION  +0.0 pts  |  CROP HEALTH  +0.0 pts\n"
            f"TREATMENT COST  0.0  |  AVG INTENSITY  0.00/3  |  "
            f"TARGET  {'CURRENTLY MET' if initial_target_met else 'NOT MET'}"
        )
        run_status_text.set_text("READY")
        run_status_text.set_color("#8a6d3b")
        _render_field_state(scene, start_pest, start_health, 0, float(observation[8]))

        results_bg.set_visible(False)
        results_title.set_visible(False)
        results_text.set_visible(False)
        for artist in [
            step_text, pest_value, health_value, soil_value, ndvi_value,
            action_text, step_reward_text, return_text, live_metrics_text,
        ]:
            artist.set_alpha(1.0)
        for row in reward_rows.values():
            row.set_alpha(1.0)

    def start_simulation(_event):
        if state["finished"]:
            reset_episode()
        state["running"] = True
        run_status_text.set_text("RUNNING")
        run_status_text.set_color("#2e7d32")
        timer.start()
        figure.canvas.draw_idle()

    def stop_simulation(_event):
        if not state["finished"]:
            state["running"] = False
            timer.stop()
            run_status_text.set_text("PAUSED" if state["step"] else "STOPPED")
            run_status_text.set_color("#8a6d3b")
            figure.canvas.draw_idle()

    figure.subplots_adjust(left=0.03, right=0.985, top=0.90, bottom=0.12)
    timer = figure.canvas.new_timer(interval=interval)
    timer.add_callback(update)
    start_axis = figure.add_axes([0.35, 0.035, 0.14, 0.05])
    stop_axis = figure.add_axes([0.51, 0.035, 0.14, 0.05])
    start_button = Button(
        start_axis, "Start / Restart", color="#3f8290", hovercolor="#5799a3"
    )
    stop_button = Button(
        stop_axis, "Stop / Pause", color="#d9d8cd", hovercolor="#c5c4b8"
    )
    start_button.on_clicked(start_simulation)
    stop_button.on_clicked(stop_simulation)

    _render_field_state(scene, start_pest, start_health, 0, float(observation[8]))
    live_metrics_text.set_text(
        "PEST REDUCTION  +0.0 pts  |  CROP HEALTH  +0.0 pts\n"
        f"TREATMENT COST  0.0  |  AVG INTENSITY  0.00/3  |  "
        f"TARGET  {'CURRENTLY MET' if initial_target_met else 'NOT MET'}"
    )
    pest_value.set_text(f"{start_pest:.1f}%")
    pest_fill.set_width(0.84 * np.clip(start_pest / 100.0, 0.0, 1.0))
    health_value.set_text(f"{start_health:.1f}%")
    health_fill.set_width(0.84 * np.clip(start_health / 100.0, 0.0, 1.0))
    soil = float(observation[5] * 100.0)
    ndvi = float(observation[6])
    soil_value.set_text(f"{soil:.0f}%")
    soil_fill.set_width(0.84 * np.clip(soil / 100.0, 0.0, 1.0))
    ndvi_value.set_text(f"{ndvi:.2f}")
    ndvi_fill.set_width(0.84 * np.clip(ndvi, 0.0, 1.0))

    print("Displaying simulation window. Press Start to run the episode.")
    plt.show()
    timer.stop()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animate a TRPO-controlled AgriRL episode.")
    parser.add_argument("--seed", type=int, default=10001)
    parser.add_argument("--interval", type=int, default=700)
    parser.add_argument("--pest", type=float, help="Initial pest damage, 0-100%%")
    parser.add_argument("--health", type=float, help="Initial crop health, 0-100%%")
    parser.add_argument("--stress", type=float, help="Initial crop stress, 0-100%%")
    parser.add_argument("--temperature", type=float, help="Initial temperature, 0-50 C")
    parser.add_argument("--humidity", type=float, help="Initial humidity, 10-100%%")
    parser.add_argument("--soil-moisture", type=float, help="Initial soil moisture, 0-100%%")
    parser.add_argument("--ndvi", type=float, help="Initial NDVI, 0-1")
    parser.add_argument("--growth-stage", type=int, choices=range(1, 5), help="Initial crop stage, 1-4")
    parser.add_argument("--hotspots", type=int, choices=(0, 1), help="Initial pest hotspot indicator, 0 or 1")
    arguments = parser.parse_args()
    
    initial_state = _make_initial_state(arguments, parser)
    
    run_simulation(seed=arguments.seed, interval=arguments.interval, initial_state=initial_state)