"""Animate an illustrative overhead crop-field simulation controlled by A2C."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.patches import Circle, Ellipse, Rectangle
from stable_baselines3 import A2C

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agrirl_env import AgGymEnv


def _create_field_scene(axis, seed: int):
    rng = np.random.default_rng(seed)
    soil_colors = LinearSegmentedColormap.from_list(
        "field_soil",
        ["#4e4636", "#756349", "#98805d", "#b09a70"],
    )
    soil_texture = 0.52 + rng.normal(0.0, 0.09, (120, 220))
    soil_texture += np.sin(np.linspace(0, 9 * np.pi, 120))[:, None] * 0.035
    axis.imshow(
        np.clip(soil_texture, 0.0, 1.0),
        extent=(0, 100, 0, 64),
        origin="lower",
        cmap=soil_colors,
        interpolation="bilinear",
        zorder=0,
    )

    axis.add_patch(Rectangle((1, 1), 98, 62, fill=False, edgecolor="#d2c3a0", linewidth=2, zorder=8))
    for row in range(6):
        row_y = 7.5 + row * 9.5
        axis.plot([3, 97], [row_y - 3.0, row_y - 3.0], color="#594a37", linewidth=1.6, alpha=0.65, zorder=1)
        axis.plot([3, 97], [row_y + 3.0, row_y + 3.0], color="#b29a6b", linewidth=1.0, alpha=0.6, zorder=1)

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
                leaf_center = (center_x + np.cos(radians) * 1.15, center_y + np.sin(radians) * 1.15)
                leaf = Ellipse(
                    leaf_center,
                    width=5.3,
                    height=1.7,
                    angle=angle,
                    facecolor="#397b42",
                    edgecolor="#244f32",
                    linewidth=0.55,
                    zorder=3,
                )
                axis.add_patch(leaf)
                vein = axis.plot(
                    [center_x, leaf_center[0]],
                    [center_y, leaf_center[1]],
                    color="#a7ba79",
                    linewidth=0.55,
                    alpha=0.8,
                    zorder=4,
                )[0]
                leaves.append(leaf)
                veins.append(vein)
            axis.add_patch(Circle((center_x, center_y), radius=0.75, facecolor="#386c39", edgecolor="none", zorder=5))
            plants.append({
                "center": (center_x, center_y),
                "leaves": leaves,
                "veins": veins,
                "variation": rng.uniform(0.88, 1.08),
            })

    centers = np.asarray(centers)
    bug_sources = centers[rng.integers(0, len(centers), size=150)]
    bug_positions = bug_sources + rng.normal(0.0, 1.2, size=(150, 2))
    spray_sources = centers[rng.integers(0, len(centers), size=120)]
    spray_positions = spray_sources + rng.normal(0.0, 2.5, size=(120, 2))
    bugs = axis.scatter([], [], s=11, c="#25271d", alpha=0.82, zorder=6)
    spray = axis.scatter([], [], s=20, c="#e4f4f1", alpha=0.0, edgecolors="none", zorder=7)

    axis.set_xlim(0, 100)
    axis.set_ylim(0, 64)
    axis.set_aspect("auto")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("CROP ROWS  /  OVERHEAD VIEW", loc="left", fontsize=11, fontweight="bold", color="#344236", pad=10)

    return {
        "axis": axis,
        "plants": plants,
        "centers": centers,
        "bugs": bugs,
        "bug_positions": bug_positions,
        "spray": spray,
        "spray_positions": spray_positions,
    }


def _render_field_state(scene, pest_damage: float, crop_health: float, action: int, pest_hotspots: float):
    healthy_green = np.array([0.22, 0.43, 0.20])
    stressed_ochre = np.array([0.66, 0.53, 0.22])
    dry_brown = np.array([0.49, 0.34, 0.20])
    crop_stress = 1.0 - np.clip(crop_health / 100.0, 0.0, 1.0)
    global_pressure = np.clip(pest_damage / 100.0, 0.0, 1.0)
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
            color = color * (1.0 - (local_pressure - 0.72) * 0.38) + dry_brown * ((local_pressure - 0.72) * 0.38)
        leaf_color = to_hex(np.clip(color, 0.0, 1.0))
        for leaf in plant["leaves"]:
            leaf.set_facecolor(leaf_color)

    bug_count = int(np.clip(round(global_pressure * 105 * (0.65 + 0.35 * pest_hotspots)), 0, 150))
    scene["bugs"].set_offsets(scene["bug_positions"][:bug_count])

    spray_count = (0, 24, 62, 105)[int(np.clip(action, 0, 3))]
    scene["spray"].set_offsets(scene["spray_positions"][:spray_count])
    scene["spray"].set_alpha(0.0 if action == 0 else 0.48)
    return scene["plants"] and scene["bugs"], scene["spray"]


def _add_meter(axis, label: str, y: float, color: str):
    axis.text(0.08, y + 0.055, label, transform=axis.transAxes, fontsize=9, color="#55594e", weight="bold")
    value = axis.text(0.91, y + 0.055, "0%", transform=axis.transAxes, fontsize=9, color="#33382f", ha="right")
    axis.add_patch(Rectangle((0.08, y), 0.84, 0.027, transform=axis.transAxes, facecolor="#d9d8cd", edgecolor="none"))
    fill = Rectangle((0.08, y), 0.0, 0.027, transform=axis.transAxes, facecolor=color, edgecolor="none")
    axis.add_patch(fill)
    return value, fill


def _reset_with_overrides(env, seed: int, initial_state: dict | None):
    observation, info = env.reset(seed=seed)
    if not initial_state:
        return observation, info

    state = env.state.copy()
    state.update(initial_state)
    return env.reset(seed=seed, options={"initial_state": state})


def _make_initial_state(arguments, parser):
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


def run_simulation(seed: int = 10001, interval: int = 700, initial_state: dict | None = None):
    model_path = EXPERIMENT_DIR / "models" / "agrirl_a2c.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Train A2C first; model not found: {model_path}")
    model = A2C.load(str(model_path), device="cpu")
    env = AgGymEnv(
        dataset_path=str(ROOT / "agriculture_dataset.csv"),
        mode="eval",
        seed=seed,
        max_episode_steps=25,
    )
    observation, _ = _reset_with_overrides(env, seed, initial_state)
    figure = plt.figure(figsize=(14, 8), facecolor="#e9e7dc")
    grid = figure.add_gridspec(1, 2, width_ratios=(3.5, 1.0), wspace=0.045)
    field_axis = figure.add_subplot(grid[0, 0])
    field_axis.set_facecolor("#756349")
    scene = _create_field_scene(field_axis, seed)
    panel = figure.add_subplot(grid[0, 1])
    panel.set_facecolor("#f4f2e9")
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_visible(False)
    panel.text(0.08, 0.94, "FIELD REPORT", transform=panel.transAxes, fontsize=14, weight="bold", color="#283c2e")
    panel.text(0.08, 0.89, "A2C  /  SIMULATED SEASON", transform=panel.transAxes, fontsize=8, color="#77786d")
    step_text = panel.text(0.08, 0.82, "STEP 00 / 25", transform=panel.transAxes, fontsize=10, weight="bold", color="#39483a")
    pest_value, pest_fill = _add_meter(panel, "PEST PRESSURE", 0.71, "#c57b3a")
    health_value, health_fill = _add_meter(panel, "CROP HEALTH", 0.58, "#4c8954")
    panel.text(0.08, 0.48, "AGENT RECOMMENDATION", transform=panel.transAxes, fontsize=8, weight="bold", color="#77786d")
    action_text = panel.text(
        0.08,
        0.41,
        "Waiting for first action",
        transform=panel.transAxes,
        fontsize=11,
        weight="bold",
        color="#ffffff",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#557b56", "edgecolor": "none"},
    )
    reward_text = panel.text(0.08, 0.30, "STEP REWARD       +0.00", transform=panel.transAxes, fontsize=9, color="#41443c")
    return_text = panel.text(0.08, 0.24, "SEASON RETURN     +0.00", transform=panel.transAxes, fontsize=9, color="#41443c")
    panel.text(
        0.08,
        0.08,
        "Illustrative simulator view.\nNot field imagery or measurements.",
        transform=panel.transAxes,
        fontsize=8,
        color="#77786d",
        linespacing=1.5,
    )
    figure.suptitle("AgriRL  /  ADAPTIVE CROP PROTECTION", x=0.04, y=0.97, ha="left", fontsize=17, weight="bold", color="#283c2e")
    state = {"observation": observation, "step": 0, "reward": 0.0}

    def update(_frame):
        action, _ = model.predict(state["observation"], deterministic=True)
        state["observation"], reward, terminated, truncated, info = env.step(int(action))
        state["step"] += 1
        state["reward"] += float(reward)
        pest = float(info["pest_damage_next"])
        health = float(info["crop_health_next"])
        _render_field_state(scene, pest, health, int(action), info["state"]["pest_hotspots"])
        step_text.set_text(f"STEP {state['step']:02d} / 25")
        pest_value.set_text(f"{pest:.1f}%")
        pest_fill.set_width(0.84 * np.clip(pest / 100.0, 0.0, 1.0))
        health_value.set_text(f"{health:.1f}%")
        health_fill.set_width(0.84 * np.clip(health / 100.0, 0.0, 1.0))
        action_text.set_text(info["action_name"])
        action_text.get_bbox_patch().set_facecolor(["#557b56", "#3f8290", "#bd8844", "#ad5442"][int(action)])
        reward_text.set_text(f"STEP REWARD       {reward:+.2f}")
        return_text.set_text(f"SEASON RETURN     {state['reward']:+.2f}")
        if terminated or truncated:
            animation.event_source.stop()
        return scene["bugs"], scene["spray"], step_text, pest_value, pest_fill, health_value, health_fill, action_text, reward_text, return_text

    animation = FuncAnimation(figure, update, frames=25, interval=interval, blit=False, repeat=False)
    figure.subplots_adjust(left=0.035, right=0.98, top=0.89, bottom=0.055)
    plt.show()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animate an A2C-controlled AgriRL episode.")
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