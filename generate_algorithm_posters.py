from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "all_comparison" / "comparison_summary.csv"
OUT_DIR = ROOT / "posters"
OUT_DIR.mkdir(exist_ok=True)


def load_row(algorithm: str) -> pd.Series:
    df = pd.read_csv(CSV_PATH)
    row = df[df["algorithm"].str.lower() == algorithm.lower()].iloc[0]
    return row


def add_card(ax, x, y, w, h, title, value, subtitle, accent, title_color="#1f2937"):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        facecolor="#ffffff",
        edgecolor=accent,
        linewidth=1.8,
        alpha=0.96,
        transform=ax.transAxes,
    ))
    ax.text(x + 0.03, y + h - 0.12, title,
            transform=ax.transAxes, fontsize=9, weight="bold",
            color=title_color)
    ax.text(x + 0.03, y + h * 0.42, value,
            transform=ax.transAxes, fontsize=24, weight="bold",
            color=accent)
    ax.text(x + 0.03, y + h * 0.18, subtitle,
            transform=ax.transAxes, fontsize=8, color="#4b5563")


def build_algorithm_poster(algorithm: str, accent: str, bg: str, title_bg: str, save_name: str):
    row = load_row(algorithm)
    fig = plt.figure(figsize=(12, 16), facecolor=bg)
    fig.patch.set_facecolor(bg)
    gs = fig.add_gridspec(12, 10, left=0.05, right=0.95, top=0.97, bottom=0.04, hspace=0.25, wspace=0.22)

    header = fig.add_axes([0.05, 0.90, 0.90, 0.08])
    header.set_axis_off()
    header.add_patch(FancyBboxPatch(
        (0, 0), 1, 1,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=title_bg,
        edgecolor=accent,
        linewidth=2,
        transform=header.transAxes,
    ))
    header.text(0.03, 0.52, f"AgriRL: {algorithm} Results",
                transform=header.transAxes, fontsize=26, weight="bold", color="#ffffff")
    header.text(0.03, 0.2, "Adaptive Pest Management with Reinforcement Learning",
                transform=header.transAxes, fontsize=10, color="#e5f7ee")

    cards = [
        ("Mean Episode Reward", f"{row['mean_episode_reward']:.2f}", "avg return/episode", accent),
        ("Pest Reduction", f"{row['pest_reduction_pct']:.2f}%", "before vs after", accent),
        ("Health Gain", f"{row['health_improvement_pct']:.2f}%", "crop recovery", accent),
        ("Avg Treatment Intensity", f"{row['average_treatment_intensity']:.2f}", "0 to 3 scale", accent),
    ]

    card_positions = [
        [0.05, 0.77, 0.20, 0.10],
        [0.27, 0.77, 0.20, 0.10],
        [0.49, 0.77, 0.20, 0.10],
        [0.71, 0.77, 0.20, 0.10],
    ]

    for pos, (title, value, subtitle, color) in zip(card_positions, cards):
        ax = fig.add_axes(pos)
        add_card(ax, 0, 0, 1, 1, title, value, subtitle, color)

    left = fig.add_axes([0.05, 0.46, 0.42, 0.25])
    right = fig.add_axes([0.53, 0.46, 0.42, 0.25])

    treatment_labels = ["No", "Low", "Medium", "High"]
    treatment_vals = [
        row["treatment_pct_no_treatment"],
        row["treatment_pct_low_treatment"],
        row["treatment_pct_medium_treatment"],
        row["treatment_pct_high_treatment"],
    ]
    colors = ["#4CAF50", "#29B6F6", "#FFB74D", "#F06292"]
    left.bar(treatment_labels, treatment_vals, color=colors, edgecolor="#1f2937", linewidth=0.8)
    left.set_title("Treatment Distribution", fontsize=14, weight="bold", color="#1f2937")
    left.set_ylim(0, 100)
    left.set_ylabel("Usage (%)")
    left.grid(axis="y", linestyle="--", alpha=0.3)

    pest_before = row["mean_pest_before"]
    pest_after = row["mean_pest_after"]
    health_before = row["mean_health_before"]
    health_after = row["mean_health_after"]

    right.bar(["Before", "After"], [pest_before, pest_after], color=["#F6C667", accent], edgecolor="#1f2937", linewidth=0.8)
    right.set_title("Average Pest Damage", fontsize=14, weight="bold", color="#1f2937")
    right.set_ylabel("Pest (%)")
    right.grid(axis="y", linestyle="--", alpha=0.3)

    lower_left = fig.add_axes([0.05, 0.17, 0.42, 0.22])
    lower_right = fig.add_axes([0.53, 0.17, 0.42, 0.22])
    lower_left.bar(["Before", "After"], [health_before, health_after], color=["#B6E7B4", "#4CAF50"], edgecolor="#1f2937", linewidth=0.8)
    lower_left.set_title("Average Crop Health", fontsize=14, weight="bold", color="#1f2937")
    lower_left.set_ylabel("Health (%)")
    lower_left.grid(axis="y", linestyle="--", alpha=0.3)

    summary_data = [
        row["mean_episode_reward"],
        row["pest_reduction_pct"],
        row["health_improvement_pct"],
        row["treatment_changes_per_episode"],
    ]
    lower_right.bar(["Reward", "Pest\nReduction", "Health\nGain", "Treat\nChanges"], summary_data,
                    color=[accent, "#FFB74D", "#66BB6A", "#90CAF9"], edgecolor="#1f2937", linewidth=0.8)
    lower_right.set_title("Key Performance Signals", fontsize=14, weight="bold", color="#1f2937")
    lower_right.grid(axis="y", linestyle="--", alpha=0.3)

    bottom = fig.add_axes([0.05, 0.05, 0.90, 0.08])
    bottom.set_axis_off()
    bullets = [
        f"Episodes evaluated: {int(row['episodes'])}",
        f"Mean reward: {row['mean_episode_reward']:.2f} ± {row['std_episode_reward']:.2f}",
        f"Pest reduction: {row['pest_reduction_pct']:.2f}% | Health improvement: {row['health_improvement_pct']:.2f}%",
        f"Treatment changes per episode: {row['treatment_changes_per_episode']:.2f}",
    ]
    text = "  •  ".join(bullets)
    bottom.text(0.02, 0.45, text, fontsize=10, color="#1f2937", va="center")

    fig.savefig(OUT_DIR / save_name, dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def build_combined_poster():
    ddqn = load_row("DDQN")
    trpo = load_row("TRPO")

    fig = plt.figure(figsize=(20, 12), facecolor="#f4f1ea")
    gs = fig.add_gridspec(2, 2, left=0.05, right=0.95, top=0.92, bottom=0.06, wspace=0.18, hspace=0.22)

    header = fig.add_axes([0.05, 0.92, 0.90, 0.07])
    header.set_axis_off()
    header.text(0.02, 0.2, "AgriRL Algorithm Comparison Poster",
                transform=header.transAxes, fontsize=28, weight="bold", color="#1f2937")
    header.text(0.02, -0.1, "DDQN vs TRPO on held-out evaluation episodes",
                transform=header.transAxes, fontsize=12, color="#4b5563")

    for idx, (name, row, accent, bg, title_bg) in enumerate([
        ("DDQN", ddqn, "#f0ad4e", "#fff8ed", "#d97706"),
        ("TRPO", trpo, "#3aa3a3", "#eefaf7", "#0f766e"),
    ]):
        ax = fig.add_axes([0.06 + idx * 0.46, 0.14, 0.38, 0.72])
        ax.set_axis_off()
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02,rounding_size=0.03",
                                    facecolor=bg, edgecolor=accent, linewidth=2.5, transform=ax.transAxes))
        ax.text(0.05, 0.92, name, transform=ax.transAxes, fontsize=22, weight="bold", color=title_bg)
        ax.text(0.05, 0.82, f"Mean reward: {row['mean_episode_reward']:.2f}", transform=ax.transAxes, fontsize=12, color="#1f2937")
        ax.text(0.05, 0.74, f"Pest reduction: {row['pest_reduction_pct']:.2f}%", transform=ax.transAxes, fontsize=12, color="#1f2937")
        ax.text(0.05, 0.66, f"Health gain: {row['health_improvement_pct']:.2f}%", transform=ax.transAxes, fontsize=12, color="#1f2937")
        ax.text(0.05, 0.58, f"Avg treatment intensity: {row['average_treatment_intensity']:.2f}", transform=ax.transAxes, fontsize=12, color="#1f2937")

        action_labels = ["No", "Low", "Medium", "High"]
        action_vals = [
            row["treatment_pct_no_treatment"],
            row["treatment_pct_low_treatment"],
            row["treatment_pct_medium_treatment"],
            row["treatment_pct_high_treatment"],
        ]
        color_map = ["#4CAF50", "#29B6F6", "#FFB74D", "#F06292"]
        ax1 = fig.add_axes([0.12 + idx * 0.46, 0.46, 0.26, 0.18])
        ax1.bar(action_labels, action_vals, color=color_map, edgecolor="#1f2937", linewidth=0.8)
        ax1.set_ylim(0, 100)
        ax1.set_title("Treatment Mix", fontsize=11, weight="bold", color="#1f2937")
        ax1.grid(axis="y", linestyle="--", alpha=0.3)

        ax2 = fig.add_axes([0.12 + idx * 0.46, 0.22, 0.26, 0.18])
        ax2.bar(["Before", "After"], [row["mean_pest_before"], row["mean_pest_after"]], color=["#F7D18C", accent], edgecolor="#1f2937", linewidth=0.8)
        ax2.set_title("Pest Severity", fontsize=11, weight="bold", color="#1f2937")
        ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.savefig(OUT_DIR / "combined_algorithm_poster.png", dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    build_algorithm_poster("DDQN", "#f0ad4e", "#fffaf2", "#d97706", "ddqn_poster.png")
    build_algorithm_poster("TRPO", "#2aa3a3", "#f1fbfa", "#0f766e", "trpo_poster.png")
    build_combined_poster()
    print(f"Saved posters to: {OUT_DIR}")


if __name__ == "__main__":
    main()
