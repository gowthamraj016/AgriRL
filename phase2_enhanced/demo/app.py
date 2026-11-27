"""Streamlit dashboard for the actual AgriRL environment and saved agents."""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from agrirl_env import AgGymEnv
from phase2_enhanced.config import OUTPUT_ROOT
from phase2_enhanced.demo.components import field_figure, state_cards
from phase2_enhanced.demo.model_loader import available_models, load_model
from phase2_enhanced.demo.simulation_controller import SimulationController
from phase2_enhanced.evaluation.robustness_tests import SCENARIOS
from phase2_enhanced.visualization.dashboard_plots import (
    action_distribution, comparison_chart, reward_boxplot, robustness_chart,
)

st.set_page_config(page_title="AgriRL | Adaptive Pest Management", page_icon="🌱", layout="wide")
st.markdown(
    """<style>
    .stApp { background: #f6faf6; }
    [data-testid="stSidebar"] { background: #eaf3eb; }
    .hero { padding: 1.2rem 1.5rem; border-radius: 14px; color: white;
            background: linear-gradient(110deg,#174d35,#4c9463); margin-bottom: 1rem; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #dce8dd;
            padding: 0.8rem; border-radius: 10px; }
    </style>""",
    unsafe_allow_html=True,
)

st.sidebar.title("🌱 AgriRL")
page = st.sidebar.radio(
    "Navigate",
    ["Project Overview", "Interactive Simulation", "Algorithm Comparison",
     "Robustness Analysis", "Evaluation Reports"],
)


def heading(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def read_csv_if_present(path: Path) -> pd.DataFrame | None:
    if path.is_file():
        return pd.read_csv(path)
    return None


def overview() -> None:
    heading("Adaptive pest management", "A reproducible, simulation-based reinforcement-learning decision-support demonstration.")

    intro, quickstart = st.columns([1.5, 1])
    with intro:
        st.markdown(
            "**AgriRL** evaluates sequential treatment choices against pest pressure, crop condition, "
            "and environmental state. Treatments are simulated intensity levels—not chemical quantities "
            "or real-world application recommendations."
        )
        st.subheader("Reinforcement-learning workflow")
        st.markdown("### State → Agent → Treatment Action → Environment → Reward → Next State")
    with quickstart:
        st.info("Quick start: use the sidebar to switch pages and compare model behavior across scenarios.")
        st.code(
            "python -m phase2_enhanced.experiments.run_evaluation\n"
            "python -m phase2_enhanced.experiments.run_robustness",
            language="bash",
        )

    left, right = st.columns(2)
    with left:
        st.subheader("AgGym state (9 normalized features)")
        st.write(
            "Pest damage, crop health, crop stress, temperature, humidity, soil moisture, "
            "NDVI, crop growth stage, and pest-hotspot indicator."
        )
    with right:
        st.subheader("Available treatments")
        st.dataframe(pd.DataFrame(
            [{"Action": action, "Treatment": name,
              "Simulated treatment cost": AgGymEnv.TREATMENT_COST[action]}
             for action, name in AgGymEnv.ACTION_NAMES.items()]
        ), hide_index=True, width="stretch")

    st.subheader("Available trained checkpoints")
    checkpoint_rows = []
    for algorithm, model_path in available_models().items():
        checkpoint_rows.append({"Algorithm": algorithm, "Checkpoint": str(model_path.relative_to(PROJECT_ROOT))})
    if checkpoint_rows:
        st.dataframe(pd.DataFrame(checkpoint_rows), hide_index=True, width="stretch")
    else:
        st.warning("No compatible trained model checkpoints were detected yet. Train a model before running interactive simulation.")

    st.subheader("Dashboard sections")
    st.markdown(
        "- **Interactive Simulation**: step through real AgGymEnv transitions with a loaded policy.\n"
        "- **Algorithm Comparison**: compare reward and treatment trade-offs from evaluation outputs.\n"
        "- **Robustness Analysis**: assess controlled starting conditions across stress scenarios.\n"
        "- **Evaluation Reports**: inspect saved CSV/JSON reports and generated figures."
    )

    st.caption("A2C is included as an optional available checkpoint. All simulation actions and rewards come from the loaded model and env.step().")


def simulation() -> None:
    models = available_models()
    if not models:
        st.error("No compatible trained model checkpoints were found.")
        return
    heading("Interactive simulation", "Step through real AgGymEnv transitions with a saved policy.")
    algorithms = list(models)
    algorithm = st.sidebar.selectbox("Algorithm", algorithms)
    model_path = models[algorithm]
    st.sidebar.selectbox("Available checkpoint", [str(model_path)], format_func=lambda _: model_path.name)
    scenario_options = ["Random evaluation-dataset state", *SCENARIOS.keys()]
    scenario = st.sidebar.selectbox("Initial scenario", scenario_options)
    seed = st.sidebar.number_input("Reset seed", min_value=0, value=42, step=1)
    initial_state = None if scenario == scenario_options[0] else SCENARIOS[scenario]

    controller = st.session_state.get("controller")
    if controller is None or controller.algorithm != algorithm or controller.seed != int(seed):
        if controller is not None:
            controller.close()
        try:
            controller = SimulationController(algorithm, int(seed))
            st.session_state.controller = controller
            controller.reset(initial_state)
            st.session_state.scenario = scenario
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            st.error(f"Could not initialize {algorithm}: {exc}")
            return
    elif st.session_state.get("scenario") != scenario:
        controller.reset(initial_state)
        st.session_state.scenario = scenario

    current = dict(controller.env.state) if controller.observation is not None else controller.reset(initial_state)
    st.caption(f"**Agent:** {algorithm} · **Checkpoint:** `{model_path.name}` · **Scenario:** {scenario} · deterministic policy")
    cols = st.columns(3)
    for (label, value), col in zip(state_cards(current).items(), cols * 3):
        col.metric(label, value)
    st.plotly_chart(field_figure(current), width="stretch")

    reset_col, step_col, episode_col = st.columns(3)
    if reset_col.button("Reset episode", width="stretch"):
        current = controller.reset(initial_state)
        st.rerun()
    if step_col.button("Execute one step", disabled=controller.done, width="stretch"):
        controller.step()
        st.rerun()
    if episode_col.button("Run full episode", disabled=controller.done, width="stretch"):
        controller.run_episode()
        st.rerun()

    if controller.history:
        latest = controller.history[-1]
        st.subheader(f"Latest transition · step {latest['step']}")
        st.write(
            f"**Action:** {latest['action']} — {latest['action_name']} · "
            f"**Reward:** {latest['reward']:.3f} · "
            f"**Pest:** {latest['previous_state']['pest_damage']:.1f}% → {latest['state']['pest_damage']:.1f}% · "
            f"**Crop health:** {latest['previous_state']['crop_health']:.1f}% → "
            f"{latest['state']['crop_health']:.1f}% · **Simulated treatment cost:** {latest['treatment_cost']:.1f}"
        )
        st.write({
            "Pest-control benefit": latest["pest_control_benefit"],
            "Crop-health benefit": latest["crop_health_benefit"],
            "Excessive-treatment penalty": latest["excessive_penalty"],
            "Untreated-pest penalty": latest["untreated_penalty"],
        })
        st.dataframe(pd.DataFrame(controller.history), width="stretch")
    if controller.done:
        st.success(f"Episode finished after {len(controller.history)} steps.")
    st.info("Use one-step mode to pause naturally between transitions; a full episode is capped by the environment's 25-step limit.")


def comparison() -> None:
    heading("Algorithm comparison", "Compare outcomes and treatment trade-offs from saved evaluation data.")
    path = OUTPUT_ROOT / "evaluations" / "episode_results.csv"
    data = read_csv_if_present(path)
    if data is None:
        st.info("No Phase 2 evaluation is available yet. Run `python -m phase2_enhanced.experiments.run_evaluation` from the AgriRL project directory.")
        legacy = PROJECT_ROOT / "all_comparison" / "evaluation_episodes.csv"
        data = read_csv_if_present(legacy)
        if data is not None:
            st.caption("Showing the existing Phase 1 all_comparison episode data; run Phase 2 evaluation for the expanded metrics.")
            data = data.rename(columns={
                "reward": "episode_reward", "init_pest": "initial_pest_damage",
                "final_pest": "final_pest_damage", "init_health": "initial_crop_health",
                "final_health": "final_crop_health",
            })
            if {"initial_pest_damage", "final_pest_damage"}.issubset(data.columns):
                initial = data["initial_pest_damage"]
                data["pest_damage_reduction_pct"] = (
                    (initial - data["final_pest_damage"]) / initial.replace(0, float("nan")) * 100
                )
            if {"initial_crop_health", "final_crop_health"}.issubset(data.columns):
                initial = data["initial_crop_health"]
                data["crop_health_improvement_pct"] = (
                    (data["final_crop_health"] - initial) / initial.replace(0, float("nan")) * 100
                )
    if data is None or data.empty or not {"algorithm", "episode_reward"}.issubset(data.columns):
        st.warning("No compatible episode-level comparison data was found.")
        return
    summary_path = OUTPUT_ROOT / "evaluations" / "algorithm_comparison.csv"
    summary = read_csv_if_present(summary_path)
    if summary is not None and not summary.empty:
        metrics = [
            ("mean_episode_reward", "Mean episode reward", "Reward"),
            ("mean_pest_damage_reduction_pct", "Pest damage reduction", "%"),
            ("mean_crop_health_improvement_pct", "Crop-health improvement", "%"),
            ("mean_average_treatment_intensity", "Treatment intensity (0–3)", "Mean action index"),
            ("mean_episode_length", "Episode length", "Steps"),
            ("training_duration_seconds", "Training duration", "Seconds"),
        ]
        for offset in range(0, len(metrics), 3):
            metric_cols = st.columns(3)
            for col, (metric, title, unit) in zip(metric_cols, metrics[offset:offset + 3]):
                if metric in summary and summary[metric].notna().any():
                    col.plotly_chart(comparison_chart(summary, metric, title, unit), width="stretch")
        st.dataframe(summary, hide_index=True, width="stretch")

        evaluation_summary_path = OUTPUT_ROOT / "evaluations" / "evaluation_summary.json"
        if evaluation_summary_path.is_file():
            saved_summaries = json.loads(evaluation_summary_path.read_text(encoding="utf-8"))
            convergence_rows = []
            for agent, details in saved_summaries.items():
                for record in details.get("training", {}).get("training_log", []):
                    convergence_rows.append({
                        "algorithm": agent,
                        "timestep": record.get("timestep"),
                        "reward_moving_avg": record.get("reward_moving_avg"),
                    })
            if convergence_rows:
                convergence = pd.DataFrame(convergence_rows)
                st.plotly_chart(
                    px.line(convergence, x="timestep", y="reward_moving_avg",
                            color="algorithm", title="Training reward convergence (25-episode rolling mean)")
                    .update_layout(template="plotly_white", xaxis_title="Training timestep",
                                   yaxis_title="Moving-average reward"),
                    width="stretch",
                )
    st.plotly_chart(reward_boxplot(data), width="stretch")
    transition_path = OUTPUT_ROOT / "evaluations" / "transition_results.csv"
    transitions = read_csv_if_present(transition_path)
    if transitions is None:
        transitions = read_csv_if_present(PROJECT_ROOT / "all_comparison" / "evaluation_results.csv")
        if transitions is not None:
            transitions = transitions.rename(columns={"treatment_name": "action_name"})
    if transitions is not None and {"algorithm", "action_name"}.issubset(transitions.columns):
        st.plotly_chart(action_distribution(transitions), width="stretch")
    st.dataframe(data.groupby("algorithm").agg(
        episode_reward_mean=("episode_reward", "mean"),
        episode_reward_std=("episode_reward", "std"),
        episodes=("episode_reward", "count"),
    ).reset_index(), hide_index=True, width="stretch")
    st.caption("No single overall winner is declared: reward, pest reduction, crop health, and treatment intensity are separate objectives.")


def robustness() -> None:
    heading("Robustness analysis", "Controlled initial conditions use existing state variables and hold scenario settings constant across policies.")
    path = OUTPUT_ROOT / "robustness" / "robustness_results.csv"
    data = read_csv_if_present(path)
    if data is None or data.empty:
        st.info("No robustness results found. Run `python -m phase2_enhanced.experiments.run_robustness`.")
        return
    scenario = st.selectbox("Scenario", sorted(data["scenario"].unique()))
    selected = data[data["scenario"] == scenario]
    metric = st.selectbox("Outcome", ["episode_reward", "pest_damage_reduction_pct",
                                      "crop_health_improvement_pct", "average_treatment_intensity"])
    st.plotly_chart(robustness_chart(selected, metric), width="stretch")
    st.dataframe(selected, hide_index=True, width="stretch")


def reports() -> None:
    heading("Evaluation reports", "Download reproducible Phase 2 episode data, transitions, summaries, and generated figures.")
    files = [
        OUTPUT_ROOT / "evaluations" / "episode_results.csv",
        OUTPUT_ROOT / "evaluations" / "transition_results.csv",
        OUTPUT_ROOT / "evaluations" / "algorithm_comparison.csv",
        OUTPUT_ROOT / "evaluations" / "evaluation_summary.json",
        OUTPUT_ROOT / "robustness" / "robustness_results.csv",
        OUTPUT_ROOT / "reports" / "evaluation_report.md",
    ]
    for path in files:
        if path.is_file():
            st.download_button(
                f"Download {path.name}", data=path.read_bytes(), file_name=path.name,
                mime="application/json" if path.suffix == ".json" else (
                    "text/csv" if path.suffix == ".csv" else "text/markdown"
                ),
                key=str(path),
            )
            if path.suffix == ".csv":
                with st.expander(f"View {path.name}"):
                    st.dataframe(pd.read_csv(path), width="stretch")
            elif path.suffix == ".json":
                with st.expander(f"View {path.name}"):
                    st.json(json.loads(path.read_text(encoding="utf-8")))
        else:
            st.caption(f"Not generated yet: {path.name}")
    plots = sorted((OUTPUT_ROOT / "plots").glob("*.png"))
    if plots:
        st.subheader("Generated figures")
        for path in plots:
            st.image(str(path), caption=path.name, width="stretch")
            st.download_button(f"Download {path.name}", path.read_bytes(), file_name=path.name,
                               mime="image/png", key=f"plot-{path.name}")
    else:
        st.caption("No Phase 2 plots generated yet.")


if page == "Project Overview":
    overview()
elif page == "Interactive Simulation":
    simulation()
elif page == "Algorithm Comparison":
    comparison()
elif page == "Robustness Analysis":
    robustness()
else:
    reports()
