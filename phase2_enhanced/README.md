# AgriRL Phase 2

Phase 2 adds reproducible, model-backed evaluation, agricultural robustness experiments, saved reports, and a Streamlit demonstration. It reuses the Phase 1 `AgGymEnv`, dataset, trained checkpoints, and training logs; it does not change environment dynamics or the reward function.

## Existing environment and model audit

`AgGymEnv` loads and preprocesses `agriculture_dataset.csv`; its observation is nine normalized features in `[0, 1]`: pest damage, crop health, crop stress, temperature, humidity, soil moisture, NDVI, growth stage, and pest-hotspot flag. It has four discrete treatment actions (none, low, medium, high), simulated costs of 0–3, a 25-step time limit, and crop-collapse termination at health `<= 5`. `reset(options={"initial_state": ...})` supports controlled, reproducible starting conditions. Environment transitions include stochastic weather/NDVI drift; identical starting conditions and seeds therefore control the initial state, but action-dependent random branches mean later trajectories need not remain identical between agents.

Loadable checkpoints registered by Phase 2:

| Algorithm | Phase 1 checkpoint | Loader |
|---|---|---|
| PPO | `models\agrirl_ppo_improved.zip` | Stable-Baselines3 `PPO` |
| TRPO | `trpo_experiment\models\agrirl_trpo.zip` | SB3-Contrib `TRPO` |
| DDQN | `ddqn_experiment\models\agrirl_ddqn.zip` | Stable-Baselines3 `DQN` for greedy inference |
| A2C (optional) | `a2c_experiment\models\agrirl_a2c.zip` | Stable-Baselines3 `A2C` |

The Phase 1 `results\ppo_agrirl_model.zip` checkpoint has an 8-element observation space and is incompatible with the current 9-element environment; it is deliberately not selected. The registered PPO checkpoint is the compatible `models\agrirl_ppo_improved.zip`. DDQN inference uses the DQN loader because its Double-DQN distinction is in the training update; its saved greedy Q-network is compatible with DQN inference.

The Phase 1 training logs provide episode reward, length, timestep, and moving average for all four algorithms. They do not provide transition-level TD errors, value loss, or explained variance; those metrics are reported as unavailable rather than estimated.

## Structure

```text
phase2_enhanced\
  config.py
  evaluation\       shared runner, reward/agricultural/policy/value/convergence metrics
  experiments\      evaluation, robustness, and multi-seed command-line entry points
  visualization\    saved matplotlib figures and report generation
  demo\             Streamlit application and simulation controller
  tests\            unittest coverage
  outputs\
    evaluations\ robustness\ multi_seed\ plots\ reports\
```

## Installation (Windows PowerShell)

Run commands from the AgriRL project directory (the directory containing `agrirl_env.py`). The existing `.venv` is used; Phase 2 adds only Streamlit and Plotly.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\phase2_enhanced\requirements_phase2.txt
```

The existing root `requirements.txt` supplies Gymnasium, SB3, SB3-Contrib, NumPy, pandas, and Matplotlib.

## Run evaluation

Evaluate PPO, TRPO, DDQN, and A2C deterministically for ten episodes per algorithm, from the evaluation dataset:

```powershell
python -m phase2_enhanced.experiments.run_evaluation
python -m phase2_enhanced.experiments.run_evaluation --algorithms PPO TRPO DDQN --episodes 20 --seed 123
```

The runner calls each model's actual `predict(..., deterministic=True)` and uses `AgGymEnv.step(action)` until termination/truncation. It writes one episode CSV, one step/transition CSV, an algorithm comparison CSV, and a JSON summary. Per-algorithm episode/transition/summary files are also retained.

## Metrics

- **Reward:** mean, median, standard deviation, min/max, cumulative return; per-episode return distribution.
- **Agricultural:** initial/final pest damage and crop health; percentage pest reduction and crop-health improvement (null when the initial denominator is zero); treatment action-index mean and normalized mean; actual simulated treatment cost from `info`; frequency, switches, episode length, collapse and truncation counts.
- **Policy/exploration:** action counts/frequencies, distinct actions, entropy, switches, and across-episode action-distribution consistency. Evaluation is deterministic. DDQN's configured training epsilon schedule is described separately and is not confused with greedy evaluation.
- **Value:** DDQN Q-value statistics and actor-critic value predictions/policy entropy when exposed by the loaded model. TD error, value loss, and explained variance are marked unavailable when unsupported or absent from logs.
- **Training/convergence:** existing episode reward/timestep/rolling-mean logs, duration, and completed episodes where metadata is present.
- **Robustness:** reward variability, worst episode, initial-state scenarios, and episode-level outcome metrics.

No aggregate “winner” is selected: reward, pest control, crop health, and treatment intensity are distinct objectives.

## Robustness scenarios

```powershell
python -m phase2_enhanced.experiments.run_robustness
python -m phase2_enhanced.experiments.run_robustness --algorithms PPO DDQN --scenarios low_pest high_pest pest_hotspot --episodes 3 --seed 42
```

The scenarios use only state fields exposed by the actual environment: low/moderate/high pest severity, low/high crop health, low/high soil moisture, high humidity, hotspot present, and early/late growth stage. Scenario definitions are valid initial states. Each algorithm receives the same scenario state and seed; action-driven randomness may still produce different subsequent trajectories.

## Multi-seed analysis

Each Phase 1 algorithm currently has a saved model trained with seed 42. A cross-training-seed analysis must not treat repeated evaluation episodes of one checkpoint as independent training seeds. Either supply a distinct checkpoint trained for every seed:

```powershell
python -m phase2_enhanced.experiments.run_multi_seed --algorithm PPO --seeds 42 123 2026 --models "42=.\models\agrirl_ppo_improved.zip" "123=.\phase2_enhanced\outputs\multi_seed\seed123\ppo.zip" "2026=.\phase2_enhanced\outputs\multi_seed\seed2026\ppo.zip"
```

Or train isolated seed-specific models with each existing Phase 1 training script and its unchanged hyperparameters (60000 timesteps by default):

```powershell
python -m phase2_enhanced.experiments.run_multi_seed --algorithm PPO --seeds 42 123 2026 --train
```

`--training-timesteps` optionally overrides only the requested total timesteps; algorithm hyperparameters remain those in the Phase 1 trainer. New models, logs, and summaries are stored under distinct `outputs\multi_seed\training_seed_<seed>\<algorithm>\` directories. Existing outputs are never overwritten. All seed models are evaluated on the same evaluation seed for a fair comparison. The command refuses cross-seed summaries when mappings are missing or point to the same checkpoint and writes per-seed evaluations plus mean/standard-deviation summaries.

## Interactive demo

```powershell
python -m streamlit run .\phase2_enhanced\demo\app.py
```

Navigate from the sidebar between the overview, interactive simulation, algorithm comparison, robustness analysis, and reports. The simulation offers one-step execution (natural pause), full episode, and reset controls. Its model action, reward, state transitions, and reward components are read from the real loaded policy and environment. The field heatmap is illustrative, with colors derived from the current simulated crop-health and pest state; it is not a measured spatial map.

## Outputs

- `outputs\evaluations\episode_results.csv`: one record per evaluated episode.
- `outputs\evaluations\transition_results.csv`: one record per actual environment transition, including before/after state and reward components.
- `outputs\evaluations\algorithm_comparison.csv`: one row per algorithm for supported aggregate metrics.
- `outputs\evaluations\evaluation_summary.json`: complete metrics, diagnostics, training logs, model path, and configuration.
- Per-algorithm CSV/JSON under `outputs\evaluations\`.
- `outputs\robustness\robustness_results.csv`: episode outcomes by controlled scenario and algorithm.
- `outputs\multi_seed\`: supplied-checkpoint evaluations and seed aggregates.
- `outputs\plots\`: reward, agricultural outcome, action, convergence, robustness, and multi-seed charts when applicable.
- `outputs\algorithm_comparison\`: PPO/TRPO/DDQN convergence, agricultural success, optimizer-loss, efficiency, and evaluation-matrix graphs generated from the saved three-seed results. Rebuild with `python -m phase2_enhanced.visualization.algorithm_comparison`.
- `outputs\reports\`: JSON and Markdown evaluation reports.

## Tests

From the project directory:

```powershell
python -m unittest discover -s .\phase2_enhanced\tests -v
```

Tests check environment contracts, reproducible controlled resets, all registered checkpoint loaders/predictions, saved evaluator outputs, and the real-environment simulation controller. They do not modify Phase 1 model files.

## Limitations and troubleshooting

- If a model is missing or fails to load, the evaluator reports the path/loader error; the dashboard lists only registered files that exist.
- The incompatible 8-observation PPO checkpoint is excluded; retrain it against the current environment before using it.
- The environment has no externally mutable transition-noise model, rainfall state, or spatial crop grid. Robustness therefore varies only supported starting-state fields; it does not invent altered dynamics.
- There is only one existing training seed per algorithm, so cross-training-seed claims require separate checkpoints. The multi-seed command requires each explicit mapping.
- Q-value means/maxima are predictions from the actual DDQN network; no TD error is inferred from them.
- If imports fail, activate the existing `.venv` and install the Phase 2 requirements above. Run module commands from the directory containing `agrirl_env.py` so project imports and dataset resolution remain stable.
