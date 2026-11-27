# TRPO Experiment

This experiment keeps TRPO outputs separate from the existing PPO and A2C artifacts. It uses the shared `agrirl_env.py` and `agriculture_dataset.csv` from the project root. TRPO is provided by `sb3-contrib`.

## Run

From the project root:

```powershell
python trpo_experiment/train_trpo.py
python ddqn_experiment/train_ddqn.py
python trpo_experiment/evaluate_compare.py
python trpo_experiment/visual_simulation.py
```

Train PPO, TRPO, and DDQN before running the comparison. Each trainer uses 60,000 timesteps and seed 42. Evaluation runs the three policies on the same 60 held-out reset seeds, starting at 10001. It writes transition and episode CSVs, JSON metrics, a comparison CSV, combined graphs, and individual algorithm graphs under the project-root `all_comparison/` directory. A2C is not included.

The visualization accepts the same initial-field overrides as the A2C experiment, for example:

```powershell
python trpo_experiment/visual_simulation.py --seed 10001 --pest 68 --health 55 --temperature 30 --humidity 72 --soil-moisture 38 --ndvi 0.48 --growth-stage 3 --hotspots 1
```

The comparison evaluates policies in the project's simulated environment; it is not evidence of field effectiveness.
