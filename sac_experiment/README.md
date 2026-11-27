# SAC Experiment

This folder contains the SAC implementation and its artifacts for the original
AgriRL environment. AgGym exposes four discrete treatment choices, while
Stable-Baselines3 SAC requires continuous actions. `sac_discrete_adapter.py`
maps SAC's four-dimensional action to one of the environment's treatment
choices by selecting its maximum component.

The shared environment and plotting/evaluation logic remain in the project
root. SAC checkpoints, logs, summaries, evaluation CSVs, and plots stay in this
experiment folder.

From the AgriRL project root, run:

```powershell
python .\sac_experiment\train_sac.py
python .\sac_experiment\evaluate_compare.py --episodes 60
python .\sac_experiment\demo.py
python .\sac_experiment\visual_simulation.py
```

Training defaults to 60,000 timesteps. For a quick smoke test, pass
`--timesteps 1200`. The existing model currently in `models\agrirl_sac.zip`
was trained for only 1,200 timesteps and is not suitable for judging policy
performance; train a full run before relying on its recommendations.

Folder layout:

```text
sac_experiment\
  logs\training_log.csv
  models\agrirl_sac.zip
  results\training_summary.json
  results\evaluation_*.csv
  results\plots\
```
