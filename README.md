# AgriRL

AgriRL is a research environment for agricultural pest management using PPO, TRPO, and DDQN. It simulates crop health, pest damage, weather, and treatment costs to compare agent strategies across growing seasons. Results are simulated, not field measurements.

## Project contents

- `agrirl_env.py`: Gymnasium-compatible agricultural environment.
- `train_ppo.py`, `trpo_experiment/`, `ddqn_experiment/`, and `phase2_enhanced/`: training and evaluation implementations.
- `models/` and experiment `models/` folders: saved policy checkpoints.
- `requirements.txt`: base Python dependencies.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
```

The local `agriculture_dataset.csv`, virtual environments, logs, and generated result files are intentionally excluded from Git. Provide any required dataset locally before running workflows that use it. Check each experiment directory's README for its algorithm-specific instructions.
