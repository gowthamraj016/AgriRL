# DDQN Experiment

This experiment trains a Double Deep Q-Network on the shared AgriRL environment. It keeps model weights, training logs, and metadata separate from the PPO, A2C, and TRPO artifacts. DDQN uses the online network to select the next action and the target network to evaluate it.

## Run

From the project root:

```powershell
python ddqn_experiment/train_ddqn.py
python trpo_experiment/evaluate_compare.py
```

Training uses 60,000 timesteps and seed 42. Before evaluating, train PPO and TRPO as well. The shared evaluator compares PPO, TRPO, and DDQN on identical held-out episode seeds and writes aggregate comparison files under the project-root `all_comparison/` directory. It also saves DDQN-only transitions, episode metrics, a summary CSV, and individual A-G graphs under this folder's `results/` directory. A2C is excluded from this comparison.

The comparison measures behavior in the project's simulated environment; it is not evidence of field effectiveness.
