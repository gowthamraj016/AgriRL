# A2C Experiment

This experiment keeps A2C outputs separate from the existing PPO artifacts. It uses the shared `agrirl_env.py` and `agriculture_dataset.csv` from the project root.

## Run

From the project root:

```powershell
python a2c_experiment/train_a2c.py
python a2c_experiment/evaluate_compare.py
python a2c_experiment/visual_simulation.py
```

Optional field values can be set on the simulation command. Any omitted values are taken from the seeded held-out field row:

```powershell
python a2c_experiment/visual_simulation.py --seed 10001 --pest 68 --health 55 --temperature 30 --humidity 72 --soil-moisture 38 --ndvi 0.48 --growth-stage 3 --hotspots 1
```

Available overrides are `--pest`, `--health`, `--stress`, `--temperature`, `--humidity`, `--soil-moisture`, `--ndvi`, `--growth-stage`, and `--hotspots`. If only health or stress is given, the other is derived so they sum to 100.

Training uses 60,000 timesteps and seed 42. Evaluation runs A2C and the existing PPO model on the same 60 held-out reset seeds, starting at 10001. It writes transition and episode CSVs, JSON metrics, a PPO/A2C comparison CSV, seven evaluation plots, and a comparison dashboard under this folder's `results/` directory.

The comparison evaluates policies in the project's simulated environment; it is not evidence of field effectiveness.