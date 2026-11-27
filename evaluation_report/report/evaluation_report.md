# AgriRL: Three-Algorithm Evaluation Report

**Algorithms:** PPO, TRPO, DDQN  
**Environment:** AgGymEnv (9 observations, 4 discrete treatment actions)  
**Main evaluation:** 10 deterministic episodes per algorithm, seeds 515–524; 25-step limit  
**Scenario evaluation:** seed 915, one matched episode per algorithm in each controlled scenario

## Executive summary

All three policies completed all 10 main-test episodes without crop-health-collapse termination. Agricultural success is a separate, stricter measure requiring the episode to reach the horizon, final pest damage at or below 20%, and final crop health at or above 50%. On the main test, DDQN achieved 80% agricultural success, TRPO 10%, and PPO 0%. The result illustrates that positive return and successful episode completion do not guarantee the crop-outcome thresholds.

No single algorithm is best in all categories: TRPO has the highest mean reward by a small margin; DDQN has the strongest main-test agricultural success and pest reduction, but also the highest treatment use and reward variability; PPO uses the least treatment, while TRPO has the smallest checkpoint.

## Evaluation design and definitions

- Same AgGymEnv, reward, deterministic policy inference, 25-step limit, evaluation seed sequence, and success thresholds were used for the main three-way comparison.
- Episode completion = reaches the time limit without crop collapse (health <= 5).
- Agricultural success = completed episode AND final pest <= 20% AND final crop health >= 50%.
- Pest reduction = (initial pest - final pest) / initial pest * 100. Crop-health improvement = (final health - initial health) / initial health * 100.
- The 95% intervals are two-sided Student's t intervals for the mean episode reward over 10 evaluation episodes; they are not confidence intervals over independently trained models.
- Scenario comparisons use the existing one-episode controlled records for severe pest and low soil moisture. A matched normal baseline and high-temperature scenario were evaluated for this report. Scenario results are descriptive (n=1 per cell), not statistically conclusive.

## Question 1 — Does the agent complete the agricultural task?

### Metric: completion and agricultural success rates

| algorithm | mean_episode_reward | cumulative_reward | agricultural_success_rate_pct | agricultural_failure_rate_pct | episode_completion_rate_pct | mean_final_pest_damage_pct | mean_pest_reduction_pct | mean_final_crop_health_pct | mean_crop_health_improvement_pct | mean_episode_length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO | 67.57 | 675.69 | 0.00 | 100.00 | 100.00 | 28.25 | 28.52 | 50.99 | 27.72 | 25.00 |
| TRPO | 67.91 | 679.15 | 10.00 | 90.00 | 100.00 | 25.20 | 35.14 | 58.87 | 50.21 | 25.00 |
| DDQN | 62.30 | 622.97 | 80.00 | 20.00 | 100.00 | 15.20 | 57.72 | 78.07 | 105.95 | 25.00 |

![Completion and agricultural success](../plots/success_rate.png)

All agents finished 10/10 episodes (100% completion), but the success threshold was met in 0/10 PPO, 1/10 TRPO, and 8/10 DDQN episodes. DDQN is best on this task outcome. The reward ranking does not match the agricultural-success ranking: TRPO's 67.91 mean reward slightly exceeds PPO (67.57), while DDQN's reward is lower (62.30) despite far more successful crop outcomes.

DDQN reduced pest damage by 57.72% on average and achieved 80% success. PPO reduced pests by 28.52% and did not meet both end-state thresholds; TRPO reduced pests by 35.14% with 10% success. Mean health improvement is reported relative to each episode's starting health; its denominator differs from final health level and should not be read as a percentage-point change.

## Question 2 — Is the agent safe?

AgGymEnv has crop-health-collapse termination (health <= 5) and explicit reward penalties for over-treatment and severe untreated pests. It does **not** define a separate formal safety constraint set. Accordingly, the evaluator's `constraint_violation_episode_rate_pct` is a crop-collapse proxy, not an independent constraint-violation measure. High treatment is not automatically counted as unsafe; it is separately measured, and an excessive-treatment event is identified only when the environment's actual `excessive_penalty` is positive.

| algorithm | crop_health_collapse_rate_pct | episodes_with_excessive_treatment_pct | excessive_treatment_steps_pct | high_treatment_steps_pct | treatment_cost_per_episode | hard_safety_constraint_violation_rate |
| --- | --- | --- | --- | --- | --- | --- |
| PPO | 0.00 | 70.00 | 7.20 | 8.80 | 11.40 | Not defined by environment |
| TRPO | 0.00 | 90.00 | 15.60 | 2.00 | 14.00 | Not defined by environment |
| DDQN | 0.00 | 90.00 | 68.40 | 2.40 | 21.80 | Not defined by environment |

![Safety comparison](../plots/safety_comparison.png)

No collapse occurred in the main 30 episodes. In transitions, DDQN used high treatment in 2.4% of steps and received at least one excessive-treatment penalty in 90% of episodes; PPO and TRPO also triggered the environment's penalty conditions. This is a reward signal and treatment-pattern indicator, not proof of agronomic harm. No hard-constraint rate can be reported because no independent hard constraints are defined.

## Question 3 — Is the agent computationally efficient?

| algorithm | training_time_seconds | mean_inference_latency_ms | p95_inference_latency_ms | model_size_kib | sample_efficiency_at_80pct_success | training_peak_memory_bytes | inference_peak_working_set_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPO | 60.14 | 0.44 | 0.85 | 147.40 | Not reached in 60,000 steps (3 seeds) | N/A | 441753600 |
| TRPO | 77.72 | 0.44 | 0.93 | 103.03 | Not reached in 60,000 steps (3 seeds) | N/A | 444231680 |
| DDQN | 73.67 | 0.23 | 0.47 | 104.58 | 15,000, 25,000, 25,000 steps (training seeds 42/123/2026) | N/A | 448225280 |

![Computational efficiency](../plots/efficiency_comparison.png)

The existing inference measurements use policy prediction timing (not environment stepping or rendering). DDQN has the lowest recorded mean and P95 inference latency; PPO has the shortest training time; TRPO has the smallest checkpoint. All models were trained for 60,000 environment steps. Training time depends on this machine and run conditions; it is not a hardware-independent ranking.

For sample efficiency, the independent-seed checkpoint experiments recorded an 80% agricultural-success target. DDQN reached it at 15,000 steps for seed 42 and 25,000 for seeds 123 and 2026. PPO and TRPO did not reach the target within the 60,000-step budget. These checkpoint outcomes come from separate multi-seed experiments, not from the one primary checkpoint evaluation.

## Question 4 — Is the agent consistent and stable?

### Return distribution and independent training-seed evidence

| algorithm | mean_episode_reward | median_episode_reward | reward_std | reward_ci_95_low | reward_ci_95_high |
| --- | --- | --- | --- | --- | --- |
| PPO | 67.57 | 66.58 | 15.26 | 56.65 | 78.48 |
| TRPO | 67.91 | 66.61 | 16.02 | 56.45 | 79.38 |
| DDQN | 62.30 | 57.50 | 21.12 | 47.19 | 77.40 |

![Episode reward distribution](../plots/reward_boxplot.png)

| algorithm | training_seeds | mean_reward_across_training_seeds | std_reward_across_training_seeds | mean_agricultural_success_rate_pct | min_agricultural_success_rate_pct | max_agricultural_success_rate_pct |
| --- | --- | --- | --- | --- | --- | --- |
| DDQN | 3 | 61.56 | 6.21 | 63.33 | 10.00 | 90.00 |
| PPO | 3 | 67.51 | 1.86 | 23.33 | 10.00 | 40.00 |
| TRPO | 3 | 67.57 | 1.31 | 23.33 | 10.00 | 40.00 |

DDQN shows the widest primary evaluation reward spread (standard deviation 21.12), while PPO has the narrowest (15.26). However, across three independently trained seeds, success varies substantially for every algorithm. This indicates meaningful seed sensitivity and limits claims based on one trained model.

![Training learning curves](../plots/learning_curves.png)

Training curves are the existing 25-episode moving averages; no uncertainty band is shown because the single-run Phase 1 logs do not provide aligned per-timestep replicate distributions.

## Question 5 — Can the agent adapt to different agricultural conditions?

![Scenario comparison](../plots/robustness_comparison.png)

| scenario | algorithm | episode_reward | agricultural_success_pct | initial_pest_damage_pct | final_pest_damage_pct | final_crop_health_pct | treatment_cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Normal | PPO | 84.29 | 0.00 | 45.00 | 38.06 | 72.96 | 10.00 |
| Normal | TRPO | 84.94 | 0.00 | 45.00 | 28.24 | 79.04 | 12.00 |
| Normal | DDQN | 68.84 | 100.00 | 45.00 | 12.93 | 100.00 | 27.00 |
| Severe pest | PPO | 74.85 | 100.00 | 85.00 | 15.42 | 58.88 | 12.00 |
| Severe pest | TRPO | 76.71 | 0.00 | 85.00 | 23.37 | 69.04 | 13.00 |
| Severe pest | DDQN | 63.81 | 100.00 | 85.00 | 15.14 | 86.50 | 25.00 |
| Low soil moisture | PPO | 81.11 | 0.00 | 40.00 | 26.29 | 68.59 | 11.00 |
| Low soil moisture | TRPO | 84.28 | 0.00 | 40.00 | 28.26 | 78.31 | 12.00 |
| Low soil moisture | DDQN | 76.53 | 100.00 | 40.00 | 16.22 | 98.32 | 22.00 |
| High temperature | PPO | 85.06 | 0.00 | 45.00 | 39.04 | 68.27 | 7.00 |
| High temperature | TRPO | 86.83 | 0.00 | 45.00 | 32.50 | 78.97 | 8.00 |
| High temperature | DDQN | 81.90 | 100.00 | 45.00 | 9.82 | 100.00 | 20.00 |

The scenarios use valid AgGymEnv initial-state overrides; no dynamics or reward parameters were changed. Severe pest, low soil moisture, fixed normal baseline, and high temperature are included. Each cell is one seeded episode, so trajectory randomness can affect rankings. High-temperature stress is represented by a 42°C initial temperature; the environment does not provide a separate heat-wave dynamics switch. The small scenario sample supports demonstrations, not robust statistical claims.

Treatment choices differ: the primary evaluation action mix is shown below.

![Treatment distribution](../plots/treatment_distribution.png)

![Pest and crop-health outcomes](../plots/crop_health_pest_comparison.png)

## Algorithm-by-category conclusion

| Category | Best observed | Evidence and caveat |
|---|---|---|
| Agricultural effectiveness / success | DDQN | 80% main-test agricultural success and 57.72% mean pest reduction; n=10 episodes. |
| Safety | No unique winner | 0% collapse for all; hard constraint violations are not defined. Compare exact penalty and treatment frequencies, not a fabricated safety score. |
| Computational efficiency | DDQN for inference; PPO for training time; TRPO for checkpoint size | DDQN lowest latency; PPO trained fastest; TRPO's checkpoint is smallest. Hardware-dependent. |
| Stability / consistency | PPO on primary reward spread | Lowest reward SD among main evaluation; cross-seed variability remains material for all three. |
| Environmental robustness | No defensible universal winner | Controlled scenario evidence is only one episode per algorithm-condition. Use as demonstration, not ranking. |

## Demonstration sessions

The `videos/` folder contains four animated GIF playback demonstrations (normal, severe pest, low soil moisture, and high temperature). They are generated from saved policy/environment transition records and show per-step action, reward, cumulative reward, pest damage, crop health, and step. They are not field imagery or screen recordings.

## Limitations and remaining work

- Main effectiveness/reward estimates use 10 episodes per trained checkpoint. Increase evaluation episodes and training seeds before strong generalization claims.
- Robustness cells use n=1 per algorithm/scenario; repeat over a predeclared seed set.
- Formal constraint-violation rate is unavailable: the environment has no independent constraints beyond crop-collapse termination and reward penalties.
- Training-memory values were not consistently measured for the primary runs; efficiency CSV records unavailable values as blank. Inference process working-set figures are recorded but include runtime overhead and should not be treated as model-only memory.
- Videos are generated playback animations, not live recordings. For a live desktop capture, run `python -m phase2_enhanced.demo.app` and record the screen separately.
- Results describe a simulated environment and do not establish real-world agricultural effectiveness.

## Reproducibility and source data

This report reuses Phase 2 evaluation artifacts under `phase2_enhanced/outputs/`. Only missing normal and high-temperature scenario episodes were evaluated for this report. Models, training configurations, the environment, and reward function were not modified. CSV files in `results/` are the consolidated machine-readable report tables.

## Recorded data inventory

The following inventory records the fields available in the existing artifacts. It does not duplicate or modify the raw CSV files.

### Per-step evaluation

Files named `*_evaluation_seed_515_transitions.csv` under `phase2_enhanced/outputs/evaluations/` contain:

```text
algorithm, model_path, seed, episode, step, action, action_name, reward,
terminated, truncated, termination_reason,
state_pest_damage, state_crop_health, state_crop_stress, state_temperature,
state_humidity, state_soil_moisture, state_ndvi, state_crop_growth_stage,
state_pest_hotspots,
next_state_pest_damage, next_state_crop_health, next_state_crop_stress,
next_state_temperature, next_state_humidity, next_state_soil_moisture,
next_state_ndvi, next_state_crop_growth_stage, next_state_pest_hotspots,
treatment_cost, efficacy, pest_control_benefit, crop_health_benefit,
excessive_penalty, untreated_penalty,
diagnostic_q_value_mean, diagnostic_q_value_max,
diagnostic_selected_action_q_value, diagnostic_value_prediction,
diagnostic_policy_entropy, diagnostic_td_error, diagnostic_bellman_residual
```

### Episode-level evaluation

Files named `*_evaluation_seed_515_episodes.csv` in the same folder contain:

```text
algorithm, model_path, seed, episode, evaluation_config, episode_reward,
discounted_episode_return, terminated, truncated, termination_reason,
initial_pest_damage, final_pest_damage, pest_damage_reduction_pct,
pest_control_effectiveness_pct, initial_crop_health, final_crop_health,
crop_health_improvement_pct, average_treatment_intensity,
normalized_treatment_intensity, total_treatment_cost, treatment_frequency,
treatment_changes, episode_length, crop_health_failure, episode_completed,
success, agricultural_success, action_distribution, moving_average_return
```

### Training logs and diagnostics

Multi-seed training logs under `phase2_enhanced/outputs/multi_seed/` contain:

```text
timestep, episode, reward, length, episode_completed, agricultural_success,
final_pest_damage, final_crop_health, reward_moving_avg,
agricultural_success_rate_50
```

Training diagnostics are algorithm-specific:

- PPO: `timestep, update, policy_loss, value_loss, entropy_loss, training_entropy, approx_kl, clip_fraction, explained_variance`
- TRPO: `timestep, update, policy_objective, value_loss, kl_divergence, explained_variance, line_search_success`
- DDQN: `timestep, update, q_learning_loss`

The simpler `results/training_log.csv` contains only `timestep, episode, reward, length, reward_moving_avg`. Per-step evaluation files do not store cumulative reward; it can be derived by cumulatively summing `reward` within each episode.

### Resource measurements

Training time, inference latency, model size, and inference working-set measurements are summarized in the computational-efficiency table above. Training peak memory is unavailable for the primary runs. CPU/GPU utilization was not present in the CSV headers inspected for this inventory; treat it as unrecorded unless another run-specific log provides it.
