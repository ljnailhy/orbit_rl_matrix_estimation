# Experiment Roadmap

This document describes the follow-up experiment plan for the one-to-one orbital pursuit-evasion matrix-estimation project.

## 1. Overall Objective

The thesis experiment framework studies an incomplete-information orbital pursuit-evasion differential game. The pursuer does not know the evader's true cost matrix parameters. A reinforcement learning estimator predicts the unknown matrix parameters online, and the predicted matrices are passed into a finite-horizon zero-sum LQ differential-game Riccati controller.

The current representative baseline experiment is:

```text
experiments/01_DQN_R_LEO_main
```

It should remain as the first clean demonstration:

- LEO one-to-one pursuit-evasion.
- HCW relative orbital dynamics.
- Equal maximum acceleration for pursuer and evader.
- Evader follows nominal patrol motion first.
- Evader switches to evasive behavior after alert distance.
- DQN predicts fixed diagonal R_E.
- Static and GIF trajectory visualization use a +/-4 km encounter window.

Follow-up experiments are stored in grouped folders, not mixed with the representative baseline.

## 2. Directory Convention

All new experiments use this structure:

```text
experiments/
  01_DQN_R_LEO_main/
  01_fixed_matrix_prediction/
    R/
      DQN/
      PPO/
      TD3/
      00_task_summary/
    Q/
    S/
    RQ/
    RS/
    QS/
    RQS/
  02_mode_switching_prediction/
  03_noise_robustness/
  04_orbit_generalization/
```

For each algorithm under a task:

```text
Algorithm/
  01_model_and_training/
    model checkpoint
    train_log.json
    train_config.json
    experiment_manifest.json
  02_evaluation/
    comparison_summary.json
    comparison_bars.png
    training_curves.png
    detailed training plots
  03_visuals/
    algorithm_name/
      satellite_trajectories_ep1.png
      satellite_trajectories_ep1.gif
      relative_chase_ep1.png
      relative_chase_ep1.gif
      episode_diagnostics_ep1.png
      trajectory_ep1_metrics.json
      eval_summary.json
```

For each task, `00_task_summary` contains:

```text
task_training_summary.png
task_result_comparison.png
task_result_comparison.json
```

Important rule: compare algorithms only within the same prediction task. For example, `R_switch` compares DQN/PPO/TD3 and baselines for `R_switch` only. It is not mixed with `Q`, `S`, or `RQS`.

## 3. Algorithms

The reinforcement learning algorithms are:

- DQN: discrete candidate matrix-parameter prediction.
- PPO: continuous matrix-parameter prediction.
- TD3: continuous deterministic actor-critic matrix-parameter prediction.

CEM is no longer used in the main experiment plan.

The non-RL baselines are:

- fixed oracle: complete-information upper reference.
- zero: midpoint/zero-action degraded baseline.
- svsf_proxy: SVSF-style sliding-mode filtering proxy.
- lms_inverse: least-mean-square inverse estimator.
- mle_grid: grid maximum-likelihood-style estimator.

The goal is not to demand unrealistically perfect estimation, but the result cannot be too loose. A useful experiment should show that RL has clear value:

- RL relative matrix error should be clearly lower than zero and usually lower than statistical/SVSF-style baselines.
- Interception performance should be close to fixed oracle.
- Pursuer and evader acceleration limits remain equal.
- Results with very poor matrix prediction are removed from evaluation/visual folders to save space.

Current default quality threshold in grouped experiments:

```text
mean_relative_param_error <= 0.35
intercept_success_rate >= 0.70
```

For publication-style final runs, a stricter threshold such as `0.20` can be used after tuning.

## 4. Experiment Group 1: Fixed Matrix Prediction

Purpose: prove that RL can estimate different fixed cost-matrix targets and close the differential-game control loop.

Prediction targets:

```text
R
Q
S
RQ
RS
QS
RQS
```

For each target, train and compare:

```text
DQN
PPO
TD3
fixed
zero
svsf_proxy
lms_inverse
mle_grid
```

Outputs per target:

- DQN/PPO/TD3 training summary plot.
- Full result comparison plot across all methods.
- Static trajectory and GIF for each RL algorithm.
- JSON reports.

Recommended first command:

```powershell
python grouped_experiment_suite.py --tier smoke --clean --max-relative-error 0.35
```

This runs:

```text
01_fixed_matrix_prediction/R/DQN
01_fixed_matrix_prediction/R/PPO
01_fixed_matrix_prediction/R/TD3
```

Recommended core command:

```powershell
python grouped_experiment_suite.py --tier core --clean --max-relative-error 0.35
```

The core tier includes fixed `R/Q/S/RQS` and mode-switching `R/Q/S/RQS`.

## 5. Experiment Group 2: Mode Switching Prediction

Purpose: prove that RL does not only memorize a fixed matrix. It should handle evader intent changes.

The evader has distance-triggered modes:

```text
far mode: nominal patrol / weak evasive intent
middle mode: alert evasive behavior
near mode: stronger escape behavior
```

Representative prediction tasks:

```text
R_switch
Q_switch
S_switch
RQS_switch
```

Optional extension:

```text
RQ_switch
RS_switch
QS_switch
```

Visualization requirements:

- Static trajectory plot must show mode-switch markers.
- Mode switch points are marked with red stars.
- Labels such as `0->1` and `1->2` are drawn near switch points.
- Diagnostics plot contains vertical red switch-time lines.
- `trajectory_ep1_metrics.json` records switch step/time/mode changes.

Important detail: mode switching is not only a plotting trick. The true matrix profile changes inside the environment through the distance-triggered matrix profile.

Example command:

```powershell
python grouped_experiment_suite.py --tier core --only-group 02_mode_switching_prediction --clean
```

## 6. Experiment Group 3: Observation Noise Robustness

Purpose: show that the method is useful under observation uncertainty, not only in a clean simulator.

Representative targets:

```text
R
Q
S
RQS
```

Noise levels:

```text
light
normal
strong
```

Each task compares:

```text
DQN / PPO / TD3 / fixed / zero / svsf_proxy / lms_inverse / mle_grid
```

The main reported metrics should include:

- Relative parameter error.
- Absolute parameter error.
- Terminal distance.
- Minimum distance.
- Intercept success rate.
- Pursuer fuel proxy.
- Evader fuel proxy.

Example command:

```powershell
python grouped_experiment_suite.py --tier full --only-group 03_noise_robustness --clean
```

## 7. Experiment Group 4: Orbit Generalization

Purpose: verify that the method is not tied to one LEO mean motion.

Orbit scenarios:

```text
LEO
MEO-like
GEO
```

Representative targets:

```text
R
RQS
```

Each orbit-target task compares:

```text
DQN / PPO / TD3 / fixed / zero / svsf_proxy / lms_inverse / mle_grid
```

Example command:

```powershell
python grouped_experiment_suite.py --tier full --only-group 04_orbit_generalization --clean
```

## 8. Recommended Execution Order

Use the following order to keep the thesis story clean and avoid wasting time on weak combinations:

1. Keep `01_DQN_R_LEO_main` as the representative first experiment.
2. Run smoke fixed `R` with DQN/PPO/TD3.
3. If smoke looks good, run fixed `R/Q/S/RQS`.
4. Add fixed `RQ/RS/QS`.
5. Run mode-switching `R/Q/S/RQS`.
6. Run noise robustness for `R/Q/S/RQS`.
7. Run orbit generalization for `R/RQS`.
8. Only after these are stable, consider optional multi-agent expansion.

## 9. Important Technical Details

- Dynamics: HCW/CW relative orbital model.
- Game state: `X_PE = X_P - X_E`.
- Differential game: finite-horizon zero-sum LQ game solved by Riccati recursion.
- Control law: rolling feedback saddle-point control from the predicted matrix profile.
- RL role: estimate unknown matrix parameters, not directly replace the orbital dynamics.
- Equal capability: pursuer and evader use equal acceleration limits.
- Visualization: one-to-one encounter-frame plots use a fixed +/-4 km window.
- Mode-switching visualization must expose switching points in the static plot and diagnostics plot.
- Bad result cleanup: poor evaluation/visual folders are removed, but `poor_result_note.json` remains in the training folder.

## 10. Current Smoke Result

The first grouped smoke task has been run:

```text
experiments/01_fixed_matrix_prediction/R
```

Current task-level comparison shows:

```text
DQN relative error: about 0.47%
PPO relative error: about 14.73%
TD3 relative error: about 0.58%
SVSF proxy relative error: about 29.65%
zero relative error: about 21.44%
```

This is a good smoke result because DQN and TD3 clearly outperform the non-RL baselines, while PPO remains acceptable but weaker.
