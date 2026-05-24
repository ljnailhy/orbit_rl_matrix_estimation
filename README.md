# 一对一轨道追逃强化学习代价矩阵预测

本工程放在 `D:\bishe\one_to_one_orbit_rl_matrix_estimation`。所有一对一实验结果都统一放在本工程的 `experiments\实验名\` 下面，不再另建“扩展实验”总文件夹。

## 目录约定

每个实验目录保持同一格式：

```text
experiments\01_DQN_R_LEO_main\
  01_model_and_training\   模型、训练日志、候选动作、训练配置
  02_evaluation\           多回合统计、训练曲线、算法对比图
  03_visuals\              轨迹静态图、GIF 动图、单回合轨迹指标
```

训练曲线统一在每个实验自己的 `02_evaluation\training_curves.png`。

轨迹图和动图统一在每个实验自己的 `03_visuals\算法名\`，常见文件包括：

```text
relative_chase_ep1.png / .gif
satellite_trajectories_ep1.png / .gif
trajectory_ep1_metrics.json
```

同一场景下的算法统一比较图会写回对应实验的 `02_evaluation\`：

```text
unified_algorithm_comparison.png
unified_algorithm_comparison.json
```

## 实验内容

当前代码支持预测以下代价矩阵组合：

```text
R, Q, S, RQ, RS, QS, RQS
```

当前代码支持的强化学习/对照方法：

```text
DQN
PPO
CEM policy-search RL
fixed oracle
zero baseline
svsf_proxy baseline
lms_inverse baseline
mle_grid baseline
```

其中 `svsf_proxy` 是滑模/边界层滤波风格的代理基线，`lms_inverse` 和 `mle_grid` 是根据观测到的逃方机动反推代价矩阵的数学统计基线。它们用于和强化学习方法做统一比较，不声称是某篇论文的逐行复现。

轨道场景包括：

```text
LEO: mean_motion = 0.00113 rad/s
GEO: mean_motion = 7.2921159e-5 rad/s
MEO-like: mean_motion = 0.00053 rad/s
```

追逃双方最大加速度默认保持一致，保证双方性能基本对称；差异主要来自代价矩阵，而不是硬件能力碾压。

## 推荐运行

请在本目录运行命令：

```powershell
cd D:\bishe\one_to_one_orbit_rl_matrix_estimation
conda activate bishe
```

先编译检查：

```powershell
python -m compileall leo_pe train.py train_dqn.py train_policy_search.py eval_dqn.py run_experiments.py test.py experiment_suite.py
```

跑一批代表性实验，包含不同矩阵、LEO/GEO、模式切换、DQN/PPO/CEM：

```powershell
python experiment_suite.py --tier representative --quick --clean
```

跑完整实验组合：

```powershell
python experiment_suite.py --tier full --clean
```

如果已有模型，只想补评估、补图和补统一比较：

```powershell
python experiment_suite.py --tier representative --skip-existing
```

跳过 GIF、只生成静态图和统计：

```powershell
python experiment_suite.py --tier representative --quick --no-animations
```

只跑指定实验：

```powershell
python experiment_suite.py --only 01_DQN_R_LEO_main 02_CEM_R_LEO 31_PPO_R_LEO --quick
```

## 单个实验命令示例

DQN 预测 `R_E`：

```powershell
python train_dqn.py --estimate-target R --episodes 240 --output-dir experiments\01_DQN_R_LEO_main\01_model_and_training
python eval_dqn.py --estimate-target R --model experiments\01_DQN_R_LEO_main\01_model_and_training\dqn_agent.pt --output-dir experiments\01_DQN_R_LEO_main\02_evaluation
python test.py --mode dqn --estimate-target R --model experiments\01_DQN_R_LEO_main\01_model_and_training\dqn_agent.pt --output-dir experiments\01_DQN_R_LEO_main\03_visuals\dqn --no-show-animation --animation-view both
```

CEM policy-search RL 预测 `R_E`：

```powershell
python train_policy_search.py --estimate-target R --iterations 40 --population 42 --output-dir experiments\02_CEM_R_LEO\01_model_and_training
python run_experiments.py --estimate-target R --rl-label cem --model experiments\02_CEM_R_LEO\01_model_and_training\ppo_intent.pt --output-dir experiments\02_CEM_R_LEO\02_evaluation
python test.py --mode ppo --estimate-target R --model experiments\02_CEM_R_LEO\01_model_and_training\ppo_intent.pt --output-dir experiments\02_CEM_R_LEO\03_visuals\cem --no-show-animation --animation-view both
```

PPO 预测 `R_E`：

```powershell
python train.py --estimate-target R --episodes 260 --output-dir experiments\31_PPO_R_LEO\01_model_and_training
python run_experiments.py --estimate-target R --rl-label ppo --model experiments\31_PPO_R_LEO\01_model_and_training\ppo_intent.pt --output-dir experiments\31_PPO_R_LEO\02_evaluation
python test.py --mode ppo --estimate-target R --model experiments\31_PPO_R_LEO\01_model_and_training\ppo_intent.pt --output-dir experiments\31_PPO_R_LEO\03_visuals\ppo --no-show-animation --animation-view both
```

打开逃方模式切换时加：

```powershell
--enable-mode-switching
```

## 质量控制

`experiment_suite.py` 默认会检查强化学习估计器的平均相对矩阵参数误差。如果误差超过阈值，会删除该实验的 `02_evaluation` 和 `03_visuals` 结果文件，只在 `01_model_and_training\poor_result_note.json` 留下原因，避免差结果占空间。

默认阈值：

```text
mean_relative_param_error <= 0.18
```

可以用下面参数调整：

```powershell
python experiment_suite.py --tier representative --max-relative-error 0.25
```

## Latest main scenario note

`01_DQN_R_LEO_main` now uses a staged evader behavior:

- Before alert, the evader follows a deterministic nominal LVLH patrol acceleration under HCW orbital dynamics.
- When separation enters the alert band around `1.8 km`, the evader blends into zero-sum differential-game escape control.
- Pursuer and evader keep the same acceleration limit: `0.18 m/s^2`.
- Static and GIF trajectory outputs are written to:

```text
experiments\01_DQN_R_LEO_main\03_visuals\dqn\
```

To reproduce only this polished one-to-one DQN case:

```powershell
python experiment_suite.py --only 01_DQN_R_LEO_main --quick --clean --max-relative-error 1.0
```

For the grouped follow-up experiment roadmap and commands, see `EXPERIMENT_STEPS.md`.

The new grouped runner is:

```powershell
python grouped_experiment_suite.py --tier smoke --clean --max-relative-error 0.35
```
