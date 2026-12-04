# Q1 踢球任务：训练、预测误差与课程自评

截至 2026 年 12 月 4 日，小组发布的 `full_improved_seed0` 最佳权重（第 1,386 轮）在训练阶段的 22 个固定验证场景中取得 **21/22**。另一位组员用同一份发布权重完成课程规定的 40 回合自评，取得 **5/40，2.53125/15**。两次评测使用不同的起始场景和重置方式。后者给出了这份权重的课程自评分数；5/40 本身仍不能定位预测误差发生在哪个网络。[训练结果](../../experiments/stage3_soccer_continuation/README.md) · [课程自评 PR #5](https://github.com/weixingWan/master_project_q1_robot_soccer/pull/5) · [逐回合 JSON](https://github.com/LuminaMaker/master_project_q1_robot_soccer/blob/31612711b255cc5e2ffb05b5c9541e2e7cdd72c1/experiments/stage4_kicking_self_eval/submission/kicking.json)

## 课程任务与评分

老师提供 Q1 的 MuJoCo 仿真、会踢球的专家 Actor 权重 `model_17800.pth`、成功示范轨迹及基线代码。课程数据说明列出 1,719 个成功回合，训练、验证、测试分别为 1,254、152、313 个。小组四次改进实验的实际日志另有明确记录：初始训练池为 **152 回合、68,610 个控制步**，另有 **22 个验证回合**。两组数字分别描述课程提供的数据和这批实验实际加载的数据。[课程资源](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/shared/supermimic/expert/README.md) · [小组数据记录](../../experiments/stage2_soccer/full_improved_seed0/data_policy.json)

学生需要用独立验证集选定一个策略，冻结权重，用统一入口跑满 40 回合并提交 JSON 和 CSV。课程允许自定义训练方法。踢球策略读取当前 79 维观测和 50 帧历史，输出 22 个关节动作。评测每回合最多 60 秒，使用固定种子 20261103–20261142。24 种基础组合来自 4 种人球距离（0.4、0.8、1.5、3 米）、3 种朝向（−60°、0°、60°）及 2 个球位。40 局依次循环使用这些组合，起点另加最多 5 厘米的位置偏移和 ±5° 的朝向偏移。[课程作业说明](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/courses/football-kicking/README.zh-CN.md#L58-L97) · [基础场景](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/a16664cc2ff785dac42943b9ce3b55958f51cd3d/shared/q1-mujoco/evaluate_q1.py#L14-L36)

| 单回合达到的最高阶段 | 进度值 | 本次 40 回合 |
|---|---:|---:|
| 脚未触球 | 0 | 26 |
| 脚已触球，未达到更高阶段 | 0.50 | 6 |
| 有效踢球，未核验进球：触球后球到门心的距离至少缩短 0.20 米 | 0.75 | 3 |
| 核验进球：环境判定进球、脚实际触过球、触球后向门心推进至少 0.10 米，且从首次触球到结束至少 1 秒 | 1.00 | 5 |

任务得分为 **10 × 核验成功率 + 5 × 平均进度**。本次平均进度为 0.25625，故得 **10 × 5/40 + 5 × 0.25625 = 2.53125 分**。40 局的终止结果为 5 次进球、13 次摔倒、18 次超时、4 次出界。五次成功回合平均用时 4.456 秒。仅按进度看，最常见的失分发生在触球之前（26/40）；原因需进一步检查这些回合的轨迹。[评分实现](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/a16664cc2ff785dac42943b9ce3b55958f51cd3d/shared/supermimic/course_evaluation/runner.py#L102-L160) · [逐回合 CSV](https://github.com/LuminaMaker/master_project_q1_robot_soccer/blob/31612711b255cc5e2ffb05b5c9541e2e7cdd72c1/experiments/stage4_kicking_self_eval/submission/kicking.csv)

## 小组如何训练

Actor 从老师提供的权重出发，初始策略在小组 22 个验证场景中已达到 21/22（1 次超时，0 次摔倒）。每组主实验共 1,500 轮，前 500 轮保持 Actor 不变。世界模型学习给定状态和动作后，机器人及球接下来怎样运动；价值网络（Critic）学习预测从当前状态到回合结束的折扣回报。第 501 轮起，预测误差等条件都满足后，才尝试通过世界模型向前推演 8 步来更新 Actor。训练奖励包括接近球、向球门推进、跟随成功示范的关节动作和保持直立，同时惩罚动作突变。候选策略还要经过动作变化检查和实际仿真验证。主实验要求验证成功率不下降、摔倒率不上升才接受更新。新增训练轨迹只保留核验成功的回合。[初始成绩](../../experiments/stage2_soccer/full_improved_seed0/baseline.json) · [训练流程](../../shared/supermimic/q1_soccer/train.py#L527-L632) · [奖励函数](../../shared/supermimic/q1_soccer/robot.py#L169-L192)

| 方案 | 相对基线的改动 | 最好验证成绩 |
|---|---|---:|
| 原版基线 | 沿用课程方法，运行 1,500 轮 | 21/22 |
| `orient_cosine`，两个种子 | 机身姿态损失权重提高至 4 倍，世界模型学习率按余弦退火至初始值的 20% | 均为 21/22 |
| `full_improved`，两个种子 | 在上一方案上将动作模仿约束从 50 降至 15，加强向门推进奖励和动作平滑惩罚 | 均为 21/22 |

预热后的 1,000 轮中，基线的机身姿态误差达标率为 **9.2%**，四个改进模型均为 **100%**。同样的 1,500 轮训练中，候选策略进入仿真验证的次数从 66 增至 343–381 次。这个数量统计评估机会；以 `full_improved_seed0` 为例，实际接受了 12 次 Actor 更新。[方案对照](../../docs/hyperparams-summary.md#L29-L45) · [结果汇总](../../docs/experiment-handoff.md#L23-L30) · [更新计数](../../experiments/stage2_soccer/full_improved_seed0/status.json)

## 两个网络的 loss 怎样变化

![五组踢球训练中世界模型和价值网络的逐轮损失](kicking_training_losses.png)

浅线保留每轮原始记录，深线为过去 25 轮的中位数。主图使用对数纵轴，虚线标出第 500 轮。世界模型的 `model_loss` 包含状态预测和终止预测误差；每轮做 10 个小批次更新，日志记录最后一批的值。不同方案的姿态项权重不同，直接按 loss 绝对值给方案排名会混入权重差异。Critic 的 `critic_real_loss` 比较预测价值与实际 MuJoCo 轨迹算出的折扣回报。两者均在训练样本上计算。[损失实现](../../shared/supermimic/q1_soccer/algorithm.py) · [逐轮 CSV，7 份日志共 8,150 行数据](kicking_training_losses.csv)

以 `full_improved_seed0` 为例，首次接受 Actor 更新在第 745 轮。表中误差是各区间的 50 轮中位数，轨迹数取区间末值。[逐轮原始日志](../../experiments/stage2_soccer/full_improved_seed0/metrics.jsonl)

| 指标 | 第 695–744 轮 | 第 951–1,000 轮 | 第 1,451–1,500 轮 |
|---|---:|---:|---:|
| 训练池轨迹数 | 152 | 162 | 791 |
| 世界模型训练 loss | 1.493 | 1.355 | 1.591 |
| Critic 训练 loss | 0.141 | 0.109 | 0.486 |
| 固定专家验证片段的世界模型 RMSE | 0.159 | 0.154 | 0.140 |

后续两项实验分别从同一模型的第 1,500 轮检查点出发。保留主要超参数续训到第 2,000 轮，没有新增获接受的策略更新。另一次将 Actor 学习率从 `1e-7` 提到 `3e-7`，并允许验证成功率下降 5 个百分点，150 轮内接受了 138 次更新，最高仍为 21/22，末轮为 20/22。[原参数续训](../../experiments/stage3_soccer_continuation/README.md) · [放宽条件的实验](../../experiments/stage3_soccer_probe/README.md)

![同一检查点出发的两条续训损失曲线](kicking_continuation_losses.png)

## 姿态误差与过拟合判断

验证时从 22 个留出的专家回合抽 64 个片段，每轮重新将抽样种子设为 123，因此反复考同一批片段。模型从每个片段记录的真实初始状态出发，依次输入专家实际执行的 8 个动作，不用中间帧真值纠正。每步将预测机身四元数与同帧 MuJoCo 记录的四元数比较。两个单位四元数的最小旋转角为 $\theta=2\arccos(|\hat q\cdot q|)$，代码对 64 × 8 个角误差取均方根。阈值 **0.12 弧度（约 6.88°）** 是这一批量统计量的上限。500 轮预热、预热期冻结 Actor 以及这个阈值均可追溯到教师仓库的基线；仓库未给出数值最优性的实验依据。[验证计算](../../shared/supermimic/q1_soccer/train.py#L249-L295) · [每轮固定抽样](../../shared/supermimic/q1_soccer/train.py#L527-L553) · [课程原始配置](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/5728b2db9ae5edb4ae885a883aa181d69ef0d151/courses/football-kicking/configs/soccer.json)

**现有证据支持的判断。** Actor 首次更新后，两个训练 loss 仍继续下降了一段时间。明显回升伴随训练池扩张，Critic 的后期回升尤其明显。同时，在固定专家片段上测得的世界模型 RMSE 继续下降。正式自评低于训练验证成绩，说明该策略在两种评测设置下的实测表现差异很大。现有日志无法把这一差距单独归因于世界模型、Critic、Actor、初始场景或重置方式。

**怎样区分前期过拟合和策略分布变化。** 固定第 500 轮的世界模型，在相同的新起点分别让专家 Actor 和后期 Actor 采集独立轨迹，保留成功和失败回合，比较两组的 8 步预测误差。再用后期世界模型对同一批轨迹重测。若新专家轨迹的误差也明显高于原固定片段，支持模型对原验证片段的表现缺乏代表性；若误差主要在后期 Actor 上升，支持模型对新策略访问的状态与动作覆盖不足。Critic 可在相应策略的独立轨迹上用实际折扣回报单独检验。该对照尚未出现在已核对的实验记录里。
