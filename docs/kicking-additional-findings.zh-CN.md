二、查源码发现：当前 q1_soccer 捆死 SuperMimic 的 4 个“姿势问题”

对比绕杆（SuperMimic 跑出 100/100 验收 + 40/40 抗推）和踢球（卡在 8/40），问题出在 q1_soccer 自己加的 4 个限制上：

姿势问题 1（最致命）：失败/摔倒轨迹全部被丢弃，World Model 和 Critic 根本没见过“怎么摔的”
看 train.py#L597-L615：代码硬性规定 Only strictly successful training rollouts may enter replay，凡是摔倒或超时的在线回合全部直接 discard 扔掉。
后果：World Model 和 Critic 的训练池里全是“已经成功的片段”，从来没见过静止起步 1.5 秒前扑摔倒的真实物理过程。Critic 没见过摔倒，就不可能给“即将前扑失衡的状态”打低分；World Model 没见过，也预测不准起步失稳。

姿势问题 2：bootstrap_weight = 0.05 把 Critic 的长期梯度砍掉了 95%
绕杆里 bootstrap_weight = 1.0，Critic 完整负责第 H
H 步之后的长期后果；
踢球配置把 bootstrap_weight 压成了 0.05，相当于把 SuperMimic 负责“看长远”的那只眼睛蒙住了 95%，硬逼它只看 8 步（0.16 秒）内的局部奖励。

姿势问题 3：奖励函数对 ±60° 原地转身给的是“0 梯度”
看 robot.py#L169-L192：当前奖励只有 4 项——track（贴合参考关节）、upright（直立）、progress（球靠近球门）、approach（人靠近球）。
当球在 ±60° 盲区时：原地转身并不会缩短人球距离（approach = 0），球也没动（progress = 0），反而会偏离参考关节（track 扣分）！也就是说，按当前奖励函数，SuperMimic 沿着 World Model 反传出来的梯度根本不鼓励机器人转身找球。

姿势问题 4：教师锚定 + 微步长 + 断层门槛把策略焊死在了 model_17800.pth
anchor_weight = 50.0 + actor_lr = 1e-7 + trust_action_rms = 0.01，再加上 22 局静止起步要求一步从 4/22 跳到 20/22 才晋升，导致策略几乎动弹不得。
