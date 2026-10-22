# 面试讲解及实现注意事项

## 30 秒版本
我的 Safe RL 项目分两块：先使用 OmniSafe 复现 CPO 并在六种 Safety Gymnasium 速度约束环境和多随机种子上做基准实验；之后团队研究了 PPO-Lag 的约束惩罚更新。选取其中 State-Lambda 方向：保留由平均 episode cost 更新的全局拉格朗日乘子，但在策略梯度里依据 cost critic 对各状态的风险估值和 bootstrap residual 生成逐样本有效乘子，从而让风险较高的样本受到更大安全惩罚。

## 原理
标准 PPOLag: A_mix=(A_R-λ A_C)/(1+λ)，λ 不随样本变。改进方法从 cost critic 的 V_C(s) 和 cost target 构造风险值与残差，再算 λ_eff(s)，替换 actor PPO clip surrogate 中的 λ。风险和残差计算 detach，critic 和全局 dual update 不改。这里 uncertainty 实际上是 TD/GAE 残差近似，不是多模型 ensemble 的统计不确定性。

## 结果及不足
原团队报告：Swimmer 回报 59.31→89.86，cost 21.95<25；但回报标准差 14.39→59.53，说明对随机种子敏感。PointGoal 收益接近基线（11.52 vs 11.74），早期压低约束代价更快。面试时应主动提稀疏 cost 信号可能导致局部加权过强，后续可做 coefficient/clip 消融、更多 seeds、尾部 cost 分布和 CVaR 指标。

## 为什么没有宣称直接即插即用
现有 OmniSafe `PolicyGradient._update_actor(obs,act,logp,adv_r,adv_c)` 只接收优势，不直接接收 V_C 和 GAE target。真实训练版必须改造 sampler / buffer 的 mini-batch，让相同索引的 V_C(s_i) 与 cost target_i 进入 actor update。否则把不同随机 batch 的 residual 错配，会导致虚假改进。本文件提供独立可测试核心函数，不能冒充完整可运行的 OmniSafe 训练分支。

## 最低复现实验流程
1. 用独立分支保存原版 `PPOLag` 作为 baseline。
2. 为 rollout buffer 增加与 actor mini-batch index 对齐的 cost_target 数据。
3. 在新子类的 `_update_actor` 内按 mini-batch 计算 detached lambda_eff，并用 mixed_advantage 调用原版 PPO `_loss_pi`；保留 global cost-based dual update。
4. 日志记录 LambdaGlobal、LambdaEffMean/Std/Min/Max、RiskMean/Std、UncertaintyMean/Std。
5. 在 SafetyPointGoal1-v0 和 SafetySwimmerVelocity-v1 按报告配置分别做 5 seeds、4M steps 和 d=25，并与相同种子标准 PPOLag 比较平均收益、平均 cost、方差及成本超限占比。

## 简历归因
五个改进方向属于课程**团队研究**。没有成员分工证据时应写“团队提出/研究”，不要写“本人独立发明、独立完整实现五种算法”。当前代码仓库中的本目录是从报告重建的参考实现，不等于历史原始实验代码。
