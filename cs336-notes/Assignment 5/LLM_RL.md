<h1 style="text-align:center">LLM Reinforcement Learning</h1>

# 一、Deep Q-Network (DQN)

DQN论文首次提出了深度 Q 网络（Deep Q-Network, DQN），是深度强化学习领域的开山之作。

## 1. 背景与动机 (Background & Motivation)

在 DQN 提出之前，大多数成功的强化学习（RL）应用依赖于手工设计的特征（hand-crafted features）结合线性值函数。深度学习在计算机视觉和语音识别领域的突破，促使研究者思考是否可以将其应用于 RL，以直接从原始感知数据（如视频）中学习。

然而，将深度学习应用于强化学习面临主要挑战：

1. **缺乏标注数据**：DL 通常需要大量人工标注的训练数据，而 RL 必须从稀疏、嘈杂且延迟的标量奖励信号中学习。
2. **数据相关性**：DL 算法通常假设数据是独立同分布（i.i.d.）的，而 RL 中的状态序列是高度相关的。
3. **非平稳分布**：RL 中的数据分布会随着算法学习新策略而发生变化，这与 DL 假设的固定底层分布相冲突。

### 理论基础：Q-Learning

DQN 建立在经典的 Q-learning 算法之上。

- 目标：智能体与环境 $\mathcal{E}$ 交互，目标是最大化未来的折扣回报（Future Discounted Return）：

  

  $$R_t = \sum_{t'=t}^{T} \gamma^{t'-t} r_{t'}$$

  

  其中 $\gamma$ 是折扣因子。

- 最优动作-价值函数 $Q^*(s, a)$：遵循贝尔曼方程（Bellman Equation）：

  

  $$Q^*(s, a) = \mathbb{E}_{s'} \left[ r + \gamma \max_{a'} Q^*(s', a') \mid s, a \right]$$

- 函数近似：由于状态空间巨大，DQN 使用神经网络（Q-network）来近似这个函数：

  

  $$Q(s, a; \theta) \approx Q^*(s, a)$$

  

  其中 $\theta$ 为网络参数。

## 2. 方法 (The Method: Deep Q-Learning)

DQN 的核心贡献在于结合了**卷积神经网络 (CNN)** 和**经验回放 (Experience Replay)** 机制，从而稳定了深度神经网络在强化学习中的训练。

### 2.1 深度 Q 网络 (Q-Network)

论文使用一个卷积神经网络来处理原始视频帧。

- **输入**：预处理后的状态表示 $\phi(s_t)$（连续 4 帧图像的堆叠）。
- **输出**：对于每一个可能的动作 $a$，输出其对应的 Q 值 $Q(\phi(s_t), a; \theta)$。
- **架构优势**：这种架构（输入状态，输出所有动作的 Q 值）只需一次前向传播即可计算当前状态下所有动作的价值，这比将 (状态, 动作) 作为输入并输出单个 Q 值的架构要高效得多。

### 2.2 经验回放 (Experience Replay)

为了解决数据相关性和非平稳分布的问题，DQN 引入了**经验回放**机制。

- **存储**：在每一步 $t$，将智能体的经验 $e_t = (s_t, a_t, r_t, s_{t+1})$ 存储在数据集（Replay Memory）$D = \{e_1, \dots, e_N\}$ 中。
- **采样**：在训练的内循环中，从 $D$ 中**随机均匀采样**一个小批量（minibatch）的转移样本 $(s, a, r, s')$ 来更新网络。
- **优势**：
  1. **打破相关性**：随机采样打破了连续样本之间的强相关性，降低了更新的方差。
  2. **数据效率**：每个样本可以被多次用于权重更新，提高了数据利用率。
  3. **平滑分布**：通过对过往行为分布的平均，平滑了学习过程，避免了由于当前策略改变导致的数据分布剧烈波动（避免参数震荡或发散）。

### 2.3 训练算法 (Algorithm)

训练过程基于 Q-learning 的变体，使用随机梯度下降（SGD）来最小化损失函数。

损失函数：

$$L_i(\theta_i) = \mathbb{E}_{(s,a,r,s') \sim U(D)} \left[ \left( y_i - Q(s, a; \theta_i) \right)^2 \right]$$

目标值 (Target) $y_i$：

$$y_i = \begin{cases} r & \text{for terminal } s' \\ r + \gamma \max_{a'} Q(s', a'; \theta_{i-1}) & \text{for non-terminal } s' \end{cases}$$

注：在此早期版本（NIPS 2013）中，目标值的计算使用的是上一轮迭代的参数 $\theta_{i-1}$，这与后来 Nature 2015 版本中引入独立的“目标网络 (Target Network)”略有不同，但核心思想一致：固定目标以通过监督学习的方式进行更新。

### 2.4 预处理与模型架构 (Preprocessing & Architecture)

为了降低计算复杂度，论文对 Atari 原始图像进行了预处理：

1. **预处理**：
   - 将 $210 \times 160$ 的 RGB 图像转换为灰度图。
   - 下采样并裁剪至 $84 \times 84$ 像素。
   - **堆叠 (Stacking)**：将最近的 **4 帧**处理后的图像堆叠在一起作为输入 $\phi(s_t)$。这是为了捕捉游戏中的运动信息（例如球的移动方向），仅凭单帧图像通常无法判断这些信息。
2. **具体网络结构**：
   - **输入层**：$84 \times 84 \times 4$。
   - **隐藏层 1**：16 个 $8 \times 8$ 卷积核，步长 4，激活函数 Rectifier (ReLU)。
   - **隐藏层 2**：32 个 $4 \times 4$ 卷积核，步长 2，激活函数 Rectifier (ReLU)。
   - **隐藏层 3**：全连接层，256 个单元，激活函数 Rectifier (ReLU)。
   - **输出层**：全连接线性层，输出每个有效动作的 Q 值（动作数量在 4 到 18 之间）。

### 2.5 实验设置

- **超参数统一**：在所有 7 个测试游戏中，使用了完全相同的网络架构和超参数（学习率、折扣因子、回放内存大小等），证明了方法的鲁棒性。
- **奖励截断 (Reward Clipping)**：将所有正奖励设为 1，负奖励设为 -1，零奖励不变。这限制了误差导数的范围，使得在不同游戏间可以使用相同的学习率。
- **跳帧 (Frame-Skipping)**：每 $k$ 帧（通常 $k=4$）做一次决策，以此减少计算量并让代理在更宏观的时间尺度上操作。

## 3. 总结

DQN 通过引入**经验回放**成功地将深度神经网络与 Q-learning 结合，克服了训练不稳定的问题。它不依赖任何手工设计的特征，仅凭原始像素输入就能在多个 Atari 游戏中超越之前的强化学习方法，甚至在部分游戏中超越人类专家。



# 二、Trust Region Policy Optimization (TRPO)

## 1. 背景与动机 (Background & Motivation)

在强化学习领域，策略优化算法主要分为三类：

1. **策略迭代 (Policy Iteration):** 交替进行价值评估和策略提升 。
2. **策略梯度 (Policy Gradient):** 使用采样轨迹的预期回报梯度来更新策略 。
3. **无导数优化 (Derivative-free Optimization):** 如交叉熵方法 (CEM) 或 CMA，将回报视为黑盒函数进行优化 。

尽管无导数方法在某些任务上表现优异，但基于梯度的优化算法在样本复杂度上具有更好的理论保证 。然而，传统的策略梯度方法在更新步长选择上非常困难：步长太小导致学习缓慢，步长太大会导致策略性能崩溃且难以恢复。

**TRPO 的核心目标**是设计一种迭代过程，能够保证策略在每一步更新中都能**单调提升 (Monotonic Improvement)** 。为了将理论上保证单调提升的算法转化为实际可用的算法，TRPO 通过近似推导出了**置信域 (Trust Region)** 的约束优化方法。

## 2. 预备知识 (Preliminaries)

TRPO 建立在无限视界折扣马尔可夫决策过程 (MDP) 之上，定义为 tuple $(\mathcal{S}, \mathcal{A}, P, r, \rho_0, \gamma)$ 。

- 目标函数 $\eta(\pi)$: 策略 $\pi$ 的预期折扣回报：
  $$
  \eta(\pi) = \mathbb{E}_{s_0, a_0, \dots} \left[ \sum_{t=0}^{\infty} \gamma^t r(s_t) \right]
  $$

- **价值函数与优势函数:**

  - 状态-动作价值函数: $Q_{\pi}(s_t, a_t) = \mathbb{E} [\sum_{l=0}^{\infty} \gamma^l r(s_{t+l})]$
  - 价值函数: $V_{\pi}(s_t) = \mathbb{E} [\sum_{l=0}^{\infty} \gamma^l r(s_{t+l})]$
  - 优势函数 (Advantage Function): $A_{\pi}(s, a) = Q_{\pi}(s, a) - V_{\pi}(s)$

## 3. 理论基础：单调提升保证 (Theoretical Foundations)

TRPO 的理论核心在于如何量化新策略 $\tilde{\pi}$ 相对于旧策略 $\pi$ 的性能提升。

### 3.1 性能差异恒等式

新策略的预期回报可以表示为旧策略的回报加上优势函数的累积期望:
$$
\eta(\tilde{\pi}) = \eta(\pi) + \mathbb{E}_{s_0, a_0, \dots \sim \tilde{\pi}} \left[ \sum_{t=0}^{\infty} \gamma^t A_{\pi}(s_t, a_t) \right]
$$
这表明，如果我们在每个状态下选择优势 $A_{\pi} \ge 0$ 的动作，策略性能就会提升。但是，直接优化上述公式很困难，因为状态访问分布 $\rho_{\tilde{\pi}}$ 依赖于新策略 $\tilde{\pi}$ 。

### 3.2 替代目标函数 (Surrogate Objective)

为了解决依赖性问题，TRPO 引入了局部近似目标函数 $L_{\pi}(\tilde{\pi})$，它使用旧策略的状态访问分布 $\rho_{\pi}$:
$$
L_{\pi}(\tilde{\pi}) = \eta(\pi) + \sum_{s} \rho_{\pi}(s) \sum_{a} \tilde{\pi}(a|s) A_{\pi}(s, a)
$$
该函数在 $\pi_{\theta_{old}}$ 处的一阶导数与原目标函数 $\eta$ 相同，这意味着提升 $L$ 也能在局部提升 $\eta$ 。

### 3.3 策略提升下界 (The Bound)

论文扩展了 Kakade & Langford (2002) 的结果，证明了对于一般的随机策略，存在以下下界:
$$
\eta(\pi_{new}) \ge L_{\pi_{old}}(\pi_{new}) - \frac{4\epsilon\gamma}{(1-\gamma)^2} \alpha^2
$$
其中 $\alpha = D_{TV}^{max}(\pi_{old}, \pi_{new})$ 是全变分距离，$\epsilon$ 是最大优势值。

利用 KL 散度与全变分距离的关系 ($D_{TV}^2 \le D_{KL}$)，可以得到基于 KL 散度的下界 :
$$
\eta(\tilde{\pi}) \ge L_{\pi}(\tilde{\pi}) - C D_{KL}^{max}(\pi, \tilde{\pi})
$$
其中 $C$ 是一个常数系数。这证明了通过最大化 $L$ 并惩罚 KL 散度，可以保证真实回报 $\eta$ 单调不减 。

## 4. TRPO 方法 (The TRPO Method)

虽然理论上使用惩罚项（Penalty）可以保证提升，但在实际操作中，$C$ 的值会导致步长极小 。TRPO 提出了一种从理论到实践的转化方法。

### 4.1 核心优化问题：置信域约束 (Trust Region Constraint)

TRPO 不使用惩罚项，而是使用**硬约束 (Hard Constraint)** 来限制策略更新的幅度，这就是“置信域”。

理论上的优化问题是:
$$
\text{maximize } L_{\theta_{old}}(\theta)
$$

$$
\text{subject to } D_{KL}^{max}(\theta_{old}, \theta) \le \delta
$$

由于限制所有状态下的最大 KL 散度 ($D_{KL}^{max}$) 在计算上不可行，TRPO 使用平均 KL 散度作为近似约束:
$$
\bar{D}_{KL}^{\rho}(\theta_{old}, \theta) := \mathbb{E}_{s \sim \rho} [D_{KL}(\pi_{\theta_{old}}(\cdot|s) || \pi_{\theta}(\cdot|s))]
$$
最终的优化问题变为 :
$$
\text{maximize } L_{\theta_{old}}(\theta)
$$

$$
\text{subject to } \bar{D}_{KL}^{\rho_{old}}(\theta_{old}, \theta) \le \delta
$$

### 4.2 目标函数的采样估计 (Sample-Based Estimation)

为了求解上述问题，需要通过蒙特卡洛模拟来估计目标函数。

目标函数展开为:
$$
\text{maximize } \mathbb{E}_{s \sim \rho_{\theta_{old}}, a \sim q} \left[ \frac{\pi_{\theta}(a|s)}{q(a|s)} Q_{\theta_{old}}(s, a) \right]
$$
这里使用了重要性采样（Importance Sampling），其中 $q$ 是采样分布。

论文提出了两种采样方案：

1. **Single Path (单路径):** 基于模拟整条轨迹采样，通常 $q(a|s) = \pi_{\theta_{old}}(a|s)$ 。
2. **Vine (藤蔓):** 在轨迹的某些状态点（Rollout set）进行多次不同动作的短时模拟，以获得更低方差的优势估计。

### 4.3 实际求解算法 (Practical Algorithm)

在获得目标函数和约束的估计后，TRPO 使用以下步骤更新参数 ：

1. 线性化目标与二次化约束:

   对目标函数 $L$ 进行线性近似，对 KL 散度约束进行二次近似（即使用 Fisher 信息矩阵, Fisher Information Matrix, FIM）。

   问题转化为：
   $$
   \text{maximize } \nabla_{\theta} L \cdot (\theta - \theta_{old})
   $$
   
   $$
   \text{subject to } \frac{1}{2} (\theta - \theta_{old})^T A (\theta - \theta_{old}) \le \delta
   $$
   其中 $A$ 是 Fisher 信息矩阵 。

2. 共轭梯度法 (Conjugate Gradient, CG):

   在大规模问题（如神经网络）中，显式计算和存储矩阵 $A$ 及其逆矩阵极其昂贵。TRPO 利用共轭梯度法，只需要计算矩阵-向量乘积 ($Ax$) 即可求解搜索方向 $s \approx A^{-1}g$ 。

   - TRPO 使用解析解来计算 Fisher-向量乘积，而不是梯度的协方差矩阵 。

3. 线性搜索 (Line Search):

   由于上述步骤使用了近似（线性化和二次化），计算出的更新步长可能不满足原有的非线性 KL 约束或导致目标函数下降。因此，TRPO 执行线性搜索：沿着计算出的方向指数衰减步长，直到满足约束且目标函数提升。

## 5. 总结 (Summary)

TRPO 通过以下关键步骤实现了稳定且有效的策略优化：

1. **理论保证:** 建立在单调提升的理论界限之上。
2. **置信域约束:** 用 KL 散度约束替代步长参数，避免了传统策略梯度方法中更新步长难以调整的问题。
3. **高效近似:** 使用共轭梯度法和 Fisher 向量乘积，使得算法能够应用于具有成千上万参数的深层神经网络。

实验证明，TRPO 能够从头开始学习复杂的机器人运动控制任务（如游泳、跳跃、行走）以及 Atari 游戏策略。



# 三、Proximal Policy Optimization (PPO)

## 1. 背景与动机 (Background & Motivation)

在 PPO 提出之前，强化学习领域主要有几种主流方法：深度 Q 学习 (Deep Q-learning)、原始策略梯度 (Vanilla Policy Gradient) 和信任区域/自然策略梯度方法 (Trust Region / Natural Policy Gradient) 。然而，这些方法在可扩展性、数据效率和鲁棒性方面仍有改进空间 。

### 现有方法的局限性

- **Q-learning:** 在许多简单问题上表现失败，且理论理解不足 。
- **Vanilla Policy Gradient:** 数据效率低且鲁棒性差 。标准策略梯度方法通常每采集一个数据样本只能进行一次梯度更新，无法有效利用数据 。
- **TRPO (Trust Region Policy Optimization):** 虽然数据效率高且性能可靠，但其算法相对复杂 。更重要的是，TRPO 与包含噪声（如 Dropout）或参数共享（策略与价值函数共享参数）的架构不兼容 。

### PPO 的目标

PPO 旨在实现与 TRPO 相同的数据效率和可靠性能，但仅使用**一阶优化 (First-order Optimization)** 。其主要优势包括：

1. **实现简单:** 比 TRPO 更容易实现 。
2. **通用性强:** 适用于更多样的模型架构 。
3. **多轮更新:** 允许使用小批量 (Minibatch) 更新进行多个 Epoch 的优化 。

## 2. 预备知识：从 TRPO 到 PPO (Preliminaries)

### 2.1 策略梯度的挑战

标准的策略梯度损失函数 $L^{PG}$ 如下：
$$
L^{PG}(\theta) = \hat{\mathbb{E}}_t [\log \pi_{\theta}(a_t|s_t) \hat{A}_t]
$$
虽然在同一次轨迹数据上对该损失函数进行多步优化很有吸引力，但在经验上这往往导致策略更新幅度过大，从而产生破坏性的结果 。

### 2.2 TRPO 的回顾

TRPO 通过在优化“代理”目标函数时增加一个硬约束 (Constraint) 来解决更新步长问题 ：
$$
\text{maximize } \hat{\mathbb{E}}_t \left[ \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)} \hat{A}_t \right]
$$

$$
\text{subject to } \hat{\mathbb{E}}_t [\text{KL}[\pi_{\theta_{old}}(\cdot|s_t), \pi_{\theta}(\cdot|s_t)]] \le \delta
$$

TRPO 需要使用共轭梯度算法来近似求解，计算复杂。虽然理论上可以使用惩罚项（Penalty）代替约束（即 $\dots - \beta \text{KL}[\dots]$），但在实际操作中，很难找到一个固定的系数 $\beta$ 能在不同问题甚至同一问题的不同阶段都表现良好。

## 3. PPO 核心方法 (The PPO Method)

PPO 提出了一种新的目标函数，通过**截断 (Clipping)** 概率比率来形成策略性能的悲观估计（下界）。

### 3.1 截断代理目标函数 (Clipped Surrogate Objective)

首先，定义新旧策略的概率比率 $r_t(\theta)$ ：
$$
r_t(\theta) = \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}
$$
当 $\theta = \theta_{old}$ 时，$r_t(\theta) = 1$。

PPO 提出的核心目标函数 $L^{CLIP}$ 如下 ：
$$
L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min \left( r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right]
$$
**公式解析：**

1. **超参数 $\epsilon$:** 通常设置为 0.2 。这意味着 $r_t$ 被限制在 $[0.8, 1.2]$ 的区间内。
2. **第一项 $r_t(\theta)\hat{A}_t$:** 这是标准的保守策略迭代目标 (CPI) 。
3. **第二项 $\text{clip}(\dots)\hat{A}_t$:** 修改了目标函数，消除了将 $r_t$ 移出 $[1-\epsilon, 1+\epsilon]$ 区间的激励 。
4. **$\min$ 操作:** 最终目标取未截断项和截断项的最小值。这是一个**悲观界限 (Pessimistic Bound)** 。
   - 如果概率比率的变化使得目标函数提升（例如优势 $A > 0$ 且 $r$ 很大），截断操作会限制这种提升，防止策略更新过大。
   - 如果概率比率的变化使得目标函数变差，我们则保留原值。
   - 简而言之，只有当概率比率的变化会导致目标函数改进时，我们才忽略超出范围的变化 。

### 3.2 自适应 KL 惩罚 (Adaptive KL Penalty) - *作为基线*

除了截断目标，论文还提出了一种替代方案（或补充方案），即使用 KL 惩罚但自适应地调整系数 $\beta$ 。

- 如果 KL 散度 $d < d_{targ} / 1.5$，则减小惩罚：$\beta \leftarrow \beta / 2$ 。
- 如果 KL 散度 $d > d_{targ} \times 1.5$，则增大惩罚：$\beta \leftarrow \beta \times 2$ 。
- **注：** 实验发现这种方法的效果不如截断代理目标函数 ($L^{CLIP}$)，但仍作为重要的基线被提及 。

## 4. 算法实现细节 (Algorithm Implementation)

### 4.1 完整损失函数

如果使用策略和价值函数共享参数的神经网络架构，损失函数需要结合策略代理损失、价值函数误差项和熵奖励 ：
$$
L_t^{CLIP+VF+S}(\theta) = \hat{\mathbb{E}}_t [L_t^{CLIP}(\theta) - c_1 L_t^{VF}(\theta) + c_2 S[\pi_{\theta}](s_t)]
$$

- $c_1, c_2$: 系数。
- $L_t^{VF}$: 价值函数的平方误差损失 $(V_{\theta}(s_t) - V_t^{targ})^2$ 。
- $S$: 熵奖励，用于鼓励探索。

### 4.2 优势估计 (Advantage Estimation)

PPO 使用截断的广义优势估计 (Generalized Advantage Estimation, GAE) ：
$$
\hat{A}_t = \delta_t + (\gamma\lambda)\delta_{t+1} + \dots + (\gamma\lambda)^{T-t+1}\delta_{T-1}
$$
其中 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 。

### 4.3 算法流程 (PPO Algorithm)

PPO 采用 Actor-Critic 风格，算法流程如下 ：

1. **采样:** $N$ 个并行 Actor 收集 $T$ 个时间步的数据 。
2. **评估:** 计算优势估计 $\hat{A}_1, \dots, \hat{A}_T$ 。
3. **优化:** 基于收集的 $NT$ 个数据，构建代理损失函数 $L$，并使用小批量 (Minibatch) SGD（或 Adam）进行 $K$ 个 Epoch 的优化 。
4. **更新:** 更新旧策略参数 $\theta_{old} \leftarrow \theta$ 。

## 5. 实验结论 (Experimental Results)

- **对比代理目标:** 带有截断的目标函数 ($L^{CLIP}$) 表现优于无截断、固定 KL 惩罚和自适应 KL 惩罚的方法 。
- **连续控制任务:** 在 MuJoCo 环境中，PPO 的表现优于 A2C、CEM、Vanilla PG 和 TRPO 。
- **Atari 游戏:** PPO 在样本复杂度上显著优于 A2C，且在更简单的实现下达到了与 ACER 相当的表现 。

## 6. 总结 (Conclusion)

PPO 是一类使用随机梯度上升进行多轮优化的策略优化方法 。它具备信任区域方法（如 TRPO）的稳定性和可靠性，但实现起来要简单得多——只需要对标准策略梯度实现进行几行代码的修改 。PPO 实现了样本复杂度、简单性和运行时间之间的良好平衡 。



# 四、Direct Preference Optimization (DPO)

## 1. 背景与动机 (Background & Motivation)

虽然大规模无监督语言模型 (LMs) 学习到了广泛的世界知识和推理能力，但由于其训练完全是无监督的，要精确控制其行为非常困难 。为了获得这种可控性，现有方法通常收集人类对模型生成质量的相对偏好标签，并对无监督 LM 进行微调以与这些偏好对齐，这通常通过**基于人类反馈的强化学习 (RLHF)** 来实现 。

### 现有 RLHF 方法的挑战

RLHF 是一个复杂且通常不稳定的过程。标准的 RLHF 流程通常包括：

1. 拟合一个反映人类偏好的奖励模型 (Reward Model) 。
2. 使用强化学习（如 PPO）微调大型无监督 LM，以最大化该估计奖励，同时不偏离原始模型太远 。

这一过程涉及训练多个 LM，并且在训练循环中需要从 LM 策略中进行采样，这带来了巨大的计算成本 。

### DPO 的目标

本文提出了一种名为 **直接偏好优化 (Direct Preference Optimization, DPO)** 的算法 。

- **核心理念**：利用奖励模型参数化的一种新方法，使得对应的最优策略可以以闭式解 (closed form) 提取 。
- **优势**：DPO 稳定、性能高且计算量小。它消除了在微调期间从 LM 采样的需求，也无需进行大量的超参数调整 。
- **效果**：DPO 使用简单的分类损失 (classification loss) 即可解决标准的 RLHF 问题。

## 2. 预备知识 (Preliminaries)

### 2.1 RLHF 流程回顾

标准的 RLHF 流程通常包含三个阶段 ：

1. **监督微调 (SFT)**：在高质量数据集上微调预训练 LM，获得模型 $\pi^{SFT}$ 。

2. 奖励建模 (Reward Modelling)：利用 $\pi^{SFT}$ 生成回答对 $(y_1, y_2)$，并由人类标注偏好（$y_w \succ y_l$） 。假设偏好由潜在奖励模型 $r^*(y, x)$ 生成，通常使用 Bradley-Terry (BT) 模型建模 ：
   $$
   p^*(y_1 \succ y_2 | x) = \frac{\exp(r^*(x, y_1))}{\exp(r^*(x, y_1)) + \exp(r^*(x, y_2))}
   $$
   通过最大似然估计训练参数化奖励模型 $r_{\phi}(x, y)$ 。

3. RL 微调 (RL Fine-Tuning)：使用学习到的奖励函数提供反馈，优化目标为 ：
   $$
   \max_{\pi_{\theta}} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_{\theta}(y|x)} [r_{\phi}(x, y)] - \beta \mathbb{D}_{KL}[\pi_{\theta}(y|x) || [cite_start]\pi_{ref}(y|x)]
   $$
   其中 $\beta$ 控制与基准参考策略 $\pi_{ref}$（即 $\pi^{SFT}$）的偏离程度 。

## 3. Direct Preference Optimization (DPO) 方法

DPO 的目标是直接使用偏好数据进行策略优化，而不需要显式的奖励建模或强化学习循环。

### 3.1 从奖励函数到最优策略的映射 (Deriving the DPO Objective)

DPO 的关键洞察在于利用从奖励函数到最优策略的解析映射。

对于带 KL 约束的奖励最大化目标（即公式 3），其最优解 $\pi_r$ 具有以下闭式形式：
$$
\pi_r(y|x) = \frac{1}{Z(x)} \pi_{ref}(y|x) \exp\left(\frac{1}{\beta} r(x, y)\right)
$$
其中 $Z(x)$ 是配分函数。

### 3.2 你的语言模型实际上是一个奖励模型 (Your Language Model is Secretly a Reward Model)

通过简单的代数变换，我们可以将上述公式重排，将奖励函数 $r(x,y)$ 表示为最优策略 $\pi_r$、参考策略 $\pi_{ref}$ 和配分函数 $Z(x)$ 的函数 ：
$$
r(x, y) = \beta \log \frac{\pi_r(y|x)}{\pi_{ref}(y|x)} + \beta \log Z(x)
$$

### 3.3 消除配分函数与显式奖励 (Canceling Out the Partition Function)

将上述重参数化的奖励函数代入 Bradley-Terry 偏好模型（公式 1）中 。由于 Bradley-Terry 模型仅依赖于两个回答的奖励差值，配分函数 $Z(x)$ 会相互抵消。

最终，最优策略 $\pi^*$ 下的人类偏好概率可以表示为：
$$
p^*(y_1 \succ y_2 | x) = \frac{1}{1 + \exp\left(\beta \log \frac{\pi^*(y_2|x)}{\pi_{ref}(y_2|x)} - \beta \log \frac{\pi^*(y_1|x)}{\pi_{ref}(y_1|x)}\right)}
$$

$$
= \sigma\left(\beta \log \frac{\pi^*(y_1|x)}{\pi_{ref}(y_1|x)} - \beta \log \frac{\pi^*(y_2|x)}{\pi_{ref}(y_2|x)}\right)
$$


这意味着我们不再需要训练一个显式的奖励模型 $r_{\phi}$，而是可以直接优化策略网络 $\pi_{\theta}$ 。

### 3.4 DPO 目标函数 (The DPO Objective)

基于上述推导，DPO 将策略优化问题转化为一个简单的二元分类损失函数 。对于参数化策略 $\pi_{\theta}$，DPO 的目标函数为 ：
$$
\mathcal{L}_{DPO}(\pi_{\theta}; \pi_{ref}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_{\theta}(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log \frac{\pi_{\theta}(y_l|x)}{\pi_{ref}(y_l|x)} \right) \right]
$$

### 3.5 梯度分析与直觉 (What does the DPO update do?)

分析 DPO 损失函数的梯度有助于理解其工作原理。梯度更新会增加首选回答 $y_w$ 的似然，并降低非首选回答 $y_l$ 的似然 。

重要的是，每个样本的更新权重是动态的：

- 权重取决于隐式奖励模型 $\hat{r}_{\theta}$ 对非首选回答的评分高出多少 。

- 也就是模型在预测偏好顺序时的“错误程度” 。

  这种加权机制至关重要，实验表明如果没有这个系数，模型可能会退化 。

## 4. 总结 (Summary)

DPO 提供了一种无需强化学习即可直接从偏好中训练语言模型的范式。

- **方法论**：它利用了语言模型策略与奖励函数之间的映射关系，将受限的奖励最大化问题转化为一个简单的交叉熵损失最小化问题 。
- **效率**：DPO 在微调过程中不需要从 LM 采样，显著降低了计算障碍。
- **性能**：实验表明，DPO 在情感控制、摘要和对话任务中，能够达到或超越基于 PPO 的 RLHF 方法的性能。



# 五、Group Relative Policy Optimization (GRPO)

## 1. 背景与动机 (Background & Motivation)

在大型语言模型（LLM）的数学推理能力提升中，强化学习（RL）已被证明在监督微调（SFT）之后仍然有效。然而，主流的强化学习算法 **Proximal Policy Optimization (PPO)** 在应用于 LLM 时存在显著的资源消耗问题。

### PPO 的局限性

PPO 是一种 Actor-Critic 算法，它依赖于一个**价值函数（Value Function / Critic Model）**来估计优势（Advantage）。这带来了以下问题：

1. **巨大的内存和计算负担：** 价值函数通常是一个与策略模型（Policy Model）大小相当的模型。这意味着在训练过程中，除了策略模型，还需要加载和训练一个庞大的 Critic 模型。
2. **训练难度大：** 在数学推理等任务中，通常只有在生成的最后才会有奖励信号（如答案正确与否）。在这种稀疏奖励的场景下，训练一个能够为每个 Token 提供准确预测的逐词（per-token）价值函数是非常困难的。

### GRPO 的目标

GRPO 旨在通过**摒弃 Critic 模型（Value Model）**来解决上述问题，同时保持甚至超越 PPO 的性能。它通过利用同一问题的**一组（Group）**采样输出的相对得分来估计基线（Baseline），从而大幅减少训练资源需求。

## 2. GRPO 核心方法 (The GRPO Method)

GRPO 的核心思想是不再训练一个价值网络 $V(s)$ 来计算优势函数，而是通过对同一个问题采样多条路径，利用这些路径回报的均值和方差来计算优势。

### 2.1 算法流程

对于每一个问题 $q$：

1. **分组采样 (Group Sampling):** 从旧策略 $\pi_{\theta_{old}}$ 中采样一组 $G$ 个输出 $\{o_1, o_2, ..., o_G\}$ 。

2. **奖励计算:** 使用奖励模型给这 $G$ 个输出打分，得到对应的奖励 $\{r_1, r_2, ..., r_G\}$ 。

3. 优势估计 (Advantage Estimation):

   GRPO 不使用价值函数 $V(s)$ 作为基线，而是通过组内标准化的方式计算优势。对于第 $i$ 个输出，其优势 $\hat{A}_{i,t}$ 计算如下：
   $$
   \hat{A}_{i,t} = \frac{r_i - \text{mean}(r)}{\text{std}(r)}
   $$
   其中 $\text{mean}(r)$ 和 $\text{std}(r)$ 分别是该组奖励的均值和标准差 。

### 2.2 目标函数 (Objective Function)

GRPO 优化的目标函数与 PPO 类似，包含 Surrogate Loss 和 KL 散度惩罚，但去掉了价值函数的 Loss 项。公式如下 ：
$$
J_{GRPO}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \left( \min \left( \frac{\pi_{\theta}(o_i)}{\pi_{\theta_{old}}(o_i)} \hat{A}_i, \text{clip}(\dots) \hat{A}_i \right) - \beta \mathbb{D}_{KL}(\pi_{\theta} || \pi_{ref}) \right) \right]
$$
**关键区别：**

- **无 Critic:** 公式中完全不涉及价值函数 $V$。
- **KL 散度处理:** 传统的 PPO 实现（如 InstructGPT）通常将 KL 惩罚作为奖励的一部分（$r_t = r_{\phi} - \beta \log \dots$）。而 GRPO 将 KL 散度直接作为损失函数中的正则项，避免了让优势计算变得复杂。
- **KL 估计:** GRPO 使用了一种无偏估计器来计算 KL 散度。

## 3. GRPO 的变体 (Variants of GRPO)

论文探讨了 GRPO 在不同监督信号下的应用形式：

### 3.1 结果监督 (Outcome Supervision)

这是最基础的形式。只在输出结束时获得一个奖励（如答案正确得1分，错误得0分）。

- **机制:** 将归一化后的奖励赋予该输出的所有 Token 作为优势值。

### 3.2 过程监督 (Process Supervision)

为了处理复杂的数学步骤，可以使用过程奖励模型（Process Reward Model）对每个推理步骤进行打分。

- **机制:** 对于第 $i$ 个输出的第 $j$ 个步骤，获得奖励 $r_i^{\text{index}(j)}$。优势计算为当前步骤及之后所有步骤的归一化奖励之和 。
- **效果:** 实验表明，结合过程监督的 GRPO (GRPO+PS) 性能优于结果监督。

### 3.3 迭代式 GRPO (Iterative GRPO)

为了防止 Reward Model 在训练过程中失效（分布偏移），GRPO 可以采用迭代训练：

1. 使用当前 Policy 采样生成新数据。

2. 更新 Reward Model（使用 Replay 机制）。

3. 使用新 Reward Model 继续训练 Policy。

   实验显示迭代式训练能进一步显著提升性能。

## 4. 统一范式下的对比 (Comparison in Unified Paradigm)

论文提出了一个统一范式来理解 SFT、RFT（拒绝采样微调）、DPO、PPO 和 GRPO。在这个范式下，所有方法都可以看作是利用不同数据源和梯度系数的 RL。

| **方法**       | **数据源 (Data Source)** | **梯度系数/信号 (Gradient Coefficient)** | **核心区别**                      |
| -------------- | ------------------------ | ---------------------------------------- | --------------------------------- |
| **SFT**        | 给定数据集               | 1 (恒定)                                 | 纯监督学习                        |
| **RFT**        | SFT模型采样              | 0 或 1 (基于规则，如答案对错)            | 仅保留正确样本，缺乏细粒度反馈    |
| **DPO**        | SFT模型采样              | 基于隐式奖励的 Sigmoid 函数              | 离线策略，无显式奖励模型          |
| **Online RFT** | 实时策略采样             | 0 或 1 (基于规则)                        | 在线采样，但信号仅为二值          |
| **PPO**        | 实时策略采样             | 优势 $A_t$ (依赖价值函数)                | 使用 Critic 模型减少方差          |
| **GRPO**       | **实时策略分组采样**     | **组内相对优势** $\hat{A}_{i,t}$         | **无 Critic，利用组内均值做基线** |

GRPO vs. Online RFT:

Online RFT 仅利用答案正确与否（0/1）作为信号，不惩罚错误答案。而 GRPO 利用 Reward Model 的连续值打分，并根据组内相对表现调整梯度幅度（有正有负），这使得 GRPO 能够更有效地强化高质量回答并抑制低质量回答。

## 5. 总结 (Summary)

GRPO 是一种专为大型语言模型设计的高效强化学习算法。

- **效率:** 它通过移除 Critic (Value) 模型，显著降低了显存和计算资源消耗。
- **性能:** 在数学推理任务上，GRPO 结合指令微调数据，不仅在域内任务（如 GSM8K, MATH）上实现了大幅提升，还展现了良好的域外泛化能力。
- **机制:** 它利用“分组采样”和“相对优势”来替代传统的价值函数基线，更符合奖励模型通常基于比较数据训练的本质。



# 六、Group Sequence Policy Optimization (GSPO)

## 1. 背景与动机 (Background & Motivation)

随着强化学习（RL）在扩展语言模型（LLM）能力方面的作用日益凸显（如 DeepSeek-R1, QwQ 等），保持训练的**稳定性**和**鲁棒性**成为了首要前提。然而，现有的 SOTA 算法（如 GRPO）在训练超大规模模型或处理长序列任务时，表现出严重的稳定性问题。

### GRPO 的局限性与崩溃 (The Collapse of GRPO)

论文指出，GRPO 虽然通过移除 Critic 模型提高了效率，但在训练大型模型（尤其是 MoE 模型）时，经常导致**灾难性的模型崩溃 (Model Collapse)**。

- **根本原因**：论文认为 GRPO 的不稳定性源于其算法设计中对**重要性采样权重 (Importance Sampling Weights)** 的根本性误用。
- **失效机制**：GRPO 在每个 Token 位置应用重要性权重 $\frac{\pi_{\theta}(y_t|...)}{\pi_{\theta_{old}}(y_t|...)}$。由于这个权重仅基于单个样本（即当前的 Token），它无法起到纠正分布偏差的作用，反而引入了高方差的训练噪声。这种噪声随着序列长度增加而累积，并被截断（Clipping）机制放大，最终导致模型崩溃。

### GSPO 的目标

GSPO 旨在通过纠正这一理论缺陷，提供一种**稳定、高效且高性能**的 RL 算法。

- **核心理念**：奖励（Reward）是给予整个序列的，因此优化目标和重要性权重也应该基于**序列级别 (Sequence-Level)**，而非 Token 级别。

## 2. GSPO 核心方法 (The GSPO Method)

GSPO 的核心创新在于重新定义了重要性比率（Importance Ratio），使其基于序列似然度，从而符合重要性采样的基本原则。

### 2.1 序列级重要性比率 (Sequence-Level Importance Ratio)

与 GRPO 计算每个 Token 的概率比不同，GSPO 计算整个回答序列 $y$ 的概率比，并进行长度归一化：
$$
s_i(\theta) = \left( \frac{\pi_{\theta}(y_i|x)}{\pi_{\theta_{old}}(y_i|x)} \right)^{\frac{1}{|y_i|}} = \exp\left( \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \log \frac{\pi_{\theta}(y_{i,t}|x, y_{i,<t})}{\pi_{\theta_{old}}(y_{i,t}|x, y_{i,<t})} \right)
$$

- $s_i(\theta)$ 反映了新策略生成的完整序列与旧策略的偏离程度。
- 长度归一化（$\frac{1}{|y_i|}$）用于减少方差，并将比率控制在统一的数值范围内。

### 2.2 优化目标 (Optimization Objective)

GSPO 的目标函数对整个序列进行截断（Clipping）、奖励和优化：
$$
\mathcal{J}_{GSPO}(\theta) = \mathbb{E}_{x, \{y_i\} \sim \pi_{\theta_{old}}} \left[ \frac{1}{G} \sum_{i=1}^{G} \min \left( s_i(\theta) \hat{A}_i, \text{clip}(s_i(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_i \right) \right]
$$
其中 $\hat{A}_i$ 是基于组（Group）的优势估计（与 GRPO 类似，利用组内均值和标准差进行归一化）：
$$
\hat{A}_i = \frac{r(x, y_i) - \text{mean}(\{r_i\})}{\text{std}(\{r_i\})}
$$

### 2.3 梯度分析：GSPO vs GRPO

通过对比两者的梯度，可以更清楚地看到 GSPO 的改进：

- **GRPO 的梯度**：
  $$
  \nabla \mathcal{J}_{GRPO} \approx \sum_{t} \left( \frac{\pi_{\theta}(y_t)}{\pi_{\theta_{old}}(y_t)} \right) \hat{A}_i \nabla \log \pi_{\theta}(y_t)$$
  $$
  GRPO 根据每个 Token 自身的概率变化对该 Token 的梯度进行加权。这会导致不同 Token 的更新幅度剧烈波动。

- **GSPO 的梯度**：
  $$
  \nabla \mathcal{J}_{GSPO} \approx \sum_{t} \left( \frac{\pi_{\theta}(y)}{\pi_{\theta_{old}}(y)} \right)^{\frac{1}{|y|}} \hat{A}_i \nabla \log \pi_{\theta}(y_t)
  $$
  GSPO 对同一个回答中的**所有 Token 使用相同的权重**。这消除了 Token 级别的噪声，使得优化过程更加平滑和稳定。

## 3. 解决 MoE 训练的不稳定性 (Stabilizing MoE Training)

这是 GSPO 的一个关键贡献。

### MoE 的挑战：专家激活波动 (Expert-Activation Volatility)

在混合专家模型（MoE）中，对于同一个输入，更新后的策略 $\pi_\theta$ 激活的专家可能与旧策略 $\pi_{\theta_{old}}$ 不同。

- 在 GRPO 中，这种专家的变化会导致 Token 级别的概率比剧烈波动，使得重要性权重失效，阻碍收敛。
- **GRPO 的临时补丁**：为了解决这个问题，GRPO 通常需要一种称为 **Routing Replay** 的策略（强制新策略在计算概率时复用旧策略的专家路由）。但这增加了显存和通信开销，并限制了模型的容量。

### GSPO 的解决方案

GSPO 仅关注序列级别的似然度 $\pi_\theta(y|x)$，而不敏感于单个 Token 的似然度波动。

- 由于 MoE 模型通常能保持语言建模能力，序列总概率不会剧烈波动。
- 因此，**GSPO 不需要 Routing Replay** 就能稳定地训练 MoE 模型。这不仅简化了训练流程，还允许模型充分利用其全部容量。

## 4. 实验结论与优势 (Key Findings)

### 4.1 训练效率与性能

- **更高的效率**：尽管 GSPO 截断了更多的 Token（Clipping Fraction 远高于 GRPO，见论文 Figure 2），但它实现了更高的训练效率。这反直觉地证明了 GRPO 保留的那些 Token 级梯度包含大量噪声，而 GSPO 的信号更可靠。
- **性能提升**：在 Qwen3-30B 的实验中，GSPO 在 AIME'24、LiveCodeBench 和 CodeForces 等基准测试上均优于 GRPO。

### 4.2 基础设施的简化

- **解耦训练与推理**：由于精度差异，训练引擎（如 Megatron）和推理引擎（如 vLLM）计算的概率通常不一致。GRPO 需要在训练引擎上重新计算概率（Recomputation）。
- GSPO 使用序列级概率，对精度差异的容忍度更高，使得直接使用推理引擎返回的概率进行优化成为可能，这对于分离式架构（Training-Inference Disaggregated）非常有益。

## 5. 总结 (Summary)

GSPO 是 GRPO 的一次重要进化，它通过回归重要性采样的基本原理，解决了 GRPO 在数学上的不适定性（Ill-posed nature）。

- **核心变革**：从 Token 级截断/加权转变为 **序列级 (Sequence-Level)** 截断/加权。
- **主要收益**：
  1. **极高的稳定性**：解决了长序列和 MoE 模型的训练崩溃问题。
  2. **移除复杂补丁**：不再需要 Routing Replay 等针对 MoE 的特殊处理。
  3. **高性能**：在 Qwen3 的开发中起到了关键作用。



# 七、Decoupled Clip and Dynamic sampling Policy Optimization (DAPO)

## 1. 背景与动机 (Background & Motivation)

随着 OpenAI o1 和 DeepSeek R1 的出现，**推理时扩展（Test-time Scaling）** 和 **长思维链（Long Chain-of-Thought, CoT）** 成为了提升 LLM 推理能力的关键。然而，现有的 SOTA 推理模型通常隐瞒了强化学习（RL）的具体训练细节。

社区在尝试复现这些结果时（例如使用 Qwen2.5-32B + GRPO），往往面临严峻挑战：

1. **性能差距**：简单的 GRPO 实现只能达到 AIME 30分左右，远低于 DeepSeek 报告的 47分。
2. **训练不稳定**：面临熵坍塌（Entropy Collapse）、奖励噪声（Reward Noise）和训练不收敛等问题。

### DAPO 的目标

DAPO 旨在通过开源一套完整的、工业级的 RL 系统来填补这一空白。

- **核心成果**：在 Qwen2.5-32B 基座上，DAPO 在 AIME 2024 上达到了 **50分**，超过了 DeepSeek-R1-Zero-Qwen-32B 的 47分，且仅使用了 **50% 的训练步数**。
- **开源贡献**：提供了算法、基于 `verl` 的训练代码以及处理好的数据集。

## 2. 面临的挑战 (Challenges in Large-Scale RL)

论文深入分析了在长 CoT 场景下，现有算法（如 PPO 和 Naive GRPO）失效的根本原因：

1. **熵坍塌 (Entropy Collapse)**：随着训练进行，策略的熵迅速下降，模型过早陷入确定性模式，丧失探索能力。
2. **梯度消失 (Gradient Vanishing)**：在 GRPO 中，如果一组（Group）内的所有样本都回答正确（或都错误），它们的相对优势（Advantage）接近 0，导致该批次数据对梯度更新无贡献，降低了样本效率。
3. **长序列的权重失衡**：传统的 GRPO 使用“样本级（Sample-level）”损失平均。这意味着一个长 CoT 回答和一个短回答在损失计算中权重相同，导致模型难以充分学习长 CoT 中的复杂模式，或无法有效惩罚长序列中的胡言乱语。
4. **奖励噪声**：对于超出最大长度限制的截断样本，如果给予不当的硬性惩罚，会引入严重的奖励噪声，破坏训练稳定性。

## 3. DAPO 核心方法 (The DAPO Method)

DAPO（Decoupled Clip and Dynamic sampling Policy Optimization）通过**四项关键技术**改进解决了上述问题。

### 3.1 Clip-Higher：提升探索天花板

**问题**：PPO/GRPO 中的截断机制（Clip）限制了新旧策略的比率 $r_t(\theta)$。对于低概率的“探索性”Token（例如 $p=0.01$），其概率增长被严格限制（上限约为 $0.01 \times 1.2$），导致模型很难提升那些尚未充分探索的路径的概率。

解决方案：解耦截断范围。保持下限 $\epsilon_{low}$ 不变，但显著提高上限 $\epsilon_{high}$。
$$
\text{clip}(r_{i,t}(\theta), 1-\epsilon_{low}, 1+\epsilon_{high})
$$

- 通常设置 $\epsilon_{low}=0.2$, $\epsilon_{high}=0.28$ (或其他更高值)。
- 这允许低概率 Token 有更大的增长空间，从而保持策略的熵，防止过早收敛。

### 3.2 Dynamic Sampling：动态采样

**问题**：随着模型变强，许多 Prompt 的生成结果可能全部正确（Accuracy=1）。在 GRPO 中，这意味着组内方差为 0，优势（Advantage）归零，导致无效训练。

**解决方案**：**动态过采样与过滤**。

- 在采样阶段，实时过滤掉那些全对（Acc=1）或全错（Acc=0）的 Prompt。
- 持续采样，直到填满一个 Batch 的有效数据（即组内既有正确也有错误，存在梯度信号）。
- 虽然这增加了采样成本，但显著提高了每一步梯度的质量，实际上减少了总的收敛步数。

### 3.3 Token-Level Policy Gradient Loss：Token 级损失

**问题**：原版 GRPO 先计算每个样本的平均损失，再对 Batch 求平均。这使得长序列（包含更多信息或更多错误）的权重被稀释。

解决方案：采用 Token 级别的损失聚合。
$$
\mathcal{J} \propto \frac{1}{\sum |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \dots
$$

- 直接将所有样本的所有 Token 损失求和，除以 Token 总数。
- 这使得长 CoT 样本在梯度更新中拥有更大的影响力，有助于模型学习深度推理模式，并有效抑制长序列中的重复/乱码行为。

### 3.4 Overlong Reward Shaping：超长奖励重塑

**问题**：简单的截断（Truncation）并给予负分会让模型感到困惑——它可能推理是正确的，仅仅是因为被切断了而受罚。

**解决方案**：

1. **Overlong Filtering**：在初期直接忽略（Mask）掉那些被截断样本的损失，避免脏数据干扰。

2. Soft Overlong Punishment：定义一个软惩罚区间。
   $$
   R_{length}(y) = \begin{cases} 0 & |y| \le L_{max} - L_{cache} \\ -(L_{max} - L_{cache}) \times \alpha & \text{In buffer zone} \end{cases}
   $$
   

   通过在接近最大长度时施加渐进式惩罚，引导模型学会自我精简，而不是突然被截断。

## 4. 实验结果 (Experimental Results)

### 4.1 性能对比

在 Qwen2.5-32B-Instruct 模型上进行实验：

- **Naive GRPO**: AIME 2024 准确率仅为 **30%**。
- **DeepSeek-R1-Zero-Qwen-32B**: AIME 准确率为 **47%**。
- **DAPO**: AIME 准确率达到 **50%**。

**关键结论**：DAPO 不仅超过了 DeepSeek 报告的性能，而且仅使用了其 **50%** 的训练步数，证明了极高的数据效率。

### 4.2 消融实验 (Ablation Study)

论文逐步叠加技术验证了每一项的贡献：

1. 基础 GRPO: 30%
2. - Overlong Filtering: 36%
3. - Clip-Higher: 38%
4. - Soft Punishment: 41%
5. - Token-level Loss: 42%
6. - Dynamic Sampling: **50%**

### 4.3 训练动态与涌现能力

- **自我反思 (Self-Reflection)**：随着训练进行，模型自然涌现出了“Wait, let me rethink...”（等等，让我重新思考...）的行为，并能够纠正之前的错误。
- **长度变化**：模型生成的回复长度在训练过程中呈现健康的增长趋势，随后在 Soft Punishment 的作用下趋于稳定。

##  5. 总结 (Summary)

DAPO 是一个面向大规模 LLM 强化学习的高性能开源系统。通过 **Clip-Higher（防止熵坍塌）**、**Dynamic Sampling（提升样本效率）**、**Token-Level Loss（平衡长短序列）** 和 **Overlong Reward Shaping（稳定训练）** 四大核心技术，DAPO 成功解决了长思维链推理训练中的稳定性难题。

该工作不仅复现并超越了 DeepSeek R1 Zero 在同等规模下的效果，更重要的是通过开源代码和数据，为社区揭开了大规模 RL 训练的“黑盒”。