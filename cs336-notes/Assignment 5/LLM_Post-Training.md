<h1 style="text-align:center">LLM Post-Training</h1>

大模型的训练通常分为两个核心阶段：**预训练 (Pre-training)** 和 **后训练 (Post-training)**。

预训练让模型拥有了“海量的知识”，但它此时更像是一个只会续写文本的“狂野天才”，不懂得如何遵循指令。**SFT (Supervised Fine-Tuning)** 和 **RLHF (Reinforcement Learning from Human Feedback)** 就是后训练阶段最重要的两个步骤，目的是让这个天才变得“听话、好用、安全”。

### 1. SFT (Supervised Fine-Tuning, 有监督微调)

SFT 是后训练的第一阶段，也是基石。它的核心目标是**指令对齐（Instruction Alignment）**。

- **本质：** 依然是语言模型任务（Next Token Prediction），但数据分布和计算 Loss 的方式发生了变化。

- **数据格式：** 数据由成对的 $(Prompt, Response)$ 组成。

  - **Prompt:** 指令、问题或对话历史。
  - **Response:** 期望模型生成的标准答案（Ground Truth）。

- 关键技术点：Masking (掩码)

  在预训练中，模型对所有 token 计算 Loss。但在 SFT 中，我们通常只计算 Response 部分的 Loss，而将 Prompt 部分的 Loss 掩盖（Mask）掉。

  - *原因：* 我们希望模型学习“如何回答问题”，而不是学习“如何重复问题”。

  - 公式示意：
    $$
    \mathcal{L}_{SFT} = - \sum_{t=i}^{n} \log P(x_t | x_{1}, ..., x_{t-1})
    $$
    

    其中 $x_1...x_{i-1}$ 是 Prompt，$x_i...x_n$ 是 Response。

- **作用：** SFT 赋予了模型特定的行为模式（如不仅能续写小说，还能写代码、翻译、按 JSON 格式输出）。

- **局限性：** 这种基于“模仿学习”的方法存在上限。模型只是在拟合训练集中的人类回答，很难超越人类标注员的水平，且容易对长尾问题产生幻觉。

### 2. RLHF (Reinforcement Learning from Human Feedback)

RLHF 是为了解决 SFT 无法很好处理的**价值观对齐**（Helpful, Honest, Harmless）问题而引入的框架。

- **核心逻辑：** 既然直接让模型生成“完美答案”很难（SFT），那不如让模型生成多个答案，让人类来评判哪个更好（Reward Modeling），然后用强化学习算法让模型向高分方向进化。
- **RLHF 的标准三步走：**
  1. **SFT 阶段：** 训练一个有初步指令遵循能力的模型（即 Actor 模型）。
  2. **RM 阶段 (Reward Modeling)：** 训练一个奖励模型。
     - *数据：* 给定一个 Prompt，让模型生成 2 个回答 $(y_w, y_l)$，人类标注员标记 $y_w$ 优于 $y_l$（Winner vs Loser）。
     - *Loss：* 使用 Pairwise Ranking Loss（成对排序损失），最大化好回答与坏回答之间的分数差。
     - $$\mathcal{L}_{RM} = - \log(\sigma(r(x, y_w) - r(x, y_l)))$$
  3. **RL 阶段：** 使用强化学习算法（通常是 PPO），利用 RM 的打分来优化 SFT 模型。

### 3.  PPO (Proximal Policy Optimization，近端策略优化)

PPO 是 RLHF 第三步中最常用的**强化学习算法**。在 NLP 语境下，它极为复杂，因为它涉及到同时维护多个模型。

- PPO 在大模型中的架构（4-Model 架构）：

  为了运行 PPO，显存中通常需要同时加载 4 个模型：

  1. **Actor (策略模型):** 我们正在训练的 LLM，参数可变。
  2. **Reference Model (参考模型):** 通常是 SFT 后的原始模型，参数冻结。用于计算 KL 散度。
  3. **Critic (评论家模型):** 用于估计状态价值函数 $V(s)$，辅助 Actor 更新，参数可变。
  4. **Reward Model (奖励模型):** 也就是第二步训练出来的模型，给 Actor 的输出打分，参数冻结。

- 目标函数与 KL 散度惩罚 (KL Penalty)：

  PPO 的核心目标是最大化 Reward，但为了防止模型为了高分而“崩坏”（Reward Hacking，例如输出乱码但正好骗过 RM），我们必须约束它不能偏离 SFT 模型太远。

  - 最终奖励计算：
    $$
    R_{total} = R_{model}(x, y) - \beta \cdot \log \frac{\pi_{\theta}^{RL}(y|x)}{\pi^{SFT}(y|x)}
    $$
    其中后一项就是 KL 散度惩罚，$\beta$ 是控制约束力度的系数。

- **PPO 的特点：**

  - *优势：* 理论严谨，在处理极其复杂的推理任务时，上限通常被认为比 SFT 高。
  - *劣势：* 训练极不稳定，超参数敏感，且因为要加载 4 个模型，显存开销巨大，吞吐量低。

### 4.  DPO (Direct Preference Optimization, 直接偏好优化)

DPO 是 2023 年提出的一种颠覆性算法（由斯坦福大学等机构提出）。它在数学上证明了：**我们其实不需要显式地训练一个 Reward Model，也不需要复杂的 PPO 采样过程。**

- 核心洞察：

  DPO 的作者推导出一个数学关系：最优的策略模型（Policy）和最优的奖励函数（Reward Function）之间存在一一映射关系。因此，我们可以直接用“偏好数据”构建 Loss 函数来优化模型。

- **工作流程：**

  1. 不需要训练 Reward Model。
  2. 直接使用偏好数据集 $(Prompt, y_{win}, y_{lose})$。
  3. 在 SFT 模型的基础上直接微调。

- DPO Loss 函数：

  DPO 的目标是增加“好回答”的概率，降低“坏回答”的概率，其 Loss 形式非常简洁：
  $$
  \mathcal{L}_{DPO} = - \log \sigma \left( \beta \log \frac{\pi_{\theta}(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log \frac{\pi_{\theta}(y_l|x)}{\pi_{ref}(y_l|x)} \right)
  $$
  这个公式本质上是在做一个分类任务，直接优化策略模型 $\pi_{\theta}$。

- **DPO 的特点：**

  - *稳定性：* 就像训练普通的 SFT 一样稳定，不容易发散。
  - *效率：* 只需要加载 Actor 和 Reference 两个模型，显存占用减半，无需采样，速度快。
  - *效果：* 在大多数通用聊天任务中，DPO 的效果已经匹敌甚至超越了复杂的 PPO。

### 5. 方法对比

| **维度**         | **SFT (有监督微调)**             | **PPO (RLHF 经典算法)**               | **DPO (直接偏好优化)**                    |
| ---------------- | -------------------------------- | ------------------------------------- | ----------------------------------------- |
| **核心机制**     | 极大似然估计 (MLE)，模仿正确答案 | 强化学习 (RL)，通过奖励信号探索       | 偏好优化的分类任务，数学转换              |
| **数据需求**     | $(Prompt, Response)$ 标准问答对  | $(Prompt, y_w, y_l)$ 偏好排序对       | $(Prompt, y_w, y_l)$ 偏好排序对           |
| **模型数量**     | 1 个 (Actor)                     | **4 个** (Actor, Ref, Critic, Reward) | 2 个 (Actor, Ref)                         |
| **显存开销**     | 低                               | **极高** (通常需要多卡甚至多机)       | 中等 (约为 SFT 的 1.5 倍)                 |
| **训练稳定性**   | 极高，容易收敛                   | **极低**，超参数极其敏感，难调试      | 高，接近 SFT                              |
| **主要解决问题** | 格式遵循、知识注入               | 复杂推理、缓解幻觉、创造性探索        | 风格对齐、减少有害性、通用对话            |
| **当前业界地位** | 必经的基础阶段                   | 在逻辑/数学/代码等硬核领域仍有优势    | 通用 Chat 模型的首选微调方案 (如 Llama 3) |

### 6. On-Policy Policy Gradient（在线策略梯度）

强化学习算法是一种**在线策略（on-policy）算法**：训练数据由当前正在优化的策略生成。

#### 流程拆解

我们可通过拆解 REINFORCE 算法的流程来理解这一点：

1. **采样轨迹**：从当前策略 $\pi_\theta$ 中采样一批轨迹 $\{\tau^{(i)}\}_{i=1}^N$。

2. **估计策略梯度**：对策略梯度进行近似估计：  
   $$
   \nabla_\theta J(\pi_\theta) \approx \hat{g} = \frac{1}{N} \sum_{i=1}^N \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)}) R(\tau^{(i)})
   $$
   
3. **更新策略参数**：利用计算得到的梯度更新策略参数：  
   $$
   \theta \leftarrow \theta + \alpha \hat{g}
   $$
   
   其中 $\alpha$ 为学习率。

#### 效率问题

该算法需要执行大量推理来采样新的轨迹批次，却仅能进行一步梯度更新。由于语言模型（LM）的行为通常无法在单步更新中发生显著变化，这种在线策略方法的效率极低。

### 7. Off-Policy Policy Gradient（离线策略梯度）

在离线策略（off-policy）学习中，轨迹（rollouts）的采样来源不再是当前正在优化的策略，而是其他策略。主流策略梯度算法（如 PPO、GRPO）的离线策略变体，会利用策略先前版本 $\pi_{\theta_{\text{old}}}$ 生成的轨迹，来优化当前策略 $\pi_{\theta}$。

#### 离线策略梯度估计量

其离线策略梯度的估计量为：

$$
\hat{g}_{\text{off-policy}} = \frac{1}{N} \sum_{i=1}^N \sum_{t=0}^T \frac{\pi_\theta(a_t^{(i)} \mid s_t^{(i)})}{\pi_{\theta_{\text{old}}}(a_t^{(i)} \mid s_t^{(i)})} \cdot \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)}) \cdot R(\tau^{(i)})
$$



#### 重要性采样解释

该估计量可看作基础策略梯度（vanilla policy gradient）的重要性采样（importance sampling）版本，其中 $\frac{\pi_\theta(a_t^{(i)} \mid s_t^{(i)})}{\pi_{\theta_{\text{old}}}(a_t^{(i)} \mid s_t^{(i)})}$ 是重要性权重（reweighting term）。事实上，上述公式可通过重要性采样推导得出，且只需满足"当前策略 $\pi_\theta$ 与旧策略 $\pi_{\theta_{\text{old}}}$ 差异不大"这一合理近似条件即可成立。
