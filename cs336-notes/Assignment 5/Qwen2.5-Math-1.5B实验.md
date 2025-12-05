<h1 style="text-align:center">Qwen2.5-Math-1.5B</h1>

# MATH-500数据集

## 原始模型

- **实验结果：**

​	Evaluation Summary:
​	Average format_reward: 0.3820
​	Average answer_reward: 0.1500
​	Average reward: 0.1500

## SFT 微调

- **算法：**

  ![image-20251204150245832](C:\Users\luowe\AppData\Roaming\Typora\typora-user-images\image-20251204150245832.png)

- **实验设置：**

  ```json
  # lora设置
  
  # 训练设置
  
  ```

- **实验结果：**

​	Evaluation Summary:
​	Average format_reward: 0.6120
​	Average answer_reward: 0.2620
​	Average reward: 0.2620

## Expert Iteration 微调

- **算法：**

​	![image-20251204150234897](C:\Users\luowe\AppData\Roaming\Typora\typora-user-images\image-20251204150234897.png)

- **实验设置：**

  ```json
  # lora设置
  
  # 训练设置
  
  ```

- **实验结果：**

​	Evaluation Summary:
​	Average format_reward: 0.7580
​	Average answer_reward: 0.3700
​	Average reward: 0.3700

## GRPO微调

- **算法：**

  ![image-20251204155053663](C:\Users\luowe\AppData\Roaming\Typora\typora-user-images\image-20251204155053663.png)

- 

## DPO微调





# GRPO（Group Relative Policy Optimization）

## 优势估计（Advantage Estimation）

GRPO 的核心思想是：针对每个问题，从策略 $\pi_\theta$ 中采样多个输出，并利用这些输出计算一个基线。这种方式的优势在于，我们无需学习神经网络价值函数 $V_\phi(s)$——该函数不仅训练难度大，而且从系统实现角度来看也较为繁琐。

对于某个问题 \(q\)，以及从 $\pi_\theta(\cdot \mid q)$ 中采样得到的 \(G\) 个输出 $\{o^{(i)}\}_{i=1}^G$，设 $r^{(i)} = R(q, o^{(i)})$ 为第 $i$ 个输出的奖励，第 $i$ 个输出的组归一化奖励（即优势）计算公式为：

$$
A^{(i)} = \frac{r^{(i)} - \text{mean}(r^{(1)}, r^{(2)}, \dots, r^{(G)})}{\text{std}(r^{(1)}, r^{(2)}, \dots, r^{(G)}) + \text{advantage\_eps}}
$$
其中，$\text{advantage\_eps}$ 是一个极小的常数，用于避免分母为零。需要注意的是，该优势 $A^{(i)}$ 对输出 $o^{(i)}$ 中的每个 Token 都相同，即对所有 $t \in \{1, \dots, |o^{(i)}|\}$，均有 $A_t^{(i)} = A^{(i)}$。

## GRPO 目标函数（GRPO Objective）

GRPO 的目标函数融合了三个核心思想：

1. 离线策略梯度；
2. 基于组归一化的优势计算；
3. 裁剪机制（借鉴近端策略优化（PPO））。

裁剪机制的作用是：当使用同一批轨迹进行多步梯度更新时，维持训练的稳定性。其原理是通过限制当前策略 $π_θ$ 与旧策略 $\pi_{\theta_{\text{old}}}$ 的差异，避免策略更新幅度过大。

## GRPO-Clip 目标函数及裁剪机制分析

### GRPO-Clip 目标函数

GRPO-Clip 的整体优化目标为：
$$
\mathbb{E}*{q\sim D,{o^{(i)}}*{i=1}^G \sim \pi_\theta(\cdot\mid q)}
 \left[
 \frac{1}{G}
 \sum_{i=1}^{G}
 \frac{1}{|o^{(i)}|}
 \sum_{t=1}^{|o^{(i)}|}
 \text{逐Token目标函数}
 \right]
$$

------

### 逐 Token 目标函数（per-token objective）

$$
\min\left(
 \frac{
 \pi_\theta(o^{(i)}*t \mid q, o^{(i)}*{<t})
 }{
 \pi_{\theta_{\text{old}}}(o^{(i)}*t \mid q, o^{(i)}*{<t})
 } A^{(i)},
 \text{clip}\left(
 \frac{
 \pi_\theta(o^{(i)}*t\mid q,o^{(i)}*{<t})
 }{
 \pi_{\theta_{\text{old}}}(o^{(i)}*t\mid q,o^{(i)}*{<t})
 },
 1-\epsilon,
 1+\epsilon
 \right) A^{(i)}
 \right)
$$

其中超参数 $\epsilon > 0$ 用于控制策略更新的最大允许变化幅度。

------

### 更易理解的改写方式

定义：
$$
g(\epsilon, A^{(i)})=
 \begin{cases}
 (1+\epsilon)A^{(i)}, & A^{(i)} \ge 0 \\
 (1-\epsilon)A^{(i)}, & A^{(i)} < 0
 \end{cases}
$$
则逐 Token 目标函数可重写为：
$$
\text{逐Token目标函数} = 

\min\left(
 \frac{
 \pi_\theta(o^{(i)}*t\mid q,o^{(i)}*{<t})
 }{
 \pi_{\theta_{\text{old}}}(o^{(i)}*t\mid q,o^{(i)}*{<t})
 }A^{(i)},
 g(\epsilon, A^{(i)})
 \right)
$$


------

### 裁剪机制的作用拆解

#### 情况一：优势 $A^{(i)} > 0$

逐 Token 目标函数变为：
$$
\min\left(
 \frac{
 \pi_\theta(o^{(i)}*t\mid q,o^{(i)}*{<t})
 }{
 \pi_{\theta_{\text{old}}}(o^{(i)}*t\mid q,o^{(i)}*{<t})
 },
 1+\epsilon
 \right)A^{(i)}
$$
含义：

- $\pi_\theta$ 若 **增大动作概率**，目标函数随之上升（因为 $A^{(i)} > 0$）。

- 但裁剪限制比例不能超过 $1+\epsilon$：
  $$
  \pi_\theta(o^{(i)}*t) > (1+\epsilon)\pi*{\theta_{\text{old}}}(o^{(i)}_t)
   \Rightarrow
   \text{目标函数达到最大值 } (1+\epsilon)A^{(i)}
  $$

- 防止策略过度偏离旧策略 $\pi_{\theta_{\text{old}}}$。

------

#### 情况二：优势 $A^{(i)} < 0$

此时应 **降低动作概率**：

- 但裁剪机制限制比例不能低于 $1-\epsilon$。

即：
$$
\pi_\theta(o^{(i)}*t) \ge (1-\epsilon)\pi*{\theta_{\text{old}}}(o^{(i)}_t)
$$
这避免了策略对不利动作的概率降低过快，从而保证训练稳定性



# DPO（Direct Preference Optimization）

在 RLHF 中，需先基于偏好数据显式训练奖励模型 $r_\theta$，再优化语言模型以生成高奖励响应。DPO 的核心洞察是：无需先（a）找到与偏好数据一致的最优奖励模型 $r^*$，再（b）找到该奖励模型对应的最优策略 $\pi_r$；相反，可直接推导最优奖励模型的重新参数化形式，使其能用最优策略本身表示：

$$
r(x,y) = \beta \log \frac{\pi_r(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)
$$

其中：
- $\pi_{\text{ref}}$ 为“参考策略”：即 SFT 后的原始模型，需避免优化后的模型偏离该模型过多；
- $\beta$ 为超参数：控制偏离参考策略 $\pi_{\text{ref}}$ 的惩罚强度；
- $\pi_r$ 为奖励模型 $r$ 对应的最优策略：即该奖励模型下的最优语言模型；
- $Z(x)$ 为仅依赖于指令的归一化常数（配分函数），与响应 $y$ 无关。

注意，RLHF 中公式（1）的单样本损失仅依赖于不同响应的奖励差异。计算奖励差异时，配分函数 $Z(x)$ 会被抵消，最终得到 DPO 更简洁的单样本损失函数：

$$
\ell_{\text{DPO}}(\pi_\theta, \pi_{\text{ref}}, x, y_w, y_l) = -\log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right)
$$

需注意：
- 与 RLHF 不同，计算 DPO 损失时无需在对齐过程中采样响应——只需计算条件对数概率，因此不存在显式的“强化学习”步骤；
- 偏好数据也不一定来自人类标注——已有多项研究表明，使用其他语言模型（通过提示让其根据特定标准评判同一查询的两组不同响应）生成的偏好数据，也能成功应用这些方法。因此，该过程也不一定涉及“人类反馈”。