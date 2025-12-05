

### MOE(Mixture of experts)

MoE 本质上是一种稀疏模型架构

在标准的 Transformer 模型（我们称之为“密集模型”）中，每个输入 token 在通过每一层时，都会**激活并更新该层的所有参数**。例如，在 FFN（Feed-Forward Network）层，一个 token 会经过两个大的线性层。

MoE 的核心思想是：**用多个“专家”（Experts）来替换单个 FFN 层，并引入一个“门控网络”（Gating Network）或“路由器”（Router）来决定每个 token 应该由哪些专家来处理。**

这种设计的最大优势是：**你可以在不显著增加计算成本（FLOPs）的情况下，极大地增加模型的总参数量。**1

#### 1. 核心组件

一个 MoE 层主要由两部分组成：

1. **N 个专家 (Experts)：**
   - 每个专家本身通常就是一个标准的 FFN（前馈网络）。
   - 所有专家的架构都相同，但**权重是独立训练、互不相同的**。
   - 你可以把它们想象成 N 个并行的、具有不同“知识”的小型 FFN。
2. **一个门控网络 (Gating Network / Router)：**
   - 这是一个小型的神经网络（通常只是一个线性层 + Softmax）。
   - 它的工作是**“路由”**：对于**每一个**输入的 token，门控网络会输出一个概率分布，表示该 token 应该被分配给各个专家的“置信度”。

#### 2. MoE (稀疏) vs. FFN (密集) 的对比

| **特性**         | **标准 FFN (Dense Model)**      | **MoE (Sparse Model)**                              |
| ---------------- | ------------------------------- | --------------------------------------------------- |
| **结构**         | 1 个 FFN 层                     | N 个 FFN 专家 + 1 个 Gating Network                 |
| **参数**         | 总参数 = 1 个 FFN               | 总参数 = (N * 1 个 FFN) + Gating                    |
| **计算 (FLOPs)** | 每个 token 激活 **100%** 的参数 | 每个 token 仅激活 **Top-K** 个专家 (e.g., K=2)      |
| **示例**         | GPT-3 (175B)                    | Mixtral (8x7B)                                      |
| **说明**         | 计算昂贵，但参数高效。          | **参数量巨大** (e.g., 8 个专家)，但**计算量可控**。 |

以 Mixtral 8x7B 为例：

- 它有 8 个专家 (8x)。
- 对于每个 token，门控网络会选择 **2 个**（K=2）最合适的专家来处理它。
- 所以，尽管模型总参数量是 8 * 7B ≈ 47B（实际总参数，加上共享的注意力层等），但它在推理时每个 token 实际使用的参数量大约只有 12.9B 左右。
- **结果：** 它以约等于一个 13B 密集模型的计算成本，获得了远超 13B 模型的性能，甚至能媲美 70B 的 Llama 2。

#### 3. 关键技术：Top-K 路由

如果门控网络对每个 token 都计算所有 N 个专家的加权平均值，那它就又变回“密集”模型了，计算成本将是 N 倍。

稀疏性的关键在于**Top-K 路由**：

1. 对于一个 token，门控网络输出 N 个专家的分数（logits）。
2. 通过 `Softmax` 将分数转换-为概率。
3. 我们**只选择概率最高的 K 个专家**（例如 K=1 或 K=2）。
4. 该 token 的最终输出 = **这 K 个专家输出的加权和**。权重就是它们各自的（归一化后的）Softmax 概率。

#### 4. 主要挑战：负载均衡 (Load Balancing)

MoE 的一个主要挑战是**训练稳定性**和**负载均衡**。

- **问题：** 如果 Gating Network “偷懒”，把所有 token 都路由到某几个“热门”专家（比如专家 #1 和 #3），那么：
  1. 热门专家会过拟合，计算成为瓶颈。
  2. 其他“冷门”专家得不到训练，其参数被浪费。
- **解决方案：** 引入一个**辅助损失函数 (Auxiliary Loss / Balancing Loss)**。
  - 这个损失函数会“惩罚”不均衡的路由。
  - 它鼓励 Gating Network **将 token 尽可能均匀地分配给所有 N 个专家**，确保每个专家都能得到充分的训练。
  - 最终的总损失 = 任务损失 (e.g., 交叉熵) + (一个小的超参 $\alpha$ * 负载均衡损失)。


```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import math
torch.manual_seed(42)
from einops import rearrange, einsum, reduce
```

### Dense Model
Dense Model是一个标准FFN层，通常在 Transformer 块中使用。它由两个线性层和一个激活函数（如 GELU 或 SiLU/SwiGLU）组成。

```python
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.fc3 = nn.Linear(d_model, d_ff)
    
    def forward(self, x):
        x_up = F.silu(self.fc1(x)) * self.fc3(x)
        x = self.fc2(x_up)
        return x

# Dense Model
# 一个标准的密集前馈网络 (FFN)，也用作 MoE 中的“专家”
class DenseFFN(nn.Module):
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_model)
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x

D_MODEL = 512  # 模型的维度
D_HIDDEN = 2048 # FFN 隐藏层维度
BATCH_SIZE = 4
SEQ_LEN = 10

# 1. 密集模型
dense_model = DenseFFN(d_model=D_MODEL, d_hidden=D_HIDDEN)
x = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)

# 密集模型的前向传播
output = dense_model(x)

print(f"--- Dense FFN ---")
print(f"输入形状: {x.shape}")
print(f"输出形状: {output.shape}")
print(f"总参数量: {sum(p.numel() for p in dense_model.parameters()):,}")
```

### Sparse Model
Sparse Model 属于一个稀疏 MoE 层，它包含 num_experts 个 DenseFFN 实例和一个 gating_network。

```python
# Sparse MoE Model
class SparseMoE(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, num_experts: int, top_k: int):
        """
        参数:
        d_model: 输入和输出的维度
        d_hidden: 每个专家 FFN 的隐藏层维度
        num_experts: 专家的数量
        top_k: 为每个 token 选择的专家数量
        """
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        # 创建一个专家列表，每个都是一个DenseFFN
        self.experts = nn.ModuleList([DenseFFN(d_model, d_hidden) for _ in range(num_experts)])
        # Gating Network（Routing），一个简单的线性层，输出N个专家的分数
        self.gate = nn.Linear(d_model, num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状: [batch_size, seq_len, d_model]
        batch_size, seq_len, d_model = x.shape

        # 为了进行 token 级别的路由，将 batch 和 seq_len 维度展平
        x_flat = x.view(-1, d_model)
        num_tokens = x_flat.size(0)

        # 通过Gating Network获取路由分数
        # 形状: [num_tokens, num_experts]
        router_logits = self.gate(x_flat)

        # 使用Softmax计算路由权重
        router_weights_all = F.softmax(router_logits, dim=-1)

        # 计算 top-k 专家索引和对应的分数
        # topk_weights 形状: [num_tokens, top_k]
        # topk_indices 形状: [num_tokens, top_k]
        topk_weights, topk_indices = torch.topk(router_weights_all, self.top_k, dim=-1)
        # 归一化 Top-K 分数，使其和为 1（可选，可以稳定训练）
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        
        # 计算专家输出
        # 因为我们不想在所有专家上运行所有 token

        # 初始化最终输出张量
        final_output = torch.zeros_like(x_flat)
        # 创建一个稀疏的 one-hot 掩码，用于高效地将 token 分配给专家
        # router_mask 形状: [num_tokens, top_k, num_experts]
        router_mask = F.one_hot(topk_indices, num_classes=self.num_experts) 

        # 计算负载均衡损失 (辅助损失)
        # 我们希望每个专家处理的 token 数量 (P) 和 Gating 权重 (f) 保持均衡
        # f_i: 专家 i 的平均路由概率， shape： [num_experts]
        f_i = router_weights_all.mean(dim=0)
        # P_i: 路由到专家 i 的 token 比例，shape： [num_experts]
        P_i = router_mask.float().sum(dim=1).mean(dim=0)
        # 负载均衡损失 L_balance = num_experts * (f_i * P_i)
        # 我们希望 f_i 和 P_i 都接近 1/num_experts
        load_balance_loss = self.num_experts * torch.sum(f_i * P_i)

        # --- 核心计算：将 token 路由到专家 ---
        # 将 topk_weights 扩展以匹配专家输出的 d_model 维度
        # topk_weights 形状: [num_tokens, top_k, 1]
        topk_weights_expanded = topk_weights.unsqueeze(-1)

        # 循环top-k次
        for k in range(self.top_k):
            # 获取当前 top-k 专家的索引
            # 形状: [num_tokens]
            expert_indices = topk_indices[:, k]

            # 获取路由到这些专家的 token 的权重
            # 形状: [num_tokens, 1]
            weights_k = topk_weights_expanded[:, k]

            # 循环num_experts次，计算每个专家的输出
            for i in range(self.num_experts):
                # 找到路由到专家 i 的 token 的掩码
                # 形状: [num_tokens]
                token_mask = (expert_indices == i)

                # 如果没有 token 被路由到这个专家，就跳过
                if token_mask.sum() == 0:
                    continue

                # 获取这些 token 的输入
                # 形状: [num_tokens_for_expert_i, d_model]
                tokens_for_expert = x_flat[token_mask]

                # 通过专家网络计算第i个专家的输出
                expert_output = self.experts[i](tokens_for_expert)
                
                # 将专家输出加权
                weighted_output = expert_output * weights_k[token_mask]

                # 将加权输出累加到最终输出
                final_output.index_add_(0, torch.where(token_mask)[0], weighted_output)

        # 将输出形状恢复为 [batch_size, seq_len, d_model]
        final_output = final_output.view(batch_size, seq_len, d_model)
        
        # 返回最终输出和负载均衡损失(需要加到主损失函数中)
        return final_output, load_balance_loss
    

NUM_EXPERTS = 8
TOP_K = 2

# 2. 稀疏 MoE 模型
sparse_moe_model = SparseMoE(
    d_model=D_MODEL,
    d_hidden=D_HIDDEN,
    num_experts=NUM_EXPERTS,
    top_k=TOP_K
)

# 稀疏 MoE 的前向传播
moe_output, load_balance_loss = sparse_moe_model(x)

print(f"\n--- Sparse MoE ---")
print(f"输入形状: {x.shape}")
print(f"MoE 输出形状: {moe_output.shape}")
print(f"负载均衡损失: {load_balance_loss.item()}")

# 比较参数量
dense_params = sum(p.numel() for p in dense_model.parameters())
sparse_params = sum(p.numel() for p in sparse_moe_model.parameters())

print(f"\n--- 参数对比 ---")
print(f"Dense FFN (1 个专家) 参数: {dense_params:,}")
print(f"Sparse MoE ({NUM_EXPERTS} 个专家) 参数: {sparse_params:,}")
print(f"MoE 参数大约是 Dense 的 {sparse_params / dense_params:.2f} 倍")
print(f"但是，每个 token 的计算量只用了 {TOP_K} / {NUM_EXPERTS} ({TOP_K}个) 专家！")
         
```

### Routing

路由（Routing）是 MoE 架构的灵魂，它如何工作直接决定了模型的效率和性能。

| **路由策略**      | **核心思想**                          | **优点**                              | **缺点**                         |
| ----------------- | ------------------------------------- | ------------------------------------- | -------------------------------- |
| **标准 Top-K**    | Token 选择 K 个最匹配的专家。         | 灵活性高，性能好 (K>1)。              | 负载不均，需要辅助损失。         |
| **Switch 路由**   | Token 选择 1 个专家，但专家有容量 C。 | 计算高效，硬件友好，负载均衡。        | Token 会被“丢弃”，性能可能受损。 |
| **Expert-Choice** | 专家选择 C 个最匹配的 Token。         | **完美的负载均衡**，没有 Token 掉落。 | Token 可能“饥饿”（未被选中）。   |


#### Token-Choice 路由 (标准 Top-K)
**机制**: 每个 Token 独立地查看所有 N 个专家，并通过 Gating Network（路由器）计算出一个分数。Token 随后被发送给分数最高的 K 个专家（例如 K=2）。

**优点**:

- **灵活性**: 每个 Token 都可以根据内容动态选择最合适的专家。
- **质量高**: Top-K（K>1）允许 Token 组合来自不同专家的知识，通常比 Top-1 性能更好。

**挑战**:

- **负载不均 (Load Imbalance)**: 某个“热门”专家可能被分配了 50% 的 Token，而另一个“冷门”专家只被分配了 2%。
- **解决方案**: 引入**负载均衡损失 (Load Balancing Loss)**，如上一个代码所示，以“软性”方式鼓励路由器均匀分配。



#### Noisy Top-K Gating 路由
噪声门控是 GShard 论文中提出的一种简单而有效的方法。

机制：在训练时，向 Gating Network 的 logits (Softmax 之前) 添加一些随机高斯噪声。

$$\text{logits}_{\text{noisy}} = \text{logits} + \text{Normal}(0, \sigma^2)$$

**为什么有效**：

1. **防止“马太效应”**：防止路由器过早地“锁定”几个热门专家。噪声会“晃动”路由决策，迫使冷门的专家偶尔也能收到 Token，从而得到训练。
2. **鼓励探索**：它本质上是一种探索机制，确保模型的路由决策更具鲁棒性。

```python
class NoisyTopKRouter(nn.Module):
    """
    一个 Top-K 路由器，实现了噪声门控 (Noisy Gating)。
    """
    def __init__(self, d_model: int, num_experts: int, top_k: int, noise_std: float = 1.0):
        super().__init__()
        self.gating_network = nn.Linear(d_model, num_experts, bias=False)
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std # 噪声的标准差

    def forward(self, x_flat: torch.Tensor):
        # x_flat 形状: [num_tokens, d_model]
        
        # [num_tokens, num_experts]
        router_logits = self.gating_network(x_flat)
        
        # --- 核心：添加噪声 ---
        if self.training: # 仅在训练时添加噪声
            # 噪声形状与 logits 相同
            noise = torch.randn_like(router_logits) * self.noise_std
            router_logits = router_logits + noise
        
        # 后续步骤相同 (Softmax, Top-K...)
        router_probs = F.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        
        # (通常，噪声门控会与方案 A 的 L_balance 结合使用)
        
        print(f"--- 方案 B: 噪声门控 (Noisy Gating) ---")
        if self.training:
            print("处于训练模式，已添加路由噪声。")
        else:
            print("处于评估模式，未添加噪声。")
        
        return topk_weights, topk_indices

# --- 演示 ---
router_noisy = NoisyTopKRouter(D_MODEL, NUM_EXPERTS, TOP_K)

# 测试噪声门控路由
x_flat = x.view(-1, D_MODEL)
topk_weights_noisy, topk_indices_noisy = router_noisy(x_flat)
print(f"Top-K 权重形状: {topk_weights_noisy.shape}")
print(f"Top-K 索引形状: {topk_indices_noisy.shape}")

```

#### Token-Choice with Capacity (Switch Transformer 路由)
Switch路由是 Google 的 Switch Transformer（万亿参数模型）中使用的关键路由策略。它通过设置“硬性”容量来解决负载不均问题。

- **机制**:
  1. 它是一种 **Top-1** 路由（K=1）。每个 Token 只选择一个最可能的专家。
  2. 每个专家被设置了一个**“容量” (Capacity)**，即它在一次前向传播中最多能处理多少个 Token。
  3. 容量通常设置为 `(总 Token 数 / 专家数) * 容量因子` (例如，`C = 1.25`)。
  4. **Token 掉落**: 如果一个专家被分配的 Token 数量超过了它的容量，**多余的 Token 会被“丢弃” (dropped)**。
  5. “丢弃”意味着该 Token **不经过专家层处理**，而是直接通过残差连接（Residual Connection）跳到下一层（即 `output = input`）。
- **优点**:
  - **计算稳定**: 每个专家的计算负载是固定的（最大为容量 C），这使得在 TPU/GPU 上的硬件加速和并行化变得极其高效。
  - **简单**: Top-1 路由的实现比 Top-K 更简单。
- **挑战**:
  - **Token 掉落**: 如果容量因子设置得太低，很多 Token 会被丢弃，导致模型性能下降。
  - **负载均衡损失**: 尽管有硬容量，它仍然需要一个辅助的负载均衡损失，以防止路由器“偷懒”总是尝试把 Token 塞给同一个专家（导致大量 Token 被丢弃）。

```python
class SwitchRouter(nn.Module):
    """
    Switch Transformer 路由 (Token-Choice with Capacity)。
    
    这是一种 Top-1 路由，具有专家容量限制。
    """
    def __init__(self, d_model: int, num_experts: int, d_hidden: int, 
                 capacity_factor: float = 1.25, drop_tokens: bool = True):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.d_hidden = d_hidden
        self.capacity_factor = capacity_factor
        self.drop_tokens = drop_tokens

        # 1. 专家
        self.experts = nn.ModuleList(
            [DenseFFN(d_model, d_hidden) for _ in range(num_experts)]
        )

        # 2. Gating Network
        self.gating_network = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor):
        # x 形状: [batch_size, seq_len, d_model]
        batch_size, seq_len, d_model = x.shape
        
        # 展平为 Token 列表
        # 形状: [num_tokens, d_model]
        x_flat = x.view(-1, d_model)
        num_tokens = x_flat.shape[0]
        
        # 1. 计算专家容量
        # 每个专家最多能处理的 Token 数量
        expert_capacity = int((num_tokens / self.num_experts) * self.capacity_factor)

        # 2. 计算 Gating 分数和辅助损失
        # 形状: [num_tokens, num_experts]
        router_logits = self.gating_network(x_flat)
        router_probs = F.softmax(router_logits, dim=-1)
        
        # 计算辅助负载均衡损失 (与标准 MoE 相同)
        # f_i: 专家 i 的平均路由概率
        f_i = router_probs.mean(dim=0)
        # P_i: 路由到专家 i 的 Token 比例 (这里用 one_hot 来近似)
        P_i = (F.one_hot(router_probs.argmax(dim=-1), self.num_experts).float() / num_tokens).sum(dim=0)
        load_balancing_loss = self.num_experts * torch.sum(f_i * P_i)

        # 3. 执行 Top-1 路由
        # 形状: [num_tokens]
        top_1_weights, top_1_indices = torch.topk(router_probs, 1, dim=-1)
        top_1_indices = top_1_indices.squeeze(-1) # 形状: [num_tokens]
        top_1_weights = top_1_weights.squeeze(-1) # 形状: [num_tokens]

        # 4. 执行容量限制 (Capacity Gating)
        # 我们需要知道每个 Token 是其所选专家的第几个 Token
        
        # [num_tokens, num_experts]
        expert_mask = F.one_hot(top_1_indices, self.num_experts)
        
        # [num_tokens] (每个 Token 在其专家队列中的位置, 1-based)
        # cumsum(0) 会计算每个专家到目前为止累积了多少 Token
        position_in_expert = (expert_mask.float().cumsum(dim=0) * expert_mask).sum(dim=-1)
        
        # 掩码：如果 Token 的位置 <= 容量，则保留
        # 形状: [num_tokens]
        capacity_mask = position_in_expert <= expert_capacity

        # [num_tokens]
        # 对于被丢弃的 Token，将其 Gating 权重设为 0
        gating_weights = top_1_weights * capacity_mask.float()

        # 5. 路由 Token 并计算专家输出
        final_output = torch.zeros_like(x_flat)
        
        for e in range(self.num_experts):
            # 找到所有被路由到专家 e 且未被丢弃的 Token
            token_indices_for_expert = torch.where((top_1_indices == e) & capacity_mask)[0]
            
            if token_indices_for_expert.numel() > 0:
                # [num_tokens_for_expert, d_model]
                tokens_for_expert = x_flat[token_indices_for_expert]
                
                # 计算专家输出
                expert_output = self.experts[e](tokens_for_expert)
                
                # [num_tokens_for_expert, 1]
                weights_for_expert = gating_weights[token_indices_for_expert].unsqueeze(-1)
                
                # 加权并写回 (Scatter add)
                final_output.index_add_(0, token_indices_for_expert, expert_output * weights_for_expert)

        # 6. 处理被丢弃的 Token
        if not self.drop_tokens:
            # 如果不允许丢弃，让它们通过残差连接
            # 找到所有被丢弃的 Token
            dropped_mask = ~capacity_mask
            
            # [num_dropped_tokens, d_model]
            dropped_tokens = x_flat[dropped_mask]
            
            # 将它们直接添加到输出中（等效于 output = input）
            final_output.index_add_(0, torch.where(dropped_mask)[0], dropped_tokens)
            
        # 恢复原始形状
        final_output = final_output.view(batch_size, seq_len, d_model)
        
        # 返回输出和辅助损失
        return final_output, load_balancing_loss
    
# 3. Switch Transformer 路由示例
switch_router = SwitchRouter(
    d_model=D_MODEL,
    num_experts=NUM_EXPERTS,
    d_hidden=D_HIDDEN,
    capacity_factor=1.25,
    drop_tokens=False
)
# Switch Transformer 的前向传播
switch_output, switch_load_balance_loss = switch_router(x)
print(f"\n--- Switch Transformer Router ---")
print(f"输入形状: {x.shape}")
print(f"Switch 输出形状: {switch_output.shape}")
print(f"负载均衡损失: {switch_load_balance_loss.item()}")
print(f"参数量: {sum(p.numel() for p in switch_router.parameters()):,}")
```

#### Expert-Choice 路由

这是一种完全不同的范式。与其让 Token 选择专家，不如让**专家选择 Token**。

- **机制**:
  1. Gating Network 仍然计算一个 `[num_tokens, num_experts]` 的分数矩阵。
  2. 我们将这个矩阵**转置**为 `[num_experts, num_tokens]`。
  3. 现在，**每个专家**（每一行）查看所有的 Token，并**选择分数最高的 C 个 Token** (C 是专家的容量)。
  4. 每个专家并行处理它选择的 C 个 Token。
  5. 最后，将所有专家的输出加权并“分散”回它们各自的 Token 位置。
- **优点**:
  - **完美的负载均衡**: 每个专家总是处理 C 个 Token。没有负载不均，也没有 Token 掉落。
- **挑战**:
  - **Token 饥饿**: 一个 Token 可能**没有被任何专家选中**。
  - **Token 过载**: 一个 Token 可能**被多个专家同时选中**。
  - **解决方案**: 现实中的实现（例如 V-MoE）更复杂，通常会确保每个 Token 至少被 K 个专家选中（例如 K=2），但这会增加路由的复杂性。

```python
class ExpertChoiceRouter(nn.Module):
    """
    Expert-Choice 路由 (简化版)。
    
    每个专家从所有 Token 中选择 Top-C 个 Token 进行处理。
    """
    def __init__(self, d_model: int, num_experts: int, d_hidden: int, 
                 expert_capacity: int):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.d_hidden = d_hidden
        self.expert_capacity = expert_capacity # C

        # 1. 专家
        self.experts = nn.ModuleList(
            [DenseFFN(d_model, d_hidden) for _ in range(num_experts)]
        )

        # 2. Gating Network
        self.gating_network = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor):
        # x 形状: [batch_size, seq_len, d_model]
        batch_size, seq_len, d_model = x.shape
        
        # 展平为 Token 列表
        # 形状: [num_tokens, d_model]
        x_flat = x.view(-1, d_model)
        num_tokens = x_flat.shape[0]

        # 1. 计算 Gating 分数
        # 形状: [num_tokens, num_experts]
        router_logits = self.gating_network(x_flat)
        
        # 2. Expert-Choice: 转置并选择 Top-C
        # 形状: [num_experts, num_tokens]
        router_logits_t = router_logits.transpose(0, 1)
        
        # 形状: [num_experts, capacity]
        top_c_weights, top_c_indices = torch.topk(router_logits_t, self.expert_capacity, dim=-1)
        
        # 在选定的 Token 中计算 Softmax 权重
        top_c_weights = F.softmax(top_c_weights, dim=-1)

        # 3. 收集 Token (Gather)
        # 我们需要从 x_flat 中收集每个专家选择的 C 个 Token
        
        # [E, C] -> [E * C]
        flat_top_c_indices = top_c_indices.view(-1)
        
        # [E * C, d_model]
        # 使用 index_select 从 x_flat 中收集 Token
        gathered_tokens = x_flat[flat_top_c_indices]
        
        # [E, C, d_model]
        gathered_tokens = gathered_tokens.view(self.num_experts, self.expert_capacity, d_model)
        
        # 4. 并行计算专家输出
        # 我们需要一个地方来存储输出
        expert_outputs = torch.zeros_like(gathered_tokens)
        
        # 循环专家 (在实际硬件中，这会是并行的)
        for e in range(self.num_experts):
            # [C, d_model]
            expert_outputs[e] = self.experts[e](gathered_tokens[e])

        # 5. 加权并分散 Token (Scatter)
        # [E, C, 1]
        top_c_weights_expanded = top_c_weights.unsqueeze(-1)
        
        # [E, C, d_model]
        weighted_expert_outputs = expert_outputs * top_c_weights_expanded
        
        # [E * C, d_model]
        weighted_expert_outputs_flat = weighted_expert_outputs.view(-1, d_model)
        
        # [num_tokens, d_model]
        final_output = torch.zeros_like(x_flat)
        
        # 使用 index_add_ 将结果分散回它们原始的 Token 位置
        # 如果一个 Token 被多个专家选中，它们的值会在这里相加
        final_output.index_add_(0, flat_top_c_indices, weighted_expert_outputs_flat)
        
        # 恢复原始形状
        final_output = final_output.view(batch_size, seq_len, d_model)
        
        # Expert-Choice 通常不需要辅助损失，因为它天生就是负载均衡的
        # 但它有 Token 饥饿的问题
        return final_output, 0.0 # 返回 0.0 作为辅助损失
    

# 4. Expert-Choice 路由示例
expert_choice_router = ExpertChoiceRouter(
    d_model=D_MODEL,
    num_experts=NUM_EXPERTS,
    d_hidden=D_HIDDEN,
    expert_capacity=math.ceil((BATCH_SIZE * SEQ_LEN) / NUM_EXPERTS)  # 每个专家的容量
)
# Expert-Choice 的前向传播
expert_choice_output, expert_choice_loss = expert_choice_router(x)
print(f"\n--- Expert-Choice Router ---")
print(f"输入形状: {x.shape}")
print(f"Expert-Choice 输出形状: {expert_choice_output.shape}")
print(f"辅助损失: {expert_choice_loss}")
print(f"参数量: {sum(p.numel() for p in expert_choice_router.parameters()):,}")
```

