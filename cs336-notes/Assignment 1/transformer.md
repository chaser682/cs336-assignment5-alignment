---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: qwen3
    language: python
    name: python3
---

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import math
torch.manual_seed(42)
from einops import rearrange, einsum, reduce
```

### Normalization（归一化）

LayerNorm（层归一化）与 RMSNorm（均方根归一化）

**主要区别：**

- RMSNorm 不计算均值，只计算平方均值
- RMSNorm 通常没有偏置参数 β
- RMSNorm 计算更简单，性能更好



#### LayerNorm（层归一化）

LayerNorm 对每个样本的所有特征维度进行归一化：

**计算公式：**

```python
μ = mean(x) = (1/D) * Σ_{i=1}^D x_i
σ² = var(x) = (1/D) * Σ_{i=1}^D (x_i - μ)²
y_i = (x_i - μ) / sqrt(σ² + ε)
output_i = γ * y_i + β
```

其中：

- `x` 是输入向量，维度为 D
- `μ` 是均值，`σ²` 是方差
- `ε` 是小常数，防止除零
- `γ` 和 `β` 是可学习的缩放和偏移参数


```python
# Layer Normalization Module
class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
    
    def forward(self, x):
        # x: (batch_size, seq_len, hidden_size) or (batch_size, hidden_size)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta
    
# 创建样例数据
batch_size, seq_len, hidden_size = 2, 3, 4
x = torch.tensor([
    [[1.0, 2.0, 3.0, 4.0],
     [2.0, 3.0, 4.0, 5.0],
     [3.0, 4.0, 5.0, 6.0]],
    
    [[-1.0, 0.0, 1.0, 2.0],
     [0.0, 1.0, 2.0, 3.0],
     [1.0, 2.0, 3.0, 4.0]]
])

print("输入数据形状:", x.shape)
print("输入数据:\n", x)

# LayerNorm 计算
layer_norm = LayerNorm(hidden_size)
output_ln = layer_norm(x)

print("\n=== LayerNorm 计算过程 ===")
print("输入的第一个向量:", x[0, 0])
print("均值:", x[0, 0].mean().item())
print("方差:", x[0, 0].var(unbiased=False).item())
print("归一化结果:", output_ln[0, 0])
```



#### RMSNorm（均方根归一化）

RMSNorm 是 LayerNorm 的简化版本，只使用均方根，不减去均值：

**计算公式：**

```python
RMS(x) = sqrt((1/D) * Σ_{i=1}^D x_i²)
y_i = x_i / (RMS(x) + ε)
output_i = γ * y_i
```


```python
# RMS Normalization Module
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        # x: (batch_size, seq_len, hidden_size) or (batch_size, hidden_size)
        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + self.eps)
        x_norm = x / rms
        return self.gamma * x_norm
    
# RMSNorm 计算
rms_norm = RMSNorm(hidden_size)
output_rms = rms_norm(x)

print("\n=== RMSNorm 计算过程 ===")
print("输入的第一个向量:", x[0, 0])
rms = torch.sqrt(torch.mean(x[0, 0]**2))
print("RMS值:", rms.item())
print("归一化结果:", output_rms[0, 0])
```

### Activations（激活函数）
ReLU、GeLU、SwiGLU 和 GeGLU 这几种激活函数

**总结对比**

| 特性           | ReLU     | GeLU        | SwiGLU   | GeGLU    |
| :------------- | :------- | :---------- | :------- | :------- |
| **数学复杂度** | 简单     | 中等        | 较高     | 较高     |
| **计算效率**   | 最高     | 中等        | 较低     | 较低     |
| **门控机制**   | 无       | 无          | 有       | 有       |
| **平滑性**     | 不连续   | 平滑        | 平滑     | 平滑     |
| **负值处理**   | 完全抑制 | 部分保留    | 门控调节 | 门控调节 |
| **应用场景**   | 传统CNN  | Transformer | 现代LLM  | T5等模型 |
| **性能表现**   | 基础     | 优秀        | 最先进   | 优秀     |

**关键洞察：**

- **ReLU**: 计算高效，但存在神经元死亡问题
- **GeLU**: Transformer的标准选择，平衡了性能和平滑性
- **SwiGLU**: 在大型语言模型中表现最佳，但计算成本较高
- **GeGLU**: 优秀的替代方案，在T5等模型中验证有效



#### ReLU (Rectified Linear Unit)

 **数学公式**

```python
ReLU(x) = max(0, x)
```

**特点：**

- 计算简单，效率高
- 存在"神经元死亡"问题（负值完全为0）
- 非零区间导数为常数1


```python
# ReLU Activation Function
class ReLU(nn.Module):
    def forward(self, x):
        return torch.maximum(torch.tensor(0.0), x)
    
def demo_relu():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    relu = nn.ReLU()
    output = relu(x)
    
    print("输入:", x.numpy())
    print("ReLU输出:", output.numpy())
    
    # 可视化
    x_plot = torch.linspace(-3, 3, 100)
    y_plot = relu(x_plot)
    
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 3, 1)
    plt.plot(x_plot.numpy(), y_plot.numpy(), 'b-', linewidth=2)
    plt.title('ReLU Activation')
    plt.grid(True)

demo_relu()
```


#### SwiGLU (Swish-Gated Linear Unit)

**数学公式**

```python
SwiGLU(x, W, V, b, c) = Swish(xW + b) ⊗ (xV + c)

其中：
Swish(x) = x * σ(x)  # σ是sigmoid函数
⊗ 表示逐元素乘法
```

**特点：**

- GLU (Gated Linear Unit) 的Swish版本
- 在大型语言模型中表现优异
- 包含门控机制，能更好地控制信息流


```python
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim  # 默认4倍扩展
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        
    def forward(self, x):
        # Swish门控：swish(xW1) ⊗ (xW2)
        return self.w3(nn.SiLU()(self.w1(x)) * self.w2(x))

# 简化版本
class SimpleSwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear_gate = nn.Linear(dim, dim)
        self.linear_value = nn.Linear(dim, dim)
        
    def forward(self, x):
        gate = nn.SiLU()(self.linear_gate(x))  # Swish激活
        value = self.linear_value(x)
        return gate * value
    

def demo_swiglu():
    batch_size, seq_len, hidden_size = 2, 3, 4
    x = torch.randn(batch_size, seq_len, hidden_size)
    
    swiglu = SimpleSwiGLU(hidden_size)
    output = swiglu(x)
    
    print("输入形状:", x.shape)
    print("SwiGLU输出形状:", output.shape)
    
    # 单个向量的计算过程演示
    test_vec = torch.tensor([1.0, 2.0, 3.0, 4.0])
    gate = nn.SiLU()(test_vec * 0.5)  # 简化的门计算
    value = test_vec * 0.8            # 简化的值计算
    result = gate * value
    
    print(f"\n测试向量: {test_vec}")
    print(f"门信号: {gate}")
    print(f"值信号: {value}")
    print(f"SwiGLU结果: {result}")

demo_swiglu()
```


#### GeLU (Gaussian Error Linear Unit)

**数学公式**

```python
GeLU(x) = x * Φ(x) = x * 0.5 * [1 + erf(x/√2)]

近似公式（常用）：
GeLU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
```

**特点：**

- 平滑的ReLU变体
- 在Transformer模型中广泛使用
- 负值区域有小的梯度


```python
# GELU Activation Function
class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * 
            (x + 0.044715 * torch.pow(x, 3))
        ))


def demo_gelu():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    gelu = nn.GELU()
    output = gelu(x)
    
    print("输入:", x.numpy())
    print("GeLU输出:", output.numpy())
    
    # 与ReLU对比
    x_plot = torch.linspace(-3, 3, 100)
    y_gelu = gelu(x_plot)
    y_relu = nn.ReLU()(x_plot)
    
    plt.subplot(2, 3, 2)
    plt.plot(x_plot.numpy(), y_gelu.numpy(), 'r-', linewidth=2, label='GeLU')
    plt.plot(x_plot.numpy(), y_relu.numpy(), 'b--', linewidth=1, label='ReLU')
    plt.title('GeLU vs ReLU')
    plt.legend()
    plt.grid(True)

demo_gelu()
```


#### GeGLU (GELU-Gated Linear Unit)

**数学公式**

```python
GeGLU(x, W, V, b, c) = GELU(xW + b) ⊗ (xV + c)
```

**特点：**

- GLU的GeLU版本
- 结合了GeLU的平滑性和GLU的门控机制
- 在T5等模型中广泛使用


```python
# GeGLU Activation Function
class GeGLU(nn.Module):
    def __init__(self, dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        
    def forward(self, x):
        # GeLU门控：gelu(xW1) ⊗ (xW2)
        return self.w3(nn.GELU()(self.w1(x)) * self.w2(x))

# 简化版本
class SimpleGeGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear_gate = nn.Linear(dim, dim)
        self.linear_value = nn.Linear(dim, dim)
        
    def forward(self, x):
        gate = nn.GELU()(self.linear_gate(x))  # GeLU激活
        value = self.linear_value(x)
        return gate * value
    
def demo_geglu():
    batch_size, seq_len, hidden_size = 2, 3, 4
    x = torch.randn(batch_size, seq_len, hidden_size)
    
    geglu = SimpleGeGLU(hidden_size)
    output = geglu(x)
    
    print("输入形状:", x.shape)
    print("GeGLU输出形状:", output.shape)
    
    # 单个向量的计算过程演示
    test_vec = torch.tensor([1.0, 2.0, 3.0, 4.0])
    gate = nn.GELU()(test_vec * 0.5)  # 简化的门计算
    value = test_vec * 0.8            # 简化的值计算
    result = gate * value
    
    print(f"\n测试向量: {test_vec}")
    print(f"门信号: {gate}")
    print(f"值信号: {value}")
    print(f"GeGLU结果: {result}")

demo_geglu()
```

### Positional Embeddings（位置编码）


#### Sine Positional Embeddings（正弦位置）
##### 数学公式

对于维度索引 $i$：

- **偶数索引** $(2i)$：
  $$
  PE_{pos,2i} = \sin\left(\frac{pos}{10000^{2i/d}}\right)
  $$

- **奇数索引** $(2i+1)$：
  $$
  PE_{pos,2i+1} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
  $$
  
##### 特点

- **确定性**：计算结果是固定的
- **无学习参数**：不需要训练，直接计算得到
- **直接相加**：可以直接加到输入嵌入向量上

```python
## 正弦位置编码
class SinePositionalEncoding(nn.Module):
    def __init__(self, d_model, max_length=5000):
        super().__init__()
        pe = torch.zeros(max_length, d_model)
        position = torch.arange(0, max_length).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (- math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:seq_len, :]
    
def demo_sine_positional_encoding():
    batch_size, seq_len, d_model = 2, 10, 16
    x = torch.zeros(batch_size, seq_len, d_model)
    
    pos_enc = SinePositionalEncoding(d_model)
    output = pos_enc(x)
    
    print(f"位置编码pe输出形状: {pos_enc.pe.shape}" )
    print("输入形状:", x.shape)
    print("位置编码输出形状:", output.shape)
    # print("位置编码输出:\n", output[0])  # 打印第一个样本的位置编码
    # print("位置编码pe部分:\n", pos_enc.pe[:seq_len, :])  # 打印位置编码矩阵的前seq_len行

demo_sine_positional_encoding()
```

#### Learnable Absolute Positional Embeddings（可学习绝对位置编码）
##### 数学表示

使用一个可训练的嵌入表 $P \in \mathbb{R}^{L \times d}$，其中：
- $L$：最大序列长度
- $d$：模型维度
- $T \leq L$：实际序列长度

位置 $pos$ 的编码向量为 $P[pos]$。

通常与 token embedding 相加：
$$
E_t' = E_t + P[t]
$$

##### 特点

- **灵活**：能够自适应地学习位置表示
- **参数可学习**：通过训练优化位置编码
- **任务适应性**：对某些特定任务更有利
- **局限性**：不具备 Sine 编码的外推性（无法处理超过训练时最大长度的序列）

```python
## 可学习绝对位置编码
class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_length, d_model):
        super().__init__()
        self.pos_emb = nn.Embedding(max_length, d_model)
    
    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        batch_size, seq_len, _ = x.size()
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        pos_embeddings = self.pos_emb(positions)
        return x + pos_embeddings
    
def demo_learnable_positional_encoding():
    batch_size, seq_len, d_model = 2, 10, 16
    x = torch.zeros(batch_size, seq_len, d_model)
    
    pos_enc = LearnablePositionalEncoding(max_length=500, d_model=d_model)
    output = pos_enc(x)
    
    print(f"可学习位置编码Embedding形状: {pos_enc.pos_emb.weight.shape}" )
    print("输入形状:", x.shape)
    print("位置编码输出形状:", output.shape)
    # print("位置编码输出:\n", output[0])  # 打印第一个样本的位置编码
    # print("位置编码Embedding部分:\n", pos_enc.pos_emb.weight[:seq_len, :])  # 打印位置编码矩阵的前seq_len行

demo_learnable_positional_encoding()
```

#### Relative Positional Embeddings（相对位置编码）
##### 核心思想

将相对位置信息作为注意力机制的偏置项加入计算。

##### 数学表示

令相对距离 $r = j - i$，为每个可能的相对距离学习一个偏置向量（或标量）。

以"偏置表"为例：
- 对每个相对距离学习一个向量 $b_r \in \mathbb{R}^H$（$H$ = 注意力头数）
- 对于注意力头 $h$ 的偏置为 $b_r[h]$

##### 注意力计算

将相对位置偏置加入缩放点积注意力：

$$
\text{logit}_{h,i,j} = \frac{q_{h,i} \cdot k_{h,j}}{\sqrt{d_h}} + b_{j-i}[h]
$$

其中：
- $q_{h,i}$：头 $h$ 在位置 $i$ 的查询向量
- $k_{h,j}$：头 $h$ 在位置 $j$ 的键向量  
- $d_h$：每个头的维度
- $b_{j-i}[h]$：相对距离 $j-i$ 在头 $h$ 上的偏置

##### 实现细节

在实际实现中：
- 将相对距离限制在区间 $[-M, M]$ 内
- 超出范围的相对距离进行截断（clip）
- 使用索引映射到偏置嵌入表

```python
## 相对位置编码
## 实现（返回每个 head 的偏置矩阵）
class RelativePositionalEncoding(nn.Module):
    def __init__(self, max_rel, num_heads):
        super().__init__()
        self.max_rel = max_rel
        self.num_heads = num_heads
        self.rel_emb = nn.Embedding(2 * max_rel + 1, num_heads)

    def forward(self, q_len, k_len):
        device = self.rel_emb.weight.device
        range_q = torch.arange(q_len, device=device)
        range_k = torch.arange(k_len, device=device)
        rel_pos = range_k.unsqueeze(0) - range_q.unsqueeze(1)  # (q_len, k_len)
        rel_pos_clipped = rel_pos.clamp(-self.max_rel, self.max_rel) + self.max_rel # shift to positive
        rel_embeddings = self.rel_emb(rel_pos_clipped) # (q_len, k_len, num_heads)
        return rel_embeddings.permute(2, 0, 1).contiguous() # (num_heads, q_len, k_len)
    
def demo_relative_positional_encoding():
    max_rel = 10
    num_heads = 8
    q_len, k_len = 16, 6
    
    rel_pos_enc = RelativePositionalEncoding(max_rel, num_heads)
    rel_embeddings = rel_pos_enc(q_len, k_len)
    
    print(f"相对位置编码Embedding形状: {rel_pos_enc.rel_emb.weight.shape}" )
    print("查询长度:", q_len)
    print("键长度:", k_len)
    print("相对位置编码输出形状:", rel_embeddings.shape)
    # print("相对位置编码输出:\n", rel_embeddings)  # 打印相对位置编码矩阵

demo_relative_positional_encoding()
```

#### Rotary Positional Embedding（旋转位置编码）

##### 核心思想

将嵌入向量的维度按对划分，使用位置相关角度进行二维旋转，使注意力内积隐式包含相对位置信息。

##### 数学直观

- 将嵌入向量维度按对划分为 $(x_{2i}, x_{2i+1})$
- 使用位置相关角度 $\theta_{pos,i}$ 在每个维度对上进行二维旋转
- 对查询和键同时应用相同的旋转变换
- 在复数域中，旋转等价于乘以 $e^{i\theta}$

##### 具体公式

###### 角度计算
$$
\theta_{pos,i} = pos \cdot \omega_i, \quad \omega_i = \frac{1}{base^{2i/d}}
$$

###### 旋转变换
对于每个维度对 $(x_{2i}, x_{2i+1})$：
$$
\text{RoPE}(x)_{2i,2i+1} = 
\begin{bmatrix}
\cos\theta & -\sin\theta \\
\sin\theta & \cos\theta
\end{bmatrix}
\begin{bmatrix}
x_{2i} \\
x_{2i+1}
\end{bmatrix}
$$

其中：
- $base$：常数（通常为10000）
- $d$：模型维度
- $pos$：当前位置
- $i$：维度对索引

```python
## 实现旋转位置编码（RoPE）
def apply_rope(x, seq_len, base=10000):
    '''
    x: (B, T, D)
    seq_len: 序列长度
    '''
    B, T, D = x.shape
    assert D % 2 == 0
    dim = D // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, dim).float() / dim))
    position = torch.arange(seq_len, device=x.device).float()
    angles = torch.einsum("i , j -> i j", position, inv_freq) # (T, D/2)
    sin = torch.sin(angles).unsqueeze(0).expand(B, -1, -1)
    cos = torch.cos(angles).unsqueeze(0).expand(B, -1, -1)
    x1, x2 = x[..., :dim], x[..., dim:]
    x_rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return x_rotated

def demo_rope():
    batch_size, seq_len, hidden_size = 2, 10, 16
    x = torch.randn(batch_size, seq_len, hidden_size)
    
    x_rope = apply_rope(x, seq_len)
    
    print("输入形状:", x.shape)
    print("RoPE输出形状:", x_rope.shape)
    # print("RoPE输出:\n", x_rope)  # 打印RoPE后的输出

demo_rope()
```


### Attention（注意力）
在 Transformer 模型进行自回归推理（即一个一个地生成token）时，为了避免重复计算，模型会把过去所有 token 的 $K$ 和 $V$ 向量都缓存起来。

- 对于一个序列长度为 $L$，批次大小为 $B$，隐藏层维度为 $d$，注意力头数为 $N$ 的模型：
- MHA 的 KV 缓存大小为 $2 \times B \times L \times N \times d_k$ (其中 $d = N \times d_k$)。
- 当 $L$（上下文长度）变得非常大时（例如 100k token），这个缓存会占用巨量的显存。

MQA、GQA 和 MLA 的主要目的都是为了**在保持模型性能的同时，显著减小这个 KV 缓存的大小**。



| **机制** | **Q 头数量** | **K/V 头数量**      | **KV 缓存大小 (相对 MHA)**                     | **主要特点**                           |
| -------- | ------------ | ------------------- | ---------------------------------------------- | -------------------------------------- |
| **MHA**  | $N_h$        | $N_h$               | $1$ (最大)                                     | 标准实现，性能最强，缓存最大           |
| **MQA**  | $N_h$        | $1$                 | $1/N_h$ (最小)                                 | 激进压缩，所有 Q 头共享 1 组 K/V       |
| **GQA**  | $N_h$        | $G$ ($1 < G < N_h$) | $G/N_h$ (中等)                                 | MHA 和 MQA 的平衡，Q 头分组共享 K/V    |
| **MLA**  | $N_h$        | $N_h$ (逻辑上)      | $\approx d_{\text{latent}} / (N_h d_k)$ (极小) | 通过低秩分解压缩 K/V，缓存低维潜在表示 |




#### MHA (Multi-Head Attention)

##### 介绍

MHA 是 Transformer 中的核心模块，它通过并行计算多个不同的注意力头来捕捉输入的多种表示。每个注意力头独立学习输入的不同子空间信息，最后将其拼接起来，形成最终的输出。

##### 数学公式

给定输入矩阵 $Q, K, V$（查询、键和值），以及头数 $h$，每个头的维度为 $d_k$，最终输出为：

$$
\text{Attention}(Q,K,V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O
$$

其中每个头的计算为：

$$
\text{head}_i = \text{Softmax}\left(\frac{QW_i^Q (KW_i^K)^T}{\sqrt{d_k}}\right)VW_i^V
$$

###### 参数说明

- $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$：第 $i$ 个头的查询变换矩阵
- $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$：第 $i$ 个头的键变换矩阵  
- $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$：第 $i$ 个头的值变换矩阵
- $W^O \in \mathbb{R}^{h \cdot d_v \times d_{\text{model}}}$：输出变换矩阵
- $d_k = d_v = d_{\text{model}}/h$：每个头的维度

```python
## 多头注意力
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads):
        super().__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        assert self.head_dim * num_heads == embed_size, "Embedding size must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_size, embed_size)
        self.k_proj = nn.Linear(embed_size, embed_size)
        self.v_proj = nn.Linear(embed_size, embed_size)
        self.out_proj = nn.Linear(embed_size, embed_size)

    def forward(self, values, keys, query, mask):
        '''
        注意：values, keys, query均未进行投影变换
        values: (N, value_len, embed_size)
        keys: (N, key_len, embed_size)
        query: (N, query_len, embed_size)
        mask: (N, 1, 1, key_len) or None
        '''

        # 使用einops库实现forward方法
        return self.forward_einops(values, keys, query, mask)

        N = query.shape[0]
        values_len, keys_len, query_len = values.shape[1], keys.shape[1], query.shape[1]

        # 划分多头
        v = self.v_proj(values).view(N, values_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(keys).view(N, keys_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_proj(query).view(N, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        print("查询Q形状:", q.shape)

        # 计算注意力分数
        # energy = torch.einsum("nhqd, nhkd -> nhqk", [q, k]) # 等价于 energy = (q @ k.transpose(-2, -1))
        energy = torch.matmul(q, k.transpose(-2, -1))
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))
        attention = torch.softmax(energy / math.sqrt(self.head_dim), dim=-1)
        print("注意力分数形状:", attention.shape)

        # out1 = torch.einsum("nhqk, nhkd -> nhqd", [attention, v])
        # out1 = self.out_proj(rearrange(out1, 'n h q d -> n q (h d)'))
        out = torch.matmul(attention, v)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(N, query_len, self.embed_size))
        # assert torch.allclose(out, out1), "两种拼接方式结果不一致"
        return out

    # 使用einops库实现forward方法
    def forward_einops(self, values, keys, query, mask):
        # 划分多头
        q = rearrange(self.q_proj(query), 'n q (h d) -> n h q d', h = self.num_heads)
        k = rearrange(self.k_proj(keys), 'n k (h d) -> n h k d', h = self.num_heads)
        v = rearrange(self.v_proj(values), 'n v (h d) -> n h v d', h = self.num_heads)
        print("查询Q形状:", q.shape)

        # 计算注意力分数
        energy = einsum(q, k, 'n h q d, n h k d -> n h q k')
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20")) 
        attention = torch.softmax(energy / math.sqrt(self.head_dim), dim=-1)
        print("注意力分数形状:", attention.shape)    

        # 计算输出
        out = einsum(attention, v, 'n h q k, n h k d -> n h q d')
        out = self.out_proj(rearrange(out, 'n h q d -> n q (h d)'))
        return out
    
def demo_multi_head_attention():
    batch_size, seq_len, embed_size, num_heads = 2, 5, 16, 4
    x = torch.randn(batch_size, seq_len, embed_size)
    
    mha = MultiHeadAttention(embed_size, num_heads)
    output = mha(x, x, x, mask=None)
    
    print("输入形状:", x.shape)
    print("多头注意力输出形状:", output.shape)
    # print("多头注意力输出:\n", output)  # 打印多头注意力的输出

demo_multi_head_attention()
```


#### MQA (Multi-Query Attention)
MQA 最早由论文 "Fast Transformer Decoding" 提出。它是一种激进的 KV 缓存优化手段。

💡 核心思想：

所有 $N_h$ 个查询头（Q-heads）共享同一组 K 和 V 投影。

- **Q 头 (Query Heads)：** 保持 $N_h$ 个不变。
- **KV 头 (Key/Value Heads)：** 减少到 **1** 个。
- **优点：** 极大地减少了 KV 缓存大小（变为 MHA 的 $1/N_h$），显著加快了推理速度。
- **缺点：** 可能会导致一定程度的性能下降，因为所有头被迫共享相同的 K/V 表示。



#### 📐 数学公式



1. **投影：**

   - 查询 (Query): $Q_i = X W_i^Q$ (共 $N_h$ 组不同的 $W_i^Q$)
   - 键 (Key): $K = X W^K$ (只有 1 组 $W^K$)
   - 值 (Value): $V = X W^V$ (只有 1 组 $W^V$)

2. 注意力计算：

   

   $$\text{head}_i = \text{Attention}(Q_i, K, V) = \text{softmax}\left(\frac{Q_i K^T}{\sqrt{d_k}}\right) V$$

   

   (注意这里的 $K$ 和 $V$ 对所有 $i$ 都是相同的)

3. 合并：

   

   $$\text{MQA}(X) = \text{Concat}(\text{head}_1, ..., \text{head}_{N_h}) W^O$$


```python
## MQA 多查询注意力
class MultiQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "Embedding size must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 多个查询头，单一键值头
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, self.d_k)
        self.v_proj = nn.Linear(d_model, self.d_k)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask):
        B, N, D = x.shape
        q = self.q_proj(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)  # (B, num_heads, N, d_k)
        k = self.k_proj(x).view(B, N, 1, self.d_k).transpose(1, 2)          # (B, 1, N, d_k)
        v = self.v_proj(x).view(B, N, 1, self.d_k).transpose(1, 2)          # (B, 1, N, d_k)

        # 计算注意力分数
        energy = torch.matmul(q, k.transpose(-2, -1))
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))
        attention = torch.softmax(energy / math.sqrt(self.d_k), dim=-1)

        # 计算输出
        out = torch.matmul(attention, v)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, N, D))
        return out
    
def demo_multi_query_attention():
    batch_size, seq_len, embed_size, num_heads = 2, 5, 16, 4
    x = torch.randn(batch_size, seq_len, embed_size)
    
    mqa = MultiQueryAttention(embed_size, num_heads)
    output = mqa(x, mask=None)
    
    print("输入形状:", x.shape)
    print("多查询注意力输出形状:", output.shape)
    # print("多查询注意力输出:\n", output)  # 打印多查询注意力的输出
demo_multi_query_attention()
```


#### GQA (Grouped-Query Attention)

GQA (来自 Google 的论文 "GQA: Training Generalized Multi-Query Transformer Models") 是 MHA 和 MQA 之间的一种折中方案。

💡 核心思想：

将 $N_h$ 个 Q 头分成 $G$ 组，每组 $N_h/G$ 个 Q 头共享同一组 K 和 V 投影。

- **Q 头 (Query Heads)：** $N_h$ 个。
- **KV 头 (Key/Value Heads)：** $G$ 个。
- **关系：** $1 \le G \le N_h$。
  - 当 $G = N_h$ 时，GQA = MHA。
  - 当 $G = 1$ 时，GQA = MQA。
- **优点：** 在 MHA 的高性能和 MQA 的高效率之间取得了很好的平衡。Llama 2/3、Mistral 等模型均采用了 GQA。
- **缺点：** 实现上比 MQA 稍复杂。



#### 📐 数学公式



假设 $N_h$ 个 Q 头被分为 $G$ 组，每组 $K = N_h / G$ 个头。

$g(i) \in \{1, ..., G\}$ 表示第 $i$ 个 Q 头所属的组。

1. **投影：**

   - 查询 (Query): $Q_i = X W_i^Q$ (共 $N_h$ 组)
   - 键 (Key): $K_j = X W_j^K$ (共 $G$ 组)
   - 值 (Value): $V_j = X W_j^V$ (共 $G$ 组)

2. 注意力计算：

   

   $$\text{head}_i = \text{Attention}(Q_i, K_{g(i)}, V_{g(i)})$$

   

   (第 $i$ 个 Q 头，使用它所属组 $g(i)$ 的 $K$ 和 $V$)

3. 合并：

   

   $$\text{GQA}(X) = \text{Concat}(\text{head}_1, ..., \text{head}_{N_h}) W^O$$


```python
## GQA 分组查询注意力
class GQA(nn.Module):
    def __init__(self, d_model, num_q_heads, num_kv_groups):
        super().__init__()
        assert d_model % num_q_heads == 0, "Embedding size must be divisible by num_q_heads"
        assert num_q_heads % num_kv_groups == 0, "num_q_heads must be divisible by num_kv_groups"

        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_groups = num_kv_groups
        self.num_kv_heads = num_kv_groups
        self.heads_per_group = num_q_heads // num_kv_groups
        self.d_k = d_model // num_q_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, self.num_kv_heads * self.d_k)
        self.v_proj = nn.Linear(d_model, self.num_kv_heads * self.d_k)
        self.out_proj = nn.Linear(d_model, d_model)

    def repeat_kv(self, x, num_repeats):
        # x: (B, G, N, D)
        # G = num_kv_heads
        # num_repeats = heads_per_group
        B, G, N, D = x.shape
        x = x.unsqueeze(2).expand(B, G, num_repeats, N, D)
        return x.contiguous().view(B, G * num_repeats, N, D)
    
    def forward(self, x, mask):
        # x : (B, N, D)
        B, N, D = x.shape

        # 投影并划分头
        q = self.q_proj(x).view(B, N, self.num_q_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_kv_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_kv_heads, self.d_k).transpose(1, 2)
        print(f"k 形状: {k.shape}, v 形状: {v.shape}")

        # 重复键值以匹配查询头数
        k = self.repeat_kv(k, self.heads_per_group)
        v = self.repeat_kv(v, self.heads_per_group)
        print(f"重复后 k 形状: {k.shape}, v 形状: {v.shape}")

        # 计算注意力分数
        engery = torch.matmul(q, k.transpose(-2, -1))
        if mask is not None:
            engery = engery.masked_fill(mask == 0, float("-1e20"))
        attention = torch.softmax(engery / math.sqrt(self.d_k), dim=-1)
        print("注意力分数形状:", attention.shape)

        # 计算输出
        out = torch.matmul(attention, v)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, N, D))
        return out
    
def demo_gqa():
    batch_size, seq_len, embed_size = 2, 5, 16
    num_q_heads = 4
    num_kv_groups = 2
    x = torch.randn(batch_size, seq_len, embed_size)
    
    gqa = GQA(embed_size, num_q_heads, num_kv_groups)
    output = gqa(x, mask=None)
    
    print("输入形状:", x.shape)
    print("GQA输出形状:", output.shape)
    # print("GQA输出:\n", output)  # 打印GQA的输出

demo_gqa()
```


#### MLA (Multi-Head Latent Attention)
MLA 是一个较新的概念，在搜索结果中，它最明确的指向是 **Multi-Head Latent Attention (多头潜在注意力)**，由 **DeepSeek-V2** 模型引入。

💡 核心思想：

MLA 不再像 MQA/GQA 那样减少 K/V 头的 数量，而是通过低秩分解 (Low-Rank Factorization) 来 压缩 K 和 V 矩阵本身。它将 K 和 V 投影到一个共享的、更低维度的“潜在空间”（Latent Space），然后再从这个潜在空间中恢复出每个头所需的 K 和 V。

- **目标：** 同样是减少 KV 缓存。MQA/GQA 是通过减少 K/V 头的数量（$G < N_h$）来实现的。MLA 则是通过减小 K/V 投影的 *秩* (rank) 来实现的。
- **优点：** DeepSeek 论文声称，MLA 相比 GQA 能在保持 $N_h$ 个独立 K/V 头结构的同时，实现更高的数据压缩率（即更小的 KV 缓存）和更优的性能。
- **缺点：** 结构更复杂，引入了额外的上/下投影层。



#### 📐 数学公式



MLA 的核心是 K 和 V 的投影方式。

1. 标准 MHA/GQA 投影 (回顾):

   $K_i = X W_i^K$

   $V_i = X W_i^V$

   (其中 $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$)

2. MLA 投影:

   它引入了一个共享的“下投影”（down-projection）矩阵 $W^{\text{down}}$ 和 $N_h$ 个独立的“上投影”（up-projection）矩阵 $W_{i}^{\text{up}}$。

   - 共享潜在表示 (Latent Representation):

     $L_K = X W^{\text{down}}_K$

     $L_V = X W^{\text{down}}_V$

     (其中 $W^{\text{down}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{latent}}}$， $d_{\text{latent}} \ll d_k \times N_h$)

   - 恢复特定头的 K/V:

     $K_i = L_K W_{i}^{\text{up\_k}}$

     $V_i = L_V W_{i}^{\text{up\_v}}$

     (其中 $W_{i}^{\text{up}} \in \mathbb{R}^{d_{\text{latent}} \times d_k}$)

   **关键在于 KV 缓存：** 模型现在**只需要缓存 $L_K$ 和 $L_V$**，它们的大小由 $d_{\text{latent}}$ 决定，远小于 MHA 中缓存 $N_h \times d_k$ 所需的空间。当需要计算注意力时，再通过 $W_{i}^{\text{up}}$ 动态地“解压”出 $K_i$ 和 $V_i$。


```python
## MLA 多头潜在注意力
class MLA(nn.Module):
    def __init__(self, d_model, num_heads, d_latent):
        super().__init__()
        assert d_model % num_heads == 0, "Embedding size must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_latent = d_latent

        # Q投影，正常投影
        self.q_proj = nn.Linear(d_model, d_model)
        # KV投影，投影到潜在空间
        # 共享下投影
        self.k_down_proj = nn.Linear(d_model, d_latent)
        self.v_down_proj = nn.Linear(d_model, d_latent)
        # 独立上投影
        self.k_up_proj = nn.Linear(d_latent, num_heads * self.d_k)
        self.v_up_proj = nn.Linear(d_latent, num_heads * self.d_k)

        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask):
        B, N, D = x.shape

        # Q投影并划分头
        q = self.q_proj(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        # KV投影到潜在空间
        k_latent = self.k_down_proj(x)
        v_latent = self.v_down_proj(x)
        print(f"k_latent 形状: {k_latent.shape}, v_latent 形状: {v_latent.shape}")
        '''
        在推理时，只缓存 k_latent 和 v_latent，从而避免重复计算
        '''
        # KV从潜在空间投影回多头空间
        k = self.k_up_proj(k_latent).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_up_proj(v_latent).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        print(f"投影后 k 形状: {k.shape}, v 形状: {v.shape}")

        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-1e20"))
        attention = torch.softmax(scores / math.sqrt(self.d_k), dim=-1)
        print("注意力分数形状:", attention.shape)

        # 计算输出
        out = torch.matmul(attention, v)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, N, D))
        return out
    
def demo_mla():
    batch_size, seq_len, embed_size = 2, 5, 16
    num_heads = 4
    d_latent = 8
    x = torch.randn(batch_size, seq_len, embed_size)
    
    mla = MLA(embed_size, num_heads, d_latent)
    output = mla(x, mask=None)
    
    print("输入形状:", x.shape)
    print("MLA输出形状:", output.shape)
    # print("MLA输出:\n", output)  # 打印MLA的输出

demo_mla()

```


### Optimizer
优化器是现代深度学习中为了解决标准随机梯度下降（SGD）的收敛速度和稳定性问题而逐步发展出来的。

常见的优化器有：
- 随机梯度下降 (SGD)
- Momentum (动量法)
- AdaGrad (Adaptive Gradient Algorithm)
- RMSProp (Root Mean Square Propagation)
- Adam (Adaptive Moment Estimation)



| **优化器**   | **核心思想 (基于SGD)**               | **动量 (一阶矩)** | **自适应学习率 (二阶矩)** |
| ------------ | ------------------------------------ | ----------------- | ------------------------- |
| **SGD**      | -                                    | 否                | 否                        |
| **Momentum** | + 历史梯度的移动平均 (速度)          | 是                | 否                        |
| **AdaGrad**  | + 历史梯度平方的**累加和**           | 否                | 是                        |
| **RMSProp**  | + 历史梯度平方的**移动平均**         | 否                | 是                        |
| **Adam**     | + 动量 (一阶矩)   + RMSProp (二阶矩) | 是                | 是                        |
| **AdamW**    | + Adam   + 解耦的权重衰减 (L2)       | 是                | 是                        |




#### SGD
为了方便比较，首先定义一些共享的数学符号：

- $\theta$：模型的参数（例如，权重和偏置）。
- $\mathcal{L}$：损失函数。
- $g_t = \nabla_{\theta_{t-1}} \mathcal{L}(\theta_{t-1})$：在 $t$ 时刻，损失函数 $\mathcal{L}$ 对参数 $\theta_{t-1}$ 的梯度。
- $\eta$：学习率（learning rate）。
- $\epsilon$：一个非常小的数（例如 $10^{-8}$），用于防止除以零。

这是所有优化器的基础。

- **核心思想**：参数沿着梯度的反方向更新一小步。

- **数学公式**：
  $$
  \theta_t = \theta_{t-1} - \eta \cdot g_t
  $$



```python
# SGD 是后续 Momentum, Adagrad 等的基础
class SGD(nn.Module):
    def __init__(self, params, lr=0.01):
        super().__init__()
        self.params = list(params)
        self.lr = lr
    
    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data -= self.lr * p.grad.data

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

def demo_sgd():
    # 创建简单模型
    model = nn.Linear(2, 1)
    criterion = nn.MSELoss()
    optimizer = SGD(model.parameters(), lr=0.001)
    
    # 创建简单数据
    x = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
    y = torch.tensor([[7.0], [14.0]])
    
    # 训练步骤
    for epoch in range(5):
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        print(f"sgd gradients after step {epoch+1}:", [p.grad for p in model.parameters()])
        optimizer.zero_grad()
        print(f"sgd gradients after zero_grad {epoch+1}:", [p.grad for p in model.parameters()])
        
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

demo_sgd()
```

#### Momentum

Momentum = SGD + 梯度的指数平均。

- **核心思想**：引入一个“速度”向量 $v_t$，它是过去梯度的指数加权移动平均。这有助于在相关方向上加速 SGD，并抑制振荡。

- **数学公式**：

  1. 计算动量（速度）：

     $v_t = \beta v_{t-1} + g_t$ or $v_t = \beta v_{t-1} - \eta g_t$

     （在很多实现中，也会用 $v_t = \beta v_{t-1} + (1-\beta)g_t$，PyTorch 的形式更接近前者）

  2. 更新参数：

     $\theta_t = \theta_{t-1} - \eta v_t$ or $\theta_t = \theta_{t-1} + v_t$

  - $\beta$ 是动量系数（通常设为 0.9）。

```python
class SGD_Momentum(nn.Module):
    def __init__(self, params, lr=0.01, momentum=0.9):
        super().__init__()
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.velocities = [torch.zeros_like(p) for p in self.params]
    
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is not None:
                self.velocities[i] = self.momentum * self.velocities[i] - self.lr * p.grad.data
                p.data += self.velocities[i]

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

def demo_sgd_momentum():
    # 创建简单模型
    model = nn.Linear(2, 1)
    criterion = nn.MSELoss()
    optimizer = SGD_Momentum(model.parameters(), lr=0.001, momentum=0.9)
    
    # 创建简单数据
    x = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
    y = torch.tensor([[7.0], [14.0]])
    
    # 训练步骤
    for epoch in range(5):
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        print(f"momentum gradients after step {epoch+1}:", [p.grad for p in model.parameters()])
        optimizer.zero_grad()
        print(f"momentum gradients after zero_grad {epoch+1}:", [p.grad for p in model.parameters()])
        
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")
    
demo_sgd_momentum()
```

#### AdaGrad

AdaGrad = SGD + 按 $grad^2$ 的累加进行缩放。

- **核心思想**：为每个参数设置自适应的学习率。对于不经常更新的参数（梯度小），使用较大的学习率；对于经常更新的参数（梯度大），使用较小的学习率。它非常适合处理稀疏数据。

- **数学公式**：

  1. 累积平方梯度：

     $G_t = G_{t-1} + g_t \odot g_t$

     （$G_0$ 初始化为 0，$t$ 时刻的 $G_t$ 包含了从 1 到 $t$ 所有梯度的平方和，$\odot$ 表示逐元素相乘）

  2. 更新参数：

     $\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{G_t + \epsilon}} \odot g_t$

     （学习率被 $\sqrt{G_t + \epsilon}$ 逐元素地缩放）

- **缺点**：由于 $G_t$ 是不断累加的，分母会越来越大，导致学习率最终会变得过小，使训练提前停止。

  

```python
## AdaGrad 优化器
class AdaGrad(nn.Module):
    def __init__(self, params, lr=0.01, eps=1e-10):
        super().__init__()
        self.params = list(params)
        self.lr = lr
        self.eps = eps
        self.sum_squares = [torch.zeros_like(p) for p in self.params]
    
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is not None:
                self.sum_squares[i] += p.grad.data.pow(2)
                adjusted_lr = self.lr / (torch.sqrt(self.sum_squares[i]) + self.eps)
                p.data -= adjusted_lr * p.grad.data

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

def demo_adagrad():
    # 创建简单模型
    model = nn.Linear(2, 1)
    criterion = nn.MSELoss()
    optimizer = AdaGrad(model.parameters(), lr=0.1)
    
    # 创建简单数据
    x = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
    y = torch.tensor([[7.0], [14.0]])
    
    # 训练步骤
    for epoch in range(5):
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        print(f"adagrad gradients after step {epoch+1}:", [p.grad for p in model.parameters()])
        optimizer.zero_grad()
        print(f"adagrad gradients after zero_grad {epoch+1}:", [p.grad for p in model.parameters()])
        
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

demo_adagrad()
```


#### RMSProp (Root Mean Square Propagation)



RMSProp = AdaGrad + $grad^2$ 的指数平均。

- **核心思想**：为了解决 AdaGrad 学习率急剧下降的问题，RMSProp 不再累加所有的平方梯度，而是使用**指数加权移动平均**来计算 $grad^2$。

- **数学公式**：

  1. 计算平方梯度的移动平均：

     $E[g^2]_t = \beta_2 E[g^2]_{t-1} + (1 - \beta_2) g_t \odot g_t$

     （$E[g^2]_0$ 初始化为 0）

  2. 更新参数：

     $\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{E[g^2]_t + \epsilon}} \odot g_t$

  - $\beta_2$ 是衰减率（通常设为 0.999）


```python
## RMSProp 优化器
class RMSProp(nn.Module):
    def __init__(self, params, lr=0.01, alpha=0.99, eps=1e-10):
        super().__init__()
        self.params = list(params)
        self.lr = lr
        self.alpha = alpha
        self.eps = eps
        self.mean_squares = [torch.zeros_like(p) for p in self.params]
    
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is not None:
                self.mean_squares[i] = self.alpha * self.mean_squares[i] + (1 - self.alpha) * p.grad.data.pow(2)
                adjusted_lr = self.lr / (torch.sqrt(self.mean_squares[i]) + self.eps)
                p.data -= adjusted_lr * p.grad.data

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

def demo_rmsprop():
    # 创建简单模型
    model = nn.Linear(2, 1)
    criterion = nn.MSELoss()
    optimizer = RMSProp(model.parameters(), lr=0.1, alpha=0.9)
    
    # 创建简单数据
    x = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
    y = torch.tensor([[7.0], [14.0]])
    
    # 训练步骤
    for epoch in range(5):
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        print(f"rmsprop gradients after step {epoch+1}:", [p.grad for p in model.parameters()])
        optimizer.zero_grad()
        print(f"rmsprop gradients after zero_grad {epoch+1}:", [p.grad for p in model.parameters()])
        
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

demo_rmsprop()
```

#### Adam (Adaptive Moment Estimation)

Adam = RMSProp + Momentum。

- **核心思想**：Adam 是目前最流行的优化器之一。它结合了 Momentum（一阶矩估计）和 RMSProp（二阶矩估计）的优点。

- **数学公式**：

  1. 更新一阶矩估计（动量）：

     $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$

  2. 更新二阶矩估计（平方梯度）：

     $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t \odot g_t$

  3. 计算偏差修正后的一阶矩（用于在训练初期修正 $m_0, v_0$ 为0带来的偏差）：

     $\hat{m}_t = m_t / (1 - \beta_1^t)$

  4. 计算偏差修正后的二阶矩：

     $\hat{v}_t = v_t / (1 - \beta_2^t)$

  5. 更新参数：

     $\theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$

  - $\beta_1$ 通常为 0.9，$\beta_2$ 通常为 0.999。

```python
## Adam 优化器
class Adam(nn.Module):
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-10):
        super().__init__()
        self.params = list(params)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.moments1 = [torch.zeros_like(p) for p in self.params]
        self.moments2 = [torch.zeros_like(p) for p in self.params]
        self.t = 0
    
    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is not None:
                self.moments1[i] = self.betas[0] * self.moments1[i] + (1 - self.betas[0]) * p.grad.data
                self.moments2[i] = self.betas[1] * self.moments2[i] + (1 - self.betas[1]) * p.grad.data.pow(2)

                m1_hat = self.moments1[i] / (1 - self.betas[0] ** self.t)
                m2_hat = self.moments2[i] / (1 - self.betas[1] ** self.t)

                p.data -= self.lr * m1_hat / (torch.sqrt(m2_hat) + self.eps)

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

def demo_adam():
    # 创建简单模型
    model = nn.Linear(2, 1)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=0.1)
    
    # 创建简单数据
    x = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
    y = torch.tensor([[7.0], [14.0]])
    
    # 训练步骤
    for epoch in range(5):
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        print(f"adam gradients after step {epoch+1}:", [p.grad for p in model.parameters()])
        optimizer.zero_grad()
        print(f"adam gradients after zero_grad {epoch+1}:", [p.grad for p in model.parameters()])
        
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

demo_adam()
```

#### AdamW (Adam with Decoupled Weight Decay)

**核心思想**：

- 在 Adam 中使用 L2 正则化（`weight_decay`）时存在一个问题：L2 正则化项（$\lambda \theta_{t-1}$）在计算梯度 $g_t$ 时被加了进去。这意味着，当 Adam 对 $g_t$ 进行自适应缩放（除以 $\sqrt{\hat{v}_t}$）时，这个 L2 项也被缩放了。
- 这导致权重越大（梯度越大）的参数，其 L2 惩罚（权重衰减）反而越小，这与 L2 正则化的初衷相悖。
- **AdamW** 解决了这个问题，它将 **权重衰减（Weight Decay）** 与**梯度更新（Gradient Update）** 这两步**解耦（Decouple）**。

**数学公式**：

1. 计算 Adam 的梯度更新部分（不包括 L2 正则化）：

   $g_t = \nabla_{\theta_{t-1}} \mathcal{L}(\theta_{t-1})$

   $m_t, v_t, \hat{m}_t, \hat{v}_t$ （计算方法同 Adam）

2. 更新参数：

   $\theta_t = \theta_{t-1} - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \right) - (\eta \cdot \lambda) \cdot \theta_{t-1}$

- $\lambda$ 是权重衰减系数。
- **关键区别**：权重衰减项 $(\eta \cdot \lambda) \cdot \theta_{t-1}$ 是在最后**直接从参数中减去**的，它不再受 $\sqrt{\hat{v}_t}$ 的影响。

```python
## AdamW 优化器
class AdamW(nn.Module):
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-10, weight_decay=0.01):
        super().__init__()
        self.params = list(params)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.moments1 = [torch.zeros_like(p) for p in self.params]
        self.moments2 = [torch.zeros_like(p) for p in self.params]
        self.t = 0
    
    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is not None:
                # 权重衰减
                p.data -= self.lr * self.weight_decay * p.data

                self.moments1[i] = self.betas[0] * self.moments1[i] + (1 - self.betas[0]) * p.grad.data
                self.moments2[i] = self.betas[1] * self.moments2[i] + (1 - self.betas[1]) * p.grad.data.pow(2)

                m1_hat = self.moments1[i] / (1 - self.betas[0] ** self.t)
                m2_hat = self.moments2[i] / (1 - self.betas[1] ** self.t)

                p.data -= self.lr * m1_hat / (torch.sqrt(m2_hat) + self.eps)

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

def demo_adamw():
    # 创建简单模型
    model = nn.Linear(2, 1)
    criterion = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=0.1, weight_decay=0.01)
    
    # 创建简单数据
    x = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
    y = torch.tensor([[7.0], [14.0]])
    
    # 训练步骤
    for epoch in range(5):
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        print(f"adamw gradients after step {epoch+1}:", [p.grad for p in model.parameters()])
        optimizer.zero_grad()
        print(f"adamw gradients after zero_grad {epoch+1}:", [p.grad for p in model.parameters()])
        
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

demo_adamw()
```


### LLM核心损失函数
在LLM的训练中，损失函数根据训练阶段（预训练、微调、对齐）的不同而有所区别。最核心的是**交叉熵损失（Cross-Entropy Loss）**，但用于对齐（alignment）的损失函数也至关重要。

三个最关键的损失函数：

1. **交叉熵损失 (Cross-Entropy Loss)**：用于模型的"预训练"和"监督微调"（SFT）阶段
2. **排序损失 (Ranking Loss)**：用于RLHF中的"奖励模型"（RM）训练阶段
3. **PPO-KL 损失 (PPO-KL Loss)**：用于RLHF中的"策略模型"（即LLM本身）的强化学习微调阶段



| **训练阶段**        | **损失函数**                        | **目的**                                                     |
| ------------------- | ----------------------------------- | ------------------------------------------------------------ |
| **预训练 / SFT**    | **交叉熵损失 (Cross-Entropy Loss)** | 预测下一个词，使模型输出的概率分布接近真实数据分布。         |
| **RM 训练 (RLHF)**  | **排序损失 (Ranking Loss)**         | 训练一个奖励模型，使其能准确区分“好”的回复和“坏”的回复。     |
| **PPO 训练 (RLHF)** | **PPO-KL 损失 (Policy Objective)**  | 利用RM的奖励信号优化LLM，同时用KL散度防止模型偏离原始SFT模型太远。 |
||||

#### 交叉熵损失 (Cross-Entropy Loss)

这是LLM训练中最基础、最核心的损失函数。无论是GPT、Llama还是其他模型，在预训练阶段（Next Token Prediction）和监督微调阶段（SFT）都使用它。

**概念**

交叉熵损失衡量的是模型预测的"下一个词"的概率分布与"真实"的下一个词（一个one-hot向量）之间的差异。

在自回归语言模型中，我们的目标是最大化给定上下文（前面的词）时，下一个真实词 $w_t$ 出现的概率。最小化负对数似然（Negative Log-Likelihood, NLL）就等价于最小化交叉熵。

**数学公式**

假设词汇表大小为 $V$。在时间步 $t$，模型的原始输出（logits）是一个向量 $\mathbf{z} \in \mathbb{R}^V$。

1. 首先，通过 **Softmax** 函数将 Logits 转换为概率分布 $\mathbf{q}$：

   $$q(w_i | w_{<t}) = \text{Softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

   其中 $q(w_i | w_{<t})$ 是模型预测第 $i$ 个词为下一个词的概率。

2. 真实的标签 $w_t$ 是一个 one-hot 向量 $\mathbf{p}$，其中 $p_c = 1$（$c$ 是正确词的索引），所有其他的 $p_j = 0$。

3. **交叉熵 (Cross-Entropy)** 定义为：

   $$L_{CE}(\mathbf{p}, \mathbf{q}) = - \sum_{i=1}^{V} p_i \log(q_i)$$

4. 由于 $\mathbf{p}$ 是 one-hot 的，上式简化为：

   $$L_{CE} = -p_c \log(q_c) = -1 \cdot \log(q_c) = - \log(q_c)$$

   其中 $q_c$ 是模型预测**正确词**的概率。

因此，我们的目标就是最小化这个损失，这等价于最大化正确词的对数概率。

> 在实践中，PyTorch的 `nn.CrossEntropyLoss` 会自动帮我们完成 Softmax 和 NLL Loss 两步。它直接接收原始的 Logits $\mathbf{z}$ 和正确的词索引 $c$ 作为输入，其内部计算等价于：
>
> $$
> Loss = \text{NLLLoss}(\text{LogSoftmax}(\mathbf{z})) = - \log \left( \frac{e^{z_c}}{\sum_{j=1}^{V} e^{z_j}} \right) = -z_c + \log \left( \sum_{j=1}^{V} e^{z_j} \right)
> $$

```python
import torch
import torch.nn as nn

# --- 假设参数 ---
batch_size = 4
seq_len = 10
vocab_size = 50000

# --- 模拟模型输出和标签 ---
# 模型的原始输出 (Logits)
# 形状: [batch_size, seq_len, vocab_size]
logits = torch.randn(batch_size, seq_len, vocab_size)

# 真实的标签 (下一个词的索引)
# 形状: [batch_size, seq_len]
labels = torch.randint(0, vocab_size, (batch_size, seq_len))

# --- 计算损失 ---

# PyTorch的CrossEntropyLoss期望的输入形状是：
# 1. Logits: [N, C, ...] (N是批量大小, C是类别数)
# 2. Labels: [N, ...]

# 因此，我们需要调整形状：
# Logits 变为: [batch_size * seq_len, vocab_size]
# Labels 变为: [batch_size * seq_len]
logits_flat = logits.view(-1, vocab_size)
labels_flat = labels.view(-1)

# 初始化损失函数
# ignore_index=-100 是一个常见的设置，用于忽略padding_token的损失
loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

# 计算损失
loss = loss_fn(logits_flat, labels_flat)

print(f"Logits 形状 (原始): {logits.shape}")
print(f"Labels 形状 (原始): {labels.shape}")
print(f"Logits 形状 (扁平化): {logits_flat.shape}")
print(f"Labels 形状 (扁平化): {labels_flat.shape}")
print(f"计算出的交叉熵损失: {loss.item()}")
```

#### 排序损失 (Ranking Loss) / Bradley-Terry Loss

在RLHF（基于人类反馈的强化学习）的第一步，我们需要训练一个奖励模型（Reward Model, RM）。这个模型的作用是给一个"提示+回复"对打分，分数越高表示回复质量越好。

**概念**

我们不直接给回复打绝对分数（这很难），而是让人类标注者比较：对于同一个提示（prompt），两个不同的回复 $y_c$ (chosen, 更好的) 和 $y_r$ (rejected, 较差的)，哪一个更好。

RM的目标是：$r(x, y_c) > r(x, y_r)$，即给"更好"的回复打更高的分。

排序损失的目标就是最大化 $y_c$ 和 $y_r$ 之间的得分差距。

**数学公式**

最常用的RM损失是基于 **Bradley-Terry 模型**的，它将得分差异通过 Sigmoid 函数转换为 $y_c$ 优于 $y_r$ 的概率。

1. RM模型为提示 $x$ 和回复 $y$ 输出一个标量分数 $r(x, y)$。

2. 我们希望最大化 $r(x, y_c)$ 和 $r(x, y_r)$ 之间的差异。

3. 损失函数（负对数似然）定义为：
   $$
   L_{RM} = - \mathbb{E}_{(x, y_c, y_r) \sim D} \left[ \log \left( \sigma \left( r(x, y_c) - r(x, y_r) \right) \right) \right]
   $$
   其中：

   - $D$ 是人类偏好数据集
   - $r(x, y_c)$ 是RM给"选中"回复的分数
   - $r(x, y_r)$ 是RM给"拒绝"回复的分数
   - $\sigma(z) = \frac{1}{1 + e^{-z}}$ 是 Sigmoid 函数

这个损失函数会惩罚那些 $r(x, y_r)$ 接近或高于 $r(x, y_c)$ 的情况。



```python
import torch
import torch.nn.functional as F

# --- 假设参数 ---
batch_size = 4

# --- 模拟RM模型的输出 ---
# 假设RM已经为一批数据中的 "chosen" 和 "rejected" 回复打分
# 形状: [batch_size]
scores_chosen = torch.randn(batch_size)
scores_rejected = torch.randn(batch_size)

# --- 计算损失 ---

# 1. 计算得分差异
score_diff = scores_chosen - scores_rejected

# 2. 计算Bradley-Terry损失
# L = -log(sigmoid(score_diff))
#   = -log(1 / (1 + exp(-score_diff)))
#   = log(1 + exp(-score_diff))
# 这在数值上等价于 F.binary_cross_entropy_with_logits(score_diff, ones_like(score_diff))
# 或者更稳定地使用 F.logsigmoid

# 我们希望最大化 log(sigmoid(diff))，所以最小化 -log(sigmoid(diff))
loss = -F.logsigmoid(score_diff).mean()

# F.logsigmoid(x) = log(1 / (1 + exp(-x)))
# -F.logsigmoid(x) = -log(1 / (1 + exp(-x))) = log(1 + exp(-x))

print(f"Chosen 得分: {scores_chosen}")
print(f"Rejected 得分: {scores_rejected}")
print(f"得分差异: {score_diff}")
print(f"计算出的RM排序损失: {loss.item()}")
```

#### PPO-KL 损失 (PPO-KL Loss)
PPO-KL损失是RLHF（基于人类反馈的强化学习）流程中的第三步，也是技术最复杂的环节。该阶段使用PPO（近端策略优化）算法，利用奖励模型的反馈信号对经过监督微调的模型（即策略模型 $\pi_{\theta}$）进行进一步优化。

**核心概念**  
PPO-KL损失的设计旨在平衡两个关键目标：
- 我们希望模型生成的回复 $y$ 能够从奖励模型获得更高的评分 $r(x, y)$，从而更好地符合人类偏好。
- 通过KL散度惩罚项，确保当前训练的策略模型 $\pi_{\theta}$ 不会过度偏离原始的SFT模型 $\pi_{\text{SFT}}$。

**数学公式**  
- 基础奖励信号：
对于每个生成的词元（token），综合奖励信号定义为：
$$
\text{Total Reward} = \text{Reward}_{\text{RM}} - \beta \cdot \text{KL Penalty}
$$

- 完整目标函数：    
PPO的完整目标函数体系复杂，但其核心的优化目标可以简化为：
$$
J(\theta) = \mathbb{E}_{(x, y) \sim \pi_{\theta}} \left[ r(x, y) - \beta \cdot \text{KL}\left(\pi_{\theta}(\cdot|x) \| \pi_{\text{SFT}}(\cdot|x)\right) \right]
$$
   **参数说明：**  
    - $J(\theta)$：待最大化的目标函数   
    - $x \sim D$：从数据集中采样的提示  
    - $y \sim \pi_{\theta}$：由当前策略模型生成的回复  
    - $r(x, y)$：奖励模型给出的评分  
    - $\beta$：KL惩罚强度的超参数  
    - $\text{KL}(\pi_{\theta} \| \pi_{\text{SFT}})$：两个策略在给定提示下的KL散度  
- KL散度计算    
理论上的KL散度计算公式为：
$$
\text{KL}(\pi_{\theta} \| \pi_{\text{SFT}}) = \sum_{w \in V} \pi_{\theta}(w|x) \log \left( \frac{\pi_{\theta}(w|x)}{\pi_{\text{SFT}}(w|x)} \right)
$$
   **实际计算优化：**
在实践中，我们采用高效的近似计算方法，只针对实际生成序列 $y$ 中的每个词元计算：
$$
\log(\pi_{\theta}(y_t|x, y_{<t})) - \log(\pi_{\text{SFT}}(y_t|x, y_{<t}))
$$
- 损失函数定义    
PPO损失函数实际上是最小化目标函数的负值：
$$
L_{\text{PPO}} = -J(\theta)
$$
完整的PPO算法还包含以下关键组件：  
    - **Clipped Surrogate Objective**：防止策略更新步幅过大  
    - **Value Function Loss**：优化价值函数的估计准确性      
    - **Entropy Bonus**：鼓励探索，防止策略过早收敛    


```python
import torch

# --- 假设参数 ---
batch_size = 4
seq_len = 20
vocab_size = 50000
beta_kl = 0.1 # KL 惩罚系数

# --- 模拟模型 ---
# 假设我们有两个模型：
# 1. policy_model (pi_theta, 正在训练的模型)
# 2. sft_model (pi_sft, 引用模型，不更新梯度)
# 3. reward_model (rm, 奖励模型)

# --- 模拟输入和输出 ---
# 提示(prompts)和生成的回复(responses)
prompts = torch.randint(0, vocab_size, (batch_size, 5)) # 假设提示长度为5
responses = torch.randint(0, vocab_size, (batch_size, seq_len)) # 假设回复长度为20

# 模拟模型计算log_probs
# 形状: [batch_size, seq_len]
log_probs_policy = torch.randn(batch_size, seq_len) * -1.0 # (通常是负数)
log_probs_sft = torch.randn(batch_size, seq_len) * -1.0    # (通常是负数)

# 模拟RM在序列结束时给出的奖励
# 形状: [batch_size]
# (注：实践中RM奖励会分布到每个token上)
rewards_rm = torch.randn(batch_size)

# --- 计算PPO-KL奖励信号 ---

# 1. 计算每个token的KL散度 (的近似)
# KL(P || Q) 约等于 log(P) - log(Q)
# 形状: [batch_size, seq_len]
kl_div_per_token = log_probs_policy - log_probs_sft

# 2. 计算每个序列的KL惩罚 (简单求和)
# 形状: [batch_size]
kl_penalty = kl_div_per_token.sum(dim=1)

# 3. 计算最终的、经过KL惩罚的奖励
# 这是PPO算法要去优化的目标
# 形状: [batch_size]
total_rewards = rewards_rm - beta_kl * kl_penalty

print(f"RM 原始奖励: \n{rewards_rm}")
print(f"KL 惩罚 (beta * KL): \n{beta_kl * kl_penalty}")
print(f"PPO 最终奖励信号: \n{total_rewards}")

# 接下来，PPO算法会使用 total_rewards 和 log_probs_policy 
# 来计算策略损失 (Policy Loss) 和价值损失 (Value Loss)，
# 这是一个更复杂的强化学习步骤。
```

### Transformer实现


#### 分词与向量化（Tokenization and Embedding）
分词通常在模型外部完成（例如使用Hugging Face Tokenizers或SentencePiece），向量化（Embedding）是Transformer的初始阶段

```python
class TokenEmbedding(nn.Module):
    """
    词向量嵌入
    """
    def __init__(self, vocab_size, d_model):
        """
        :param vocab_size: 词汇表大小
        :param d_model: 模型的维度
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model
    
    def forward(self, x):
        """
        :param x: 输入的token ID (batch_size, seq_len)
        :return: (batch_size, seq_len, d_model)
        
        注意：在原始论文中，嵌入层的输出会乘以 sqrt(d_model)
        """
        return self.embedding(x) * math.sqrt(self.d_model)
```

#### 位置编码 (Positional Encoding)
Transformer论文使用正弦位置编码、后续常用的位置编码则为旋转位置编码RoPE（如llama2，qwen2等等）

```python
class PositionalEncoding(nn.Module):
    """
    实现位置编码，使用 sin 和 cos 函数。
    PE(pos, 2i) = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    def __init__(self, d_model, max_len=10000, dropout=0.1):
        """
        :param d_model: 模型的维度
        :param max_len: 句子的最大长度
        :param dropout: Dropout比例
        """
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for sinusoidal positional encoding"
        # Dropout层
        self.dropout = nn.Dropout(p=dropout)
        # 初始化一个（max_len, d_model）的位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        # (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # (d_model / 2)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        # 注册为 buffer，这样它就不会被视为模型参数（即不参与梯度更新）
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        :param x: 词嵌入 (batch_size, seq_len, d_model)
        :return: 词嵌入 + 位置编码 (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :].requires_grad_(False)
        return self.dropout(x)
```

#### 注意力模块 (Attention Module)
Transformer 注意力模块中使用的是MHA（多头注意力机制），后续常见的LLM使用GQA（分组查询注意力，如llama2，qwen2等等）、MLA（Deepseekv3等等）

```python
def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
    """
    计算缩放点积注意力
    Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V
    
    :param query: (batch_size, num_heads, seq_len, d_k)
    :param key: (batch_size, num_heads, seq_len, d_k)
    :param value: (batch_size, num_heads, seq_len, d_k)
    :param mask: 掩码
    :param dropout: Dropout层
    :return: (batch_size, num_heads, seq_len, d_k), (batch_size, num_heads, seq_len, seq_len)
    """
    d_k = query.size(-1)
    
    # (batch_size, num_heads, seq_len, d_k) * (batch_size, num_heads, d_k, seq_len)
    # -> (batch_size, num_heads, seq_len, seq_len)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    
    # 应用掩码
    if mask is not None:
        # mask == 0 的地方，填充一个非常小的负数，使其在softmax后接近0
        scores = scores.masked_fill(mask == 0, -1e9)
        
    # 在最后一个维度（key的维度）上进行softmax
    p_attn = F.softmax(scores, dim=-1)
    
    if dropout is not None:
        p_attn = dropout(p_attn)
        
    # (batch_size, num_heads, seq_len, seq_len) * (batch_size, num_heads, seq_len, d_k)
    # -> (batch_size, num_heads, seq_len, d_k)
    return torch.matmul(p_attn, value), p_attn

class MultiHeadAttention(nn.Module):
    """
    实现多头注意力
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        """
        :param d_model: 模型的维度
        :param num_heads: 头数
        :param dropout: Dropout比例
        """
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.d_model = d_model
        
        # 定义 W_q, W_k, W_v 和 W_o
        # 这里使用一个大的Linear层然后拆分，或者使用三个独立的Linear层
        # 为清晰起见，我们使用三个独立的层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # 输出的Linear层
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None # 用于存储注意力权重

    def forward(self, query, key, value, mask=None):
        """
        :param query: (batch_size, seq_len_q, d_model)
        :param key: (batch_size, seq_len_k, d_model)
        :param value: (batch_size, seq_len_v, d_model) (seq_len_k == seq_len_v)
        :param mask: 掩码
        :return: (batch_size, seq_len_q, d_model)
        """
        batch_size = query.size(0)
        
        # 1. 线性投影
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, num_heads, d_k)
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k)
        
        # 2. 调整形状以进行多头计算
        # (batch_size, num_heads, seq_len, d_k)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # 3. 计算缩放点积注意力
        # x: (batch_size, num_heads, seq_len_q, d_k)
        # self.attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        x, self.attention_weights = scaled_dot_product_attention(Q, K, V, mask=mask, dropout=self.dropout)
        
        # 4. 拼接多头
        # (batch_size, num_heads, seq_len_q, d_k) -> (batch_size, seq_len_q, num_heads, d_k)
        x = x.transpose(1, 2).contiguous()
        # -> (batch_size, seq_len_q, d_model)
        x = x.view(batch_size, -1, self.d_model)
        
        # 5. 最终的线性投影
        return self.W_o(x)
```

#### 前馈神经网络模块（FFN）
Transformer FFN网络模块中使用的激活函数是ReLU，常见的激活函数还有GeLU，而后续LLM中常使用门控激活函数SwiGLU和GeGLU

```python
class PositionwiseFeedForward(nn.Module):
    """
    实现Transformer中的前馈神经网络模块
    FNN(x) = max(0, x * W1 + b1) * W2 + b2
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        初始化
        :param d_model: 模型的维度 (e.g., 512)
        :param d_ff: 内部隐藏层的维度 (e.g., 2048)
        :param dropout: Dropout比例
        """
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x):
        """
        前向传播
        :param x: (batch_size, seq_len, d_model)
        :return: (batch_size, seq_len, d_model)
        """
        return self.w_2(self.dropout(self.activation(self.w_1(x))))
```

#### 编码器 (Encoder)
编码器是N 个 EncoderLayer 堆叠的编码器。  
编码器层组成：多头注意力模块 -》残差连接+层归一化 -》前馈神经网络 -》残差连接+层归一化  
**后续LLM中常见的编码器组成结构为：RMSNormalization -》 GQA -》 Residual Connection -》 RMSNormalization -》 FFN -》 Residual Connection**

```python
class EncoderLayer(nn.Module):
    """
    实现一个编码器层 (Post-Norm)
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask):
        """
        :param x: (batch_size, seq_len, d_model)
        :param mask: (batch_size, 1, 1, seq_len)
        :return: (batch_size, seq_len, d_model)
        """
        # 1. 自注意力 + Add & Norm
        # (batch_size, seq_len, d_model)
        attn_output = self.self_attn(query=x, key=x, value=x, mask=mask)
        # x + Sublayer(x)
        x = x + self.dropout1(attn_output)
        # LayerNorm(x + Sublayer(x))
        x = self.norm1(x)
        
        # 2. 前馈网络 + Add & Norm
        # (batch_size, seq_len, d_model)
        ff_output = self.feed_forward(x)
        # x + Sublayer(x)
        x = x + self.dropout2(ff_output)
        # LayerNorm(x + Sublayer(x))
        x = self.norm2(x)
        
        return x
    
class Encoder(nn.Module):
    """
    实现 N 个 EncoderLayer 堆叠的编码器
    """
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout=0.1):
        super(Encoder, self).__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.d_model = d_model
        self.norm = nn.LayerNorm(d_model) # 最终的 LayerNorm

    def forward(self, x, mask):
        """
        :param x: (batch_size, seq_len) - token IDs
        :param mask: (batch_size, 1, 1, seq_len)
        :return: (batch_size, seq_len, d_model)
        """
        # 1. Embedding + Positional Encoding
        x = self.embedding(x)
        x = self.pos_encoding(x)
        
        # 2. 逐层通过 EncoderLayer
        for layer in self.layers:
            x = layer(x, mask)
            
        # 3. 最终的 LayerNorm
        return self.norm(x)
```

#### 解码器 (Decoder)
解码器是由N 个 DecoderLayer 堆叠的解码器  
解码器层结构组成：因果注意力模块 -》 残差连接+层归一化 -》 交叉注意力模块 -》 残差连接+层归一化 -》前馈神经网络 -》 残差连接+层归一化

```python
class DecoderLayer(nn.Module):
    """
    实现一个解码器层 (Post-Norm)
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        :param x: (batch_size, tgt_seq_len, d_model) - 解码器输入
        :param encoder_output: (batch_size, src_seq_len, d_model) - 编码器输出
        :param src_mask: (batch_size, 1, 1, src_seq_len) - 源序列掩码
        :param tgt_mask: (batch_size, 1, tgt_seq_len, tgt_seq_len) - 目标序列掩码
        :return: (batch_size, tgt_seq_len, d_model)
        """
        # 1. 带掩码的自注意力 (Masked Self-Attention) + Add & Norm
        attn_output = self.self_attn(query=x, key=x, value=x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # 2. 交叉注意力 (Cross-Attention) + Add & Norm
        # Query 来自解码器，Key 和 Value 来自编码器
        cross_attn_output = self.cross_attn(query=x, key=encoder_output, value=encoder_output, mask=src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_output))
        
        # 3. 前馈网络 + Add & Norm
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))
        
        return x
    
class Decoder(nn.Module):
    """
    实现 N 个 DecoderLayer 堆叠的解码器
    """
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout=0.1):
        super(Decoder, self).__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model) # 最终的 LayerNorm

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        :param x: (batch_size, tgt_seq_len) - token IDs
        :param encoder_output: (batch_size, src_seq_len, d_model)
        :param src_mask: (batch_size, 1, 1, src_seq_len)
        :param tgt_mask: (batch_size, 1, tgt_seq_len, tgt_seq_len)
        :return: (batch_size, tgt_seq_len, d_model)
        """
        # 1. Embedding + Positional Encoding
        x = self.embedding(x)
        x = self.pos_encoding(x)
        
        # 2. 逐层通过 DecoderLayer
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
            
        # 3. 最终的 LayerNorm
        return self.norm(x)
```

#### 完整的 Transformer 模型
Transformer 由编码器和解码器串联组成，最终经过一个线性层（分类头），将模型维度映射到词汇表大小

```python
class Transformer(nn.Module):
    """
    组装编码器和解码器
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, num_layers, num_heads, 
                 d_ff, max_len, dropout=0.1):
        super(Transformer, self).__init__()
        
        self.encoder = Encoder(src_vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout)
        
        # 最终的线性层，将 (d_model) 映射到词汇表大小
        self.final_linear = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src, tgt, src_mask, tgt_mask):
        """
        :param src: (batch_size, src_seq_len)
        :param tgt: (batch_size, tgt_seq_len)
        :param src_mask: (batch_size, 1, 1, src_seq_len)
        :param tgt_mask: (batch_size, 1, tgt_seq_len, tgt_seq_len)
        :return: (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        # 编码器
        encoder_output = self.encoder(src, src_mask)
        
        # 解码器
        decoder_output = self.decoder(tgt, encoder_output, src_mask, tgt_mask)
        
        # 最终输出
        output = self.final_linear(decoder_output)
        
        return output

    def create_pad_mask(self, seq, pad_token_id):
        """
        创建 padding mask
        :param seq: (batch_size, seq_len)
        :param pad_token_id: padding token 的 ID
        :return: (batch_size, 1, 1, seq_len)
        """
        return (seq != pad_token_id).unsqueeze(1).unsqueeze(2)

    def create_subsequent_mask(self, seq):
        """
        创建 look-ahead mask (subsequent mask)
        :param seq: (batch_size, seq_len)
        :return: (batch_size, 1, seq_len, seq_len)
        """
        seq_len = seq.size(1)
        # torch.triu 生成上三角矩阵, diagonal=1 表示不包括对角线
        # mask.size() == (1, seq_len, seq_len)
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).type(torch.bool)
        # (batch_size, 1, seq_len, seq_len)
        return (mask == 0).unsqueeze(0).unsqueeze(1)

transformer = Transformer(
    src_vocab_size=50000,
    tgt_vocab_size=50000,
    d_model=512,
    num_layers=6,
    num_heads=8,
    d_ff=2048,
    max_len=10000,
    dropout=0.1
)
mask1 = transformer.create_pad_mask(torch.tensor([[1,2,3,0,0],[4,5,0,0,0]]), pad_token_id=0)
mask2 = transformer.create_subsequent_mask(torch.tensor([[1,2,3,4],[5,6,7,8]]))
print("Padding Mask Shape:", mask1.shape)  # 应该是 (batch_size, 1, 1, seq_len)
print(mask1)
print("Subsequent Mask Shape:", mask2.shape)  # 应该是 (batch_size, 1, seq_len, seq_len)
print(mask2)
```

```python
## Transformer 模型实例化与掩码创建示例
# 1. 定义超参数
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SRC_VOCAB_SIZE = 5000  # 源词汇表大小
TGT_VOCAB_SIZE = 6000  # 目标词汇表大小
D_MODEL = 512          # 模型维度
NUM_LAYERS = 6         # 编码器和解码器的层数
NUM_HEADS = 8          # 多头注意力的头数
D_FF = 2048            # 前馈网络隐藏层维度
MAX_LEN = 100          # 句子最大长度
DROPOUT = 0.1
PAD_TOKEN_ID = 0       # 假设 0 是 <pad> token

# 2. 实例化模型
model = Transformer(
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    d_model=D_MODEL,
    num_layers=NUM_LAYERS,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    max_len=MAX_LEN,
    dropout=DROPOUT
).to(DEVICE)

# 3. 创建模拟数据
BATCH_SIZE = 16
SRC_SEQ_LEN = 20
TGT_SEQ_LEN = 18

# (BATCH_SIZE, SRC_SEQ_LEN)
src_seq = torch.randint(1, SRC_VOCAB_SIZE, (BATCH_SIZE, SRC_SEQ_LEN)).to(DEVICE)
# 模拟一些 padding
src_seq[:, -5:] = PAD_TOKEN_ID

# (BATCH_SIZE, TGT_SEQ_LEN)
tgt_seq = torch.randint(1, TGT_VOCAB_SIZE, (BATCH_SIZE, TGT_SEQ_LEN)).to(DEVICE)
# 模拟一些 padding
tgt_seq[:, -3:] = PAD_TOKEN_ID

print(f"输入 src 形状: {src_seq.shape}")
print(f"输入 tgt 形状: {tgt_seq.shape}")

# 4. 创建掩码
# (BATCH_SIZE, 1, 1, SRC_SEQ_LEN)
src_mask = model.create_pad_mask(src_seq, PAD_TOKEN_ID).to(DEVICE)

# 目标序列的 padding mask
# (BATCH_SIZE, 1, 1, TGT_SEQ_LEN)
tgt_pad_mask = model.create_pad_mask(tgt_seq, PAD_TOKEN_ID).to(DEVICE)

# 目标序列的 look-ahead mask
# (1, 1, TGT_SEQ_LEN, TGT_SEQ_LEN)
tgt_subsequent_mask = model.create_subsequent_mask(tgt_seq).to(DEVICE)

# 最终的目标掩码 (结合了 padding 和 look-ahead)
# (BATCH_SIZE, 1, TGT_SEQ_LEN, TGT_SEQ_LEN)
tgt_mask = tgt_pad_mask & tgt_subsequent_mask

print(f"src_mask 形状: {src_mask.shape}")
print(f"tgt_mask 形状: {tgt_mask.shape}")

# 5. 模型前向传播
# 注意：在训练时，tgt_seq 通常是向右移动一位的 (e.g., [SOS, w1, w2])
# 这里的模拟数据只是为了演示形状
output = model(src_seq, tgt_seq, src_mask, tgt_mask)

# 6. 检查输出形状
# 应该为 (BATCH_SIZE, TGT_SEQ_LEN, TGT_VOCAB_SIZE)
print(f"\n模型输出形状: {output.shape}")
assert output.shape == (BATCH_SIZE, TGT_SEQ_LEN, TGT_VOCAB_SIZE)

print("经典的 Transformer 模型实现成功！")
```



🎯 **【注意力机制演进】**

| 类型 | KV头数   | 缓存大小 | 特点              |
| :--- | :------- | :------- | :---------------- |
| MHA  | N        | 最大     | 标准版            |
| MQA  | 1        | 最小     | 共享KV            |
| GQA  | G组      | 中等     | LLaMA2采用        |
| MLA  | 潜在压缩 | 极小     | DeepSeek-V3黑科技 |
