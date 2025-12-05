### FlashAttention

FlashAttention 是一种 I/O 感知（IO-aware）的精确注意力算法，它通过**内核融合（Kernel Fusion）**和**分块（Tiling）**技术，**显著减少**了在计算注意力时对 GPU **高带宽内存（HBM）**的读写次数。

**核心结论：** FlashAttention 解决了标准注意力机制中的**内存带宽瓶**颈，使其：

1. **更快**：减少了内存读写（I/O）的等待时间。
2. **更省内存**：**不需要**存储那个巨大的 $N \times N$（序列长度 $\times$ 序列长度）的注意力矩阵。

这使得模型能够处理更长的序列（Longer Context）。

### 1. 标准Attention的瓶颈

要理解 FlashAttention，必须先明白标准 Attention（如 PyTorch 的 `torch.nn.MultiHeadAttention` 的默认实现）为什么慢。

标准的自注意力计算过程如下：

1. 计算 $S = QK^T$ （$Q, K$ 的维度是 $[N, d]$，$S$ 的维度是 $[N, N]$）
2. 计算 $P = \text{softmax}(S)$ （$P$ 依旧是 $[N, N]$）
3. 计算 $O = PV$ （$O$ 是 $[N, d]$）

这里的 $N$ 是序列长度，$d$ 是头维度（head dimension）。

**瓶颈在哪里？**

- **GPU 内存层级**：GPU 有两种内存：
  1. **HBM (高带宽内存)**：就是你的显存（如 40GB）。它很大，但**很慢**（相对SRAM）。
  2. **SRAM (片上缓存)**：在 GPU 核心旁边。它非常小（只有几 MB），但**极快**。
- **I/O 密集型操作**：当 $N$ 很大时（例如 $N=64k$），$N \times N$ 矩阵（即 $S$ 和 $P$）会变得**极其巨大**（$64k \times 64k \approx 43\text{亿个元素}$）。SRAM 根本存不下。
- **标准实现的“灾难”**：
  1. GPU 从 HBM 加载 $Q$ 和 $K$ 到 SRAM。
  2. GPU 计算 $S = QK^T$ 的一小块。
  3. GPU 将 $S$ 的结果**写回 HBM**。（**第一次昂贵的 I/O**）
  4. GPU 从 HBM **读回 $S$** 到 SRAM。
  5. GPU 计算 $P = \text{softmax}(S)$。
  6. GPU 将 $P$ **写回 HBM**。（**第二次昂贵的 I/O**）
  7. GPU 从 HBM **读回 $P$** 和 $V$ 到 SRAM。
  8. GPU 计算 $O = PV$。
  9. GPU 将 $O$ **写回 HBM**。（**第三次昂贵的 I/O**）

> **一句话总结**：标准 Attention 的所有时间都花在了等待 HBM 的读写上，而不是计算上。它是一个 **I/O 密集型（I/O-bound）**操作，而非计算密集型（Compute-bound）操作。

### 2. FlashAttention 的核心思想与工作原理

FlashAttention 的目标是：**将所有计算步骤在 SRAM 中一次性完成，根本不要把 $N \times N$ 的中间矩阵 $S$ 和 $P$ 写回 HBM。**

它通过三个关键技术实现：

#### (1) 内核融合 (Kernel Fusion)

FlashAttention 将 $S = QK^T$、$\text{softmax}$ 和 $O = PV$ 这三个步骤“融合”成一个单一的 GPU **CUDA 内核**。

这个内核从 HBM 加载 $Q, K, V$，然后在 SRAM 中执行所有计算，最后只将最终的输出 $O$ 写回 HBM。这直接消除了上述的**第一次和第二次昂贵的 I/O**。

#### (2) 分块 (Tiling)

“等等，” 你可能会问，“SRAM 那么小，连 $Q, K, V$ 都装不下，更别提 $S$ 了！”

没错。所以 FlashAttention 引入了**分块（Tiling）**。它将 $Q, K, V$ 矩阵**切分成块（Blocks/Tiles）**。

计算过程变成这样：

1. 从 HBM 加载 $Q$ 的一个**块**（$Q_i$）、$K$ 的一个**块**（$K_j$）和 $V$ 的一个**块**（$V_j$）到 SRAM。
2. 在 SRAM 中，计算 $S_{ij} = Q_i K_j^T$。
3. 在 SRAM 中，计算（一个不完整的）$\text{softmax}$。
4. 在 SRAM 中，计算（一个不完整的）$O_i = P_{ij} V_j$。
5. 不断重复这个过程，加载 $K$ 和 $V$ 的下一个块（$K_{j+1}, V_{j+1}$），并**在 SRAM 中**不断累积和更新 $O_i$ 的值。

#### (3) 在线 Softmax (Online Softmax)

这是 FlashAttention 最巧妙的数学技巧。

标准的 Softmax 需要知道 $S$ 矩阵**整行**的值才能计算分母（$\sum \exp(s_{ik})$）。但如果我只加载了 $S$ 的一个块 $S_{ij}$，我怎么知道它正确的 $\text{softmax}$ 值？

FlashAttention 使用一种“流式算法”来解决：

- 在处理 $K_j$ 块时，它会计算出一个局部的 $\text{softmax}$。
- 当处理下一个 $K_{j+1}$ 块时，它会发现一个新的局部最大值。
- 它利用这个新最大值，**回过头去“修正”之前算出的 $O_i$ 块和分母（$d_i$）的值**，使其数值上等同于拥有全局信息。

这个技巧（在论文中称为 "online softmax"）保证了 FlashAttention 的计算结果与标准 Attention **数学上完全等价**。

#### (4) 反向传播的重计算 (Recomputation)

在训练（反向传播）时，标准 Attention 依赖于在 HBM 中存储的 $S$ 和 $P$ 矩阵。但 FlashAttention 根本没有存它们！

**解决方案：** 在反向传播时，FlashAttention 从 HBM 重新加载 $Q, K, V$ 的块，然后**在 SRAM 中重新计算** $S_{ij}$ 和 $P_{ij}$。

这是一种经典的“**用计算换内存**”的策略。因为 SRAM 上的计算远快于 HBM 的 I/O，所以“重算一遍”比“存储并读取一遍”要快得多。

### 3. FlashAttention 核心算法

#### （1）分块计算 KQV 矩阵

将 Q、K、V 切割为小 tile，加载到 SM 的共享内存（19TB/s，远快于 HBM 的 1.5TB/s），在共享内存内完成局部矩阵乘法：

- 外循环：加载 K^T 和 V 的 tile 到共享内存。
- 内循环：加载 Q 的 tile 到共享内存，计算局部注意力分数（Q×K^T），并与 V 的 tile 相乘，积累部分结果。
- 优势：避免将完整的 N×N 分数矩阵存储到全局内存，仅存储部分结果，减少 HBM 访问。

#### （2）增量计算Softmax

传统Softmax 需先遍历所有元素计算 max 和求和，再遍历一次计算结果；FlashAttention 采用 “在线Softmax”，增量更新 max 和归一化因子：

- 步骤：①遍历 tile 时，实时更新当前 max 值；②通过 “telescoping sum”（ telescoping 求和）实时更新指数和；③遍历结束后，一次计算所有Softmax 结果。
- 优势：无需存储完整的分数矩阵，可在分块计算时同步完成Softmax，进一步减少内存访问。

**Softmax公式：**
$$
y_{i}=\frac{e^{x_{i}-max _{k=1}^{V} x_{k}}}{\sum_{j=1}^{V} e^{x_{j}-max _{k=1}^{V} x_{k}}}
$$

- 标准的Softmax算法流程：

  ![image-20251104213808328](C:\Users\luowe\AppData\Roaming\Typora\typora-user-images\image-20251104213808328.png)

- 流式的Softmax算法流程：

  ![image-20251104213842006](C:\Users\luowe\AppData\Roaming\Typora\typora-user-images\image-20251104213842006.png)

#### （3）FlashAttention整体实现

![image-20251105154933052](C:\Users\luowe\AppData\Roaming\Typora\typora-user-images\image-20251105154933052.png)

### 原始Attention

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


```python
def naive_attention(q, k, v, causal=False):
    """标准的、非优化的注意力实现"""
    
    # q, k, v: (B, H, N, d)
    d = q.shape[-1]
    scale = d ** -0.5

    # (B, H, N, N)
    s = torch.matmul(q, k.transpose(-1, -2)) * scale

    # 应用因果掩码
    if causal:
        mask = torch.tril(torch.ones(s.shape[-2], s.shape[-1], device=s.device)).unsqueeze(0).unsqueeze(0)
        s = s.masked_fill(mask == 0, float('-inf'))
    
    # 对行进行 softmax
    p = torch.softmax(s, dim=-1)
    
    # (B, H, N, d)
    o = torch.matmul(p, v)
    return o
```

### FlashAttention

模拟 FlashAttention（Tiling 和 Online Softmax）的 Python 实现

```python
def conceptual_flash_attention(Q, K, V, B_c, B_r):
    """
    FlashAttention 算法逻辑的 Python 模拟 
    Q, K, V: 维度 (H, N, d) - 为简单起见，省略 Batch 维度
    B_c: K, V 的块大小 (列块)
    B_r: Q 的块大小 (行块)
    """

    # Q, K, V 的维度
    H, N, d_k = Q.shape
    d_v = V.shape[-1]
    scale = d_k ** -0.5

    # l : FlashAttention 论文里面Online Softmax算法中的 l，归一化因子
    # m : FlashAttention 论文里面Online Softmax算法中的 m，行最大值
    # O : FlashAttention 计算得到的输出张量
    l = torch.zeros((H, N), device=Q.device, dtype=torch.float32)
    m = torch.full((H, N), -torch.inf, device=Q.device, dtype=torch.float32)
    O = torch.zeros((H, N, d_v), device=Q.device, dtype=Q.dtype)


    # 将 K 和 V 分块
    # T_c 是列块（K, V）的数量
    T_c = (N + B_c - 1) // B_c
    # T_r 是行块（Q）的数量
    T_r = (N + B_r - 1) // B_r

    for j in range(T_c):
        # 1. 加载 K, V 的块 (K_j, V_j) 到 SRAM
        k_j = K[:, j*B_c : (j+1)*B_c, :]
        v_j = V[:, j*B_c : (j+1)*B_c, :]

        for i in range(T_r):
            # 2. 加载 Q 的块 (Q_i) 到 SRAM
            q_i = Q[:, i*B_r : (i+1)*B_r, :]

            # 加载 l, m, o 的状态到 SRAM
            o_i = O[:, i*B_r : (i+1)*B_r, :]
            l_i = l[:, i*B_r : (i+1)*B_r]
            m_i = m[:, i*B_r : (i+1)*B_r]

            # 3. 在 SRAM 中计算 S_ij = Q_i * K_j^T
            # S_ij 的形状 (H, B_r, B_c)
            s_ij = torch.matmul(q_i, k_j.transpose(-1, -2)) * scale

            # --- Online Softmax 算法核心 ---
            # 4. 计算新的最大值 m_ij
            m_ij = torch.max(s_ij, dim=-1)[0]  # (H, B_r)
            m_i_new = torch.maximum(m_i, m_ij)
            

            # 5. 计算 e_ij (即论文中的 P_ij tilde)
            # 使用新的 m_i_new 进行缩放
            e_ij = torch.exp(s_ij - m_i_new.unsqueeze(-1))

            # 6. 计算当前块的e_ij之和 (即论文中的 l_ij)
            e_ij_block = torch.sum(e_ij, dim=-1)  # (H, B_r)

            # 7. 计算新的归一化因子 l_i_new
            # 修正旧的 l_i
            l_i_new = l_i * torch.exp(m_i - m_i_new) + e_ij_block

            # 8. 累加新的 O_i
            # 旧输出块o_i * l_i，修正缩放
            o_i_old_scaled = (o_i * l_i.unsqueeze(-1)) * torch.exp(m_i - m_i_new).unsqueeze(-1)
            # e_ij * V_j
            o_ij = torch.matmul(e_ij, v_j) # 未归一化的输出块

            # 9. 写回 l_i_new, m_i_new, O_i_new 到主存
            l[:, i*B_r : (i+1)*B_r] = l_i_new
            m[:, i*B_r : (i+1)*B_r] = m_i_new
            O[:, i*B_r : (i+1)*B_r, :] = (o_i_old_scaled + o_ij) / l_i_new.unsqueeze(-1)
            # -- - Online Softmax 算法核心 结束 ---

    return O

if torch.cuda.is_available():
    N_seq = 256 # 必须是 B_c 和 B_r 的倍数才能使这个简单代码工作
    H_num = 2
    D_head = 64
    B_c = 64 # 列块大小
    B_r = 64 # 行块大小
    
    device = "cuda"
    dtype = torch.float32 # 使用 float32 保证数值精度
    
    Q = torch.randn(H_num, N_seq, D_head, device=device, dtype=dtype)
    K = torch.randn(H_num, N_seq, D_head, device=device, dtype=dtype)
    V = torch.randn(H_num, N_seq, D_head, device=device, dtype=dtype)
    
    # 1. 朴素实现
    naive_out = naive_attention(Q, K, V)

    # 2. 概念上的 Flash Attention 模拟
    flash_out = conceptual_flash_attention(Q, K, V, B_c, B_r)

    # 检查两个输出是否非常接近
    print("朴素实现和 Flash Attention 模拟的输出是否接近？")
    print(torch.allclose(naive_out, flash_out, atol=1e-5, rtol=1e-5))
    
    # 打印差异
    print("最大差异:", (naive_out - flash_out).abs().max())

    '''
    朴素实现和 Flash Attention 模拟的输出是否接近？
    True
    最大差异: tensor(3.5763e-07, device='cuda:0')
    '''
```

### FlashAttention官方库

github 仓库链接 https://github.com/Dao-AILab/flash-attention

安装（需要与cuda、python、torch环境一一对应）  
我的版本为cuda\==11.8，python\==3.10，torch\==2.4.1

```sh
# pip install flash-attn 
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu11torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```
```python
import torch
import torch.nn.functional as F
from flash_attn import flash_attn_func
from einops import rearrange # 导入 einops

# --- 1. 定义超参数 ---
B, H, N, d = 16, 8, 1024, 64
dtype = torch.float16
device = "cuda"

# --- 2. 创建输入张量 ---
# (B, N, H, d) 格式，用于 flash_attn
q = torch.randn(B, N, H, d, dtype=dtype, device=device)
k = torch.randn(B, N, H, d, dtype=dtype, device=device)
v = torch.randn(B, N, H, d, dtype=dtype, device=device)

# --- 3. 测量 Flash Attention ---
print("--- 正在运行 Flash Attention ---")
begin_time = torch.cuda.Event(enable_timing=True)
end_time = torch.cuda.Event(enable_timing=True)
# 确保 GPU 空闲
torch.cuda.synchronize()
# (修正点) 记录开始事件
begin_time.record()
# 运行 Flash Attention
output = flash_attn_func(q, k, v, causal=True)
# (修正点) 记录结束事件
end_time.record()
# (修正点) 等待 GPU 完成
torch.cuda.synchronize()
flashattention_time = begin_time.elapsed_time(end_time)
print(f"Flash Attention 计算时间 (ms): {flashattention_time}")
print("Flash Attention 输出形状:", output.shape)
print("-" * 30)


# --- 4. 测量标准（朴素）Attention ---
print("--- 正在运行标准Attention（非PyTorch实现的SDPA） ---")
# PyTorch 的标准 (B, H, N, d) 格式
q_naive = rearrange(q, 'b n h d -> b h n d').contiguous()
k_naive = rearrange(k, 'b n h d -> b h n d').contiguous()
v_naive = rearrange(v, 'b n h d -> b h n d').contiguous()
begin_time_naive = torch.cuda.Event(enable_timing=True)
end_time_naive = torch.cuda.Event(enable_timing=True)
# 确保 GPU 空闲
torch.cuda.synchronize()
# (修正点) 记录开始事件
begin_time_naive.record()
# 运行标准 Attention (非PyTorch实现的SDPA)
output_naive = naive_attention(
    q_naive, k_naive, v_naive, causal=True
)
# (修正点) 记录结束事件
end_time_naive.record()
# (修正点) 等待 GPU 完成
torch.cuda.synchronize()
nativeattention_time = begin_time_naive.elapsed_time(end_time_naive)
print(f"朴素实现计算时间 (ms): {nativeattention_time}")
# 将输出转回 (B, N, H, d) 以便比较
output_naive = rearrange(output_naive, 'b h n d -> b n h d')
print("朴素实现输出形状:", output_naive.shape)
print("-" * 30)

# --- 5. 比较时间 ---
print("--- 计算时间比较 ---")
print(f"Flash Attention 时间 (ms): {flashattention_time}")
print(f"朴素实现时间 (ms): {nativeattention_time}")
print(f"Flash Attention 比朴素实现快 {nativeattention_time / flashattention_time:.2f} 倍")

# --- 6. 比较结果 ---
print("--- 比较结果 ---")
print("输出是否接近？", torch.allclose(output, output_naive, atol=1e-2, rtol=1e-2))
print("最大差异:", (output - output_naive).abs().max())

'''
--- 正在运行 Flash Attention ---
Flash Attention 计算时间 (ms): 9.556991577148438
Flash Attention 输出形状: torch.Size([16, 1024, 8, 64])
------------------------------
--- 正在运行标准Attention（非PyTorch实现的SDPA） ---
朴素实现计算时间 (ms): 173.66835021972656
朴素实现输出形状: torch.Size([16, 1024, 8, 64])
------------------------------
--- 计算时间比较 ---
Flash Attention 时间 (ms): 9.556991577148438
朴素实现时间 (ms): 173.66835021972656
Flash Attention 比朴素实现快 18.17 倍
--- 比较结果 ---
输出是否接近？ True
最大差异: tensor(0.0020, device='cuda:0', dtype=torch.float16)
'''
```
