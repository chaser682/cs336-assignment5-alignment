## ZeRO

### 前置知识：集合通信原语

并行计算中核心数据交互方式，关键原语包括：

1. **Reduce（规约）**：所有节点各自有一份相同大小的数据，通过一个规约操作（如 sum / max / mean...）聚合到 **root** 节点；
2. **All Reduce（全规约）**：和 Reduce 一样先规约，但最终结果会 **广播给所有节点**，因此每个节点得到完全相同的数据；
3. **Broadcast（广播）**：某一节点 (root) 的数据复制发送到所有其他节点；
4. **Scatter（分发）：** Root 将不同的数据片段发给不同节点；
5. **Gather（收集）：**与 Scatter 相反，将**所有节点的数据发送回 root**，由 root 执行拼接。
6. **All Gather（全收集）**：每个节点将自己的数据发送给所有其他节点，并最终得到**所有节点数据的拼接结果**；
7. **Reduce Scatter（规约＋分散）**：所有节点先将数据按块切分，再对每个块执行 Reduce，最后每个节点最终保留 **属于自己的那块规约结果**。

> **Reduce操作可通过两个步骤实现：Reduce Scatter + All Gather**

![image-20251106194415646](C:\Users\luowe\AppData\Roaming\Typora\typora-user-images\image-20251106194415646.png)

### 为什么需要 ZeRO？

在深度学习，尤其是大模型训练中，**模型参数、梯度、优化器状态** 需要全部存储在 GPU 显存中。随着模型规模从亿级发展到万亿级，传统的并行方法（如数据并行）遇到了显存瓶颈。

- **传统数据并行 (Data Parallelism, DP) 的缺陷**：
  - **工作原理**：将训练数据分批，分配到多个 GPU 上。每个 GPU 都持有一个**完整的模型副本**（包括参数、梯度和优化器状态）。每个 GPU 独立完成前向和反向传播，然后通过 **All-Reduce** 操作同步所有 GPU 上的梯度，最后每个 GPU 用同步后的梯度独立更新自己的模型参数。
  - **显存瓶颈**：在这种模式下，每个 GPU 都需要存储一份完整的模型状态。对于一个拥有 10 亿参数的模型，使用混合精度训练（FP16 参数和梯度，FP32 的优化器状态如 Momentum 和 Variance），其显存占用大致为：
    - 参数： 1B * 2 bytes = 2 GB
    - 梯度： 1B * 2 bytes = 2 GB
    - 优化器状态 (Adam)： 1B * 4 bytes (FP32参数副本) * 8 (Momentum & Variance) = 12 GB （优化器使用FP32计算，优化器的一阶矩和二阶矩使用BF16计算也是可以的，这样优化器参数为8 GB）
    - **总计约 16 GB**。这已经接近甚至超过了当时许多 GPU 的显存容量。对于万亿参数模型，这种冗余存储是完全不可行的。

**核心矛盾**：传统数据并行在每个设备上都存储了**完整模型状态的冗余副本**，造成了巨大的显存浪费。

### ZeRO概念

ZeRO，全称 **Zero Redundancy Optimizer**，由微软提出，旨在**消除数据并行中所有形式的显存冗余**。它的核心思想是：**分区，而非复制**。

与其让每个 GPU 都存储所有内容，不如将模型状态（参数、梯度、优化器状态）**分区** 到所有 GPU 上。每个 GPU 只负责存储和更新其中的一部分。在需要时，通过集合通信操作从其他 GPU 那里**收集** 所需的数据。

### ZeRO 的核心思想

ZeRO 通过三个渐进式的阶段来实现显存优化，每个阶段都消除了特定部分的冗余。

#### **阶段一：优化器状态分区 (ZeRO-1, $P_{os}$)**

- **做了什么**：将优化器状态（如 Adam 的 FP32 参数、动量、方差）均匀地分给所有 GPU。假设有 $N_d$ 个 GPU，每个 GPU 只需要存储 $1/N_d$ 的优化器状态。
- **如何工作**：
  1. 每个 GPU 仍然持有完整的 FP16 参数和梯度。
  2. 在反向传播后，通过 **Reduce-Scatter** 操作同步梯度，每个 GPU 得到自己负责的那部分梯度。
  3. 每个 GPU 只更新自己负责的那部分优化器状态和 FP32 参数。
  4. 最后，通过 **All-Gather** 操作，每个 GPU 从所有其他 GPU 那里收集更新后的 FP16 参数，使自己再次拥有完整的参数。
- **显存节省**：**优化器状态的显存占用减少为原来的 $1/N_d$**。这是节省最多显存的部分。

#### **阶段二：添加梯度分区 (ZeRO-2, $P_{os+g}$)**

- **做了什么**：在阶段一的基础上，**梯度也被分区**。每个 GPU 只存储自己负责的那部分梯度（$1/N_d$）。
- **如何工作**：
  1. 反向传播后，立即通过 **Reduce-Scatter** 操作来同步和分区梯度。每个 GPU 只保留自己对应分区的聚合后的梯度。
  2. 然后，每个 GPU 只更新自己分区的优化器状态和参数。
  3. 同样，通过 **All-Gather** 获取完整的参数。
- **显存节省**：**梯度显存占用也减少为原来的 $1/N_d$**。

#### **阶段三：添加参数分区 (ZeRO-3, $P_{os+g+p}$)**

- **做了什么**：这是最彻底的优化。在阶段二的基础上，**模型参数本身也被分区**。每个 GPU 只存储自己负责的那部分参数（$1/N_d$）。
- **如何工作**：
  1. 任何时候，每个 GPU 只持有部分参数。
  2. 在前向传播时，当需要不属于自己分区的参数时，通过 **All-Gather** 操作从其他 GPU 临时收集所需的参数，计算完成后立即释放。
  3. 在反向传播时，同样需要临时收集参数来计算梯度。梯度计算完成后，同样通过 Reduce-Scatter 进行分区和同步。
- **显存节省**：**参数显存占用也减少为原来的 $1/N_d$**。这是显存最优的模式，可以支持训练极其巨大的模型。

**总结：**

| 特性           | 传统数据并行 | ZeRO-1 ($P_{os}$) | ZeRO-2 ($P_{os + g}$) | ZeRO-3 ($P_{os + g + p}$) |
| :------------- | :----------- | :---------------- | :-------------------- | :------------------------ |
| **参数**       | 完整复制     | 完整复制          | 完整复制              | **分区**                  |
| **梯度**       | 完整复制     | 完整复制          | **分区**              | **分区**                  |
| **优化器状态** | 完整复制     | **分区**          | **分区**              | **分区**                  |
| **显存效率**   | 低           | 中                | 高                    | **极高**                  |
| **通信量**     | 中等         | 中等              | 中等                  | 中等（但频率高）          |

## Collective Operations

集合操作是分布式编程中使用的概念原语，集体操作意味着需要指定跨多个节点（例如 256 个节点）的通信模式。

- World size: 设备数量（例如4个）  
- Rank: 设备IDs（例如1、2、3）  

### Broadcast

broadcast表示将root节点的数据发送给其他节点

 **使用场景：**

- 初始化模型权重，使多 GPU 模型参数一致。

```python
def broadcast(rank: int, world_size: int):
    """This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
    # 设置分布式环境
    setup(rank, world_size)
    # Broadcast
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)
    if rank == 0:
        tensor = torch.tensor([1.0, 2.0, 3.0], device=get_device(rank))
    else:
        tensor = torch.tensor([0.0, 0.0, 0.0], device=get_device(rank))
    print(f"Rank {rank} [before broadcast]: {tensor}", flush=True)
    dist.broadcast(tensor=tensor, src=0, async_op=False)  # Modifies tensor in place
    print(f"Rank {rank} [after broadcast]: {tensor}", flush=True)
'''
Rank 2 [before broadcast]: tensor([0., 0., 0.])
Rank 1 [before broadcast]: tensor([0., 0., 0.])
Rank 3 [before broadcast]: tensor([0., 0., 0.])
Rank 0 [before broadcast]: tensor([1., 2., 3.])
Rank 0 [after broadcast]: tensor([1., 2., 3.])
Rank 2 [after broadcast]: tensor([1., 2., 3.])
Rank 1 [after broadcast]: tensor([1., 2., 3.])
Rank 3 [after broadcast]: tensor([1., 2., 3.])
'''
```

![img](http://localhost:5173/var/files/image-525847c9d4b48933cb231204a2d13e0e-https_pytorch_org_tutorials__images_broadcast_png)

### Scatter

Scatter表示将root节点的数据先进行分块，再将数据依次发送给其他节点

**使用场景：**

- 模型或数据分片分发阶段（pipeline 并行中不同层参数下发）

```python
def scatter(rank: int, world_size: int):
    """This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
    # 设置分布式环境
    setup(rank, world_size)
    # Scatter
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)
    if rank == 0:
        tensor_list = [torch.tensor([float(i + j * 10) for i in range(3)], device=get_device(rank)) for j in range(world_size)]
    else:
        tensor_list = None
    output_tensor = torch.tensor([0.0, 0.0, 0.0], device=get_device(rank))  # Each rank gets a chunk of size 3
    print(f"Rank {rank} [before scatter]: {output_tensor}", flush=True)
    dist.scatter(tensor=output_tensor, scatter_list=tensor_list, src=0, async_op=False)  # Modifies output_tensor in place
    print(f"Rank {rank} [after scatter]: {output_tensor}", flush=True)
'''
Rank 1 [before scatter]: tensor([0., 0., 0.])
Rank 2 [before scatter]: tensor([0., 0., 0.])
Rank 0 [before scatter]: tensor([0., 0., 0.])
Rank 3 [before scatter]: tensor([0., 0., 0.])
Rank 1 [after scatter]: tensor([10., 11., 12.])
Rank 0 [after scatter]: tensor([0., 1., 2.])
Rank 2 [after scatter]: tensor([20., 21., 22.])
Rank 3 [after scatter]: tensor([30., 31., 32.])
'''
```

![img](http://localhost:5173/var/files/image-3aa3584628cb0526c8b0e9d02b15d876-https_pytorch_org_tutorials__images_scatter_png)

### Gather

Gather表示将所有节点的数据发送给一个root节点，并拼接起来

**使用场景：**

- 推理阶段收集多 GPU 输出到 1 个 GPU 做后处理
- 分布式日志统计

```python
def gather(rank: int, world_size: int):
    """This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
    # 设置分布式环境
    setup(rank, world_size)
    # Gather
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)
    input_tensor = torch.tensor([float(i + rank * 10) for i in range(3)], device=get_device(rank))  # Each rank has its own tensor
    if rank == 0:
        output_tensor = [torch.tensor([0.0, 0.0, 0.0], device=get_device(rank)) for _ in range(world_size)]  # List to gather into
    else:
        output_tensor = None
    print(f"Rank {rank} [before gather]: {input_tensor}", flush=True)
    dist.gather(tensor=input_tensor, gather_list=output_tensor, dst=0, async_op=False)  # Modifies output_tensor in place on rank 0
    if rank == 0:
        print(f"Rank {rank} [after gather]: {[str(tensor) for tensor in output_tensor]}", flush=True)
'''
=== Gather ===
Rank 2 [before gather]: tensor([20., 21., 22.])
Rank 3 [before gather]: tensor([30., 31., 32.])
Rank 0 [before gather]: tensor([0., 1., 2.])
Rank 1 [before gather]: tensor([10., 11., 12.])
Rank 0 [after gather]: ['tensor([0., 1., 2.])', 'tensor([10., 11., 12.])', 'tensor([20., 21., 22.])', 'tensor([30., 31., 32.])']
'''
```

![img](http://localhost:5173/var/files/image-7e8670a3b7cdc7848394514ef1da090a-https_pytorch_org_tutorials__images_gather_png)

### Reduce

Reduce表示将所有节点的数据发送给root节点进行计算（如求和）

**使用场景：**

- 分布式训练中的梯度规约，但是仅 root 保存结果（例如日志统计）。

```python
def reduce(rank: int, world_size: int):
    """This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
    # 设置分布式环境
    setup(rank, world_size)
    # Reduce
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)
    tensor = torch.tensor([float(i + rank * 10) for i in range(3)], device=get_device(rank))  # Each rank has its own tensor
    print(f"Rank {rank} [before reduce]: {tensor}", flush=True)
    dist.reduce(tensor=tensor, dst=0, op=dist.ReduceOp.SUM, async_op=False)  # Modifies tensor in place on rank 0
    if rank == 0:
        print(f"Rank {rank} [after reduce]: {tensor}", flush=True)
'''
=== Reduce ===
Rank 3 [before reduce]: tensor([30., 31., 32.])
Rank 0 [before reduce]: tensor([0., 1., 2.])
Rank 2 [before reduce]: tensor([20., 21., 22.])
Rank 1 [before reduce]: tensor([10., 11., 12.])
Rank 0 [after reduce]: tensor([60., 64., 68.])
'''
```

![img](http://localhost:5173/var/files/image-1c451df4406aea85e640d1ae7df6df31-https_pytorch_org_tutorials__images_reduce_png)

### All-gather

All-gather表示将所有节点的数据拼接起来，并且发送给所有节点

**使用场景**：

- **并行模型输出拼接**（如 GPT 中张量并行）
- Pipeline 并行收集跨节点 activation

```python
def all_gather(rank: int, world_size: int):
    """This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
    # 设置分布式环境
    setup(rank, world_size)
    # All-gather
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)
    input_tensor = torch.tensor([sum([float(i) for i in range(world_size)])], device=get_device(rank)) + rank * world_size
    output_tensor = torch.zeros(world_size, device=get_device(rank))  # List of tensors to gather into
    print(f"Rank {rank} [before all-gather]: {input_tensor}", flush=True)
    dist.all_gather_into_tensor(output_tensor=output_tensor, input_tensor=input_tensor, async_op=False)
    print(f"Rank {rank} [after all-gather]: {output_tensor}", flush=True)
'''
Rank 2 [before all-gather]: tensor([14.])
Rank 1 [before all-gather]: tensor([10.])
Rank 3 [before all-gather]: tensor([18.])
Rank 0 [before all-gather]: tensor([6.])
Rank 1 [after all-gather]: tensor([ 6., 10., 14., 18.])
Rank 2 [after all-gather]: tensor([ 6., 10., 14., 18.])
Rank 0 [after all-gather]: tensor([ 6., 10., 14., 18.])
Rank 3 [after all-gather]: tensor([ 6., 10., 14., 18.])
'''
```

![img](http://localhost:5173/var/files/image-4a48977cd9545f897942a4a4ef1175ac-https_pytorch_org_tutorials__images_all_gather_png)

### Reduce-scatter

Reduce-scatter表示将所有节点的数据先分片，再将指定片区数据发送给指定节点来计算结果（如求和）

**使用场景：**

- **分布式优化器（ZeRO-2 / ZeRO-3）** 减少 All-Reduce 的通信量
- Megatron-LM Tensor Parallel 中用于梯度同步节省通信带宽

```python
def reduce_scatter(rank: int, world_size: int):
    """This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
    # 设置分布式环境
    setup(rank, world_size)
    # Reduce-scatter
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)
    input_tensor = torch.tensor([float(i) for i in range(world_size)], device=get_device(rank)) + rank
    output_tensor = torch.zeros(1, device=get_device(rank))  # Each rank gets a chunk of size 1
    print(f"Rank {rank} [before reduce-scatter]: {input_tensor}", flush=True)
    dist.reduce_scatter_tensor(output=output_tensor, input=input_tensor, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after reduce-scatter]: {output_tensor}", flush=True)
'''
Rank 3 [before reduce-scatter]: tensor([3., 4., 5., 6.])
Rank 1 [before reduce-scatter]: tensor([1., 2., 3., 4.])
Rank 0 [before reduce-scatter]: tensor([0., 1., 2., 3.])
Rank 2 [before reduce-scatter]: tensor([2., 3., 4., 5.])
Rank 0 [after reduce-scatter]: tensor([6.])
Rank 1 [after reduce-scatter]: tensor([10.])
Rank 3 [after reduce-scatter]: tensor([18.])
Rank 2 [after reduce-scatter]: tensor([14.])
'''
```



![img](http://localhost:5173/var/files/image-66ea136cfe7f3e7394fd0b056fd9d949-https_docs_nvidia_com_deeplearning_nccl_user-guide_docs__images_reducescatter_png)

### All-reduce

All-reduce表示从所有节点中收集数据，将计算的结果（如所有数据求和）发送给所有节点

**使用场景：** 

- **分布式数据并行（DDP）梯度同步**。
- 每个 GPU 独立计算梯度 → All-Reduce → 每个 GPU 得到同一梯度 → 更新参数一致。

> All-reduce = Reduce-Scatter + All-Gather

```python
def all_reduce(rank: int, world_size: int):
    """This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
    # 设置分布式环境
    setup(rank, world_size)
    # All-reduce
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)
    tensor = torch.tensor([float(i) for i in range(world_size)], device=get_device(rank)) + rank  # Both input and output
    print(f"Rank {rank} [before all-reduce]: {tensor}", flush=True)
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)  # Modifies tensor in place
    print(f"Rank {rank} [after all-reduce]: {tensor}", flush=True)
'''
Rank 2 [before all-reduce]: tensor([2., 3., 4., 5.])
Rank 0 [before all-reduce]: tensor([0., 1., 2., 3.])
Rank 1 [before all-reduce]: tensor([1., 2., 3., 4.])
Rank 3 [before all-reduce]: tensor([3., 4., 5., 6.])
Rank 0 [after all-reduce]: tensor([ 6., 10., 14., 18.])
Rank 1 [after all-reduce]: tensor([ 6., 10., 14., 18.])
Rank 2 [after all-reduce]: tensor([ 6., 10., 14., 18.])
Rank 3 [after all-reduce]: tensor([ 6., 10., 14., 18.])
'''
```

![img](http://localhost:5173/var/files/image-0ef9693f0008d5a75aa5ac2b542b83ac-https_pytorch_org_tutorials__images_all_reduce_png)

## Parallel Computing

### Data Parallelism

数据并行简单概括就是将数据分片到多个GPU上运行，具体而言：

- 每个GPU节点分配一个数据分块：

  ```python
  batch_size = data.size(0)  # batch_size
  num_dim = data.size(1)  # num_dim
  local_batch_size = int_divide(batch_size, world_size)  # local_batch_size
  start_index = rank * local_batch_size  # start_index
  end_index = start_index + local_batch_size  # end_index
  data = data[start_index:end_index].to(get_device(rank)) # 每个GPU只处理自己的一部分数据
  ```

- 每个GPU节点均需要存储完整的模型参数：

  ```python
  params = [get_init_params(num_dim, num_dim, rank) for i in range(num_layers)] # 每个GPU都有完整的模型参数
  ```

- 每个GPU节点均需要保存一个独立的优化器状态：

  ```python
  optimizer = torch.optim.AdamW(params, lr=1e-3)  # Each rank has own optimizer state
  ```

- 梯度经过All-reduce处理，使其在不同 GPU节点 之间保持一致：

  ```python
  for param in params:
      # 1. 使用 SUM (Gloo 和 NCCL 都支持)
      dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.SUM, async_op=False)
      # 2. 除以 world_size 来实现平均
      param.grad.data.div_(world_size) # (使用 .data.div_ 进行原地操作以节省内存)
  ```

![img](http://localhost:5173/images/data-parallelism.png)

### Tensor Parallelism

tensor并行简而言之就是将tensor进行分块处理（类似于分块矩阵乘法），再通过All-gather操作将计算得到的结果还原，具体而言：

- 对于网络模型的每一层，将模型参数分块到各个GPU节点上：

  ```python
  local_num_dim = int_divide(num_dim, world_size)  # Shard `num_dim` 
  params = [get_init_params(num_dim, local_num_dim, rank) for i in range(num_layers)] # Create model (each rank gets 1/world_size of the parameters)
  ```

- 在每次计算中，激活值由每个GPU节点各自计算，再通过All-gather发送到所有GPU节点中：

  ```python
  # Allocate memory for activations (world_size x batch_size x local_num_dim)
  activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]
  # Send activations via all gather
  dist.all_gather(tensor_list=activations, tensor=x, async_op=False)
  # Concatenate them to get batch_size x num_dim
  x = torch.cat(activations, dim=1)
  ```

![img](http://localhost:5173/images/tensor-parallelism.png)

### Pipeline Parallelism

流水线并行简而言之就是将模型参数进行分块，然后再将训练的BatchSize数据划分为若干个微Batch（微Batch越大，Bubble越少），再将模型的前向传播过程设计为流水线形式，具体而言：

- 先将模型划分为$N_l$（模型总层数 / GPU节点数量）层：

  ```python
  # Split up layers
  local_num_layers = int_divide(num_layers, world_size)  # @inspect local_num_layers
  # Each rank gets a subset of layers
  local_params = [get_init_params(num_dim, num_dim, rank) for i in range(local_num_layers)]
  ```

- 再将每个BatchSize的数据划分为$N_{mb}$个微Batch，用以最小化Bubble：

  ```python
  micro_batch_size = int_divide(batch_size, num_micro_batches) 
  if rank == 0:
      # The data
      micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
      else:
          # Allocate memory for activations
          micro_batches = [torch.empty(micro_batch_size, num_dim, device=get_device(rank)) for _ in range(num_micro_batches)]
  ```

- 对于模型前向传播过程中，第i+1个GPU节点需要接收第i个GPU节点计算得到的值，再进行计算：

  ```python
  # Get activations from previous rank
  if rank - 1 >= 0:
      dist.recv(tensor=x, src=rank - 1)
      # Compute layers assigned to this rank
      for param in local_params:
          x = x @ param
          x = F.gelu(x)
          # Send to the next rank
          if rank + 1 < world_size:
              print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)
              dist.send(tensor=x, dst=rank + 1)
  ```

![img](http://localhost:5173/images/pipeline-parallelism.png)

### Bubble

**Bubble** 指的是流水线并行中各个设备（rank/stage）处于**空闲等待**的时间片。原因是流水线需要先“灌满”（fill）然后“排空”（drain），在灌满和排空阶段有很多 stage 没有工作要做，从而浪费时间。简单来说，bubble = pipeline 在初始和结束阶段的空转时间。

#### 计算公式

设有 S 个 stage（等于 `world_size`），M 个 micro-batches（每个 micro-batch 在一阶段的执行时间记为 T），则：

- **流水线总时间（wall time）**（近似）：

$$
T_{\text{pipe}} \approx (S + M - 1) \cdot T
$$

（S-1 是灌满阶段，M-1 是 steady-state 后的额外延迟合并为 M-1）

- **串行总时间**（不并行，仅在单个设备按层顺序执行所有 micro-batches）：

$$
T_{\text{serial}} = S \cdot M \cdot T
$$

- **加速比（speedup）**：

$$
\text{speedup} = \frac{S\cdot M}{S + M - 1}
$$

- **设备利用率（相对于理想 S 倍）**：

$$
\text{utilization} = \frac{\text{speedup}}{S} = \frac{M}{M + S - 1}
$$

从公式看出：当 $M \gg S$ 时，利用率接近 1（接近理想），而当 M 很小时，会有大量 bubble（低利用率）。

####  Bubble 产生的原因

1. micro-batch 数 M 太小（比如等于 1）：灌满/排空开销占比大。
2. stage 之间 **计算负载不平衡**：某些 rank 比其他 rank 慢，会导致后者等待。
3. **通信延迟** 或 大量激活（activations）传输占用带宽。
4. 使用阻塞通信（`dist.send/recv`）且没有重叠通信与计算。
5. 内存受限无法增加 MMM 或 micro-batch 大小，从而限制可并行度。

#### 减少 Bubble 的方法 

##### （1）增加 micro-batches（增大 M）

把 `num_micro_batches` 设大一些（在内存允许的情况下）。根据上面公式，增大 M 能显著提高利用率。但代价是整体 latency 增加（单个样本从头到尾完成的延迟）和内存占用（除非做梯度累积）。

适用场景：追求吞吐量、内存允许。

##### （2） 均衡层划分（stage balancing）

把 `num_layers` 按计算量均匀划分到 `world_size` 个 rank。**不是简单按层数均分**，而是按每层的 FLOPS/时间估算划分（profiling）。不平衡会导致某些 rank 成为瓶颈，造成后面 rank 空等。

建议流程：

- 对每层做一次快速基准（forward 单层时间）；
- 按时间累积划分，使得每个 rank 的总时间大致相同。

##### （3）使用更好的调度：1F1B（One-Forward-One-Backward）或 GPipe 风格调度

经典两种：

- **Fill–Drain（naive）**：你的代码就是这种，先把所有微批依次向前发→然后反向传回来，bubble 大。
- **1F1B 调度**：在 steady stage，交替执行一次 forward 再一次 backward，从而把 fill/drain 的 bubble 减到最小。Megatron-LM、Pipe（fairscale）等都使用了类似策略。

效果：把灌满/排空造成的 bubble 减少到 S−1与 M 的最小影响。

##### （4） 重叠通信与计算（非阻塞通信）

在你的代码里，你用的是阻塞 `dist.recv`/`dist.send`。改为非阻塞 `dist.irecv`/`dist.isend`，并在等待时做本地计算（或启动通信后马上计算下一步），能把通信时间“掩盖”在计算时间内，减少空闲。

注意：需要正确 `work.wait()` 并用合适的 CUDA stream（NCCL 支持流）来实现真正 overlap。还要注意同步点以防数据竞争。

##### （5）减少通信量（压缩/混合精度/激活重计算）

- 使用 fp16（AMP）或量化通信，减少激活传输的字节数。
- 使用激活重计算（activation recomputation / checkpointing）：节省内存允许更大 micro-batches 或更复杂分割。
- 只传必要的激活（例如按分块传输）。

##### （6）使用成熟库实现 pipeline（高效且少出错）

如果不是教学实现，推荐使用：

- `torch.distributed.pipeline.sync.Pipe`（PyTorch 官方 pipeline），或
- FairScale 的 `Pipe`，或
- Megatron-LM 的 pipeline 实现。