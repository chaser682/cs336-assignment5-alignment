import json
import os
import gc
import torch
from typing import List, Dict, Any
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import ray
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    DataCollatorForLanguageModeling
)
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig # 推荐使用 TRL 进行 SFT，也可以用原生 Trainer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn 

# ==========================================
# 1. 工具函数：显存清理
# ==========================================
def cleanup_gpu():
    """强制清理 GPU 显存，以便在 vLLM 和 Training 之间切换"""
    gc.collect()
    torch.cuda.empty_cache()
    # 某些情况下 vLLM 很难完全释放显存，Ray 分布式后端可能需要 ray.shutdown()
    # 这里假设是单卡或简单的多卡环境

# ==========================================
# 2. 阶段一：数据生成 (Generation Step)
# ==========================================
def generate_step(
    base_model_path: str,
    lora_path: str,
    prompts: List[str],
    metadata: List[Dict],
    G: int = 4, # 采样个数
    output_path: str = "temp_gen.jsonl"
) -> List[Dict]:
    """
    使用 vLLM 针对每个问题采样 G 个回答
    """
    print(f"\n[EI-Gen] Loading vLLM model: {base_model_path}")
    print(f"[EI-Gen] Using Adapter: {lora_path}")

    # 配置采样参数 (包含 min_tokens 以防止 NaN)
    sampling_params = SamplingParams(
        temperature=0.8,      # EI 需要一定的温度来探索
        top_p=0.95,
        max_tokens=1024,
        min_tokens=4,         # 关键设置：避免空字符串
        n=G,                  # 为每个 prompt 生成 G 个样本
        stop=["</answer>"],
        include_stop_str_in_output=True
    )

    # 加载 vLLM
    # 注意：gpu_memory_utilization 设低一点，给系统留余量
    llm = LLM(
        model=base_model_path,
        enable_lora=True,
        max_lora_rank=16,
        gpu_memory_utilization=0.8, 
        tensor_parallel_size=1
    )

    lora_req = LoRARequest("ei_adapter", 1, lora_path)

    print(f"[EI-Gen] Generating {G} samples for {len(prompts)} prompts...")
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)

    generated_data = []
    
    # 整理结果
    for i, output in enumerate(outputs):
        meta = metadata[i]
        prompt = output.prompt
        
        # output.outputs 包含 G 个生成结果
        for sample in output.outputs:
            generated_text = sample.text
            generated_data.append({
                "prompt": prompt,
                "generated_text": generated_text,
                "ground_truth": meta.get("answer"),
                "problem": meta.get("problem")
            })

    print("[EI-Gen] Cleaning up vLLM resources...")
    # 1. 删除 LLM 对象引用
    del llm
    # 2. 强制垃圾回收
    gc.collect()
    # 3. 清理 PyTorch 缓存
    torch.cuda.empty_cache()
    # 4. vLLM 有时会在后台启动 Ray 进程，不关闭会导致显存不释放
    if ray.is_initialized():
        print("[EI-Gen] Shutting down Ray...")
        ray.shutdown()
    # 再次清理以确保万无一失
    gc.collect()
    torch.cuda.empty_cache()
    
    return generated_data

# ==========================================
# 3. 阶段二：奖励过滤 (Filtering Step)
# ==========================================
def filter_step(generated_data: List[Dict]) -> List[Dict]:
    """
    使用 reward_fn 过滤掉错误的答案，构建 SFT 数据集
    """
    print(f"\n[EI-Filter] Filtering {len(generated_data)} samples...")
    sft_data = []
    correct_count = 0

    for item in tqdm(generated_data, desc="Grading"):
        response = item["generated_text"]
        ground_truth = item["ground_truth"]
        
        # 调用你的奖励函数
        metrics = r1_zero_reward_fn(response, ground_truth)
        
        # 只有完全正确的才加入训练集 (reward == 1.0)
        if metrics.get("reward", 0.0) == 1.0:
            # 构建符合 SFT 格式的数据
            # 通常 SFT 需要完整的对话格式： Prompt + Response
            sft_data.append({
                "prompt": item["prompt"],
                "completion": response
            })
            correct_count += 1
            
    print(f"[EI-Filter] Found {correct_count} correct solutions out of {len(generated_data)} samples.")
    return sft_data

# ==========================================
# 4. 阶段三：微调 (SFT Step)
# ==========================================
def sft_train_step(
    base_model_path: str,
    prev_adapter_path: str,
    new_adapter_output_path: str,
    train_data: List[Dict],
    epochs: int = 1
):
    """
    加载旧策略模型，在新的正确数据上进行 SFT，保存新策略模型
    """
    if not train_data:
        print("[EI-Train] No training data found. Skipping training step.")
        # 如果没有新数据，直接复制旧模型到新路径作为占位，或者抛出异常
        return

    print(f"\n[EI-Train] Starting SFT on {len(train_data)} samples...")
    cleanup_gpu()

    # 1. 准备数据
    # 将 list[dict] 转换为 HuggingFace Dataset
    # 格式化数据：将 prompt 和 completion 拼接，或者使用 TRL 的 formatting_func
    def formatting_prompts_func(example):
        output_texts = []
        for i in range(len(example['prompt'])):
            text = f"{example['prompt'][i]}{example['completion'][i]}"
            output_texts.append(text)
        return output_texts

    dataset = Dataset.from_list(train_data)

    # 2. 加载模型 (使用 Transformers 而非 vLLM)
    # 注意：这里我们加载 Base Model，然后加载之前的 LoRA 权重进行继续训练
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        # attn_implementation="flash_attention_2"
    )
    
    # 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" # 训练通常 right padding

    # 3. 加载/初始化 LoRA
    # 如果是第一次迭代，可能直接加载 base 的 LoRA 配置，或者加载已有的 Adapter
    try:
        print(f"[EI-Train] Resuming LoRA from {prev_adapter_path}")
        model = PeftModel.from_pretrained(model, prev_adapter_path, is_trainable=True)
    except Exception as e:
        print(f"[EI-Train] Could not load adapter from {prev_adapter_path}, creating new LoRA config. Error: {e}")
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type=TaskType.CAUSAL_LM,
            lora_dropout=0.05,
            bias="none"
        )
        model.add_adapter(peft_config, adapter_name="default")

    # 4. 训练参数配置
    training_args = SFTConfig(
        output_dir=new_adapter_output_path,
        max_seq_length=1024, # 根据模型最大长度调整
        num_train_epochs=epochs,
        per_device_train_batch_size=2, # batch size
        gradient_accumulation_steps=8, # 梯度累积以模拟更大 batch
        learning_rate=2e-5,
        logging_steps=10,
        save_strategy="no", # 迭代结束统一保存
        fp16=False,
        bf16=True,
        max_grad_norm=1.0,  # 梯度裁剪 
        packing=False,      # 如果数据量小，关掉 packing 也许更稳定
        report_to="none"
    )

    # 5. 初始化 Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        formatting_func=formatting_prompts_func
    )

    # 6. 开始训练
    trainer.train()

    # 7. 保存 LoRA Adapter
    print(f"[EI-Train] Saving new adapter to {new_adapter_output_path}")
    trainer.model.save_pretrained(new_adapter_output_path)
    tokenizer.save_pretrained(new_adapter_output_path)

    # 清理内存
    del model, trainer
    cleanup_gpu()

# ==========================================
# 5. 主循环：专家迭代 (Expert Iteration Loop)
# ==========================================
def expert_iteration_loop():
    # --- 配置区域 ---
    base_model_path = "/home/chaser/model/Qwen2.5-Math-1.5B"
    initial_adapter_path = "./models/qwen2.5-math-lora-output" # 初始策略模型
    
    # 专家迭代参数
    n_ei_steps = 3           # 迭代轮数
    G = 8                    # 每个问题采样的次数
    dataset_path = "data/math-500/test.jsonl" # 这里的 D 问题集
    
    # 提示词模板
    r1_zero_prompt_path = "cs336_alignment/prompts/r1_zero.prompt"
    if os.path.exists(r1_zero_prompt_path):
        with open(r1_zero_prompt_path, "r", encoding="utf-8") as f:
            prompt_template = f.read()
    else:
        prompt_template = "Question: {question}\nAnswer:"

    # 加载原始问题集 D
    problems = []
    metadata_list = []
    print("Loading Problem Set D...")
    with open(dataset_path, "r") as f:
        for line in f: 
            item = json.loads(line)
            # 格式化 Prompt
            fmt_prompt = prompt_template.replace("{question}", item["problem"])
            problems.append(fmt_prompt)
            metadata_list.append(item)
    # # 取前 100 题进行专家迭代
    # problems = problems[:100]
    # metadata_list = metadata_list[:100]
    
    # 状态追踪
    current_adapter_path = initial_adapter_path
    
    # --- 循环开始 ---
    for step in range(1, n_ei_steps + 1):
        print(f"\n{'='*40}")
        print(f"Expert Iteration Step {step}/{n_ei_steps}")
        print(f"{'='*40}")
        
        step_output_dir = f"./models/ei_output/step_{step}"
        os.makedirs(step_output_dir, exist_ok=True)
        
        # 1. 采样 (Sample Batch Db -> Generate G outputs)
        # 这里为了简单，每轮都使用全量 D，你也可以实现 random.sample(problems)
        raw_samples = generate_step(
            base_model_path=base_model_path,
            lora_path=current_adapter_path,
            prompts=problems,   # 或 problems_batch
            metadata=metadata_list,
            G=G,
            output_path=os.path.join(step_output_dir, "raw_generations.jsonl")
        )
        
        # 2. 过滤 (Reward Function -> Dsft)
        dsft = filter_step(raw_samples)
        
        # 保存中间正确的训练数据用于分析
        with open(os.path.join(step_output_dir, "dsft.jsonl"), "w") as f:
            for item in dsft:
                f.write(json.dumps(item) + "\n")

        # 如果没有正确答案，无法进行 SFT，提前结束或跳过
        if len(dsft) == 0:
            print("No correct samples found in this iteration. Stopping early.")
            break
            
        # 3. 微调 (SFT)
        next_adapter_path = os.path.join(step_output_dir, "adapter")
        sft_train_step(
            base_model_path=base_model_path,
            prev_adapter_path=current_adapter_path,
            new_adapter_output_path=next_adapter_path,
            train_data=dsft,
            epochs=1 # 专家迭代通常训练轮数较少，甚至 0.5 - 1 epoch
        )
        
        # 更新指针：下一轮使用刚训练好的 Adapter
        current_adapter_path = next_adapter_path
        print(f"Step {step} completed. New model saved at {current_adapter_path}")

    print("\nExpert Iteration Loop Finished!")
    print(f"Final Model Adapter: {current_adapter_path}")

if __name__ == "__main__":
    expert_iteration_loop()