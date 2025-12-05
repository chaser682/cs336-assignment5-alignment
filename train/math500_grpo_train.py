import os
import torch
import typer
import json
import wandb
import numpy as np
from typing import List, Optional
from tqdm import tqdm
from dataclasses import dataclass, asdict

# vLLM imports
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# HuggingFace imports
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from tests.adapters import *

app = typer.Typer()

def pad_sequence_to_max(tensors, padding_value):
    return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=padding_value)

# ==========================================
#  Main Training Logic
# ==========================================

@app.command()
def grpo_train_loop(
    base_model_path: str = "/home/chaser/model/Qwen2.5-Math-1.5B",
    data_path: str = "data/math-500/test.jsonl",
    output_dir: str = "./models/grpo_output",
    r1_zero_prompt_path: str = "cs336_alignment/prompts/r1_zero.prompt",
    learning_rate: float = 1e-5,
    num_train_epochs: int = 1,
    rollout_batch_size: int = 1,
    train_batch_size: int = 1,
    num_generations_per_prompt: int = 4,
    max_seq_len: int = 1024,
    gradient_accumulation_steps: int = 16,
    clip_range: float = 0.2,
    grad_clip: float = 1.0,
    inner_updates: int = 2,
    val_interval_steps: int = 5,
    wandb_project: str = "grpo-math-1.5b",
    seed: int = 42
):
    """
    GRPO Training Loop optimized for single GPU (16GB) with vLLM LogProbs & Gradient Checkpointing.
    """
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Initialize WandB
    wandb.init(project=wandb_project, config={
        "lr": learning_rate,
        "batch_size": rollout_batch_size,
        "group_size": num_generations_per_prompt,
        "inner_updates": inner_updates,
        "optimization": "vllm_logprobs+grad_checkpoint"
    })

    # 2. Load Tokenizer & Training Model (Actor)
    print(f"Loading actor model: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load Model in BF16
    actor_model = AutoModelForCausalLM.from_pretrained(
        base_model_path, 
        torch_dtype=torch.bfloat16, 
        device_map="cuda:0",
        trust_remote_code=True
    )
    
    # 开启 Gradient Checkpointing (以算换显存)
    # 这会显著降低显存占用，特别是长序列时
    actor_model.gradient_checkpointing_enable()
    
    # Apply LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    actor_model = get_peft_model(actor_model, peft_config)
    
    # LoRA + Checkpointing 需要这一步，否则 backward 会报错
    actor_model.enable_input_require_grads()
    
    actor_model.print_trainable_parameters()
    
    optimizer = torch.optim.AdamW(actor_model.parameters(), lr=learning_rate)

    # 3. Initialize vLLM (with restricted memory)
    print("Initializing vLLM...")
    vllm_model = LLM(
        model=base_model_path,
        enable_lora=True,
        max_lora_rank=16,
        gpu_memory_utilization=0.4,
        trust_remote_code=True,
        dtype="bfloat16"
    )
    
    # 修改 SamplingParams，设置 logprobs=1
    # 这样 vLLM 会直接返回生成 token 的对数概率，无需后续重复计算
    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=0.95,
        max_tokens=max_seq_len,
        stop=["</answer>"],
        include_stop_str_in_output=True,
        n=num_generations_per_prompt, # 直接让 vLLM 生成 Group Size 个输出
        logprobs=1 # 获取 LogProbs
    )

    # Prompt Template
    r1_prompt_template = f.read()

    # 4. Load Data
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f]
    
    val_size = 100
    train_data = dataset[:-val_size]
    val_data = dataset[-val_size:]
    
    print(f"Train size: {len(train_data)}, Val size: {len(val_data)}")

    # 5. Training Loop
    global_step = 0
    adapter_path = os.path.join(output_dir, "latest_adapter")
    actor_model.save_pretrained(adapter_path)
    
    total_steps = len(train_data) // rollout_batch_size * num_train_epochs
    progress_bar = tqdm(total=total_steps, desc="Training Steps")

    for epoch in range(num_train_epochs):
        np.random.shuffle(train_data)
        
        for i in range(0, len(train_data), rollout_batch_size):
            batch_data = train_data[i : i + rollout_batch_size]
            if not batch_data: break
            
            # --- A. Rollout Phase (vLLM) ---
            prompts = [r1_prompt_template.replace("{question}", x["problem"]) for x in batch_data]
            ground_truths = [x["answer"] for x in batch_data]
            
            # Load latest LoRA adapter
            lora_req = LoRARequest("grpo_adapter", 1, adapter_path)
            
            # vLLM Generation (with LogProbs)
            outputs = vllm_model.generate(prompts, sampling_params, lora_request=lora_req, use_tqdm=False)
            
            # Prepare data containers
            input_ids_list = []
            attention_mask_list = []
            response_mask_list = []
            advantage_list = []
            old_log_probs_list = [] # 用于存储从 vLLM 提取的 logprobs
            
            group_rewards = [] 

            for idx, output in enumerate(outputs):
                gt = ground_truths[idx]
                
                # 获取 Prompt Token IDs (用于构建完整的 input_ids)
                prompt_ids = list(output.prompt_token_ids)
                prompt_len = len(prompt_ids)
                
                # 临时存储该 Prompt 下所有生成的 rewards 以计算 advantage
                current_group_rewards = []
                current_group_samples = [] # (gen_ids, full_text, vllm_logprobs)

                # 遍历该 Prompt 的 N 个生成结果
                for sample_out in output.outputs:
                    gen_text = sample_out.text
                    gen_ids = list(sample_out.token_ids)
                    
                    # 提取 vLLM 返回的 logprobs
                    # sample_out.logprobs 是一个 list[dict[int, Logprob]]
                    vllm_logprobs = []
                    for token_step_logprob_dict in sample_out.logprobs:
                        # vLLM 如果设置 logprobs=1，通常 dict 里只有一个我们采样的 token
                        # 但为了安全，我们用对应的 token_id 查表
                        # vLLM logprobs list 对应 gen_ids 的顺序
                        for t_id in token_step_logprob_dict:
                            # 获取这个 token 的 logprob 值
                            vllm_logprobs.append(token_step_logprob_dict[t_id].logprob)
                            break 
                    
                    # 计算 Reward
                    metrics = r1_zero_reward_fn(gen_text, gt)
                    reward = metrics.get("reward", 0.0)
                    current_group_rewards.append(reward)
                    
                    current_group_samples.append({
                        "gen_ids": gen_ids,
                        "vllm_logprobs": vllm_logprobs
                    })

                # Compute Advantages for this group
                r_tensor = torch.tensor(current_group_rewards)
                mean_r = r_tensor.mean()
                std_r = r_tensor.std() + 1e-8
                advantages = (r_tensor - mean_r) / std_r
                
                group_rewards.append(mean_r.item())

                # 构建 Tensor 数据
                for j, sample in enumerate(current_group_samples):
                    gen_ids = sample["gen_ids"]
                    vllm_lp = sample["vllm_logprobs"]
                    adv = advantages[j].item()
                    
                    # 1. 构建 Full Input IDs
                    full_ids = prompt_ids + gen_ids
                    
                    # 2. 构建 Response Mask (Mask 掉 prompt)
                    # 1 表示是 response (需要训练)，0 表示 prompt
                    mask = torch.ones(len(full_ids))
                    mask[:prompt_len] = 0.0
                    
                    # 3. 构建 Old Log Probs Tensor (Shifted)
                    # 形状应为 (L-1,)，对应 input_ids[1:] 的预测概率
                    # Prompt 部分的 old_log_probs 不参与 Loss 计算 (被 mask 了)，所以填 0 也没关系
                    # Response 部分必须填入 vLLM 的值
                    
                    # Full sequence: [P1, P2, ... Pn, G1, G2, ... Gm]
                    # Shifted Labels: [P2, ... Pn, G1, G2, ... Gm, Next?] -> 实际上我们只看 next token prediction
                    # LogProbs index:
                    #  - Position (prompt_len - 1) 对应预测 G1 的概率
                    #  - Position (prompt_len)     对应预测 G2 的概率
                    
                    full_old_lp = torch.zeros(len(full_ids) - 1)
                    
                    # 填入生成部分的 logprobs
                    # 生成部分从 full_old_lp 的 prompt_len - 1 位置开始
                    # (因为 input_ids[prompt_len-1] 是最后一个 prompt token，它的 label 是 G1)
                    start_idx = prompt_len - 1
                    end_idx = start_idx + len(vllm_lp)
                    
                    # 截断以防万一
                    valid_len = min(len(vllm_lp), len(full_old_lp) - start_idx)
                    full_old_lp[start_idx : start_idx + valid_len] = torch.tensor(vllm_lp[:valid_len])
                    
                    # Append to lists
                    input_ids_list.append(torch.tensor(full_ids, dtype=torch.long))
                    attention_mask_list.append(torch.ones(len(full_ids), dtype=torch.long))
                    response_mask_list.append(mask) # 原始长度 mask
                    old_log_probs_list.append(full_old_lp) # Shifted 长度
                    advantage_list.append(adv)

            # Pad Batch
            input_ids = pad_sequence_to_max(input_ids_list, tokenizer.pad_token_id).to(actor_model.device)
            attention_mask = pad_sequence_to_max(attention_mask_list, 0).to(actor_model.device)
            response_mask = pad_sequence_to_max(response_mask_list, 0).to(actor_model.device)
            old_log_probs = pad_sequence_to_max(old_log_probs_list, 0.0).to(actor_model.device) # [B, L-1]
            advantages = torch.tensor(advantage_list, dtype=torch.bfloat16).to(actor_model.device).unsqueeze(1)
            
            # Shift response mask to align with old_log_probs (L-1)
            response_mask_shifted = response_mask[:, 1:]

            
            # --- B. Inner Optimization Loop ---
            actor_model.train()
            # 显存优化：微批次大小设小一点
            micro_batch_size = train_batch_size
            dataset_size = input_ids.shape[0]
            indices = torch.arange(dataset_size)
            
            step_metrics = {}

            for update_i in range(inner_updates):
                indices = indices[torch.randperm(dataset_size)]
                
                for start_idx in range(0, dataset_size, micro_batch_size):
                    mb_idx = indices[start_idx : start_idx + micro_batch_size]
                    
                    mb_input_ids = input_ids[mb_idx]
                    mb_att_mask = attention_mask[mb_idx]
                    mb_resp_mask = response_mask_shifted[mb_idx]
                    mb_adv = advantages[mb_idx]
                    mb_old_lp = old_log_probs[mb_idx] # 直接使用
                    
                    # Forward (New Policy)
                    # Gradient Checkpointing 在这里生效，减少中间激活值显存
                    outputs = actor_model(mb_input_ids, attention_mask=mb_att_mask)
                    logits = outputs.logits[:, :-1, :]
                    input_ids_shifted_mb = mb_input_ids[:, 1:]
                    
                    new_log_probs = torch.log_softmax(logits, dim=-1)
                    policy_log_probs = torch.gather(new_log_probs, -1, input_ids_shifted_mb.unsqueeze(-1)).squeeze(-1)
                    
                    # Entropy
                    probs = torch.exp(new_log_probs)
                    entropy = -(probs * new_log_probs).sum(dim=-1).mean()

                    # Compute GRPO Loss & Backward
                    loss, meta = run_grpo_microbatch_train_step(
                        policy_log_probs=policy_log_probs,
                        response_mask=mb_resp_mask,
                        gradient_accumulation_steps=gradient_accumulation_steps,
                        loss_type="grpo_clip",
                        advantages=mb_adv,
                        old_log_probs=mb_old_lp,
                        cliprange=clip_range
                    )
                    
                    step_metrics["loss"] = step_metrics.get("loss", 0) + loss.item() * gradient_accumulation_steps
                    step_metrics["entropy"] = step_metrics.get("entropy", 0) + entropy.item()
                    
                    # Clip info
                    with torch.no_grad():
                        ratio = torch.exp(policy_log_probs - mb_old_lp)
                        clipped = (ratio < 1 - clip_range) | (ratio > 1 + clip_range)
                        clip_frac = run_masked_mean(clipped.float(), mb_resp_mask).item()
                        step_metrics["clip_frac"] = step_metrics.get("clip_frac", 0) + clip_frac

                # Optimizer Step
                if (start_idx // micro_batch_size + 1) % gradient_accumulation_steps == 0 or (start_idx + micro_batch_size >= dataset_size):
                    torch.nn.utils.clip_grad_norm_(actor_model.parameters(), grad_clip)
                    optimizer.step()
                    optimizer.zero_grad()
            
            # End of Inner Loop
            
            # Logging & Saving
            global_step += 1
            progress_bar.update(1)
            
            avg_reward = np.mean(group_rewards)
            wandb.log({
                "step": global_step,
                "train/reward_mean": avg_reward,
                "train/loss": step_metrics.get("loss", 0) / inner_updates / (dataset_size/micro_batch_size),
                "train/clip_frac": step_metrics.get("clip_frac", 0) / inner_updates / (dataset_size/micro_batch_size),
                "train/entropy": step_metrics.get("entropy", 0) / inner_updates / (dataset_size/micro_batch_size),
            })
            
            actor_model.save_pretrained(adapter_path)
            
            # Periodic Validation
            if global_step % val_interval_steps == 0:
                print(f"\nRunning Validation at step {global_step}...")
                
                # 定义专用的验证 SamplingParams
                val_sampling_params = SamplingParams(
                    n=1,              # 只需要生成 1 个结果
                    temperature=0.0,  # 贪婪采样，测试模型最确定的能力
                    max_tokens=max_seq_len,
                    stop=["</answer>"],
                    include_stop_str_in_output=True
                )
                
                val_prompts = [r1_prompt_template.replace("{question}", x["problem"]) for x in val_data]
                val_gts = [x["answer"] for x in val_data]
                
                # 动态 LoRA ID
                # 使用 global_step 作为 ID 的一部分，强制 vLLM 重新加载最新的权重文件，而不是读缓存
                # lora_int_id 必须是 int，这里加个 offset 防止和训练用的冲突
                val_lora_req = LoRARequest(
                    f"val_adapter_{global_step}", 
                    global_step + 10000, 
                    adapter_path
                )
                
                # 显式清理显存（可选，防止碎片化）
                import gc
                torch.cuda.empty_cache()
                gc.collect()

                # Generate
                val_outputs = vllm_model.generate(
                    val_prompts, 
                    val_sampling_params, 
                    lora_request=val_lora_req, 
                    use_tqdm=True
                )
                
                val_rewards = []
                for idx, out in enumerate(val_outputs):
                    # 因为 n=1，所以取 outputs[0] 即可
                    gen_text = out.outputs[0].text
                    gt = val_gts[idx]
                    
                    # 拼接 <think> 是因为 prompt 里没有包含它，但 reward_fn 需要
                    metrics = r1_zero_reward_fn("<think>" + gen_text, gt)
                    val_rewards.append(metrics.get("accuracy", 0.0)) # 假设 r1_zero 返回 accuracy
                
                val_acc = np.mean(val_rewards)
                wandb.log({"val/accuracy": val_acc}, step=global_step)
                print(f"Validation Accuracy: {val_acc:.4f}")
                
                # Print a few samples
                print("--- Sample Generation ---")
                print(f"Prompt: {val_prompts[0]}")
                print(f"Generated: {val_outputs[0].outputs[0].text}")
                print("-------------------------")

    print("Training Complete.")
    actor_model.save_pretrained(os.path.join(output_dir, "final_adapter"))

if __name__ == "__main__":
    app()