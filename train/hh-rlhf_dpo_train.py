import os
import torch
import typer
import json
import wandb
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm
from datasets import load_dataset

# HuggingFace imports
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed, PreTrainedTokenizerBase
from peft import LoraConfig, get_peft_model, TaskType
from torch import Tensor

app = typer.Typer()

# ==========================================
#  Helper Functions
# ==========================================

def run_get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False
) -> Dict[str, torch.Tensor]:
    """
    计算给定 input_ids 和 labels 的 log probabilities。
    labels 中 -100 (或 mask 掉的部分) 不参与计算，但在 DPO 中通常由外部 mask 控制。
    这里假设 labels 是完整的 sequence，但非 response 部分我们通过后续 mask 处理，
    或者输入进来的 labels 已经在 prompt 部分设为 -100。
    """
    # Forward pass
    outputs = model(input_ids)
    logits = outputs.logits # (B, Seq_Len, Vocab)

    # Log probs: log_softmax over vocab dimension
    # Shift logits and labels: predict next token
    # Logits: [..., :-1, :] -> 预测第 2 到第 N 个 token
    # Labels: [..., 1:]     -> 第 2 到第 N 个 token 的真实 ID
    
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    
    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    
    # Gather log probs of the ground truth tokens
    # shape: (B, Seq_Len-1)
    token_log_probs = torch.gather(log_probs, -1, shift_labels.unsqueeze(-1)).squeeze(-1)
    
    return {"log_probs": token_log_probs}

def dpo_tokenize_prompt_and_output(
    prompt_strs: str,
    response_strs: str,
    tokenizer: PreTrainedTokenizerBase,
) -> Dict[str, Tensor]:
    
    # prompt 模板 加载
    prompt_tamplate_path = "cs336_alignment/prompts/alpaca_sft.prompt"
    with open(prompt_tamplate_path, "r", encoding="utf-8") as pf:
        prompt_template = pf.read()
    full_text = prompt_template.replace("{instruction}", prompt_strs).replace("{response}", response_strs)
    
    # Tokenize full text
    tokenized = tokenizer(
        full_text,
        return_tensors=None,
        add_special_tokens=True,
    )
    
    all_tokens = []
    all_tokens.extend(tokenized["input_ids"])
    # 确保添加 EOS
    if all_tokens[-1] != tokenizer.eos_token_id:
        all_tokens.append(tokenizer.eos_token_id)

    input_ids = torch.tensor(all_tokens, dtype=torch.long).unsqueeze(0) # (1, L)
    # Labels 和 input_ids 一样，移位操作在 get_log_probs 里做
    labels = torch.tensor(all_tokens, dtype=torch.long).unsqueeze(0)    # (1, L)

    # 计算 Response Mask
    # 我们只关心 Response 部分的 log_prob
    prompt_only_text = prompt_template.replace("{instruction}", prompt_strs).replace("{response}", "")
    prompt_tokenized = tokenizer(prompt_only_text, add_special_tokens=True)["input_ids"]
    
    # 注意：这里的长度计算可能需要根据 tokenizer 的行为微调（比如是否自动加bos）
    # 简单起见，我们计算 prompt 长度，然后 mask 掉前面的部分
    response_start_idx = len(prompt_tokenized)
    
    # Response Mask 长度应该等于 input_ids 长度减 1 (因为是 next token prediction)
    # 或者我们在 compute loss 时再截断。为了匹配你的 helper function 签名：
    response_mask = torch.zeros((1, input_ids.shape[1] - 1)) # Shifted mask
    
    # 修正索引：因为 shift 之后，第 i 个位置对应的是 input_ids[i+1] 的预测
    # 如果 response 从 index k 开始 (input_ids[k] 是第一个 response token)
    # 那么我们需要预测 input_ids[k]，这是由 logits[k-1] 负责的
    start_mask_idx = max(0, response_start_idx - 1)
    response_mask[0, start_mask_idx:] = 1

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }

def run_compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
    device: str
) -> torch.Tensor:
    
    # 1. Process Chosen
    win_tokenized = dpo_tokenize_prompt_and_output(prompt, response_chosen, tokenizer)
    win_input_ids = win_tokenized["input_ids"].to(device)
    win_labels = win_tokenized["labels"].to(device)
    win_mask = win_tokenized["response_mask"].to(device)

    # Actor LogProbs
    win_act_data = run_get_response_log_probs(lm, win_input_ids, win_labels)
    # Apply Mask (只保留 Response 部分的 log sum)
    # log_probs shape: (1, L-1), mask shape: (1, L-1)
    # 需要截断 mask 以防长度不匹配 (因为 tokenize 逻辑差异)
    seq_len = win_act_data["log_probs"].shape[1]
    win_act_lp_sum = (win_act_data["log_probs"] * win_mask[:, :seq_len]).sum(dim=-1)

    # Reference LogProbs (No Grad)
    with torch.no_grad():
        win_ref_data = run_get_response_log_probs(lm_ref, win_input_ids, win_labels)
        win_ref_lp_sum = (win_ref_data["log_probs"] * win_mask[:, :seq_len]).sum(dim=-1)

    # 2. Process Rejected
    lose_tokenized = dpo_tokenize_prompt_and_output(prompt, response_rejected, tokenizer)
    lose_input_ids = lose_tokenized["input_ids"].to(device)
    lose_labels = lose_tokenized["labels"].to(device)
    lose_mask = lose_tokenized["response_mask"].to(device)

    # Actor LogProbs
    lose_act_data = run_get_response_log_probs(lm, lose_input_ids, lose_labels)
    seq_len_lose = lose_act_data["log_probs"].shape[1]
    lose_act_lp_sum = (lose_act_data["log_probs"] * lose_mask[:, :seq_len_lose]).sum(dim=-1)

    # Reference LogProbs (No Grad)
    with torch.no_grad():
        lose_ref_data = run_get_response_log_probs(lm_ref, lose_input_ids, lose_labels)
        lose_ref_lp_sum = (lose_ref_data["log_probs"] * lose_mask[:, :seq_len_lose]).sum(dim=-1)

    # 3. Compute DPO Loss
    # pi_logratios = policy_chosen_logps - policy_rejected_logps
    pi_logratios = win_act_lp_sum - lose_act_lp_sum
    
    # ref_logratios = ref_chosen_logps - ref_rejected_logps
    ref_logratios = win_ref_lp_sum - lose_ref_lp_sum

    logits = pi_logratios - ref_logratios
    
    # DPO Loss = -log(sigmoid(beta * logits))
    losses = -torch.nn.functional.logsigmoid(beta * logits)
    
    # Calculate rewards for logging
    chosen_rewards = beta * (win_act_lp_sum - win_ref_lp_sum).detach()
    rejected_rewards = beta * (lose_act_lp_sum - lose_ref_lp_sum).detach()

    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()


# ==========================================
#  Main Training Logic
# ==========================================

@app.command()
def dpo_train_loop(
    base_model_path: str = "/home/chaser/model/Qwen2.5-Math-1.5B", # 本地路径
    output_dir: str = "./models/dpo_hh-rlhf_output",
    learning_rate: float = 1e-5, # DPO 学习率通常比 SFT 小
    beta: float = 0.1,           # DPO 超参
    num_train_epochs: int = 1,
    gradient_accumulation_steps: int = 4, # 模拟更大的 Batch Size
    max_samples: int = 100,      # 使用 100 条数据
    wandb_project: str = "dpo-math-1.5b",
    seed: int = 42
):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    wandb.init(project=wandb_project, config={
        "lr": learning_rate,
        "beta": beta,
        "model": base_model_path,
        "data_samples": max_samples
    })

    # 1. Load Tokenizer
    print(f"Loading tokenizer: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load Reference Model (Frozen)
    # 1.5B 模型 BF16 约 3GB 显存，直接加载没问题
    print("Loading Reference Model...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True
    )
    ref_model.eval()
    ref_model.requires_grad_(False) # 彻底冻结

    # 3. Load Policy Model (Trainable Actor)
    print("Loading Policy Model...")
    policy_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True
    )
    policy_model.gradient_checkpointing_enable() # 开启显存优化

    # Configure LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    policy_model = get_peft_model(policy_model, peft_config)
    policy_model.print_trainable_parameters()
    
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=learning_rate)

    # 4. Load & Process Dataset (Anthropic/hh-rlhf)
    print(f"Loading Anthropic/hh-rlhf dataset (taking first {max_samples})...")
    dataset = load_dataset("data/hh-rlhf", split="test").select(range(max_samples))

    def parse_hh_rlhf(example):
        # hh-rlhf 格式是 "\n\nHuman: ... \n\nAssistant: ..."
        # 我们需要分割最后一次 Assistant 的回复
        chosen = example["chosen"]
        rejected = example["rejected"]
        
        # 找到最后一个 "\n\nAssistant:"
        split_token = "\n\nAssistant:"
        
        # 简单的分割逻辑，假设最后一段是 response
        try:
            prompt_end_idx = chosen.rindex(split_token)
            prompt = chosen[:prompt_end_idx + len(split_token)]
            response_chosen = chosen[prompt_end_idx + len(split_token):].strip()
            
            # Rejected 通常共享相同的 prompt，但为了保险起见单独解析
            rej_prompt_end_idx = rejected.rindex(split_token)
            response_rejected = rejected[rej_prompt_end_idx + len(split_token):].strip()
            
            # 可以在这里移除 prompt 前面的 "\n\nHuman:" 如果你想让 prompt 更干净
            # prompt = prompt.replace("\n\nHuman:", "").replace("\n\nAssistant:", "")
            
            return {
                "prompt": prompt, 
                "response_chosen": response_chosen, 
                "response_rejected": response_rejected
            }
        except ValueError:
            return None # 格式不匹配则跳过

    processed_data = []
    for ex in dataset:
        parsed = parse_hh_rlhf(ex)
        if parsed:
            processed_data.append(parsed)
            
    print(f"Valid samples after parsing: {len(processed_data)}")

    # 5. Training Loop
    policy_model.train()
    total_steps = len(processed_data) * num_train_epochs // gradient_accumulation_steps
    progress_bar = tqdm(total=total_steps, desc="DPO Training")
    
    global_step = 0
    accum_loss = 0
    optimizer.zero_grad()

    for epoch in range(num_train_epochs):
        np.random.shuffle(processed_data)
        
        for i, item in enumerate(processed_data):
            
            # 使用你要求的 helper function 计算 loss
            # 注意：这个函数内部会做 tokenize，所以效率不如预处理好 input_ids 高
            # 但为了符合你的代码结构要求，我们直接调用
            loss, reward_chosen, reward_rejected = run_compute_per_instance_dpo_loss(
                lm=policy_model,
                lm_ref=ref_model,
                tokenizer=tokenizer,
                beta=beta,
                prompt=item["prompt"],
                response_chosen=item["response_chosen"],
                response_rejected=item["response_rejected"],
                device=device
            )
            
            # Scale loss for gradient accumulation
            loss = loss / gradient_accumulation_steps
            loss.backward()
            accum_loss += loss.item()

            if (i + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                
                global_step += 1
                
                # Logging
                acc = (reward_chosen > reward_rejected).float().item() # Batch size 1 accuracy
                wandb.log({
                    "step": global_step,
                    "train/loss": accum_loss,
                    "train/reward_chosen": reward_chosen.item(),
                    "train/reward_rejected": reward_rejected.item(),
                    "train/accuracy": acc,
                    "train/reward_margin": (reward_chosen - reward_rejected).item()
                })
                
                accum_loss = 0
                progress_bar.update(1)

    print("Training Complete.")
    policy_model.save_pretrained(os.path.join(output_dir, "final_dpo_adapter"))
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    app()