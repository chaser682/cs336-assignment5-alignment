import re
import json
import os
import torch
from typing import Any, List, Dict, Optional
from tqdm import tqdm
from datasets import load_dataset, concatenate_datasets

# vLLM imports
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from tests.adapters import *

# ==========================================
# Prompt 格式化函数
# ==========================================
def format_mmlu_zero_shot(example: Dict[str, Any]) -> str:
    """
    标准 MMLU Zero-shot Prompt
    """
    options = example['choices']
    prompt = (
        f"Subject: {example['subject']}\n"
        f"Question: {example['question']}\n"
        f"A. {options[0]}\n"
        f"B. {options[1]}\n"
        f"C. {options[2]}\n"
        f"D. {options[3]}\n"
        "Answer:"
    )
    return prompt

# ==========================================
# 核心评估循环
# ==========================================
def evaluate_mmlu_with_lora(
    vllm_model: LLM,
    lora_request: Optional[LoRARequest],
    dataset: Any,
    eval_sampling_params: SamplingParams,
    output_path: str = "mmlu_dpo_results.jsonl"
) -> None:
    
    # 准备 Prompts
    prompts = []
    metadata = []
    
    print(f"Preparing prompts for {len(dataset)} examples...")
    for item in dataset:
        prompt = format_mmlu_zero_shot(item)
        prompts.append(prompt)
        metadata.append(item)

    print(f"Starting generation (LoRA Enabled: {lora_request is not None})...")
    
    # 批量生成 (传入 lora_request)
    request_outputs = vllm_model.generate(
        prompts, 
        eval_sampling_params, 
        lora_request=lora_request
    )

    results = []
    correct_count = 0
    total_count = 0
    idx_to_letter = ["A", "B", "C", "D"]

    for i, output in tqdm(enumerate(request_outputs), total=len(prompts), desc="Evaluating"):
        generated_text = output.outputs[0].text
        
        original_item = metadata[i]
        label_idx = original_item['answer']
        ground_truth = idx_to_letter[label_idx]
        
        # 解析
        prediction = run_parse_mmlu_response(original_item, generated_text)
        
        is_correct = (prediction == ground_truth)
        if is_correct:
            correct_count += 1
        total_count += 1

        result_item = {
            "subject": original_item['subject'],
            "question": original_item['question'],
            "prompt": prompts[i],
            "generated_text": generated_text,
            "prediction": prediction,
            "ground_truth": ground_truth,
            "is_correct": is_correct
        }
        results.append(result_item)

    accuracy = correct_count / total_count if total_count > 0 else 0.0
    
    print("\n" + "="*30)
    print("MMLU (DPO) Evaluation Summary:")
    print(f"Total Samples: {total_count}")
    print(f"Accuracy: {accuracy:.2%}")
    print("="*30 + "\n")

    with open(output_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Results saved to {output_path}")

# ==========================================
# 主程序
# ==========================================
if __name__ == "__main__":
    # 1. 路径设置
    base_model_path = "/home/chaser/model/Qwen2.5-Math-1.5B"
    
    # 这里指向你上一轮 DPO 训练保存的最终 Adapter 路径
    # 注意：vLLM 需要的是包含 adapter_model.bin 和 adapter_config.json 的目录
    lora_adapter_path = "./models/dpo_hh-rlhf_output/final_dpo_adapter"
    
    output_file = "qwen2.5_math_dpo_mmlu_results.jsonl"
    
    # 2. 采样参数
    # 对于 Zero-shot 选择题，max_tokens 不需要很长，Top-P 设为 1 且 Temp 0 保证确定性
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024, # 生成长度不需要太长
        stop=["\n"]    # 生成完一行就停止，防止模型废话
    )
    
    # 3. 初始化 vLLM (开启 LoRA)
    print(f"Loading base model: {base_model_path}")
    print(f"With LoRA adapter: {lora_adapter_path}")
    
    # 1.5B 模型很小，我们可以给 gpu_memory_utilization 设高一点 (0.7-0.8)
    # enable_lora=True 是必须的
    # max_lora_rank 需要 >= 你训练时的 rank (之前脚本设的是 16)
    llm = LLM(
        model=base_model_path,
        trust_remote_code=True,
        enable_lora=True,
        max_lora_rank=16, 
        gpu_memory_utilization=0.8,
        dtype="bfloat16"
    )

    # 4. 创建 LoRA Request 对象
    # lora_id 只要是唯一的整数即可，lora_path 必须是绝对路径或相对路径
    lora_req = LoRARequest("dpo_adapter", 1, lora_adapter_path)

    # 5. 加载数据 (Math Subsets)
    math_subsets = [
        "abstract_algebra",
        "college_mathematics",
        "elementary_mathematics",
        "high_school_mathematics",
        "high_school_statistics",
    ]

    print("Loading MMLU datasets...")
    dataset_list = []
    try:
        for sub in math_subsets:
            print(f"Loading subset: {sub}")
            ds = load_dataset("cais/mmlu", sub, split="test")
            ds = ds.map(lambda x: {"subject": sub})
            dataset_list.append(ds)
            
        full_dataset = concatenate_datasets(dataset_list)
        print(f"Total examples loaded: {len(full_dataset)}")

        # 6. 执行评估
        evaluate_mmlu_with_lora(
            vllm_model=llm,
            lora_request=lora_req, # 传入 Adapter
            dataset=full_dataset,
            eval_sampling_params=sampling_params,
            output_path=output_file
        )
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    '''
    ==============================
    MMLU (DPO) Evaluation Summary:
    Total Samples: 1064
    Accuracy: 48.31%
    ==============================
    '''