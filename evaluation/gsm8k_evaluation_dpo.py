import re
import json
import os
from typing import Any, List, Dict, Optional, Union
from tqdm import tqdm
from datasets import load_dataset

# vLLM imports
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from tests.adapters import *

# ==========================================
# 工具函数：解析与格式化
# ==========================================

def extract_gold_answer_gsm8k(answer_text: str) -> Optional[str]:
    """
    从 GSM8K 数据集的标准答案字段中提取数值部分。
    GSM8K 的 answer 字段通常包含推理过程，并在最后以 '#### ' 分隔数值。
    例如: "Janet has 3 apples... #### 3" -> 返回 "3"
    """
    if "####" in answer_text:
        return answer_text.split("####")[1].strip().replace(",", "")
    return None

def run_parse_gsm8k_response(generated_text: str) -> Optional[str]:
    """
    从模型生成的文本中提取最后的数值答案。
    策略：
    1. 查找 "The answer is X" 模式。
    2. 如果没有，查找文本中最后一个出现的数值。
    """
    # 预处理：移除逗号 (1,000 -> 1000)
    text = generated_text.replace(",", "")
    
    # 模式 1: "The answer is [number]"
    # 匹配整数或小数
    pattern_explicit = r"The answer is\s+(-?\d+\.?\d*)"
    match = re.search(pattern_explicit, text, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # 模式 2: boxed 格式 (LaTeX) \boxed{number}
    pattern_boxed = r"\\boxed\{(-?\d+\.?\d*)\}"
    match = re.search(pattern_boxed, text)
    if match:
        return match.group(1)

    # 模式 3: 提取最后一个数字
    # 这是一种兜底策略，寻找文本末尾的数字
    pattern_number = r"(-?\d+\.?\d*)"
    numbers = re.findall(pattern_number, text)
    if numbers:
        return numbers[-1]
        
    return None

def is_equiv(pred: Optional[str], gold: Optional[str]) -> bool:
    """
    比较预测值和真值是否数值相等。
    处理 '3' == '3.0' 这种情况。
    """
    if pred is None or gold is None:
        return False
    try:
        # 移除可能的末尾句号
        if pred.endswith("."): pred = pred[:-1]
        if gold.endswith("."): gold = gold[:-1]
        return float(pred) == float(gold)
    except ValueError:
        return False

def format_gsm8k_zero_shot(example: Dict[str, Any]) -> str:
    """
    将 GSM8K 样本格式化为 Prompt。
    为了触发 CoT，我们通常使用 "Question: ... \nAnswer:" 的格式。
    """
    prompt = (
        f"Question: {example['question']}\n"
        "Answer:"
    )
    return prompt

# ==========================================
# 核心评估循环
# ==========================================
def evaluate_gsm8k_with_lora(
    vllm_model: LLM,
    lora_request: Optional[LoRARequest],
    dataset: Any,
    eval_sampling_params: SamplingParams,
    output_path: str = "gsm8k_dpo_results.jsonl"
) -> None:
    
    prompts = []
    metadata = []
    
    print(f"Preparing prompts for {len(dataset)} examples...")
    for item in dataset:
        prompt = format_gsm8k_zero_shot(item)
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

    for i, output in tqdm(enumerate(request_outputs), total=len(prompts), desc="Evaluating"):
        generated_text = output.outputs[0].text
        
        # 1. 获取原始数据
        original_item = metadata[i]
        
        # 2. 提取 Ground Truth (数值部分)
        gold_answer_str = extract_gold_answer_gsm8k(original_item['answer'])
        
        # 3. 解析模型预测 (数值部分)
        prediction_str = run_parse_gsm8k_response(generated_text)
        
        # 4. 判分
        is_correct = is_equiv(prediction_str, gold_answer_str)
        
        if is_correct:
            correct_count += 1
        total_count += 1

        # 5. 构建结果对象
        result_item = {
            "question": original_item['question'],
            "original_answer": original_item['answer'], # 包含 CoT 的完整答案
            "gold_value": gold_answer_str,              # 提取出的数值真值
            "prompt": prompts[i],
            "generated_text": generated_text,
            "prediction": prediction_str,               # 提取出的数值预测
            "is_correct": is_correct
        }
        results.append(result_item)

    # 计算准确率
    accuracy = correct_count / total_count if total_count > 0 else 0.0
    
    print("\n" + "="*30)
    print("GSM8K (DPO) Evaluation Summary:")
    print(f"Total Samples: {total_count}")
    print(f"Accuracy: {accuracy:.2%}")
    print("="*30 + "\n")

    # 序列化到磁盘
    print(f"Saving results to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("Done.")

# ==========================================
# 主程序
# ==========================================
if __name__ == "__main__":
    # 1. 路径设置 (保持不变)
    base_model_path = "/home/chaser/model/Qwen2.5-Math-1.5B"
    
    # DPO Adapter 路径
    lora_adapter_path = "./models/dpo_hh-rlhf_output/final_dpo_adapter"
    
    output_file = "qwen2.5_math_dpo_gsm8k_results.jsonl"
    
    # 2. 采样参数设置
    # GSM8K 需要 Chain-of-Thought，生成的长度比 MMLU 长得多
    # 我们允许生成最多 2048 tokens
    sampling_params = SamplingParams(
        temperature=0.0,      # 贪婪解码，保证确定性
        top_p=1.0,
        max_tokens=2048,      # 足够容纳推理步骤
        stop=["Question:", "Question", "User:", "<|endoftext|>"] # 防止模型生成完答案后开始续写
    )
    
    # 3. 初始化 vLLM (开启 LoRA)
    print(f"Loading base model: {base_model_path}")
    print(f"With LoRA adapter: {lora_adapter_path}")
    
    # 1.5B 模型很小，我们可以给 gpu_memory_utilization 设高一点 (0.7-0.8)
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

    # 5. 加载 GSM8K 数据集
    print("Loading GSM8K dataset...")
    try:
        # GSM8K 通常在 'test' split 上评估
        dataset = load_dataset("gsm8k", "main", split="test")
        print(f"Total examples loaded: {len(dataset)}")

        # 6. 执行评估
        evaluate_gsm8k_with_lora(
            vllm_model=llm,
            lora_request=lora_req, # 传入 Adapter
            dataset=dataset,
            eval_sampling_params=sampling_params,
            output_path=output_file
        )
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    '''
    ==============================
    GSM8K (DPO) Evaluation Summary:
    Total Samples: 1319
    Accuracy: 41.62%
    ==============================
    '''