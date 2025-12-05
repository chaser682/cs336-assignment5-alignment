import re
import json
import os
from typing import Any, List, Dict
from tqdm import tqdm
from vllm import LLM, SamplingParams
from datasets import load_dataset
from tests.adapters import *

# ==========================================
# 工具函数：解析与格式化
# ==========================================
def extract_gold_answer_gsm8k(answer_text: str) -> str | None:
    """
    从 GSM8K 数据集的标准答案字段中提取数值部分。
    GSM8K 的 answer 字段通常包含推理过程，并在最后以 '#### ' 分隔数值。
    例如: "Janet has 3 apples... #### 3" -> 返回 "3"
    """
    if "####" in answer_text:
        return answer_text.split("####")[1].strip().replace(",", "")
    return None

def is_equiv(pred: str, gold: str) -> bool:
    """
    比较预测值和真值是否数值相等。
    处理 '3' == '3.0' 这种情况。
    """
    if pred is None or gold is None:
        return False
    try:
        return float(pred) == float(gold)
    except ValueError:
        return False

def format_gsm8k_zero_shot(example: Dict[str, Any]) -> str:
    """
    将 GSM8K 样本格式化为 Prompt。
    Qwen2.5-Math 等模型通常经过指令微调，这里使用简洁的格式。
    """
    prompt = (
        f"Question: {example['question']}\n"
        "Answer:"
    )

    # 如果有自定义的 Prompt 模板文件，可以加载并替换
    prompt_template_path = "cs336_alignment/prompts/question_only.prompt"
    with open(prompt_template_path, "r", encoding="utf-8") as f:
            prompt_template = f.read()
    prompt = prompt_template.replace("{question}", prompt)

    return prompt

# ==========================================
# 核心评估循环
# ==========================================
def evaluate_gsm8k_vllm(
    vllm_model: LLM,
    dataset: Any,
    eval_sampling_params: SamplingParams,
    output_path: str = "gsm8k_evaluation_results.jsonl"
) -> None:
    """
    执行 GSM8K 评估流程
    """
    prompts = []
    metadata = []
    
    print(f"Preparing prompts for {len(dataset)} examples...")
    for item in dataset:
        prompt = format_gsm8k_zero_shot(item)
        prompts.append(prompt)
        metadata.append(item)

    print(f"Starting generation...")
    # 批量生成
    request_outputs = vllm_model.generate(prompts, eval_sampling_params)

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
    print("GSM8K Evaluation Summary:")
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
    # 配置路径
    model_path = "/home/chaser/model/Qwen2.5-Math-1.5B" 
    output_file = "qwen2.5_math_gsm8k_results.jsonl"
    
    # 采样参数设置
    # 注意：数学题通常需要 CoT 推理，生成的长度比 MMLU 长得多
    sampling_params = SamplingParams(
        temperature=0.0,      # 贪婪解码，保证确定性
        top_p=1.0,
        max_tokens=2048,      # 增加 max_tokens 以容纳推理步骤
        stop=["Question:", "Question", "User:"] # 防止模型生成完答案后开始续写下一题
    )
    
    # 加载模型
    print(f"Loading model from {model_path}...")
    llm = LLM(model=model_path, trust_remote_code=True)

    print("Loading GSM8K dataset...")
    try:
        # GSM8K 通常在 'test' split 上评估
        # config "main" 是最常用的配置
        dataset = load_dataset("gsm8k", "main", split="test")
        print(f"Total examples loaded: {len(dataset)}")

        # 执行评估
        evaluate_gsm8k_vllm(
            vllm_model=llm,
            dataset=dataset,
            eval_sampling_params=sampling_params,
            output_path=output_file
        )
        
    except Exception as e:
        print(f"Error loading datasets: {e}")
        print("Tip: If internet is restricted, download the dataset locally or set HF_ENDPOINT.")
    
    '''
    ==============================
    GSM8K Evaluation Summary:
    Total Samples: 1319
    Accuracy: 41.70%
    ==============================
    '''