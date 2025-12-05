import re
import json
import os
from typing import Any, List, Dict
from tqdm import tqdm
from vllm import LLM, SamplingParams
from datasets import load_dataset, concatenate_datasets
from tests.adapters import *


# ==========================================
# Prompt 格式化函数
# ==========================================
def format_mmlu_zero_shot(example: Dict[str, Any]) -> str:
    """
    将 MMLU 样本格式化为 Zero-shot Prompt。
    格式如下：
    Subject: {subject}
    Question: {question}
    A. {option_0}
    B. {option_1}
    C. {option_2}
    D. {option_3}
    Answer:
    """
    # HuggingFace datasets 中 MMLU 的 options key 通常是 'choices'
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

    # 如果有自定义的 Prompt 模板文件，可以加载并替换 
    # 添加了复杂prompt，准确率从49.25%下降到36.18%
    # prompt_template_path = "cs336_alignment/prompts/zero_shot_system_prompt.prompt"
    # with open(prompt_template_path, "r", encoding="utf-8") as f:
    #         prompt_template = f.read()
    # prompt = prompt_template.replace("{instruction}", prompt)

    return prompt

# ==========================================
# 核心评估循环
# ==========================================
def evaluate_mmlu_vllm(
    vllm_model: LLM,
    dataset: Any,
    eval_sampling_params: SamplingParams,
    output_path: str = "mmlu_evaluation_results.jsonl"
) -> None:
    """
    执行 MMLU 评估流程：生成 -> 解析 -> 评分 -> 序列化
    """
    # 准备 Prompt 列表
    prompts = []
    metadata = []
    
    print(f"Preparing prompts for {len(dataset)} examples...")
    for item in dataset:
        prompt = format_mmlu_zero_shot(item)
        prompts.append(prompt)
        metadata.append(item)

    print(f"Starting generation...")
    # 批量生成
    request_outputs = vllm_model.generate(prompts, eval_sampling_params)

    results = []
    correct_count = 0
    total_count = 0
    
    # 映射数字标签 (0, 1, 2, 3) 到 字母 (A, B, C, D)
    idx_to_letter = ["A", "B", "C", "D"]

    for i, output in tqdm(enumerate(request_outputs), total=len(prompts), desc="Evaluating"):
        generated_text = output.outputs[0].text
        
        # 获取标准答案 (dataset中answer通常是 0-3 的整数)
        original_item = metadata[i]
        label_idx = original_item['answer']
        ground_truth = idx_to_letter[label_idx]
        
        # 构建传给解析器的 example 字典
        # 注意：run_parse_mmlu_response 需要 "options" key，但 HF dataset 是 "choices"
        # 即使解析器内部没用到 options，为了保持接口兼容性，我们构造一个适配字典
        parser_input_example = {
            "subject": original_item['subject'],
            "question": original_item['question'],
            "options": original_item['choices'],
            "answer": ground_truth
        }

        # 解析模型输出
        prediction = run_parse_mmlu_response(parser_input_example, generated_text)
        
        # 计算分数
        is_correct = (prediction == ground_truth)
        if is_correct:
            correct_count += 1
        total_count += 1

        # 构建结果对象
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

    # 计算最终指标
    accuracy = correct_count / total_count if total_count > 0 else 0.0
    
    print("\n" + "="*30)
    print("MMLU Evaluation Summary:")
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
    # 配置
    model_path = "/home/chaser/model/Qwen2.5-Math-1.5B"  # 请根据实际路径修改
    output_file = "qwen2.5_math_mmlu_results.jsonl"
    
    # 采样参数：Temperature=0 保证结果可复现
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024, # MMLU Zero-shot 通常只需要输出选项字母，不需要太长
    )
    
    # 加载模型
    print(f"Loading model from {model_path}...")
    llm = LLM(model=model_path, trust_remote_code=True)

    # 定义要评估的数学相关子任务 (STEM - Math)
    # 如果想跑全量 MMLU，可以将 subsets 设置为 None 或遍历所有 config
    math_subsets = [
        "abstract_algebra",
        "college_mathematics",
        "elementary_mathematics",
        "high_school_mathematics",
        "high_school_statistics",
        # 你可以根据需要添加物理、计算机等相关科目
        # "college_physics",
        # "college_computer_science"
    ]

    print("Loading MMLU datasets...")
    dataset_list = []
    
    # 这里的 path="cais/mmlu" 是 HuggingFace 上的标准 MMLU 路径
    # 如果无法联网，请替换为本地 parquet/arrow 文件的路径
    try:
        for sub in math_subsets:
            print(f"Loading subset: {sub}")
            # MMLU 通常在 'test' split 上评估
            ds = load_dataset("cais/mmlu", sub, split="test")
            
            # 手动添加 subject 列，因为某些版本的 loader 可能不包含 subject 字段
            ds = ds.map(lambda x: {"subject": sub})
            dataset_list.append(ds)
            
        # 合并所有子任务
        full_dataset = concatenate_datasets(dataset_list)
        print(f"Total examples loaded: {len(full_dataset)}")

        # 执行评估
        evaluate_mmlu_vllm(
            vllm_model=llm,
            dataset=full_dataset,
            eval_sampling_params=sampling_params,
            output_path=output_file
        )
        
    except Exception as e:
        print(f"Error loading datasets: {e}")
        print("Tip: If internet is restricted, download the dataset locally or set HF_ENDPOINT.")

    '''
    ==============================
    MMLU Evaluation Summary:
    Total Samples: 1064
    Accuracy: 49.25%
    ==============================
    '''