import json
import os
from typing import Callable, List, Dict, Any
from tqdm import tqdm
from vllm import LLM, SamplingParams
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def evaluate_vllm(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: List[str],
    references: List[str],  # 新增：用于计算分数的参考答案
    metadata: List[Dict[str, Any]], # 新增：用于序列化时保存原始题目信息
    eval_sampling_params: SamplingParams,
    output_path: str = "evaluation_results.jsonl"
) -> None:
    """
    基于一组提示词评估语言模型性能，
    计算评估指标，并将结果序列化到磁盘。
    """
    print(f"Starting generation for {len(prompts)} samples...")
    
    # 1. 批量生成 (Batch Generation)
    # VLLM 能够高效处理批量请求
    request_outputs = vllm_model.generate(prompts, eval_sampling_params)

    results = []
    total_metrics = {}
    
    # 2. 遍历结果并计算指标
    # 使用 tqdm 显示进度
    for i, output in tqdm(enumerate(request_outputs), total=len(prompts), desc="Evaluating"):
        # 获取生成的文本 (假设只有一个 output candidate)
        generated_text = output.outputs[0].text
        reference_text = references[i]
        
        # 计算 Reward / Metrics
        # r1_zero_reward_fn 返回"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0} 的字典
        metrics = reward_fn(generated_text, reference_text)
        
        # 累加指标用于最后计算平均值
        for key, value in metrics.items():
            if key not in total_metrics:
                total_metrics[key] = 0.0
            total_metrics[key] += value

        # 构建结果对象
        result_item = {
            "unique_id": metadata[i].get("unique_id"),
            "problem": metadata[i].get("problem"),
            "subject": metadata[i].get("subject"),
            "level": metadata[i].get("level"),
            "prompt": prompts[i],
            "reference": reference_text,
            "generated_text": generated_text,
            "metrics": metrics
        }
        results.append(result_item)

    # 3. 计算平均指标
    print("\n" + "="*30)
    print("Evaluation Summary:")
    for key in total_metrics:
        avg_score = total_metrics[key] / len(prompts)
        print(f"Average {key}: {avg_score:.4f}")
    print("="*30 + "\n")

    # 4. 序列化结果到磁盘
    print(f"Saving results to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("Done.")


if __name__ == "__main__":
    # 配置采样参数
    sampling_params = SamplingParams(
        temperature=0.0,  # 评估通常使用贪婪解码 (temperature=0) 以获得确定性结果
        top_p=1.0,
        max_tokens=1024,
    )
    sampling_params.stop = ["</answer>"]
    sampling_params.include_stop_str_in_output = True
    
    model_path = "/home/chaser/model/Qwen2.5-Math-1.5B"
    r1_zero_prompt_path = "cs336_alignment/prompts/r1_zero.prompt"
    math500_path = "data/math-500/test.jsonl"
    output_file = "qwen2.5_math_evaluation.jsonl"

    # 1. 初始化模型
    print(f"Loading model from {model_path}...")
    llm = LLM(model=model_path)

    # 2. 加载 Prompt 模板
    if os.path.exists(r1_zero_prompt_path):
        with open(r1_zero_prompt_path, "r", encoding="utf-8") as f:
            prompt_template = f.read()
    else:
        # 如果文件不存在，提供一个简单的 fallback 模板
        print(f"Warning: Prompt file {r1_zero_prompt_path} not found. Using default template.")
        prompt_template = "Question: {problem}\nAnswer:"

    # 3. 加载数据集并准备 Prompt
    prompts_list = []
    references_list = []
    metadata_list = []

    print(f"Loading data from {math500_path}...")
    with open(math500_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            
            problem_text = item["problem"]
            
            # 使用 r1_zero 提示词格式化
            formatted_prompt = prompt_template.replace("{question}", problem_text)

            prompts_list.append(formatted_prompt)
            
            # 提取参考答案 (answer 字段通常包含最终答案)
            references_list.append(item["answer"])
            
            # 保存元数据以便分析
            metadata_list.append(item)

    # 4. 执行评估
    evaluate_vllm(
        vllm_model=llm,
        reward_fn=r1_zero_reward_fn,
        prompts=prompts_list,
        references=references_list,
        metadata=metadata_list,
        eval_sampling_params=sampling_params,
        output_path=output_file
    )