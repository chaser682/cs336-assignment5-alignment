import json
import os
from typing import Callable, List, Dict, Any, Optional
from tqdm import tqdm
from vllm import LLM, SamplingParams
# 引入 vLLM 的 LoRA 请求类
from vllm.lora.request import LoRARequest
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def evaluate_vllm(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: List[str],
    references: List[str],  
    metadata: List[Dict[str, Any]], 
    eval_sampling_params: SamplingParams,
    lora_request: Optional[LoRARequest] = None, # 新增：接收 LoRA 请求对象
    output_path: str = "evaluation_results.jsonl"
) -> None:
    """
    基于一组提示词评估语言模型性能，
    计算评估指标，并将结果序列化到磁盘。
    """
    print(f"Starting generation for {len(prompts)} samples...")
    
    # 1. 批量生成 (Batch Generation)
    # 将 lora_request 传入 generate 函数，使推理时应用 LoRA 权重
    request_outputs = vllm_model.generate(
        prompts, 
        eval_sampling_params, 
        lora_request=lora_request 
    )

    results = []
    total_metrics = {}
    
    # 2. 遍历结果并计算指标
    for i, output in tqdm(enumerate(request_outputs), total=len(prompts), desc="Evaluating"):
        # 获取生成的文本
        generated_text = output.outputs[0].text
        reference_text = references[i]
        
        # 计算 Reward / Metrics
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
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024,
    )
    sampling_params.stop = ["</answer>"]
    sampling_params.include_stop_str_in_output = True
    
    # --- 路径配置 ---
    base_model_path = "/home/chaser/model/Qwen2.5-Math-1.5B"
    # 使用 SFT 微调的 lora 权重
    lora_adapter_path = "./models/qwen2.5-math-lora-output" 
    # 使用专家迭代的lora权重
    # lora_adapter_path = "./models/ei_output/step_3/adapter"
    
    r1_zero_prompt_path = "cs336_alignment/prompts/r1_zero.prompt"
    math500_path = "data/math-500/test.jsonl"
    # SFT 微调结果输出文件
    output_file = "qwen2.5_math_lora_evaluation.jsonl"
    # 专家迭代结果输出文件
    # output_file = "qwen2.5_math_ei_lora_evaluation.jsonl"

    # 1. 初始化模型 (启用 LoRA)
    print(f"Loading base model from {base_model_path} with LoRA support...")
    llm = LLM(
        model=base_model_path,
        enable_lora=True, # 关键：开启 LoRA 支持
        max_lora_rank=16, # 建议与微调时的 r 保持一致或更大 (lora设置的是 r=16)
        gpu_memory_utilization=0.8 # 显存不足时可适当调低，如 0.7
    )

    # 2. 创建 LoRA 请求对象
    # 这将在推理时动态加载 LoRA 权重
    print(f"Preparing LoRA adapter from {lora_adapter_path}...")
    lora_req = LoRARequest("math_finetuned_adapter", 1, lora_adapter_path)

    # 3. 加载 Prompt 模板
    if os.path.exists(r1_zero_prompt_path):
        with open(r1_zero_prompt_path, "r", encoding="utf-8") as f:
            prompt_template = f.read()
    else:
        print(f"Warning: Prompt file {r1_zero_prompt_path} not found. Using default template.")
        prompt_template = "Question: {problem}\nAnswer:"

    # 4. 加载数据集并准备 Prompt
    prompts_list = []
    references_list = []
    metadata_list = []

    print(f"Loading data from {math500_path}...")
    # 为了快速测试，如果不需要全部跑完，可以加切片，例如: islice(f, 100)
    with open(math500_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            problem_text = item["problem"]
            
            # 使用 r1_zero 提示词格式化
            # 注意检查 template 中的占位符是 {question} 还是 {problem}
            formatted_prompt = prompt_template.replace("{question}", problem_text)
            
            # 确保 prompt 格式正确，添加 Qwen 2.5 Math 可能需要的特殊 token (如果不包含在模板中)
            # 如果模板纯文本，最好加上 <|endoftext|> 或者保持原样由 tokenizer 处理
            prompts_list.append(formatted_prompt)
            
            references_list.append(item["answer"])
            metadata_list.append(item)

    # 5. 执行评估 (传入 lora_request)
    evaluate_vllm(
        vllm_model=llm,
        reward_fn=r1_zero_reward_fn,
        prompts=prompts_list,
        references=references_list,
        metadata=metadata_list,
        eval_sampling_params=sampling_params,
        lora_request=lora_req,  # 传入 LoRA 请求
        output_path=output_file
    )