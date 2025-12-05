import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTTrainer, SFTConfig

# 1. 设置路径和参数
dataset_path = "/home/chaser/pytorch/spring2025-lectures/src/assignment5/assignment5-alignment/data/math12k"
model_path = "/home/chaser/model/Qwen2.5-Math-1.5B"
output_dir = "./models/qwen2.5-math-lora-output"

# 2. 加载并处理数据集
ds = load_dataset(dataset_path, split="test")
print(f"原始数据量: {len(ds)}")

# 设置随机种子以保证复现性
# train_dataset = ds.shuffle(seed=42).select(range(5000)) # 选取5000条
train_dataset = ds.shuffle(seed=42)
print(f"微调数据量: {len(train_dataset)}")

# 定义格式化函数，将 problem/answer 转换为训练文本
# 注意：这里使用简单的 Q/A 格式，如果 Qwen2.5-Math 有特定的 chat template，也可以使用 tokenizer.apply_chat_template
def formatting_prompts_func(example):
    output_texts = []
    for i in range(len(example['problem'])):
        text = f"Problem: {example['problem'][i]}\n\nAnswer: {example['answer'][i]}" + "<|endoftext|>"
        output_texts.append(text)
    return output_texts

# 3. 加载模型和 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
# Qwen 的 pad_token 通常需要手动指定，否则 SFTTrainer 可能会报错
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    # attn_implementation="flash_attention_2", # 不使用flash attention
    device_map="auto" # 自动分配显卡
)

# 开启梯度检查点 (关键步骤：节省大量显存)
model.gradient_checkpointing_enable()

# 4. 配置 LoRA
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    inference_mode=False, 
    r=16,            # LoRA 秩，显存极度紧张可调为 8
    lora_alpha=32,   # LoRA alpha 通常是 r 的 2 倍
    lora_dropout=0.1,
    # Qwen 的线性层通常命名如下，全量微调效果最好
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] 
)

# 5. 配置训练参数 (重点在于梯度累积)
# 假设显存只能支持 batch_size=2，我们想要模拟 batch_size=64 的效果
# 那么 gradient_accumulation_steps = 64 / 2 = 32
args = SFTConfig(
    output_dir=output_dir,
    per_device_train_batch_size=2,      # 极小 batch，适应低显存
    gradient_accumulation_steps=32,     # 梯度累积步数，模拟大 batch
    learning_rate=2e-4,
    num_train_epochs=10,                 # 5000条数据2个epoch通常用来验证流程，实际训练可增加
    logging_steps=10,
    save_strategy="epoch",
    fp16=False,
    bf16=True,                          # 配合模型加载的 bfloat16
    optim="paged_adamw_32bit",          # 使用分页优化器，进一步节省显存
    max_seq_length=1024,                # 限制序列长度，防止 OOM
    packing=False,                      # 如果显存不够，建议关闭 packing
    report_to="none"                    # 不上传 wandb，可根据需要开启
)

# 6. 初始化 Trainer 并开始训练
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    peft_config=peft_config,
    formatting_func=formatting_prompts_func,
    args=args,
    tokenizer=tokenizer,
)

print("开始训练...")
trainer.train()

# 7. 保存 LoRA 权重
trainer.save_model(output_dir)
print(f"LoRA 权重已保存至: {output_dir}")