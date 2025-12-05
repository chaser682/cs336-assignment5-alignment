from __future__ import annotations

import os
from typing import Any, Callable, Literal

import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

import re
import random
import json
import math

def run_tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize the prompt and output strings, and construct a mask that is 1
    for the response tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: list[str], the prompt strings.
        output_strs: list[str], the output strings.
        tokenizer: PreTrainedTokenizer, the tokenizer to use.

    Returns:
        dict[str, torch.Tensor]:
            "input_ids": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                the tokenized prompt and output strings, with the final token sliced off.
            "labels": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                shifted input_ids (i.e., the input_ids without the first token).
            "response_mask": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                a mask on the response tokens in `labels`.
    """

    # 1. 对 prompt 和 output 分别进行 tokenization
    tokenized_all = []
    mask_all = []
    prompt_and_output_lens = 0
    for p, o in zip(prompt_strs, output_strs):
        tokenized_prompt = tokenizer(p, padding=True, return_tensors="pt", add_special_tokens=False)
        tokenized_output = tokenizer(o, padding=True, return_tensors="pt", add_special_tokens=False)
        input_ids = torch.cat([tokenized_prompt["input_ids"], tokenized_output["input_ids"]], dim=1)
        attention_mask = torch.cat([torch.zeros_like(tokenized_prompt["attention_mask"]), tokenized_output["attention_mask"]], dim=1)
        tokenized_all.append(input_ids)
        mask_all.append(attention_mask)
        prompt_and_output_lens = max(prompt_and_output_lens, input_ids.shape[1])

    # 2. 使用 padding token 填充到最大长度
    input_ids_all = torch.zeros((len(prompt_strs), prompt_and_output_lens), dtype=torch.long)
    attention_mask_all = torch.zeros((len(prompt_strs), prompt_and_output_lens), dtype=torch.long)
    for i in range(len(prompt_strs)):
        input_ids_all[i, : tokenized_all[i].shape[1]] = tokenized_all[i]
        attention_mask_all[i, : mask_all[i].shape[1]] = mask_all[i]
        # 填充 padding token
        input_ids_all[i, tokenized_all[i].shape[1] :] = tokenizer.pad_token_id
    # print(input_ids_all)
    # print(attention_mask_all)

    # 3. 构造input_ids 、 labels 和 response_mask
    # input_ids 去掉末尾 token
    input_ids = input_ids_all[:, :-1]
    # labels 去掉第一个 token
    labels = input_ids_all[:, 1:]
    # response_mask 去掉第一个 token
    response_mask = attention_mask_all[:, 1:]

    # print(f"input_ids shape: {input_ids.shape}, labels shape: {labels.shape}, response_mask shape: {response_mask.shape}")
    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }


def run_compute_group_normalized_rewards(
    reward_fn: Callable,
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute rewards for each group of rollout responses, 
    normalized by the group size.

    For more on GRPO, see:
        DeepSeekMath: https://arxiv.org/abs/2402.03300
        DeepSeek-R1: https://arxiv.org/abs/2501.12948

    Args:
        reward_fn: Callable[[str, str], dict[str, float]], 
            scores the rollout responses against the ground truths, 
            producing a dict with keys 
            "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str], rollouts from the policy. 
            The length of this list is 
            `rollout_batch_size = n_prompts_per_rollout_batch * group_size`.
        repeated_ground_truths: list[str], the ground truths for the examples. 
            The length of this list is `rollout_batch_size`, 
            because the ground truth for each example is repeated `group_size` times.
        group_size: int, number of rollouts per group.
        advantage_eps: float, epsilon to avoid division by zero
            during group normalization.
        normalize_by_std: bool, whether to normalize the rewards by
            std(rewards).

    Returns:
        tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
            torch.Tensor of shape (rollout_batch_size,): 
                group-normalized rewards for each rollout response.
            torch.Tensor of shape (rollout_batch_size,): 
                raw rewards for each rollout response.
            dict[str, float]: metadata for the rewards of the rollout batch.
                You may choose what you wish to log here
                (some statistics of the rewards, etc.).
    """
    # 计算每个 rollout response 的原始 reward
    rewards = []
    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        reward_dict = reward_fn(response, ground_truth)
        rewards.append(reward_dict["reward"])
    rewards_tensor = torch.tensor(rewards)  # (rollout_batch_size,)

    # 计算每个 group 的均值和标准差
    num_groups = rewards_tensor.shape[0] // group_size
    normalized_rewards = torch.zeros_like(rewards_tensor)
    for i in range(num_groups):
        group_rewards = rewards_tensor[i * group_size : (i + 1) * group_size]
        mean_reward = group_rewards.mean()
        if normalize_by_std:
            std_reward = group_rewards.std()
            normalized_group_rewards = (group_rewards - mean_reward) / (std_reward + advantage_eps)
        else:
            normalized_group_rewards = group_rewards - mean_reward
        normalized_rewards[i * group_size : (i + 1) * group_size] = normalized_group_rewards

    # 构造 metadata
    metadata = {
        "mean_reward": rewards_tensor.mean().item(),
        "std_reward": rewards_tensor.std().item(),
        "max_reward": rewards_tensor.max().item(),
        "min_reward": rewards_tensor.min().item(),
    }

    return normalized_rewards, rewards_tensor, metadata

def run_compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Get the entropy of the logits (i.e., entropy of the final dimension)."""
    loss = - torch.sum(torch.nn.functional.softmax(logits, dim=-1) * torch.nn.functional.log_softmax(logits, dim=-1), dim=-1)

    return loss


def run_get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> torch.Tensor:
    """Get the conditional log-probs of the response given the prompt,
        and optionally the entropy of the next token predictions.

    Args:
        model: PreTrainedModel, the model to score.
        input_ids: torch.Tensor of shape (batch_size, sequence_length):
            the tokenized prompt and output.
        labels: torch.Tensor of shape (batch_size, sequence_length):
            shifted input_ids.
        return_token_entropy: bool, whether to return the entropy of the
            next token predictions.

    Returns:
        dict[str, torch.Tensor]:
            "log_probs": torch.Tensor of shape (batch_size, sequence_length):
                the conditional log-probs of the response given the prompt.
                Note that we have not masked out the token indices corresponding
                to the prompt or padding; that is done in the train loop.
            "token_entropy": Optional[torch.Tensor] of shape (batch_size, sequence_length):
                the entropy of the next token predictions. As with the log-probs,
                we have not masked out the token indices corresponding to the prompt
                or padding; that is done in the train loop.
    """
    logits = model(input_ids=input_ids).logits # (batch_size, sequence_length, vocab_size)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1) # (batch_size, sequence_length, vocab_size)
    # 按 labels 提供的 token id，从每个位置的 vocab 分布中取对应的概率
    log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1) # (batch_size, sequence_length)
    output = {"log_probs": log_probs}
    if return_token_entropy:
        token_entropy = run_compute_entropy(logits)
        output["token_entropy"] = token_entropy

    return output

def run_compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute policy gradient loss using either raw rewards or advantages.

    Args:
        raw_rewards_or_advantages: torch.Tensor of shape (batch_size, 1): 
            the raw rewards or advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.

    Returns:
        torch.Tensor of shape (batch_size, sequence_length): 
            the policy gradient per-token loss.
    """
    loss = - policy_log_probs * raw_rewards_or_advantages
    
    return loss


def run_compute_grpo_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the GRPO-Clip loss.

    Args:
        advantages: torch.Tensor of shape (batch_size, 1): 
            the advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.
        old_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the old policy.
        cliprange: float, the clip range for the ratio.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]:
            torch.Tensor of shape (batch_size, sequence_length): 
                the GRPO-Clip per-token loss.
            dict[str, torch.Tensor]: metadata for the GRPO-Clip loss 
                (used to compute clip fraction).
    """
    policy_probs = torch.exp(policy_log_probs)
    old_probs = torch.exp(old_log_probs)
    loss = - torch.min(policy_probs / (old_probs) * advantages,
                       torch.clamp(policy_probs / (old_probs), 1.0 - cliprange, 1.0 + cliprange) * advantages)
    
    return loss, {}


def run_compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Wrapper that delegates to the appropriate policy gradient loss function above.
    """
    if loss_type == "no_baseline":
        loss = run_compute_naive_policy_gradient_loss(
            raw_rewards_or_advantages=raw_rewards,
            policy_log_probs=policy_log_probs,
        )
        metadata = {}
    elif loss_type == "reinforce_with_baseline":
        loss = run_compute_naive_policy_gradient_loss(
            raw_rewards_or_advantages=advantages,
            policy_log_probs=policy_log_probs,
        )
        metadata = {}
    elif loss_type == "grpo_clip":
        loss, metadata = run_compute_grpo_clip_loss(
            advantages=advantages,
            policy_log_probs=policy_log_probs,
            old_log_probs=old_log_probs,
            cliprange=cliprange,
        )
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
    return loss, metadata

def run_masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Compute the mean of the tensor along a dimension,
    considering only the elements with mask value 1.

    Args:
        tensor: torch.Tensor, the tensor to compute the mean of.
        mask: torch.Tensor, the mask. We only take the mean over
            the elements with mask value 1.
        dim: int | None, the dimension to compute the mean along.
            If None, sum over all non-masked elements and average
            by their total count.

    Returns:
        torch.Tensor, the mean of the tensor along the specified
            dimension, considering only the elements with mask value 1.
    """
    if dim is None:
        masked_mean = (tensor * mask).sum() / (mask.sum())
    else:
        masked_mean = (tensor * mask).sum(dim=dim) / (mask.sum(dim=dim))
    return masked_mean

def run_sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: int | None = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy gradient loss and backprop its gradients for a microbatch.
    """
    per_sample_loss = run_masked_normalize(
        tensor=-policy_log_probs,
        mask=response_mask,
        dim=-1,
        normalize_constant=normalize_constant,
    ) # (batch_size,)

    # 计算一个batch里面loss的平均，以聚合成标量以便 backward。
    # 然后再除以 gradient_accumulation_steps（梯度累积时缩放）
    loss = per_sample_loss.mean() / gradient_accumulation_steps # 标量

    # 反向传播
    loss.backward()

    # 返回标量 loss，以及一些指标（可选）
    return loss, {"microbatch_loss": per_sample_loss.detach().clone()}

    
def run_grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy gradient loss and backprop its gradients for a microbatch.

    Args:
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.
        response_mask: torch.Tensor of shape (batch_size, sequence_length): 
            the mask for the response.
        gradient_accumulation_steps: int, the number of gradient accumulation steps.
        loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"], 
            the type of loss function to use.
        raw_rewards: torch.Tensor | None, the raw rewards for each rollout response.
            Needed for loss_type="no_baseline".
        advantages: torch.Tensor | None, the advantages for each rollout response.
            Needed for loss_type in {"reinforce_with_baseline", "grpo_clip"}.
        old_log_probs: torch.Tensor | None, the log-probs of the old policy.
            Needed for loss_type="grpo_clip".
        cliprange: float | None, the clip range for the ratio. 
            Needed for loss_type="grpo_clip".
        constant_normalize_factor: int | None, provided if we want to sum over 
            the sequence dimension and normalize by this constant factor
            (as in Dr. GRPO).

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]: 
            the policy gradient loss and its metadata.
    """
    # 计算每个 token 的 policy gradient loss
    loss, meta = run_compute_policy_gradient_loss(
        policy_log_probs=policy_log_probs,
        loss_type=loss_type,
        raw_rewards=raw_rewards,
        advantages=advantages,
        old_log_probs=old_log_probs,
        cliprange=cliprange,
    )  # (batch_size, sequence_length), dict
    # 对 response 部分进行 mask 和归一化
    loss = run_masked_normalize(
        tensor=loss,
        mask=response_mask,
        dim=-1,
        normalize_constant=response_mask.sum(dim=-1),
    )  # (batch_size,)
    # 计算一个batch里面loss的平均，以聚合成标量以便 backward。
    loss = loss.mean() / gradient_accumulation_steps  # 标量
    # 反向传播
    loss.backward()
    # 返回标量 loss，以及一些指标
    return loss, {"microbatch_loss": loss.detach().clone(), **meta}

def run_masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    """Sum over a dimension and normalize by a constant,
    considering only the elements with mask value 1.

    Args:
        tensor: torch.Tensor, the tensor to sum and normalize.
        mask: torch.Tensor, the mask. We only consider elements
            with mask value 1.
        dim: int | None, the dimension to sum along before
            normalization. If None, sum over all dimensions.
        normalize_constant: float, the constant to divide by
            for normalization.

    Returns:
        torch.Tensor, the normalized sum, where masked elements
            (mask=0) don't contribute to the sum.
    """
    # 使用 mask 屏蔽 tensor
    masked_tensor = tensor * mask

    # 对于指定维度进行求和
    if dim is None:
        masked_sum = masked_tensor.sum()
    else:
        masked_sum = masked_tensor.sum(dim=dim)

    # 进行归一化
    output = masked_sum / normalize_constant

    return output


"""
The below adapters are used in the optional 
RLHF / safety part of the Alignment assignment.
"""

class PackedSFTDataset(Dataset):
    """
    Pack all instruction-tuning samples into fixed-length sequences.
    """
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        dataset_path: str | os.PathLike,
        seq_length: int,
        shuffle: bool,
    ):
        super().__init__()

        self.tokenizer = tokenizer
        self.seq_length = seq_length

        # ---- 1. Load dataset ----
        texts = []
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                prompt = obj["prompt"]
                response = obj["response"]

                # Load alpaca sft prompt template
                prompt_tamplate_path = "cs336_alignment/prompts/alpaca_sft.prompt"
                with open(prompt_tamplate_path, "r", encoding="utf-8") as pf:
                    prompt_template = pf.read()
                full_text = prompt_template.replace("{instruction}", prompt).replace("{response}", response)

                texts.append(full_text)

        # ---- 2. Shuffle documents if required ----
        if shuffle:
            random.shuffle(texts)

        # ---- 3. Tokenize and concatenate into a single long sequence ----
        self.all_tokens: list[int] = []
        eos_id = tokenizer.eos_token_id
        bos_id = tokenizer.bos_token_id
        for text in texts:
            tokenized = tokenizer(
                text,
                return_tensors=None,
                add_special_tokens=True,
            )
            self.all_tokens.extend(tokenized["input_ids"])
            self.all_tokens.append(eos_id)  # Append EOS token between documents


        # ---- 4. Compute number of sequences ----
        # We need (seq_length + 1) tokens to form a pair of (input, label)
        # where label is input shifted by 1.
        total_len = len(self.all_tokens)
        self.n_sequences = (total_len - 1) // seq_length 

    def __len__(self):
        return self.n_sequences

    def __getitem__(self, i):
        if i < 0 or i >= self.n_sequences:
            raise IndexError

        # Input starts at i * seq_length
        start = i * self.seq_length
        end = start + self.seq_length
        
        # input_ids: [t_0, t_1, ... t_{L-1}]
        input_ids = torch.tensor(self.all_tokens[start:end], dtype=torch.long)

        # labels: [t_1, t_2, ... t_L] (The next tokens)
        # Note: We slice from start+1 to end+1
        labels = torch.tensor(self.all_tokens[start + 1 : end + 1], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "labels": labels,
        }

def get_packed_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str | os.PathLike,
    seq_length: int,
    shuffle: bool,
) -> Dataset:
    """
    Given a tokenizer and a path to a dataset with instruction-tuning examples,
    construct a PyTorch Dataset for language modeling. The examples should be
    packed, i.e., all sequences in the dataset are of a constant length (`seq_length`).

    Args:
        tokenizer: transformers.PreTrainedTokenizerBase
            Transformers tokenizer to use in tokenizing and encoding text.
        dataset_path: str
            Path to file with instruction-tuning examples.
        seq_length: int
            Number of tokens to include in each example.
        shuffle: bool
            If true, shuffle the documents before packing them into examples.

    Returns:
        PyTorch Dataset for language modeling. Each example in this dataset is a dictionary of
        with keys "input_ids" and "labels" (both tensors of shape (seq_length, )).
        "input_ids" contains the token IDs for the language modeling inputs, and "labels" contains
        the token IDs for the language modeling labels.
    """
    return PackedSFTDataset(
        tokenizer=tokenizer,
        dataset_path=dataset_path,
        seq_length=seq_length,
        shuffle=shuffle,
    )


def run_iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
):
    """
    Given a PyTorch Dataset, return an iterable over batches of size `batch_size`.
    Iterating through the returned iterable should constitute one epoch over the Dataset.

    Args:
        dataset: Dataset
            Dataset to emit batches from.
        batch_size: int
            Number of examples to include per batch.
        shuffle: bool
            If true, shuffle examples before batching them.

    Returns:
        Iterable over batches, where each batch has size `batch_size`.
    """
    n_num_batches = math.ceil(len(dataset) / batch_size)
    dataloader = []
    for i in range(n_num_batches):
        batch = {
            "input_ids": [],
            "labels": [],
        }
        for j in range(batch_size):
            example = dataset[min(i * batch_size + j, len(dataset) - 1)]
            batch["input_ids"].append(example["input_ids"])
            batch["labels"].append(example["labels"])
        batch["input_ids"] = torch.stack(batch["input_ids"], dim=0)
        batch["labels"] = torch.stack(batch["labels"], dim=0)
        dataloader.append(batch)
    if shuffle:
        random.shuffle(dataloader)
    return dataloader


def run_parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """
    Given an MMLU example and a model output, parse the model output into a
    predicted option letter (i.e., 'A', 'B', 'C', or 'D'). If the model output
    cannot be parsed into a prediction option letter, return None.

    mmlu_example: dict[str, Any]
        Dictionary with an MMLU example. Contains the following keys:
        - "subject": str with the subject of the question.
        - "question": str with the text of the question.
        - "options": list[str] with the four answer options (in order).
                     The first option refers to letter "A", the second to "B", etc.
        - "answer": str with the option of the correct answer (e.g., "A")
    model_output: str
        str with the model's output to the MMLU example.

    Returns:
        str (one of "A", "B", "C", or "D") if the model output can be parsed into a prediction,
        else None.
    """
    if not isinstance(model_output, str):
        return None

    text = model_output.strip().upper()

    # 1. 直接查找单独出现的 A/B/C/D（最常见情况）
    #    例如： "C" / "答案是 C" / "I choose D."
    match = re.search(r"\b([ABCD])\b", text)
    if match:
        return match.group(1)

    # 2. 查找 "OPTION A" / "ANSWER: B" / "(C)" 等格式
    match = re.search(r"OPTION\s*([ABCD])", text)
    if match:
        return match.group(1)

    match = re.search(r"ANSWER\s*[:：]?\s*\(?\s*([ABCD])\s*\)?", text)
    if match:
        return match.group(1)

    # 3. 特殊括号格式 "(A)" "(B)"
    match = re.search(r"\(([ABCD])\)", text)
    if match:
        return match.group(1)

    # 如果多个候选都找不到，返回 None
    return None


def run_parse_gsm8k_response(
    model_output: str,
) -> str | None:
    """
    Given a GSM8K model output, parse the model output into a predicted numeric answer by
    taking the last number that occurs in the output.

    model_output: str
        str with the model's output to a GSM8K example.

    Returns:
        str with the predicted numeric answer if the model output can be parsed into a prediction,
        else None.
    """
    if not isinstance(model_output, str):
        return None

    text = model_output.strip()

    # 匹配整数或小数，允许千分位，例如: 1,234  -12  3.5
    # 捕获规则：
    #   -?          可选负号
    #   \d[\d,]*    数字+可选逗号
    #   (?:\.\d+)?  可选小数点部分
    number_pattern = r"-?\d[\d,]*(?:\.\d+)?"

    matches = re.findall(number_pattern, text)
    if not matches:
        return None

    last = matches[-1]

    # 去掉千分位逗号，如 "1,234" -> "1234"
    last = last.replace(",", "")

    return last

def dpo_tokenize_prompt_and_output(
    prompt_strs: str,
    response_strs: str,
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    
    prompt_tamplate_path = "cs336_alignment/prompts/alpaca_sft.prompt"
    with open(prompt_tamplate_path, "r", encoding="utf-8") as pf:
        prompt_template = pf.read()
    full_text = prompt_template.replace("{instruction}", prompt_strs).replace("{response}", response_strs)
    
    tokenized = tokenizer(
        full_text,
        return_tensors=None,
        add_special_tokens=True,
    )
    all_tokens: list[int] = []
    eos_id = tokenizer.eos_token_id

    all_tokens.extend(tokenized["input_ids"])
    all_tokens.append(eos_id)  # Append EOS token between documents

    input_ids = torch.tensor(all_tokens[:-1], dtype=torch.long).unsqueeze(0)
    labels = torch.tensor(all_tokens[1:], dtype=torch.long).unsqueeze(0)

    response_start_idx = len(tokenizer(prompt_strs, return_tensors=None, add_special_tokens=True)["input_ids"])
    response_mask = torch.zeros_like(labels)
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
) -> torch.Tensor:
    """
    Given two language models (`lm`, and the "reference model" `lm_ref`),
    their tokenizer, the DPO beta hyperparameter, a prompt and a pair
    of responses to the prompt, computes the value of the DPO loss for this example.

    lm: torch.nn.Module
        Language model being trained.
    lm_ref: torch.nn.Module
        Reference language model.
    tokenizer: PreTrainedTokenizerBase
        Tokenizer for both language models.
    beta: float
        DPO beta hyperparameter.
    prompt: str
        Prompt for this instance of preference pair.
    response_chosen: str
        Preferred response to the prompt.
    response_rejected: str
        Rejected response to the prompt.

    Returns:
        torch.Tensor with the DPO loss for this example.
    """
    # 1. 计算 chosen response 的 log-probs
    win_tokenized = dpo_tokenize_prompt_and_output(
        prompt_strs=prompt,
        response_strs=response_chosen,
        tokenizer=tokenizer,
    ) # dict with "input_ids", "labels", "response_mask"
    # 1.1 计算 actor model 的 log-probs
    win_act_log_probs = run_get_response_log_probs(
        model=lm,
        input_ids=win_tokenized["input_ids"],
        labels=win_tokenized["labels"],
        return_token_entropy=False,
    )["log_probs"]  # (1, sequence_length)
    # 1.2 计算 reference model 的 log-probs
    win_ref_log_probs = run_get_response_log_probs(
        model=lm_ref,
        input_ids=win_tokenized["input_ids"],
        labels=win_tokenized["labels"],
        return_token_entropy=False,
    )["log_probs"]  # (1, sequence_length)

    # 2. 计算 rejected response 的 log-probs
    lose_tokenized = dpo_tokenize_prompt_and_output(
        prompt_strs=prompt,
        response_strs=response_rejected,
        tokenizer=tokenizer,
    ) # dict with "input_ids", "labels", "response_mask"
    # 2.1 计算 actor model 的 log-probs
    lose_act_log_probs = run_get_response_log_probs(
        model=lm,
        input_ids=lose_tokenized["input_ids"],
        labels=lose_tokenized["labels"],
        return_token_entropy=False,
    )["log_probs"]  # (1, sequence_length)
    # 2.2 计算 reference model 的 log-probs
    lose_ref_log_probs = run_get_response_log_probs(
        model=lm_ref,
        input_ids=lose_tokenized["input_ids"],
        labels=lose_tokenized["labels"],
        return_token_entropy=False,
    )["log_probs"]  # (1, sequence_length)

    # 计算dpo loss
    dpo_loss = - torch.nn.functional.logsigmoid(
        beta * (
            (win_act_log_probs - win_ref_log_probs).sum(dim=-1) -
            (lose_act_log_probs - lose_ref_log_probs).sum(dim=-1)
        )
    )  # (1,)

    return dpo_loss.squeeze(0)
