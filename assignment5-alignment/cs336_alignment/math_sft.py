from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from math_baseline import evaluate_vllm, format_prompt, load_data
from drgrpo_grader import r1_zero_reward_fn

from vllm import LLM, SamplingParams
from vllm.model_executor import set_random_seed as vllm_set_random_seed

from torch.utils.data import Dataset, DataLoader
import torch
import matplotlib.pyplot as plt

import json
from typing import List
from tqdm import tqdm
import os
from unittest.mock import patch

# 1. 因为神经网络通常要求输入的张量（tensor）在 batch 维度上形状一致，所以需要对较短的文本后面补上特殊的 padding token，使得所有文本长度一致。
# 2. truncation 的作用是在文本过长时自动截断，只保留最大长度允许的部分。

class MathDataset(Dataset):
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.data = self.load_data(self.data_path)
        #     return {
        #     "input_ids": input_ids,
        #     "labels": labels,
        #     "response_mask": response_mask,
        # }

    def load_data(self, file_path: str) -> List[str]:
        with open(file_path, "r") as file:
            data = [json.loads(line) for line in file.readlines()]
            data = [
                {
                    "question": item["question"],
                    "answer": "<think> " +  item["answer"].split('####')[0] + " </think> <answer>" + item["answer"].split('####')[1] + " </answer>"
                }
                for item in data
            ]
            return data

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):

        item = self.data[idx]

        return item
    
def create_collate_fn(tokenizer):
    def collate_fn(batch):
        """
        batch: [{"question": str, "answer": str}, ...]
        """
        prompts = [item["question"] for item in batch]
        outputs = [item["answer"] for item in batch]
        
        tokenized = tokenize_prompt_and_output(prompts, outputs, tokenizer)
        
        return tokenized
    return collate_fn

def tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer):
    """
    Tokenize the prompt and output strings, and construct a mask that is 1 for the response tokens and 0 for
    other tokens (prompt or padding).
    """

    all_token_ids = []
    prompt_lens = []
    output_lens = []
    for p, o in zip(prompt_strs, output_strs):
        p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
        o_ids = tokenizer(o, add_special_tokens=False)["input_ids"]
        all_token_ids.append(p_ids + o_ids)
        prompt_lens.append(len(p_ids))
        output_lens.append(len(o_ids))

    max_len = max(len(ids) for ids in all_token_ids)
    padded = [ids + [tokenizer.pad_token_id] * (max_len - len(ids)) for ids in all_token_ids]
    padded = torch.tensor(padded)

    input_ids = padded[:, :-1] # remove last token because it can not calculate (No lavel)
    labels = padded[:, 1:] # remove first token because it can not calculate as label (No inputs)

    response_mask = torch.zeros_like(padded)
    for i, (pl, ol) in enumerate(zip(prompt_lens, output_lens)):
        response_mask[i, pl:pl+ol] = 1
    response_mask = response_mask[:, 1:] # remove first token because it can not calculate as label (No inputs)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }

def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: torch.Tensor Tensor of shape (batch_size, sequence_length, vocab_size)
    containing unnormalized logits.

    Returns:
        torch.Tensor Shape (batch_size, sequence_length). The entropy for each next-token prediction.   

    """
    probs = torch.softmax(logits, dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum((probs * logits), dim=-1)
    return entropy


def get_response_log_probs(
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        return_token_entropy: bool = False,
    ) -> dict[str, torch.Tensor]:

    logits = model(input_ids).logits

    conditional_log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)

    response_log_probs = conditional_log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    if return_token_entropy:
        token_entropy = compute_entropy(logits)
        return {"log_probs": response_log_probs, "token_entropy": token_entropy}
    else:
        return {"log_probs": response_log_probs}


def masked_normalize(
        tensor: torch.Tensor,
        mask: torch.Tensor,
        normalize_constant: float,
        dim: int | None = None,
    ) -> torch.Tensor:

    if dim is None:
        return (tensor * mask).sum() / normalize_constant
    else:
        return (tensor * mask).sum(dim=dim) / normalize_constant

def sft_microbatch_train_step(
        policy_log_probs: torch.Tensor,
        response_mask: torch.Tensor,
        gradient_accumulation_steps: int,
        normalize_constant: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    loss = -masked_normalize(policy_log_probs, response_mask, normalize_constant)

    grad_count = gradient_accumulation_steps
    while grad_count > 0:
        loss = loss / gradient_accumulation_steps
        grad_count -= 1
    
    loss.backward()

    return loss, {}

def sft_train(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: MathDataset,
    batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    num_epochs: int,
    device: torch.device,
):

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    collate_fn = create_collate_fn(tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    loss_list = []
    for epoch in tqdm(range(num_epochs), desc="Training"):
        for idx, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")):
            input_ids, labels, response_mask = batch["input_ids"], batch["labels"], batch["response_mask"]
            input_ids, labels, response_mask = input_ids.to(device), labels.to(device), response_mask.to(device)

            policy_log_probs = get_response_log_probs(model, input_ids, labels)["log_probs"]

            loss, stats = sft_microbatch_train_step(policy_log_probs, response_mask, gradient_accumulation_steps)

            loss_list.append(loss.item())
            if (idx + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
        
    plot_loss(loss_list, learning_rate, batch_size, gradient_accumulation_steps, num_epochs)

def plot_loss(loss_list: List[float], learning_rate: float, batch_size: int, gradient_accumulation_steps: int, num_epochs: int):
    plt.plot(loss_list)
    plt.savefig(f"loss_{learning_rate}_{batch_size}_{gradient_accumulation_steps}_{num_epochs}.png")
    plt.close()


def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float = 0.85):
    """
    Start the inference process, here we use vLLM to hold a model on
    a GPU separate from the policy.
    """
    vllm_set_random_seed(seed)
    # Monkeypatch from TRL:
    # https://github.com/huggingface/trl/blob/
    # 22759c820867c8659d00082ba8cf004e963873c1/trl/trainer/grpo_trainer.py
    # Patch vLLM to make sure we can
    # (1) place the vLLM model on the desired device (world_size_patch) and
    # (2) avoid a test that is not designed for our setting (profiling_patch).
    world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
    profiling_patch = patch(
        "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
        return_value=None
    )
    with world_size_patch, profiling_patch:
        return LLM(
            model=model_id,
            device=device,
            dtype=torch.bfloat16,
            enable_prefix_caching=True,
            gpu_memory_utilization=gpu_memory_utilization,
        )

def load_policy_into_vllm_instance(policy: PreTrainedModel, llm: LLM):
    """
    Copied from https://github.com/huggingface/trl/blob/
    22759c820867c8659d00082ba8cf004e963873c1/trl/trainer/grpo_trainer.py#L670.
    """
    
    state_dict = policy.state_dict()
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(state_dict.items())


def toy_test(
    model: PreTrainedModel,
    sampling_params: SamplingParams,
    dataset: MathDataset,
    device: torch.device,
):
    results = []

    for item in dataset:
        question = item["question"]

        answer = model.generate(question, sampling_params=sampling_params)[0].outputs[0].text
        results.append({
            "question": question,
            "answer": answer,
        })
    
    print(results)

    return results

def format_prompt_sft(prompts: List[str]) -> List[str]:
    formatted_prompts = []
    for single_prompt in prompts:

        formatted_prompt = {
            "question": single_prompt["question"],
            "answer": single_prompt["answer"]
        }

        formatted_prompts.append(formatted_prompt)

    return formatted_prompts

# def log_generations():

if __name__ == "__main__":
    output_path = "/home/ubuntu/arctanx/cs336/assignment5-alignment/weights"
    os.makedirs(output_path, exist_ok=True)

    learning_rate = 1e-5
    batch_size = 4
    gradient_accumulation_steps = 4
    num_epochs = 4

    device_train = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_vllm = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(device_train, device_vllm)

    model = AutoModelForCausalLM.from_pretrained(
        "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.to(device_vllm)
    
    vllm_model = init_vllm(
        model_id="/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2",
        device=device_train,
        seed=42,
    )

    tokenizer = AutoTokenizer.from_pretrained("/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2")

    math_dataset = MathDataset(
        data_path="/home/ubuntu/arctanx/cs336/assignment5-alignment/data/gsm8k/train.jsonl",
    )

    test_dataset = load_data("/home/ubuntu/arctanx/cs336/assignment5-alignment/data/gsm8k/test.jsonl")
    formatted_test_dataset = format_prompt_sft(test_dataset)

    print(len(math_dataset))
    print(math_dataset[0])

    sft_train(
        model=model,
        tokenizer=tokenizer,
        dataset=math_dataset,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        device=device_vllm
    )

    model.save_pretrained(save_directory=output_path)
    tokenizer.save_pretrained(save_directory=output_path)
    load_policy_into_vllm_instance(model, vllm_model)

    # model = AutoModelForCausalLM.from_pretrained(output_path)
    # tokenizer = AutoTokenizer.from_pretrained(output_path)

    sampling_params = SamplingParams(
        temperature=1.0, top_p=1.0, max_tokens=1024, stop=["</answer>"], include_stop_str_in_output=True
    )

    # toy_test(
    #     model=vllm_model,
    #     sampling_params=sampling_params,
    #     dataset=math_dataset,
    #     device=device_train
    # )

    full_results, metrics = evaluate_vllm(
        vllm_model=vllm_model,
        reward_fn=r1_zero_reward_fn,
        prompts=formatted_test_dataset[:100],
        eval_sampling_params=sampling_params,
        save_path=f"/home/ubuntu/arctanx/cs336/assignment5-alignment/data/gsm8k/test_generate_sft_{learning_rate}_{batch_size}_{gradient_accumulation_steps}_{num_epochs}.json"
    )

    print(metrics)


