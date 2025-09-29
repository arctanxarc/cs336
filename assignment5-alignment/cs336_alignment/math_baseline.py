from vllm import LLM, SamplingParams

import os
os.environ["VLLM_LOG_LEVEL"] = "ERROR"
import json
from typing import List, Callable
from tqdm import tqdm
import sys

from drgrpo_grader import r1_zero_reward_fn


R1_ZERO_PROMPT = """A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. 
User: {question} 
Assistant: <think>
"""

def load_data(file_path: str) -> List[str]:
    with open(file_path, "r") as file:
        return [json.loads(line) for line in file.readlines()]

def format_prompt(prompts: List[str]) -> List[str]:
    formatted_prompts = []
    for single_prompt in prompts:

        formatted_prompt = {
            "question": R1_ZERO_PROMPT.format(question=single_prompt["question"]),
            "answer": single_prompt["answer"]
        }
        formatted_prompts.append(formatted_prompt)

    return formatted_prompts

def generate_answer(llm: LLM, question: str, sampling_params: SamplingParams) -> str:
    # Ban the original output for the vllm
    old_stdout = sys.stdout
    old_stderr = sys.stderr  # 也隐藏stderr
    sys.stdout = open(os.devnull, 'w')
    sys.stderr = open(os.devnull, 'w')  # 添加这行

    try:
        response = llm.chat(messages=[{"role": "user", "content": question}], sampling_params=sampling_params)
        # Results saved to: /home/ubuntu/arctanx/cs336/assignment5-alignment/data/gsm8k/test_chat_full.json
        # {'format_reward': 0.006065200909780136, 'answer_reward': 0.0, 'reward': 0.0}

        # response = llm.generate(prompts=[question], sampling_params=sampling_params)
        # Results saved to: /home/ubuntu/arctanx/cs336/assignment5-alignment/data/gsm8k/test_generate_full.json
        # {'format_reward': 0.029567854435178165, 'answer_reward': 0.0, 'reward': 0.0}

        return response[0].outputs[0].text

    finally:
        sys.stdout.close()
        sys.stderr.close()  # 关闭stderr
        sys.stdout = old_stdout
        sys.stderr = old_stderr  # 恢复stderr


def save_results_to_disk(results: List[dict], output_path: str) -> None:

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"Results saved to: {output_path}")


def calculate_metrics(full_results: List[dict[str, float]]) -> dict[str, float]:
    format_reward = sum([result["reward"]["format_reward"] for result in full_results]) / len(full_results)
    answer_reward = sum([result["reward"]["answer_reward"] for result in full_results]) / len(full_results)
    reward = sum([result["reward"]["reward"] for result in full_results]) / len(full_results)
    return {
        "format_reward": format_reward,
        "answer_reward": answer_reward,
        "reward": reward
    }

def evaluate_vllm(
        vllm_model: LLM,
        reward_fn: Callable[[str, str], dict[str, float]],
        prompts: List[str],
        eval_sampling_params: SamplingParams,
        save_path: str | None = None
    ) -> None:
    """
    Evaluate a language model on a list of prompts,
    compute evaluation metrics, and serialize results to disk.
    """

    full_results = []
    for prompt in tqdm(prompts, total=len(prompts), desc="Evaluating"):
        answer = generate_answer(vllm_model, prompt["question"], eval_sampling_params)
        reward = reward_fn(answer, prompt["answer"])
        full_results.append({
            "question": prompt["question"],
            "answer": answer,
            "reward": reward
        })
    
    metrics = calculate_metrics(full_results)

    if save_path is not None:
        save_results_to_disk(full_results, save_path)

    return full_results, metrics


if __name__ == "__main__":
    data = load_data("/home/ubuntu/arctanx/cs336/assignment5-alignment/data/gsm8k/test.jsonl")

    formatted_data = format_prompt(data)

    sampling_params = SamplingParams(
        temperature=1.0, top_p=1.0, max_tokens=1024, stop=["</answer>"], include_stop_str_in_output=True
    )

    llm = LLM(
        model="Qwen/Qwen2.5-Math-1.5B",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.95,
    )

    full_results, metrics = evaluate_vllm(
        vllm_model=llm,
        reward_fn=r1_zero_reward_fn,
        prompts=formatted_data,
        eval_sampling_params=sampling_params,
        save_path="/home/ubuntu/arctanx/cs336/assignment5-alignment/data/gsm8k/test_chat_full.json"
    )

    print(metrics)


