---
title: "Post-Training a Small LM, Hands-On"
description: "A complete, practical recipe for post-training a 0.5–1.5B-parameter language model on one GPU: a baseline evaluation harness you can trust; reward functions and their edge cases, tested; an optional SFT stage for format; optional DPO on the model's own right and wrong answers; GRPO with TRL and vLLM, every setting explained; a memory budget that shows where the gigabytes go; what to watch while it trains; a troubleshooting table; and how to finish, merge and report."
related:
  - { id: training-sft, why: "Supervised fine-tuning in the training guide." }
  - { id: training-peft, why: "LoRA and other parameter-efficient methods." }
  - { id: langmod-hf, why: "The Hugging Face stack from the language-model side." }
  - { id: mo-lora, why: "LoRA and QLoRA from the model-optimisation side." }
---

[← Back to Contents](./README.md)

# Post-Training a Small LM, Hands-On

> **The one-sentence version:** Measure the base model first with the exact harness you will use at the end; teach the output format with a little SFT only if the model needs it; then run GRPO with a strict, tested reward function, LoRA and a fast rollout engine — and watch reward, held-out accuracy, length and entropy together, because reward alone will lie to you.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Baseline first, same extractor, same decoding. Then <b data-t="grpo">GRPO</b> with <b data-t="lora">LoRA</b> on the instruct model — skip <b data-t="sft">SFT</b> unless it can’t produce the format. Unit-test the <b data-t="verifiable-reward">reward function</b> before you spend a GPU-hour on it. vLLM as the <b data-t="rollout-engine">rollout engine</b>, adapter off for the <b data-t="reference-model">reference</b>, and report <b data-t="pass-at-k">pass@k</b> with three seeds. If you have preference data, <b data-t="dpo">DPO</b> goes before GRPO, not after.”</p><span class="oh-who">— a post-training engineer, onboarding a new team member</span></div>

## The plan

This chapter takes a small instruct model — Qwen2.5-0.5B-Instruct or 1.5B-Instruct — and improves its grade-school maths with RL on GSM8K. The same recipe works for any task with a checkable answer: code with unit tests, structured extraction checked against a schema, short-answer questions with exact matches.

<figure class="plate"><div class="fig" data-fig="ptrecipe"><noscript>The post-training recipe for a small model: start from an instruct model; optional SFT for format; optional DPO for preferences; GRPO on GSM8K with a correctness and format reward; evaluate on held-out problems.</noscript></div><figcaption><b>The recipe.</b> Click a block. Only the first and last two are required.</figcaption></figure>

1. **Baseline.** Evaluate the starting model on held-out problems with fixed decoding. Every later number is compared with this one.
2. **SFT (optional).** If the model rarely produces your answer format, a few hundred formatted examples fix that quickly. RL can only reinforce behaviour the model already produces sometimes.
3. **DPO (optional).** If you have preference pairs — or build them from the model’s own right and wrong answers — DPO is a cheap first push.
4. **GRPO.** Online RL with a verifiable reward. This is the stage that does most of the work on a checkable task.
5. **Evaluate and finish.** The same harness as step 1, several seeds, pass@k at several k; then merge the adapter and save.

**Hardware.** Everything here fits on one 24 GB GPU for models up to 1.5B parameters with LoRA. A 7B model needs about 80 GB, or QLoRA and patience. Expect a GRPO run of a few hundred steps on a 0.5B model to take hours, not days. Generation dominates the time.

**Software.** `pip install torch transformers datasets accelerate peft trl vllm math-verify`. The code follows the TRL API as of late 2025. Argument names change between versions, so if one is rejected, check the TRL documentation for your installed version.

## Step 0: a baseline you can trust

The most common mistake in a post-training project is not in the training. It is in the evaluation: a different answer extractor, a different prompt or different decoding settings between “before” and “after”, so the improvement is an artefact. Write the harness first, and never change it.

The heart of the harness is the answer extractor, and the same function will become the reward. Here it is with its edge cases, tested:

```python
import re

ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")

def extract(text):
    """The final answer, or None. Exactly one <answer> block holding exactly one number."""
    blocks = ANSWER.findall(text)
    if len(blocks) != 1:
        return None
    nums = NUMBER.findall(blocks[0])
    if len(nums) != 1:
        return None
    return float(nums[0].replace(",", ""))

def correctness_reward(text, gold):
    a = extract(text)
    return 1.0 if a is not None and abs(a - float(gold)) < 1e-6 else 0.0

def format_reward(text):
    ok = re.fullmatch(r"\s*<think>.+?</think>\s*<answer>.+?</answer>\s*", text, re.S)
    return 0.2 if ok else 0.0

gold = "18"
cases = {
    "clean":                  "<think>16 - 3 - 4 = 9 eggs, 9 * 2 = 18</think> <answer>18</answer>",
    "dollar sign":            "<think>9 * $2</think><answer>$18</answer>",
    "decimal":                "<think>...</think><answer>18.0</answer>",
    "thousands comma":        "<think>...</think><answer>1,018</answer>",
    "no tags":                "The answer is 18.",
    "two answers (hedging)":  "<think>...</think><answer>18 or 20</answer>",
    "two answer blocks":      "<answer>20</answer><think>wait</think><answer>18</answer>",
    "text after the answer":  "<think>...</think><answer>18</answer> Hope this helps!",
    "wrong":                  "<think>16 - 3 = 13, 13 * 2 = 26</think><answer>26</answer>",
}
print(f"{'case':24s} {'extracted':>10s} {'correct':>8s} {'format':>7s}")
for name, text in cases.items():
    print(f"{name:24s} {str(extract(text)):>10s} {correctness_reward(text, gold):8.1f} {format_reward(text):7.1f}")
```

```text
case                      extracted  correct  format
clean                          18.0      1.0     0.2
dollar sign                    18.0      1.0     0.2
decimal                        18.0      1.0     0.2
thousands comma              1018.0      0.0     0.2
no tags                        None      0.0     0.0
two answers (hedging)          None      0.0     0.2
two answer blocks              None      0.0     0.0
text after the answer          18.0      1.0     0.0
wrong                          26.0      0.0     0.2
```

Each row is a decision. “$18” and “18.0” count as correct, because the number is right. A hedge (“18 or 20”) and a second answer block both get 0 for correctness — otherwise the model learns to list several answers and let the extractor pick. “No tags” gets nothing: the format is part of the task. And note the hedged answer still collects the 0.2 format reward. That is why the format reward must stay much smaller than the correctness reward: if it were 1.0, a model that formats perfectly and hedges every answer would score well. For harder maths (fractions, expressions, LaTeX), replace the number comparison with Math-Verify’s `parse` and `verify`, which test mathematical equivalence.

With the extractor fixed, the harness is short. vLLM generates all answers in one call:

```python
# no-run: evaluation harness (needs a GPU and vllm). Use it unchanged for every model you compare.
import numpy as np
from datasets import load_dataset
from vllm import LLM, SamplingParams

SYSTEM = ("Solve the problem. Think step by step inside <think></think>, "
          "then give only the final number inside <answer></answer>.")

def evaluate(model_path, n_samples=1, temperature=0.0, limit=None, seed=0):
    test = load_dataset("openai/gsm8k", "main", split="test")
    if limit:
        test = test.select(range(limit))
    chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}] for q in test["question"]]
    gold = [a.split("####")[-1].strip().replace(",", "") for a in test["answer"]]
    llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=0.85, seed=seed)
    params = SamplingParams(n=n_samples, temperature=temperature, top_p=1.0, max_tokens=1024, seed=seed)
    outs = llm.chat(chats, params)
    correct = np.array([[correctness_reward(c.text, g) for c in o.outputs] for o, g in zip(outs, gold)])
    lengths = [len(c.token_ids) for o in outs for c in o.outputs]
    return {"accuracy": correct.mean(), "per_problem": correct.sum(1), "mean_length": float(np.mean(lengths)),
            "truncated": float(np.mean([c.finish_reason == "length" for o in outs for c in o.outputs]))}

base = evaluate("Qwen/Qwen2.5-0.5B-Instruct")                       # greedy: one answer per problem
print("greedy accuracy", base["accuracy"], "mean length", base["mean_length"], "truncated", base["truncated"])
pk = evaluate("Qwen/Qwen2.5-0.5B-Instruct", n_samples=16, temperature=1.0)   # sampled: for pass@k
# pass@k with the unbiased estimator from Chapter 17 / Step 19: pass_at_k(16, c, k) for each problem's count c
```

Record four numbers for the baseline: greedy accuracy, pass@k at a few k from 16 samples at temperature 1.0, mean length, and the fraction of answers cut off at the token limit. Run the greedy evaluation with two or three seeds if you use any sampling. GSM8K’s test set has 1,319 problems, so one problem is worth 0.08 percentage points, and differences of a point or two between single runs are within noise.

## Stage 1: SFT for format (only if needed)

Run the harness and look at the outputs. If most answers already use the tags, skip this stage. If the model rarely produces them, GRPO will get almost no correct-and-formatted samples, every group will score zero, and nothing will be learned. A few hundred examples of the format fix that.

The GSM8K training set includes worked solutions, so you can build SFT targets by wrapping each solution in the tags. Use the **prompt–completion** format, so that the loss is computed only on the answer, not on the prompt:

```python
# no-run: SFT for format with LoRA (needs a GPU, trl, peft)
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

def to_example(ex):
    steps, final = ex["answer"].split("####")
    steps = steps.replace("<<", "(").replace(">>", ")").strip()     # GSM8K's calculator annotations
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["question"]}],
            "completion": [{"role": "assistant",
                            "content": f"<think>{steps}</think>\n<answer>{final.strip()}</answer>"}]}

sft_data = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0).select(range(500)).map(to_example)
trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    train_dataset=sft_data,
    args=SFTConfig(output_dir="qwen-sft", num_train_epochs=1, learning_rate=1e-4,
                   per_device_train_batch_size=8, gradient_accumulation_steps=2,
                   max_length=1024, bf16=True, logging_steps=10),   # loss on the completion only (the default here)
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.train()
trainer.save_model("qwen-sft")

# Merge the adapter so the next stage starts from plain weights.
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
AutoPeftModelForCausalLM.from_pretrained("qwen-sft").merge_and_unload().save_pretrained("qwen-sft-merged")
AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").save_pretrained("qwen-sft-merged")
```

Keep this stage light: one epoch on a few hundred examples. The goal is the format, not the solutions. Heavy SFT on human-written solutions narrows the model’s distribution — lower entropy, fewer different ways of solving — and leaves GRPO less to explore. Re-run the harness afterwards: format compliance should be near 100%, and accuracy should be about where it was.

## Stage 2: DPO on the model’s own answers (optional)

Chapter 16 showed that DPO works best on **on-policy** pairs — responses the current model actually produces. For a checkable task you can build them for free: sample several answers per training problem, and pair a correct one (chosen) with an incorrect one (rejected).

```python
# no-run: build on-policy preference pairs, then DPO (needs a GPU, vllm, trl, peft)
import random
from datasets import Dataset, load_dataset
from peft import LoraConfig
from vllm import LLM, SamplingParams
from trl import DPOConfig, DPOTrainer

train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=1).select(range(4000))
chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}] for q in train["question"]]
gold = [a.split("####")[-1].strip().replace(",", "") for a in train["answer"]]
llm = LLM(model="qwen-sft-merged", dtype="bfloat16", gpu_memory_utilization=0.85)
outs = llm.chat(chats, SamplingParams(n=4, temperature=1.0, max_tokens=1024, seed=0))

pairs, rng = [], random.Random(0)
for chat, o, g in zip(chats, outs, gold):
    right = [c.text for c in o.outputs if correctness_reward(c.text, g) == 1.0]
    wrong = [c.text for c in o.outputs if correctness_reward(c.text, g) == 0.0]
    if right and wrong:                                   # only problems the model sometimes gets right
        pairs.append({"prompt": chat,
                      "chosen": [{"role": "assistant", "content": rng.choice(right)}],
                      "rejected": [{"role": "assistant", "content": rng.choice(wrong)}]})
del llm                                                   # free the GPU before training

trainer = DPOTrainer(
    model="qwen-sft-merged",
    ref_model=None,                                       # with LoRA, the reference is the base with the adapter off
    train_dataset=Dataset.from_list(pairs),
    args=DPOConfig(output_dir="qwen-dpo", beta=0.1, learning_rate=5e-6, num_train_epochs=1,
                   per_device_train_batch_size=8, gradient_accumulation_steps=4,
                   max_length=1536, bf16=True, logging_steps=10),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.train()
```

Watch the chosen and rejected log-probabilities as well as the loss. If both fall steadily, that is likelihood displacement (Chapter 16): add an SFT term on the chosen answers (`rpo_alpha` in TRL) or lower the learning rate. One round of DPO usually helps a little. Repeating it — sample again with the new model, rebuild pairs, train again — is *iterative* DPO, a step towards the fully online method in the next stage.

## Stage 3: GRPO

This is the stage that matters most. The dataset needs a `prompt` column; any other column (here `gold`) is passed to the reward functions as a keyword argument. Reward functions receive the completions — as lists of messages, for chat prompts — and return one float per completion.

```python
# no-run: GRPO with TRL, LoRA and vLLM on one GPU (needs a GPU, trl, peft, vllm)
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

def to_prompt(ex):
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["question"]}],
            "gold": ex["answer"].split("####")[-1].strip().replace(",", "")}
train = load_dataset("openai/gsm8k", "main", split="train").map(to_prompt)

def correctness(completions, gold, **kwargs):
    return [correctness_reward(c[0]["content"], g) for c, g in zip(completions, gold)]

def formatting(completions, **kwargs):
    return [format_reward(c[0]["content"]) for c in completions]

args = GRPOConfig(
    output_dir="qwen-grpo",
    # --- the RL problem
    num_generations=8,                  # G: answers per prompt
    max_prompt_length=256,
    max_completion_length=768,
    temperature=1.0,                    # sample from the policy itself: on-policy, and keeps entropy up
    # --- the objective
    loss_type="dr_grpo",                # constant normaliser: no length bias (Chapter 17); "dapo" is also good
    beta=0.0,                           # KL weight; try 0.01-0.04 if outputs drift in style or language
    epsilon=0.2, epsilon_high=0.28,     # clip-higher
    num_iterations=1,                   # mu: gradient steps per batch of rollouts
    mask_truncated_completions=True,    # don't punish answers for hitting the length limit
    # --- optimisation
    learning_rate=1e-5,                 # LoRA needs roughly 10x the full fine-tuning rate
    lr_scheduler_type="constant_with_warmup", warmup_ratio=0.02,
    per_device_train_batch_size=16,     # completions per micro-batch (a multiple of num_generations)
    gradient_accumulation_steps=8,      # 128 completions = 16 prompts per optimiser step
    max_steps=500,
    gradient_checkpointing=True, bf16=True,
    # --- generation
    use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3,
    # --- logging
    logging_steps=5, log_completions=True, save_steps=100,
)
trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",                     # or "qwen-sft-merged"
    reward_funcs=[correctness, formatting],
    args=args,
    train_dataset=train,
    peft_config=LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.train()
trainer.save_model("qwen-grpo")
```

Every setting maps to an idea from earlier chapters:

| Setting | Start with | What it controls | Chapter |
|---|---|---|---|
| `num_generations` | 8 (16 for hard tasks) | Group size *G*: more answers per prompt means fewer all-same groups and a better baseline, at the cost of generation time | 17 |
| `temperature` | 1.0 | Exploration. Lower values make samples less diverse and groups more often uniform | 17 |
| `loss_type` | `"dr_grpo"` or `"dapo"` | How token losses are averaged; the original `"grpo"` has a length bias | 17 |
| `beta` | 0.0–0.04 | KL penalty to the reference. 0 saves the reference forward pass | 14, 17 |
| `epsilon`, `epsilon_high` | 0.2, 0.28 | The clip; a higher upper bound keeps entropy alive | 10, 17 |
| `num_iterations` | 1 | Gradient steps per batch (μ). With 1 the clip never activates | 17 |
| `learning_rate` | 1e-5 to 2e-5 (LoRA); 1e-6 (full) | Step size. The most important number here | — |
| batch size | 64–256 completions per step | Gradient noise. Prompts per step = completions per step ÷ *G* | 8 |
| `max_completion_length` | 512–1024 for GSM8K | Room to think; too short truncates, too long wastes memory | 17 |
| LoRA `r`, `lora_alpha` | 16–64, 2 × r | Adapter capacity; RL needs little, so small ranks work | 14 |

**Batch arithmetic.** With 16 completions per micro-batch, 8 accumulation steps and one GPU, each optimiser step uses 128 completions — 16 prompts × 8 answers. TRL requires the number of completions per step to be divisible by `num_generations`, so that whole groups stay together. In 500 steps the run sees 8,000 prompts, a little more than one pass over GSM8K’s 7,473 training problems.

## Where the memory goes

The model is the smallest item on the bill. Here is a rough budget for GRPO with LoRA on one GPU: 8 prompts × 8 answers × up to 1,024 tokens of rollouts, and training micro-batches of 8 sequences. Activations are left out; gradient checkpointing keeps them to a few gigabytes.

```python
# Rough GPU memory for GRPO with LoRA on one GPU. Architecture numbers from each model's config.json.
GB = 1024 ** 3
models = {   #               layers hidden  inter  heads kv_heads head_dim  vocab   tied
    "Qwen2.5-0.5B-Instruct": (24,   896,   4864,  14,   2,      64,  151936, True),
    "Qwen2.5-1.5B-Instruct": (28,  1536,   8960,  12,   2,     128,  151936, True),
    "Qwen2.5-3B-Instruct":   (36,  2048,  11008,  16,   2,     128,  151936, True),
    "Qwen2.5-7B-Instruct":   (28,  3584,  18944,  28,   4,     128,  152064, False),
}
G, prompts_per_step, max_len, micro = 8, 8, 1024, 8          # rollouts and training micro-batch
print(f"{'model':22s} {'params':>7s} {'bf16 weights':>13s} {'LoRA r=16':>10s} {'LoRA state':>11s} {'KV cache':>9s} {'logits':>8s}")
for name, (L, d, ff, h, kv, hd, V, tied) in models.items():
    attn = d * h * hd + 2 * d * kv * hd + h * hd * d + (h + 2 * kv) * hd      # q, k, v, o (+ biases on q, k, v)
    mlp = 3 * d * ff
    params = L * (attn + mlp + 2 * d) + V * d * (1 if tied else 2) + d
    lora = L * 16 * ((d + h * hd) + 2 * (d + kv * hd) + (h * hd + d) + 2 * (d + ff) + (ff + d))   # r = 16, all linear layers
    weights = params * 2                                                    # bf16; the reference is the same weights, adapter off
    lora_state = lora * (2 + 4 + 4 + 4)                                     # bf16 weights, fp32 grads and two Adam moments
    kv_cache = 2 * L * kv * hd * 2 * (G * prompts_per_step * max_len)       # K and V, bf16, every rollout token
    logits = micro * max_len * V * 4                                        # one micro-batch of fp32 logits for log-probs
    print(f"{name:22s} {params / 1e9:6.2f}B {weights / GB:10.1f} GB {lora / 1e6:8.1f} M {lora_state / GB:8.2f} GB "
          f"{kv_cache / GB:6.1f} GB {logits / GB:5.1f} GB")
```

```text
model                   params  bf16 weights  LoRA r=16  LoRA state  KV cache   logits
Qwen2.5-0.5B-Instruct    0.49B        0.9 GB      8.8 M     0.11 GB    0.8 GB   4.6 GB
Qwen2.5-1.5B-Instruct    1.54B        2.9 GB     18.5 M     0.24 GB    1.8 GB   4.6 GB
Qwen2.5-3B-Instruct      3.09B        5.7 GB     29.9 M     0.39 GB    2.2 GB   4.6 GB
Qwen2.5-7B-Instruct      7.62B       14.2 GB     40.4 M     0.53 GB    3.5 GB   4.6 GB
```

Three things stand out. The LoRA training state is tiny — about 0.1–0.5 GB — which is why LoRA makes RL on one GPU possible at all, and with the adapter switched off the same weights serve as the reference model. The rollouts need their own memory: vLLM keeps a second copy of the weights for generation, plus a KV cache that is as large as the weights for the 0.5B model and grows linearly with *G* and with the completion length. And the biggest item is one that is easy to forget: **the logits**. Qwen’s vocabulary has about 152,000 tokens, so one micro-batch of 8 sequences × 1,024 tokens produces 4.6 GB of fp32 logits — five times the 0.5B model itself. That is why trainers compute log-probabilities chunk by chunk and keep only the sampled token’s value, and why lowering `per_device_train_batch_size` is the first fix for running out of memory.

## What to watch while it trains

TRL logs a long list of metrics; the exact names vary between versions. These are the ones to put on one screen:

- **Reward**, overall and per reward function. The correctness reward should rise within the first hundred steps. The format reward saturates early.
- **Reward standard deviation** within groups, or the fraction of groups with zero spread. If most groups are uniform, the prompts are too easy or too hard.
- **Completion length** and the **fraction of truncated completions**. Some growth is normal on reasoning tasks; a sudden climb to the limit is not.
- **Entropy** of the sampled tokens. A slow decline is expected; a crash within a few dozen steps is entropy collapse.
- **KL to the reference** (if β > 0) and **clip ratio**. Both should stay small.
- **The completions themselves.** With `log_completions=True`, read a few every hundred steps. Nothing else catches reward hacking as quickly.

And every 100 steps, run the held-out harness on a few hundred test problems. Train reward measures progress on the training prompts with sampling; held-out accuracy is the number you care about.

## When something goes wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| Out of memory | Logits or KV cache, not the model | Lower `per_device_train_batch_size`, then `max_completion_length`, then `vllm_gpu_memory_utilization`; enable gradient checkpointing |
| Correctness reward stuck at 0 | No correct-and-formatted samples ever | Check the extractor on real outputs; add a short SFT stage for format; use easier prompts |
| Reward up, held-out accuracy flat | Format-only gains, or reward hacking | Read completions; check what the extractor accepts; compare train and test prompt formats |
| Most groups have zero spread | Tasks too easy or too hard for the model | Filter prompts by the base model’s pass rate (keep roughly 10–90%); increase `num_generations` |
| Length climbs to the limit | Length bias, or truncation punished as wrong | `loss_type="dr_grpo"` or `"dapo"`; `mask_truncated_completions=True` |
| Entropy collapses early | Learning rate too high; symmetric clip | Lower the learning rate; `epsilon_high=0.28`; temperature 1.0 |
| Output drifts into odd style or another language | No KL anchor | `beta` = 0.01–0.04; a small language-consistency reward |
| Loss looks meaningless | It is: the surrogate is rebuilt every batch | Watch reward and held-out accuracy instead (Chapter 8) |
| Very slow steps | Generation without vLLM, or very long completions | `use_vllm=True`; shorter `max_completion_length`; fewer generations per prompt |
| Results change a lot between runs | Seed variance | Three seeds; report mean and spread (Chapter 22) |

## Finishing

When training ends, evaluate the final checkpoint and the best intermediate one with the unchanged harness: greedy accuracy, pass@k at several k from 16 samples, mean length and truncation rate, each with three seeds if you can afford them. Then merge the adapter for deployment:

```python
# no-run: merge the LoRA adapter into the base weights and save a standalone model
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained("qwen-grpo", torch_dtype="bfloat16").merge_and_unload()
model.save_pretrained("qwen-grpo-merged")
AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").save_pretrained("qwen-grpo-merged")
final = evaluate("qwen-grpo-merged")                       # the same harness as the baseline
```

Report the result against the baseline in one table, with the decoding settings written next to it. Say which stages you ran, the number of steps, and the seeds. If greedy accuracy rose but pass@16 did not, say so: the model became more reliable, not more capable (Chapter 17).

**Beyond maths.** Swap the dataset and the reward function and the recipe carries over. For **code**, run unit tests in a sandbox and reward passing all of them. For **structured output**, reward valid JSON that matches a schema, plus field-level matches against a reference. For **tool use**, check that the call is well formed and that it returns the expected result. Where no program can check the answer, use a reward model or an LLM judge — and bring back the KL penalty and the over-optimisation precautions of Chapter 15.

<div class="callout ml"><span class="ct">ML brain</span>For someone who optimises models, the interesting part of this pipeline is that it is inference-bound. Most of the wall-clock time is autoregressive generation, so every inference optimisation applies: paged KV caches and continuous batching (vLLM), prefix caching (the system prompt is shared by every sample), and — increasingly — FP8 or INT8 rollouts with importance-weight corrections for the mismatch between the sampler and the trainer. On the training side, the vocabulary-sized logits are the memory hot spot, not the weights. LoRA turns the reference model into a free forward pass with the adapter disabled, and QLoRA puts the frozen base in 4-bit. The model-optimisation guide’s chapters on LoRA, mixed precision and distillation apply directly.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“The training reward is my result.”</span><span class="fix">It is measured with sampling, on training prompts, by a function the model is optimising against. The result is held-out accuracy from the unchanged harness, compared with the baseline under the same decoding settings.</span></li><li><span class="myth">“SFT first is always the right start.”</span><span class="fix">Only if the model cannot produce the format. Heavy SFT narrows the distribution that GRPO needs to explore. An instruct model that already follows instructions often goes straight to GRPO.</span></li><li><span class="myth">“A bigger format reward makes training faster.”</span><span class="fix">It makes the format easier to learn than the task. In the tests above, a hedged answer (“18 or 20”) still earns the format reward. Keep format rewards at a fraction of the correctness reward.</span></li><li><span class="myth">“Out of memory means the model is too big for the GPU.”</span><span class="fix">For small models the logits (4.6 GB per micro-batch here) and the rollout KV cache usually dominate. Shrink the micro-batch and the completion length before reaching for a bigger GPU.</span></li><li><span class="myth">“LoRA uses the same learning rate as full fine-tuning.”</span><span class="fix">LoRA typically needs about ten times higher a rate. A LoRA run at 1e-6 will look as if RL does nothing.</span></li></ul></div>

## Key Takeaways

- Build the evaluation harness before training and never change it. Use the same extractor for the reward and for the evaluation.
- Unit-test the reward function on edge cases: units, decimals, thousands separators, hedged answers, several answer blocks, missing tags.
- SFT is for format, and only if needed. DPO on the model’s own right/wrong pairs is a cheap optional push. GRPO does the main work.
- Start GRPO with G = 8, temperature 1.0, a length-unbiased loss, clip-higher, β near zero, a LoRA learning rate around 1e-5, and 64–256 completions per step.
- On one GPU the memory goes to logits and rollouts more than to weights; LoRA makes the reference model free.
- Watch reward, zero-spread groups, length, truncation, entropy and held-out accuracy together, and read completions.
- Report against the baseline with fixed decoding, several seeds and pass@k at several k.

## Check Yourself

<details class="check"><summary>Why should the reward function and the evaluation share the same answer extractor?</summary><p>So that “reward went up” and “accuracy went up” measure the same thing. With different extractors, the model can learn to satisfy the training extractor in ways the evaluation does not accept (or the reverse), and before/after comparisons stop meaning anything.</p></details>
<details class="check"><summary>Your correctness reward is zero for the first 50 steps. What do you check first?</summary><p>Whether the model ever produces a correct, parseable answer: run the extractor on logged completions. If the format is the problem, add a short SFT stage or loosen the prompt; if the tasks are too hard, filter to problems the base model sometimes solves. With every group scoring zero, GRPO has no signal at all.</p></details>
<details class="check"><summary>With per_device_train_batch_size = 16, gradient_accumulation_steps = 8 and num_generations = 8 on one GPU, how many prompts does each optimiser step see?</summary><p>16 × 8 = 128 completions per step, in groups of 8 answers: 16 prompts.</p></details>
<details class="check"><summary>A run on Qwen2.5-0.5B runs out of memory although the model is under 1 GB. Where is the memory going?</summary><p>Mostly into the logits (sequences × tokens × a 152k vocabulary, 4.6 GB per micro-batch of 8 × 1,024 in fp32) and the vLLM KV cache for the rollouts. Reduce the micro-batch and the completion length first.</p></details>
<details class="check"><summary>When would you add DPO before GRPO, and how would you build the pairs?</summary><p>When you want a cheap first improvement, or have preference data for aspects a program cannot check. For a checkable task, sample several answers per training prompt with the current model and pair a correct one (chosen) with an incorrect one (rejected) — on-policy pairs, which work better than pairs from another model.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| TRL GRPOTrainer | Hugging Face, 2025 | [huggingface.co/docs/trl](https://huggingface.co/docs/trl/grpo_trainer) | GRPO settings, loss types, vLLM colocation, reward-function signature |
| TRL SFTTrainer | Hugging Face, 2025 | [huggingface.co/docs/trl](https://huggingface.co/docs/trl/sft_trainer) | Prompt–completion format, completion-only loss |
| TRL DPOTrainer | Hugging Face, 2025 | [huggingface.co/docs/trl](https://huggingface.co/docs/trl/dpo_trainer) | DPO with LoRA and an implicit reference; `rpo_alpha` |
| PEFT | Hugging Face, 2025 | [github.com/huggingface/peft](https://github.com/huggingface/peft) | LoRA configuration, merging adapters |
| vLLM | Kwon et al., 2023; vLLM project | [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm) | Fast batched generation for evaluation and rollouts |
| Efficient Memory Management for Large Language Model Serving with PagedAttention | Kwon et al., 2023 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | Paged KV caches |
| Training Verifiers to Solve Math Word Problems (GSM8K) | Cobbe et al., 2021 | [arXiv:2110.14168](https://arxiv.org/abs/2110.14168) | The dataset and its answer format |
| Qwen2.5 Technical Report | Qwen Team, 2024 | [arXiv:2412.15115](https://arxiv.org/abs/2412.15115) | The models and their configurations |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al., 2022 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | Adapters |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | 4-bit frozen base |
| LoRA Without Regret | Thinking Machines Lab, 2025 | [thinkingmachines.ai](https://thinkingmachines.ai/blog/lora/) | LoRA matches full fine-tuning for RL; about 10× learning rate |
| Tülu 3: Pushing Frontiers in Open Language Model Post-Training | Lambert et al., 2024 | [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) | SFT → DPO → RLVR as a staged recipe |
| Open-R1 | Hugging Face, 2025 | [github.com/huggingface/open-r1](https://github.com/huggingface/open-r1) | Open reproduction of R1-style training |
| TinyZero | Pan et al., 2025 | [github.com/Jiayi-Pan/TinyZero](https://github.com/Jiayi-Pan/TinyZero) | R1-Zero-style RL on small models |
| Math-Verify | Hugging Face, 2025 | [github.com/huggingface/Math-Verify](https://github.com/huggingface/Math-Verify) | Equivalence checking for maths answers |
| verl: Volcano Engine Reinforcement Learning for LLMs | ByteDance Seed, 2024 | [github.com/volcengine/verl](https://github.com/volcengine/verl) | Scaling beyond one GPU |
| OpenRLHF | OpenRLHF team, 2024 | [github.com/OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | Ray + vLLM RL framework |
| Language Model Evaluation Harness | EleutherAI, 2023 | [github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Standardised evaluation |
