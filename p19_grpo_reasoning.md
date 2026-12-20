---
title: "Step 19 — GRPO, Verifiable Rewards & Reasoning Models"
description: "Pathway step 19. RL with rewards a program can check. Group-relative advantages, GRPO and RLOO; best-of-N and process rewards; how reasoning models emerged; the failure modes — entropy collapse and length bias — and the engineering: rollout engines, pass@k evaluation and test-time compute. Ends with a TRL GRPO sketch for a small model."
---

[← Back to Contents](./README.md)

# GRPO, Verifiable Rewards & Reasoning Models

> **The one-sentence version:** For maths and code a program can check the answer, so sample a group of answers per question, reward the correct ones, score each answer against its own group’s average instead of training a critic, and apply PPO’s clipped update — that is GRPO, and run long enough on hard problems it taught language models to think at length before they answer.

{% include stepkit.html %}

## Rewards a program can check

Step 18’s reward model was a learned proxy, and proxies get hacked. For a large class of tasks there is something better: the answer can be *checked*. A maths problem has a known final number; code can be run against unit tests; a logic puzzle has a verifiable solution; an output format can be validated with a regular expression. A <dfn id="c-verifiable-reward">verifiable reward</dfn> is a <span class="term" data-t="sequence-reward">sequence-level reward</span> computed by a program — typically 1 for a correct final answer and 0 otherwise, plus perhaps a small bonus for the right format. Training with such rewards is called *RLVR* (RL with verifiable rewards). A program can’t be flattered, so <span class="term" data-t="reward-hacking">reward hacking</span> is much harder — though not impossible: models have learned to special-case unit tests or exploit lenient answer parsers.

Here is a real reward function of the kind you would use, run on four sample completions:

```python
import re

def correctness_reward(completion: str, gold: str) -> float:
    """1.0 if the number inside <answer>...</answer> equals the gold answer, else 0.0."""
    m = re.search(r"<answer>\s*([-+]?[\d,]*\.?\d+)\s*</answer>", completion)
    if m is None:
        return 0.0
    return 1.0 if float(m.group(1).replace(",", "")) == float(gold) else 0.0

def format_reward(completion: str) -> float:
    """A small bonus for reasoning inside <think> tags and then giving an answer."""
    return 0.2 if re.fullmatch(r"(?s)\s*<think>.+?</think>\s*<answer>.+?</answer>\s*", completion) else 0.0

gold = "51"
completions = [
    "<think>17 * 3 = 17 + 17 + 17 = 51</think> <answer>51</answer>",
    "<think>17 * 3 is about 50</think> <answer>50</answer>",
    "The answer is 51.",                                    # right number, but no answer tags: not parseable
    "<think>10*3 = 30, 7*3 = 21, total 51</think><answer>51.0</answer>",
]
for c in completions:
    print(f"correct={correctness_reward(c, gold):.0f}  format={format_reward(c):.1f}  | {c[:45]}")
```

```text
correct=1  format=0.2  | <think>17 * 3 = 17 + 17 + 17 = 51</think> <an
correct=0  format=0.2  | <think>17 * 3 is about 50</think> <answer>50<
correct=0  format=0.0  | The answer is 51.
correct=1  format=0.2  | <think>10*3 = 30, 7*3 = 21, total 51</think><
```

## Group-relative advantages

The policy gradient needs an advantage for each sampled answer. PPO in RLHF gets it from a critic — a second language model, as big as the policy, trained to predict the value of every partial answer. That is expensive, and with a single reward at the end the critic’s per-token values are hard to learn anyway.

The alternative is to let the data supply the <span class="term" data-t="baseline">baseline</span>. For each prompt, sample a *group* of *G* answers (*G* = 8 or 16 is typical) as <span class="term" data-t="rollout">rollouts</span>, score them all, and judge each answer against its own group:

<div class="eq" markdown="1">
<span class="eq-k">The group-relative advantage</span>
Âᵢ = ( *r*ᵢ − mean(*r*₁ … *r*<sub>G</sub>) ) / std(*r*₁ … *r*<sub>G</sub>)
</div>

That is a <dfn id="c-group-advantage">group-relative advantage</dfn>: the group mean is a Monte Carlo estimate of how well the model usually does on *this* prompt — exactly what a value function would predict. Every token of answer *i* gets the same advantage Âᵢ.

<figure class="plate"><div class="fig" data-fig="grpo"><noscript>Eight sampled answers to one prompt, three correct; each answer's advantage is its reward minus the group mean, divided by the group standard deviation: correct answers get about +1.29, incorrect about −0.78.</noscript></div><figcaption><b>One GRPO group.</b> Click answers to mark them right or wrong. If all eight get the same reward, every advantage is zero and the prompt teaches nothing.</figcaption></figure>

## GRPO and RLOO

<dfn id="c-grpo">GRPO</dfn> (group relative policy optimisation; Shao et al., DeepSeekMath, 2024) combines those group advantages with <span class="term" data-t="ppo">PPO</span>’s clipped objective, applied per token, and drops the critic entirely. A <span class="term" data-t="kl-penalty">KL penalty</span> to the reference model can be added directly to the loss (the original used β = 0.04); many recent recipes set it to zero or very small. Each iteration: sample *G* answers for each prompt in a batch, score them with the verifier, compute group advantages, take a few clipped gradient steps, repeat. Two models in memory instead of four, and LoRA can make the reference free.

<dfn id="c-rloo">RLOO</dfn> (REINFORCE leave-one-out; Kool et al., 2019; Ahmadian et al., 2024) is the simplest relative: plain <span class="term" data-t="reinforce">REINFORCE</span> where each answer’s baseline is the mean reward of the *other* *G* − 1 answers. Leaving the answer itself out makes the baseline independent of the answer, so the gradient stays exactly unbiased. Variants differ in small but consequential ways; *Dr. GRPO* (Liu et al., 2025) argued that dividing by the group’s standard deviation over-weights very easy and very hard prompts, and dropped it:

```python
import numpy as np

rewards = np.array([1, 0, 0, 1, 1, 0, 0, 0], dtype=float)   # 8 answers to one prompt, 3 correct
G = len(rewards)

grpo   = (rewards - rewards.mean()) / (rewards.std() + 1e-6)          # GRPO: z-score within the group
dr     = rewards - rewards.mean()                                     # Dr. GRPO: no division by the std
rloo   = rewards - (rewards.sum() - rewards) / (G - 1)                # RLOO: mean of the OTHER answers

print("rewards  ", rewards.astype(int))
print("GRPO     ", np.round(grpo, 3))
print("Dr. GRPO ", np.round(dr, 3))
print("RLOO     ", np.round(rloo, 3))
print("all correct -> GRPO advantages:", np.round((np.ones(G) - 1) / (np.ones(G).std() + 1e-6), 3))
```

```text
rewards   [1 0 0 1 1 0 0 0]
GRPO      [ 1.291 -0.775 -0.775  1.291  1.291 -0.775 -0.775 -0.775]
Dr. GRPO  [ 0.625 -0.375 -0.375  0.625  0.625 -0.375 -0.375 -0.375]
RLOO      [ 0.714 -0.429 -0.429  0.714  0.714 -0.429 -0.429 -0.429]
all correct -> GRPO advantages: [0. 0. 0. 0. 0. 0. 0. 0.]
```

<div class="lab" data-lab="grpo" id="lab-grpo"></div>

The last line is the most important practical fact about group methods: if every answer in a group gets the same reward — all right or all wrong — every advantage is zero and that prompt contributes nothing. Prompts that are too easy or too hard for the current model are wasted compute, which is why pipelines filter for prompts the model solves sometimes but not always (DAPO calls this *dynamic sampling*).

<figure class="plate"><div class="fig" data-fig="rlvr"><noscript>The RLVR loop: prompts with known answers; sampling G answers each with a fast inference engine; a verifier scores them; group-relative advantages; a clipped policy update.</noscript></div><figcaption><b>The RLVR loop.</b> Click each block. Sampling dominates the cost.</figcaption></figure>

## Two older tools: pick the best, reward the steps

The simplest way to use a verifier or reward model needs no training at all: sample *N* answers and keep the one that scores best. That is <dfn id="c-best-of-n">best-of-N</dfn> sampling (also called rejection sampling). It is a strong baseline, a way to build SFT data from a model’s own best outputs (“rejection-sampling fine-tuning”, STaR, expert iteration), and — as Step 18’s experiment showed — a way to over-optimise a learned reward if *N* gets large.

Outcome rewards say nothing about *where* a long solution went wrong — the <span class="term" data-t="credit-assignment">credit-assignment</span> problem at its worst. A <dfn id="c-process-reward">process reward model (PRM)</dfn> scores each intermediate step instead. OpenAI’s “Let’s Verify Step by Step” (Lightman et al., 2023) trained one on 800,000 human step labels and found it picked correct solutions far better than an outcome reward model did. PRMs are excellent for reranking at test time; as RL rewards they have proved harder to use — DeepSeek’s R1 report lists them among approaches that did not pay off at scale, partly because the policy learns to game the step scorer.

## How reasoning models emerged

In September 2024, OpenAI’s o1 showed that a model trained with large-scale RL to produce a long chain of thought before answering improved steadily with more RL training *and* with more thinking at inference time. In January 2025, DeepSeek-R1 published how. Its R1-Zero experiment applied GRPO directly to a base model with only rule-based rewards — answer correctness and a `<think>…</think>` format — and no SFT. Over training, responses grew from hundreds to thousands of tokens and the model began, on its own, to re-check its work, try alternative approaches and backtrack (“wait, let me reconsider…”). The final R1 added a small “cold-start” SFT set for readability and further SFT and RL stages for general ability.

A <dfn id="c-reasoning-model">reasoning model</dfn>, then, is an LLM trained — mostly with RL on verifiable tasks — to generate an extended chain of thought before its answer, and to use that thinking productively. Smaller models also get reasoning ability cheaply by SFT on a reasoning model’s outputs (distillation), which for small models often works better than RL from scratch.

Here is GRPO’s core dynamic in a toy you can run. Three hundred “questions”, each with twelve possible answers of which one is correct; the base policy finds the right answer easily on some questions and almost never on others. Each question has its own table of logits — no generalisation between questions — and we train with group-normalised advantages:

```python
import numpy as np

rng = np.random.default_rng(0)
P, V, G = 300, 12, 8                                       # questions, possible answers each, group size
correct = rng.integers(V, size=P)
logits = rng.normal(0, 1, (P, V))
logits[np.arange(P), correct] += rng.uniform(-4, 2.5, P)   # some questions easy for the base model, some hard
base = logits.copy()
softmax = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)

def report(z, tag):
    p = softmax(z); pc = p[np.arange(P), correct]
    pass_at = lambda k: np.mean(1 - (1 - pc) ** k)         # chance that at least 1 of k samples is correct
    entropy = -(p * np.log(p)).sum(-1).mean()
    kl = (p * (np.log(p) - np.log(softmax(base)))).sum(-1).mean()
    print(f"{tag}  pass@1 {pass_at(1):.2f}   pass@8 {pass_at(8):.2f}   pass@64 {pass_at(64):.2f}   "
          f"entropy {entropy:.2f}   KL from base {kl:.2f}")

report(logits, "before GRPO:")
zero_signal = []
for step in range(300):
    batch, empty = rng.choice(P, 32, replace=False), 0
    for q in batch:
        p = softmax(logits[q]); answers = rng.choice(V, G, p=p)
        r = (answers == correct[q]).astype(float)           # verifiable reward
        if r.std() == 0:                                    # all right or all wrong: zero advantage
            empty += 1; continue
        adv = (r - r.mean()) / r.std()
        grad = sum(A * (np.eye(V)[a] - p) for a, A in zip(answers, adv))
        logits[q] += 0.5 * grad / G
    zero_signal.append(empty / 32)
report(logits, "after GRPO: ")
print(f"share of groups with zero signal: {np.mean(zero_signal[:10]):.0%} at the start, {np.mean(zero_signal[-10:]):.0%} at the end")
```

```text
before GRPO:  pass@1 0.09   pass@8 0.36   pass@64 0.68   entropy 2.04   KL from base 0.00
after GRPO:   pass@1 0.52   pass@8 0.62   pass@64 0.74   entropy 1.16   KL from base 0.97
share of groups with zero signal: 64% at the start, 74% at the end
```

Three lessons, each of which holds for real models too. Pass@1 rises a lot, but pass@64 — “can the model solve it at all in 64 tries?” — moves only a little: GRPO mostly *sharpens* answers the model could already sometimes find, and a question it never solves gives it nothing to learn from. (Real networks do generalise between questions, so RL can extend their reach somewhat; whether it does so much beyond the base model’s pass@k is an active debate.) Entropy falls and the KL from the base grows: sharpening is what RL does. And most groups carry no signal, more so as the easy questions saturate.

## What goes wrong

Two failure modes come up in almost every GRPO run.

<dfn id="c-entropy-collapse">Entropy collapse</dfn>: the policy’s token entropy drops fast early in training, the model stops exploring alternative solutions, and reward plateaus. It is the LLM version of the premature collapse the <span class="term" data-t="entropy-bonus">entropy bonus</span> was meant to prevent. Remedies include a higher sampling temperature, a small entropy bonus, and DAPO’s “clip-higher” — a larger upper clip (ε<sub>high</sub> ≈ 0.28) than lower clip (0.2), so unlikely tokens that turn out well can gain probability faster.

<dfn id="c-length-bias">Length bias</dfn>: the original GRPO loss averages each answer’s token losses before averaging over the group, so every answer counts equally regardless of length. For a wrong answer with a negative advantage, a longer answer then spreads the same penalty over more tokens — so long wrong answers are punished less per token, and lengths can balloon without any gain in accuracy. Dr. GRPO and DAPO fix this by normalising by a constant or by the total number of tokens in the batch. (Some length growth is genuine — harder problems need more thinking — so watch accuracy and length together.)

## The engineering: rollouts, evaluation, inference

In LLM RL, generating the answers takes most of the time: *G* long answers per prompt, token by token. Training frameworks therefore pair the trainer with a <dfn id="c-rollout-engine">rollout engine</dfn> — a fast inference server such as vLLM or SGLang, with continuous batching and paged KV caches — that generates samples from the current policy, while the trainer computes losses; updated weights are pushed to the engine after each step. With small models on one GPU, the two share the device.

To evaluate a model with a verifier, sample *n* answers per problem and report <dfn id="c-pass-at-k">pass@k</dfn>: the probability that at least one of *k* samples is correct. With *c* correct out of *n* samples, the unbiased estimate (Chen et al., 2021) is 1 − C(*n* − *c*, *k*) / C(*n*, *k*). Pass@1 measures reliability; pass@k for large *k* measures what the model can reach at all — the distinction the toy above made visible.

```python
from math import comb

def pass_at_k(n, c, k):
    """Unbiased pass@k from n samples of which c are correct (Chen et al., 2021)."""
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)

for c in [1, 4, 12]:
    print(f"{c:2d} correct out of 16 samples:  pass@1 {pass_at_k(16, c, 1):.3f}   "
          f"pass@4 {pass_at_k(16, c, 4):.3f}   pass@16 {pass_at_k(16, c, 16):.3f}")
```

```text
 1 correct out of 16 samples:  pass@1 0.062   pass@4 0.250   pass@16 1.000
 4 correct out of 16 samples:  pass@1 0.250   pass@4 0.728   pass@16 1.000
12 correct out of 16 samples:  pass@1 0.750   pass@4 0.999   pass@16 1.000
```

Finally, reasoning models made a new axis explicit: <dfn id="c-test-time-compute">test-time compute</dfn>. Accuracy can be bought at inference time by thinking longer, sampling several answers and taking a majority vote (self-consistency), or running best-of-*N* with a verifier or PRM. Snell et al. (2024) found that spending test-time compute well can beat a much larger model on some problems. RL on verifiable rewards is, in effect, training the model to use its own test-time compute productively.

## Running it yourself

This is what the GRPO loop looks like in TRL for a small model on GSM8K grade-school maths. Chapter 18 turns it into a complete recipe with SFT and DPO stages, evaluation and hyperparameters.

```python
# no-run: GRPO with TRL on GSM8K (illustrative; needs a GPU, torch, transformers, trl, peft, and vllm for fast rollouts)
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

SYSTEM = "Think step by step inside <think></think>, then give only the final number inside <answer></answer>."
def to_prompt(ex):
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["question"]}],
            "gold": ex["answer"].split("####")[-1].strip().replace(",", "")}
train = load_dataset("openai/gsm8k", "main", split="train").map(to_prompt)

def correctness(completions, gold, **kwargs):              # extra dataset columns arrive as keyword arguments
    out = []
    for c, g in zip(completions, gold):
        m = re.search(r"<answer>\s*([-+]?[\d,]*\.?\d+)\s*</answer>", c[0]["content"])
        out.append(1.0 if m and float(m.group(1).replace(",", "")) == float(g) else 0.0)
    return out

def formatting(completions, **kwargs):
    return [0.2 if re.search(r"(?s)<think>.+?</think>\s*<answer>.+?</answer>", c[0]["content"]) else 0.0
            for c in completions]

args = GRPOConfig(
    output_dir="qwen-grpo-gsm8k",
    num_generations=8,                 # G: answers per prompt
    max_completion_length=512,
    temperature=1.0,                   # keep sampling diverse: guards against entropy collapse
    beta=0.0,                          # KL penalty weight; try 0.01-0.04 if the model drifts
    learning_rate=1e-5, per_device_train_batch_size=8, gradient_accumulation_steps=4,
    logging_steps=10, use_vllm=True,   # vLLM as the rollout engine
)
trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=[correctness, formatting],
    args=args, train_dataset=train,
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.train()                        # watch: reward, completion length, entropy, KL, and zero-std group fraction
```

<div class="callout ml"><span class="ct">ML brain</span>GRPO’s group z-score is batch normalisation of rewards within a prompt: it makes the update scale-free and centres it, the same way you would normalise a regression target. RLOO is the unbiased, leave-one-out version of the same control variate. The “sharpening” result connects to something you know from distillation: RL on verifiable rewards largely concentrates probability on solutions already in the model’s distribution, which is why distilling a strong reasoner’s outputs into a small model (SFT) is often more effective than RL from scratch at small scale — and why RL after a short distillation stage works best.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>A teacher gives you a maths question and you answer it eight different ways. The teacher only says “right” or “wrong” for each. You do more of whatever the right answers had in common and less of what the wrong ones did. After lots of practice you learn to work things out slowly and check your steps — because that is what the right answers kept doing.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>A <b>verifiable reward</b> is computed by a program (answer check, unit tests, format) — much harder to hack than a reward model.</li>
<li><b>Group-relative advantages</b> compare each answer with the others for the same prompt; <b>GRPO</b> = group advantages + PPO’s clip, no critic; <b>RLOO</b> = REINFORCE with a leave-one-out baseline.</li>
<li>Groups where every answer scores the same carry no signal; filter prompts to the model’s frontier.</li>
<li><b>Best-of-N</b> picks the best of N samples; a <b>process reward</b> model scores steps rather than outcomes.</li>
<li><b>Reasoning models</b> (o1, DeepSeek-R1) emerged from long RL on verifiable tasks; RL mostly sharpens what the model can already sometimes do.</li>
<li>Watch for <b>entropy collapse</b> and <b>length bias</b>; generation runs on a <b>rollout engine</b>; evaluate with <b>pass@k</b>; reasoning trades <b>test-time compute</b> for accuracy.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“It’s plain <b data-t="grpo">GRPO</b> with a <b data-t="verifiable-reward">verifiable reward</b> on GSM8K — <b data-t="group-advantage">group advantages</b> over eight samples, vLLM as the <b data-t="rollout-engine">rollout engine</b>. <b data-t="pass-at-k">Pass@1</b> went from 31 to 52, but pass@64 hardly moved, and we’re seeing <b data-t="entropy-collapse">entropy collapse</b> plus some <b data-t="length-bias">length bias</b>. Next: clip-higher, try <b data-t="rloo">RLOO</b>, and compare against <b data-t="best-of-n">best-of-N</b> with a <b data-t="process-reward">PRM</b> — if <b data-t="test-time-compute">test-time compute</b> gets us there, we may not need a <b data-t="reasoning-model">reasoning model</b> at all.”</p><span class="oh-who">— a researcher, presenting a weekly update (numbers illustrative)</span></div>

## Key Takeaways

- Verifiable rewards (answer checks, tests, format rules) make RL on reasoning tasks practical and hard to hack.
- GRPO replaces PPO’s critic with a group baseline: sample G answers per prompt, z-score their rewards, clip-update every token with its answer’s advantage. RLOO is the unbiased leave-one-out cousin.
- Prompts the model always or never solves give zero advantage; keep the data at the model’s frontier.
- RL raises pass@1 mostly by sharpening; check pass@k too. Watch entropy, response length, KL and the zero-signal fraction.
- Sampling dominates cost: pair the trainer with an inference engine. Test-time compute (longer thinking, voting, best-of-N) is a second lever on accuracy.

## Check Yourself

<details class="check"><summary>Eight answers get rewards [1, 1, 1, 1, 1, 1, 1, 0]. Which answer gets the largest-magnitude GRPO advantage, and what sign?</summary><p>The single wrong answer, with a large negative advantage (about −2.65): mean 0.875, std ≈ 0.331, so (0 − 0.875)/0.331 ≈ −2.65. Each correct answer gets about +0.38.</p></details>
<details class="check"><summary>Why does GRPO not need a critic?</summary><p>The group mean of rewards for the same prompt is a Monte Carlo estimate of the expected reward from that prompt — exactly the baseline a value function would provide.</p></details>
<details class="check"><summary>Your GRPO run’s pass@1 rose from 40% to 60%, but pass@64 stayed at 85%. What does that suggest?</summary><p>RL mostly made the model more reliable at problems it could already sometimes solve (sharpening), rather than teaching it to solve new ones.</p></details>
<details class="check"><summary>Why can a per-answer averaged loss let wrong answers grow longer?</summary><p>Each answer’s loss is averaged over its own tokens, so a long wrong answer spreads the same negative advantage over more tokens and each token is penalised less. Normalising by a constant or the total token count removes the bias.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>Leg E is complete: you have every idea needed to post-train a small language model with SFT, DPO and GRPO. Leg F returns to your daily work — convolutional networks. Step 20 shows how CNNs work inside RL agents, and how RL is used to train, search for and compress vision models.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| DeepSeekMath: Pushing the Limits of Mathematical Reasoning | Shao et al. / DeepSeek, 2024 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) | GRPO |
| DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL | DeepSeek-AI, 2025 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | R1-Zero, R1, rule-based rewards, unsuccessful PRM/MCTS attempts, distillation |
| Learning to Reason with LLMs (o1) | OpenAI, 2024 | [openai.com](https://openai.com/index/learning-to-reason-with-llms/) | Train-time and test-time compute scaling for reasoning |
| Tülu 3 | Lambert et al. / AI2, 2024 | [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) | RLVR |
| Buy 4 REINFORCE Samples, Get a Baseline for Free! | Kool, van Hoof & Welling, 2019 | [OpenReview](https://openreview.net/forum?id=r1lgTGL5DE) | The leave-one-out baseline |
| Back to Basics: Revisiting REINFORCE Style Optimization for RLHF (RLOO) | Ahmadian et al. / Cohere, 2024 | [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) | RLOO for LLMs |
| Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO) | Liu et al., 2025 | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) | Std and length normalisation biases |
| DAPO: An Open-Source LLM RL System at Scale | Yu et al. / ByteDance Seed, 2025 | [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) | Clip-higher, dynamic sampling, token-level loss |
| Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? | Yue et al., 2025 | [arXiv:2504.13837](https://arxiv.org/abs/2504.13837) | Pass@k: RL sharpens more than it expands |
| The Entropy Mechanism of RL for Reasoning Language Models | Cui et al., 2025 | [arXiv:2505.22617](https://arxiv.org/abs/2505.22617) | Entropy collapse |
| Let’s Verify Step by Step | Lightman et al. / OpenAI, 2023 | [arXiv:2305.20050](https://arxiv.org/abs/2305.20050) | Process reward models, PRM800K |
| STaR: Bootstrapping Reasoning With Reasoning | Zelikman, Wu, Mu & Goodman, 2022 | [arXiv:2203.14465](https://arxiv.org/abs/2203.14465) | Rejection-sampling fine-tuning on self-generated rationales |
| Evaluating Large Language Models Trained on Code (Codex) | Chen et al. / OpenAI, 2021 | [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) | The unbiased pass@k estimator |
| Self-Consistency Improves Chain of Thought Reasoning | Wang et al., 2022 | [arXiv:2203.11171](https://arxiv.org/abs/2203.11171) | Majority voting as test-time compute |
| Scaling LLM Test-Time Compute Optimally | Snell, Lee, Xu & Kumar, 2024 | [arXiv:2408.03314](https://arxiv.org/abs/2408.03314) | Test-time compute versus model size |
| Efficient Memory Management for LLM Serving with PagedAttention (vLLM) | Kwon et al., 2023 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | The rollout engine |
| Training Verifiers to Solve Math Word Problems (GSM8K) | Cobbe et al. / OpenAI, 2021 | [arXiv:2110.14168](https://arxiv.org/abs/2110.14168) | The GSM8K dataset |
| TRL GRPOTrainer | Hugging Face, 2025 | [huggingface.co/docs/trl](https://huggingface.co/docs/trl/main/en/grpo_trainer) | GRPO configuration and reward-function interface |
| GRPO and reasoning (this guide, Chapters 17–18) | divine-benevolence, 2026 | [Chapter 17](17_grpo_reasoning.md) | The same ideas at reference depth, and the full recipe |
