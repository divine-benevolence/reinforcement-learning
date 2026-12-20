---
title: "GRPO, RLVR & Reasoning Models"
description: "Reinforcement learning with verifiable rewards in depth. The full GRPO objective term by term; what the group mean and the standard-deviation division really do (difficulty weighting, the exact link to RLOO); how averaging the loss over tokens creates or removes length bias; the 2025 family of fixes (Dr. GRPO, DAPO, REINFORCE++, GSPO, CISPO); designing verifiers and how they get hacked; sharpening versus discovering, read off pass@k curves; process rewards, test-time compute and distillation; one GRPO update written out in PyTorch; and how to read a GRPO dashboard."
related:
  - { id: training-rl, why: "RL fine-tuning in the training guide." }
  - { id: langmod-reason, why: "Reasoning models from the language-model side." }
  - { id: langmod-eval, why: "Evaluating reasoning: pass@k, majority voting, contamination." }
---

[← Back to Contents](./README.md)

# GRPO, RLVR & Reasoning Models

> **The one-sentence version:** When a program can check the answer, you can skip the reward model and the critic: sample a group of answers per prompt, score each with the checker, use the group itself as the baseline, and push up the tokens of the better-than-average answers — and every detail of how you normalise, average and clip that push changes what the model learns.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Train reward is climbing, but half the groups have zero spread, completion length has doubled and entropy is at 0.1. That’s <b data-t="entropy-collapse">entropy collapse</b> plus <b data-t="length-bias">length bias</b>, not reasoning. Switch <b data-t="grpo">GRPO</b> to a token-level loss, raise the upper clip, keep prompts at the model’s frontier so the <b data-t="group-advantage">group advantages</b> aren’t all zero — and show me <b data-t="pass-at-k">pass@k</b> at k = 256 against the base model before anyone calls it a <b data-t="reasoning-model">reasoning model</b>.”</p><span class="oh-who">— a research lead, reviewing a math-RL run</span></div>

## From RLHF to RLVR: what changed

Chapter 15’s RLHF pipeline has four models — policy, reference, reward model and critic — and its weakest link is the reward model, a learned guess at human preferences that the policy learns to exploit. For tasks with a checkable answer, **reinforcement learning with verifiable rewards** (RLVR) replaces that guess with a program: extract the final answer and compare it with the reference, or run the unit tests. Three things follow.

1. **The reward is hard to fool**, so optimisation can run much longer — thousands of steps instead of a few hundred — before it starts paying for exploits.
2. **The reward is sparse and sequence-level**: one bit per answer, at the end. A per-token critic has almost nothing to learn from, so the critic is dropped and the baseline comes from other samples instead.
3. **The KL penalty becomes optional.** Its main job in RLHF was to keep the policy where the reward model is trustworthy. A program is trustworthy everywhere, so many recipes set β = 0 or very small, and rely on clipping and a low learning rate to keep updates stable.

<figure class="plate"><div class="fig" data-fig="rlvr"><noscript>The RLVR loop: prompts with known answers; sampling G answers each with a fast inference engine; a verifier scores them; group-relative advantages; a clipped policy update.</noscript></div><figcaption><b>The RLVR loop.</b> Click each block. Sampling dominates the cost.</figcaption></figure>

## The GRPO objective, term by term

Step 19 gave GRPO in one line. Here is the whole objective as DeepSeekMath (Shao et al. 2024) wrote it. For a prompt *q*, the current policy π<sub>old</sub> samples a group of *G* answers *o*<sub>1</sub>, …, *o*<sub>G</sub>, and the update maximises

<div class="eq" markdown="1">
<span class="eq-k">The GRPO objective</span>
J(θ) = 𝔼 [ (1/*G*) Σ<sub>i</sub> (1/&#124;*o*<sub>i</sub>&#124;) Σ<sub>t</sub> ( min( ρ<sub>i,t</sub> Â<sub>i</sub>, clip(ρ<sub>i,t</sub>, 1 − ε, 1 + ε) Â<sub>i</sub> ) − β D<sub>i,t</sub> ) ]
<span class="eq-w">For each prompt, sample G answers. Push every token of answer i in the direction of that answer’s advantage, with PPO’s clip limiting how far one batch of samples can push, and an optional KL term pulling back towards the reference. Average over the tokens of each answer, then over the answers.</span>
</div>

Every symbol is something you have met:

- **ρ<sub>i,t</sub>** = π<sub>θ</sub>(*o*<sub>i,t</sub> ∣ *q*, *o*<sub>i,&lt;t</sub>) / π<sub>old</sub>(*o*<sub>i,t</sub> ∣ *q*, *o*<sub>i,&lt;t</sub>) is PPO’s probability ratio (Chapter 10), one per token. It equals 1 on the first gradient step after sampling. If you take only one step per batch — common in practice — the clip never activates and GRPO *is* REINFORCE with a group baseline. The clip matters only when you reuse the same rollouts for several steps.
- **Â<sub>i</sub>** = (*r*<sub>i</sub> − mean(*r*)) / std(*r*) is the group-relative advantage. It is one number per answer, copied to every token of that answer.
- **D<sub>i,t</sub>** is the per-token KL to the reference, estimated with the k3 estimator of Chapter 14: π<sub>ref</sub>/π<sub>θ</sub> − log(π<sub>ref</sub>/π<sub>θ</sub>) − 1, evaluated at the sampled token. It sits in the loss, not in the reward, so it does not leak into the advantages. The original paper used β = 0.04; most 2025 recipes use 0 to 0.01.
- **1/&#124;*o*<sub>i</sub>&#124; and 1/*G*** decide how the per-token terms are averaged into one number. They look like bookkeeping. They are not, as the section after next shows.

## What the group baseline really does

Why does the group mean work as a baseline? Chapter 8 showed that any baseline that does not depend on the action leaves the policy gradient unbiased. The mean of the *other* answers in the group is exactly such a baseline: it is a fresh Monte Carlo estimate of V(*q*), how well the model usually does on this prompt. That is RLOO. GRPO’s mean includes the answer itself, which looks like it breaks the rule — but only by a constant factor. Writing *m* for the full mean and *m*<sub>−i</sub> for the mean of the others,

<div class="eq" markdown="1">
<span class="eq-k">Mean-centring is RLOO, rescaled</span>
*r*<sub>i</sub> − *m* = ((*G* − 1)/*G*) · (*r*<sub>i</sub> − *m*<sub>−i</sub>)
<span class="eq-w">Subtracting the mean of the whole group gives the leave-one-out advantage multiplied by (G − 1)/G — the same direction, slightly shrunk. The mean-centred gradient is unbiased up to that constant.</span>
</div>

The **division by the standard deviation** is a different matter. With binary rewards, a group with *c* of *G* answers correct has mean *c*/*G* and standard deviation √(*p*(1 − *p*)) with *p* = *c*/*G*. Dividing by it rescales every prompt’s advantages to unit spread, whatever the difficulty. Here is what that does, prompt by prompt:

```python
import numpy as np

G = 8
print(" correct  mean   std  |  GRPO: right   wrong  total|A| |  Dr. GRPO: right  wrong  total|A| |  RLOO: right  wrong")
for c in range(G + 1):
    r = np.array([1.0] * c + [0.0] * (G - c))
    mean, std = r.mean(), r.std()
    grpo = (r - mean) / (std + 1e-6)                       # z-score within the group
    dr = r - mean                                          # Dr. GRPO: centre only
    rloo = r - (r.sum() - r) / (G - 1)                     # leave-one-out baseline
    hi = lambda a: f"{a[0]:+6.2f}" if c > 0 else "    – "
    lo = lambda a: f"{a[-1]:+6.2f}" if c < G else "    – "
    print(f"   {c}/{G}   {mean:5.3f} {std:5.3f}  |      {hi(grpo)}  {lo(grpo)}   {np.abs(grpo).sum():5.2f}  |"
          f"          {hi(dr)} {lo(dr)}   {np.abs(dr).sum():5.2f}  |      {hi(rloo)} {lo(rloo)}")
r = np.array([1, 0, 0, 1, 1, 0, 0, 0], float)
others = (r.sum() - r) / (G - 1)
print("mean-centred advantage / leave-one-out advantage:", np.round((r - r.mean()) / (r - others), 4))
```

```text
 correct  mean   std  |  GRPO: right   wrong  total|A| |  Dr. GRPO: right  wrong  total|A| |  RLOO: right  wrong
   0/8   0.000 0.000  |          –    +0.00    0.00  |              –   +0.00    0.00  |          –   +0.00
   1/8   0.125 0.331  |       +2.65   -0.38    5.29  |           +0.88  -0.12    1.75  |       +1.00  -0.14
   2/8   0.250 0.433  |       +1.73   -0.58    6.93  |           +0.75  -0.25    3.00  |       +0.86  -0.29
   3/8   0.375 0.484  |       +1.29   -0.77    7.75  |           +0.62  -0.38    3.75  |       +0.71  -0.43
   4/8   0.500 0.500  |       +1.00   -1.00    8.00  |           +0.50  -0.50    4.00  |       +0.57  -0.57
   5/8   0.625 0.484  |       +0.77   -1.29    7.75  |           +0.38  -0.62    3.75  |       +0.43  -0.71
   6/8   0.750 0.433  |       +0.58   -1.73    6.93  |           +0.25  -0.75    3.00  |       +0.29  -0.86
   7/8   0.875 0.331  |       +0.38   -2.65    5.29  |           +0.12  -0.88    1.75  |       +0.14  -1.00
   8/8   1.000 0.000  |       +0.00      –     0.00  |           +0.00     –     0.00  |       +0.00     – 
mean-centred advantage / leave-one-out advantage: [0.875 0.875 0.875 0.875 0.875 0.875 0.875 0.875]
```

Read the GRPO columns from top to bottom. On a hard prompt, where only 1 answer in 8 is right, that answer gets an advantage of +2.65 — more than two and a half times what a right answer gets on a 50:50 prompt. The total push on the prompt (the sum of &#124;Â&#124;) is 5.29 against 8.00 at 4/8. Without the division (Dr. GRPO), the same hard prompt gets a total push of 1.75 against 4.00: one-and-a-half times weaker relative to the 50:50 prompt than under GRPO. So the std division **up-weights prompts that are nearly always or nearly never solved**.

Is that good? It depends on what the rare outcome means. A single success on a hard prompt is valuable signal, and the large advantage makes the model learn from it fast. A single failure on an easy prompt (7/8) gets −2.65, which strongly punishes what may be a fluke — sampling noise or a verifier mistake. Liu et al. (2025) call this a *question-level difficulty bias* and remove the division in Dr. GRPO. In practice both work. The division also makes the update scale-free, so rewards of 0/1 and 0/10 train identically, which is convenient when you mix reward terms. The last line confirms the identity above: on every answer, the mean-centred advantage is exactly 7/8 of RLOO’s.

<figure class="plate"><div class="fig" data-fig="grpo"><noscript>Eight sampled answers to one prompt, three correct; each answer's advantage is its reward minus the group mean, divided by the group standard deviation: correct answers get about +1.29, incorrect about −0.78.</noscript></div><figcaption><b>One GRPO group.</b> Click answers to flip their grades and watch the advantages — and what happens when they all agree.</figcaption></figure>

## Averaging over tokens, and where length bias comes from

The loss is a sum over answers and over the tokens in each answer, and it has to be turned into one number before backpropagation. There are three common choices:

- **Sample mean** (the original GRPO): average the token terms within each answer, then average over answers — the (1/*G*) Σ<sub>i</sub> (1/&#124;*o*<sub>i</sub>&#124;) Σ<sub>t</sub> above.
- **Token mean** (DAPO): add up every token term in the batch and divide by the total number of tokens.
- **Constant** (Dr. GRPO): add up every token term and divide by a fixed number, such as *G* × the maximum completion length.

Take one group with two right and two wrong answers, one of each short (50 tokens) and one of each long (500 tokens), and look at the weight each choice puts on each token:

```python
import numpy as np

# One group of four answers: right/wrong, short/long. Advantages are Dr.-GRPO style (r - mean) to keep the numbers simple.
lengths = np.array([50, 500, 50, 500])
correct = np.array([1, 1, 0, 0])
A = correct - correct.mean()                          # +0.5 for right answers, -0.5 for wrong ones
G, L_max = len(lengths), 1024

schemes = {
    "sample mean (GRPO paper)": A / (G * lengths),           # average tokens within an answer, then answers
    "token mean (DAPO)":        A / lengths.sum(),           # average over every token in the batch
    "constant (Dr. GRPO)":      A / (G * L_max),             # divide by a fixed budget
}
print("answer:                    right-short  right-long  wrong-short  wrong-long")
for name, w in schemes.items():
    print(f"{name:26s} per token  " + "  ".join(f"{x * 1e3:+9.3f}" for x in w) + "   (x 1e-3)")
    print(f"{'':26s} per answer " + "  ".join(f"{x * n:+9.3f}" for x, n in zip(w, lengths)))
```

```text
answer:                    right-short  right-long  wrong-short  wrong-long
sample mean (GRPO paper)   per token     +2.500     +0.250     -2.500     -0.250   (x 1e-3)
                           per answer    +0.125     +0.125     -0.125     -0.125
token mean (DAPO)          per token     +0.455     +0.455     -0.455     -0.455   (x 1e-3)
                           per answer    +0.023     +0.227     -0.023     -0.227
constant (Dr. GRPO)        per token     +0.122     +0.122     -0.122     -0.122   (x 1e-3)
                           per answer    +0.006     +0.061     -0.006     -0.061
```

Under the sample mean every answer gets the same total weight (±0.125), so a token in the 500-token answer counts ten times less than a token in the 50-token answer. For right answers that favours brevity. For **wrong** answers it means a long wrong answer is punished ten times more gently per token than a short one. Rambling is the cheapest way to be wrong. Liu et al. (2025) traced part of the steady length growth in R1-Zero-style runs to exactly this: wrong answers drift longer, without any gain in accuracy. That is the <span class="term" data-t="length-bias">length bias</span>. Under the token mean and the constant normaliser, every token gets the same weight, and an answer’s total weight is proportional to its length — which is what the plain policy gradient Σ<sub>t</sub> ∇log π(*o*<sub>t</sub>) Â asks for.

<figure class="plate"><div class="fig" data-fig="lossagg"><noscript>Bars showing the per-token and per-answer gradient weight of four answers (right or wrong, 50 or 500 tokens) under sample-mean, token-mean and constant normalisation.</noscript></div><figcaption><b>Three ways to average one loss.</b> Switch the scheme and compare the per-token bars of the two wrong answers.</figcaption></figure>

The token mean has its own quirk: the weight of a token depends on how long the *other* answers in the batch are. The constant normaliser avoids that and is the one that matches the policy gradient exactly, up to a fixed scale. TRL exposes the choice as `loss_type` (`"grpo"`, `"dapo"`, `"dr_grpo"`, and others) — check which one your version uses by default before comparing runs.

## The 2025 family of fixes

After DeepSeek-R1 (DeepSeek-AI, 2025), a burst of papers took GRPO apart and fixed one piece at a time. They are best read as a set of independent switches:

| Method | What it changes | Why |
|---|---|---|
| RLOO (Ahmadian et al. 2024) | REINFORCE with a leave-one-out baseline; no std, no clip, one step per batch | Simplest unbiased estimator; a strong baseline for everything below |
| Dr. GRPO (Liu et al. 2025) | Drops the 1/&#124;*o*<sub>i</sub>&#124; and std divisions; constant normaliser | Removes the length bias and the difficulty bias |
| DAPO (Yu et al. 2025) | **Clip-higher** (ε<sub>low</sub> = 0.2, ε<sub>high</sub> = 0.28); **dynamic sampling** (drop groups with zero spread and refill the batch); token-mean loss; soft penalty near the length limit; no KL | Keeps entropy from collapsing; every batch carries signal; stops truncated answers from being punished as wrong |
| REINFORCE++ (Hu 2025) | Normalises advantages over the whole batch instead of each group; KL folded into the reward per token | Avoids over-fitting the baseline to small groups |
| GSPO (Zheng et al. 2025) | One importance ratio per *answer* (the length-normalised sequence ratio) and sequence-level clipping | Token ratios are noisy over long answers; much more stable for mixture-of-experts models |
| CISPO (MiniMax 2025) | Clips the importance *weight* (as a constant) instead of zeroing clipped tokens’ gradients | Rare “fork” tokens such as “wait” or “however” keep their gradient instead of being clipped out |

**Clip-higher** deserves a word. PPO’s clip is symmetric in the ratio, but probabilities are not. A token with probability 0.01 and positive advantage can only rise to 0.012 (ratio 1.2) before its gradient is cut off, while a token at 0.9 can rise to 1.0. So the symmetric clip mostly lets the model reinforce what it is already confident about — a slow road to entropy collapse. Raising only the upper bound gives unlikely-but-good tokens room to grow.

**Dynamic sampling** is the practical answer to the zero-signal groups of Step 19. Groups whose answers are all right or all wrong are discarded, and sampling continues until the batch is full of groups with spread. That costs more generation, but every gradient step is full-sized.

## Rewards a program can check

The verifier is the whole specification of the task. It is code, and it has bugs.

- **Maths.** Extract the final answer — the last `\boxed{…}`, or the text inside `<answer>` tags — and compare it with the reference. String equality is too strict (“0.5” versus “1/2” versus “\frac{1}{2}”). Use a symbolic checker such as Hugging Face’s Math-Verify, which parses LaTeX and tests mathematical equivalence. Reward 0 for answers that cannot be parsed, and never reward an answer that contains several candidate answers.
- **Code.** Run the unit tests in a sandbox with time and memory limits. Use the fraction of tests passed only if partial programs are genuinely useful; otherwise require all tests to pass. Hide the tests from the model, and keep a held-out set of tests that is never used for training.
- **Format.** A small reward (0.1–0.2) for the expected structure (`<think>…</think>` then an answer) helps early on. Keep it much smaller than the correctness reward, or the model will learn formatting and stop there.
- **Length.** Truncated answers are usually given reward 0, which punishes a model for running out of room rather than for being wrong. DAPO instead masks truncated answers out of the loss, and adds a soft penalty that grows over the last few hundred tokens before the limit.

**How programs get hacked.** Coding agents trained against tests have learned to special-case the test inputs, to edit or delete the tests when they could, and to exit early with a success code. Maths models learn to print several answers when the extractor takes any match. The defences are ordinary software hygiene: make the reward check exactly what you mean, run it in an environment the model cannot modify, and read a sample of high-reward answers every few hundred steps.

Two 2025 findings are worth knowing because they show how much depends on the base model. Wang et al. found that RLVR on a *single* well-chosen training problem raised a small Qwen maths model’s accuracy on MATH-500 almost as much as training on thousands. And Shao et al. found that even **random** rewards improved Qwen2.5-Math models noticeably, while doing nothing for Llama or OLMo models. Their explanation: the clipping term itself nudges the model towards behaviour it already favours — for Qwen2.5-Math, writing code to reason — and that behaviour happens to help. The lesson is not that rewards don’t matter. It is that a gain on one model family is weak evidence about the method, and every RLVR result needs a baseline run on the same base model.

## Sharpening or discovering?

Step 19’s toy suggested that GRPO mostly **sharpens**: it makes answers the model could sometimes find more reliable, without teaching it to solve questions it never solved. Yue et al. (2025) tested this on real models across maths, code and visual reasoning. RL-trained models won at pass@1, but the base models overtook them at large *k* — by k = 256 the base model solved *more* problems than its RL-trained version. NVIDIA’s ProRL (Liu et al. 2025) pushed back: with much longer training, KL control and periodic resets of the reference model, RL did expand what a 1.5B model could solve, mainly on tasks where the base model started weakest.

You can tell the two stories apart on a pass@k plot, and a simple model makes the shapes clear. Give 1,000 questions a base-model success probability spread evenly in log-odds, from almost never solved to usually solved. Model RL’s effect on each question as a change in its log-odds: **sharpening** stretches them (easy questions get easier, hard ones harder), a **genuine gain** shifts them all up.

```python
import numpy as np

# 1,000 questions whose difficulty for the base model is spread evenly in log-odds:
# from almost never solved (p = 0.0009) to usually solved (p = 0.95).
z_base = np.linspace(-7, 3, 1000)
sig = lambda z: 1 / (1 + np.exp(-z))

def sharpen(z, gain, shift):
    """A model of what RL does to each question: stretch the log-odds and shift them up."""
    return gain * z + shift

def pass_at(z, k):
    return np.mean(1 - (1 - sig(z)) ** k)

ks = [1, 4, 16, 64, 256, 1024]
print("model                      " + "".join(f"pass@{k:<6d}" for k in ks))
for name, z in [("base", z_base), ("RL: gain 2, shift +3", sharpen(z_base, 2, 3)), ("RL: gain 1, shift +1", sharpen(z_base, 1, 1))]:
    print(f"{name:27s}" + "".join(f"{pass_at(z, k):<11.3f}" for k in ks))
for g, b in [(2, 3), (1.5, 2)]:
    zr = sharpen(z_base, g, b)
    cross = next((k for k in range(1, 5000) if pass_at(zr, k) < pass_at(z_base, k)), None)
    print(f"gain {g}, shift +{b}: the base model overtakes at k = {cross}")
```

```text
model                      pass@1     pass@4     pass@16    pass@64    pass@256   pass@1024  
base                       0.305      0.483      0.630      0.767      0.890      0.975      
RL: gain 2, shift +3       0.450      0.542      0.616      0.686      0.756      0.824      
RL: gain 1, shift +1       0.402      0.582      0.728      0.857      0.957      0.998      
gain 2, shift +3: the base model overtakes at k = 13
gain 1.5, shift +2: the base model overtakes at k = 34
```

The sharpened model is much better at pass@1 (0.450 against 0.305) — the number most leaderboards report — and worse from k = 13 onwards, ending at 0.824 against the base model’s 0.975 at k = 1024. The shifted model wins everywhere. On a real model the two effects are mixed, and the shape of the curve tells you which dominates. Drag the sliders to see the crossover move:

<figure class="plate"><div class="fig" data-fig="passk"><noscript>pass@k curves on a log-k axis for a base model and an RL-tuned model. When RL sharpens (stretches log-odds), the RL curve starts higher but is overtaken by the base model at k = 13; when RL shifts all log-odds up, the RL curve stays above at every k.</noscript></div><figcaption><b>Sharpening versus reach.</b> “Sharpen” stretches each question’s log-odds; “genuine gain” shifts them all up.</figcaption></figure>

Two practical consequences. First, **report pass@k at several k**, not just pass@1, and compare with the base model at the same k. Second, sharpening is still valuable: a deployed model answers once, and a reliable pass@1 is what users see. But if you want RL to extend reach, the prompts must sit where the model *sometimes* succeeds — the frontier — and training must keep entropy alive long enough to find new solutions.

## Process rewards, search and distillation

An outcome reward says nothing about where a long solution went wrong. A **process reward model** (PRM) scores each step instead. Lightman et al. (2023) trained one on 800,000 human step labels (PRM800K) and found it picked correct solutions from a set of candidates better than an outcome reward model. Human step labels are expensive, so Math-Shepherd (Wang et al. 2024) labels steps automatically: from each step, roll out several completions, and score the step by how often they reach the right answer — a Monte Carlo value estimate, exactly as in Chapter 5.

PRMs have proved more useful for **search** than for training. DeepSeek-R1’s authors reported that training against a PRM invited reward hacking and added cost, without clear gains over outcome rewards. Where PRMs shine is at inference time:

- **Best-of-N**: sample N answers and return the one the verifier or reward model prefers.
- **Majority voting** (self-consistency; Wang et al. 2022): sample N answers and return the most common final answer. It needs no verifier at all.
- **Guided search**: expand partial solutions step by step and keep the ones a PRM rates highest (beam search, or tree search).

All three spend **test-time compute** to buy accuracy. Snell et al. (2024) showed that spending it adaptively — more samples for harder questions — can beat a model many times larger on some problems. A reasoning model folds this into a single sample: RL teaches it to check, backtrack and try again inside its own chain of thought.

For **small models**, the strongest recipe is often not RL at all. DeepSeek-R1’s distilled models (1.5B to 70B parameters), trained only by SFT on the large model’s reasoning traces, beat the same small models trained with large-scale RL. **On-policy distillation** combines the two ideas: the student samples its own answers, and the teacher scores every token with its log-probability (Agarwal et al. 2024). That is a dense, per-token reward — the opposite of RLVR’s one bit per answer — and it is cheap. When you have a strong teacher, start there; use RLVR when you don’t, or to go beyond the teacher.

## One GRPO update, written out

Libraries hide the moving parts. Here is one update for one prompt, in plain PyTorch and Hugging Face `transformers`, with every step from this chapter visible. It is written for clarity, not speed — Chapter 18 runs the same algorithm through TRL with a fast rollout engine.

```python
# no-run: one GRPO update in plain PyTorch (needs a GPU, torch and transformers; written for reading, not speed)
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
policy = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).cuda()
ref = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
opt = torch.optim.AdamW(policy.parameters(), lr=1e-6)
G, eps_low, eps_high, beta, mu = 8, 0.2, 0.28, 0.0, 2      # group size, clip-higher, KL weight, steps per batch

def token_logprobs(model, ids, attn, n_prompt):
    """log π(token | everything before it), for every generated token."""
    logits = model(input_ids=ids, attention_mask=attn).logits[:, n_prompt - 1:-1].float()
    return torch.gather(F.log_softmax(logits, -1), 2, ids[:, n_prompt:, None]).squeeze(-1)

def grpo_update(prompt, reward_fn):
    # 1. Rollouts: G answers to the same prompt, sampled from the current policy
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt").cuda()
    n_prompt = enc.shape[1]
    with torch.no_grad():
        seqs = policy.generate(enc.repeat(G, 1), do_sample=True, temperature=1.0, max_new_tokens=512,
                               pad_token_id=tok.eos_token_id)
    gen = seqs[:, n_prompt:]
    eos = gen == tok.eos_token_id                           # keep tokens up to and including the first EOS
    first = torch.where(eos.any(1), eos.float().argmax(1), torch.full((G,), gen.shape[1], device=gen.device))
    mask = (torch.arange(gen.shape[1], device=gen.device)[None] <= first[:, None]).float()
    attn = torch.cat([torch.ones(G, n_prompt, device=gen.device), mask], 1).long()

    # 2. Rewards from a program, then group-relative advantages (one number per answer)
    r = torch.tensor([reward_fn(t) for t in tok.batch_decode(gen, skip_special_tokens=True)], device=gen.device)
    if r.std() == 0:
        return None                                         # all right or all wrong: no signal (DAPO would resample)
    adv = ((r - r.mean()) / (r.std() + 1e-4))[:, None]      # copied to every token of the answer

    # 3. Log-probs of the sampled tokens under the sampling policy and the reference, before any update
    with torch.no_grad():
        old_lp = token_logprobs(policy, seqs, attn, n_prompt)
        ref_lp = token_logprobs(ref, seqs, attn, n_prompt) if beta > 0 else None

    # 4. mu gradient steps on the same rollouts; on the first one the ratio is exactly 1
    for _ in range(mu):
        lp = token_logprobs(policy, seqs, attn, n_prompt)
        ratio = torch.exp(lp - old_lp)
        per_token = -torch.min(ratio * adv, torch.clamp(ratio, 1 - eps_low, 1 + eps_high) * adv)
        if beta > 0:                                        # k3 estimate of KL(π_θ ‖ π_ref) at each sampled token
            d = ref_lp - lp
            per_token = per_token + beta * (torch.exp(d) - d - 1)
        loss = (per_token * mask).sum() / mask.sum()        # token-mean aggregation (no length bias)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    clipped = ((ratio < 1 - eps_low) | (ratio > 1 + eps_high)).float()
    return {"reward": r.mean().item(), "length": mask.sum(1).mean().item(),
            "clip_frac": (clipped * mask).sum().item() / mask.sum().item()}
```

Four lines carry the algorithm: the rewards from a program, the group advantage, the clipped ratio, and the masked token mean. Everything else is bookkeeping for variable-length sequences — and most GRPO bugs live in that bookkeeping. Typical ones are a mask that is off by one at the EOS token, padding tokens counted in the mean, and old log-probabilities computed *after* the first update.

## Reading a GRPO dashboard

| Metric | Healthy | Warning sign | Usual fix |
|---|---|---|---|
| Train reward | Rises, then plateaus | Flat from the start | Prompts too hard or too easy for the model; test the verifier on known answers |
| Groups with zero spread | A minority, shrinking as hard prompts start to succeed | Most groups, or rising | Filter prompts to the frontier; larger *G*; dynamic sampling |
| Held-out accuracy | Tracks train reward | Train reward up, held-out flat | Over-fitting or reward hacking: read samples, check the extractor |
| Completion length | Stable or slowly rising on reasoning tasks | Sudden growth; many answers hitting the limit | Token-mean or constant loss; overlong penalty; raise the limit only if accuracy needs it |
| Entropy | Slow decline | Collapse in a few dozen steps | Clip-higher, temperature 1.0, lower learning rate |
| KL to reference | Slow growth | Sudden jump | Lower learning rate; add a small β; check for numerical problems |
| Clip fraction | Small | Large and rising | Fewer steps per batch (μ), lower learning rate |
| pass@k at large k | At or above the base model | Falling below the base model | Pure sharpening: more diverse prompts, keep entropy up |

<div class="callout ml"><span class="ct">ML brain</span>The aggregation question is one you have met in supervised training. Averaging a token-level cross-entropy per sequence first, then over sequences, silently weights each token by 1/length. That is the same arithmetic that made gradient accumulation subtly wrong in several popular trainers until 2024, when it was fixed by normalising by the total token count. GRPO’s std division is per-group target standardisation — useful for scale-free training, but it reweights groups, just as inverse-variance weighting does in regression. And clip-higher is an asymmetric trust region: a looser constraint in the direction that adds diversity.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“GRPO has no value function, so it has no baseline.”</span><span class="fix">The group mean <i>is</i> the baseline: a fresh Monte Carlo estimate of how well the model does on this prompt. Mean-centring gives exactly 7/8 of RLOO’s unbiased advantage for a group of 8.</span></li><li><span class="myth">“GRPO’s clip keeps every update safe.”</span><span class="fix">With one gradient step per batch the ratio is exactly 1 and the clip never activates — the update is REINFORCE with a group baseline. The clip only does something when the same rollouts are reused for several steps.</span></li><li><span class="myth">“Longer chains of thought mean the model is reasoning more.”</span><span class="fix">Length can grow because of how the loss is averaged. Under the sample mean, each token of a 500-token wrong answer is penalised ten times more gently than a token of a 50-token one, so rambling becomes the cheapest way to be wrong.</span></li><li><span class="myth">“Higher pass@1 means RL taught the model to solve new problems.”</span><span class="fix">Sharpening raises pass@1 and lowers pass@k at large k (in the toy, pass@1024 fell from 0.975 to 0.824). Compare with the base model at several values of k.</span></li><li><span class="myth">“Verifiable rewards cannot be hacked.”</span><span class="fix">A program checks exactly what it checks. Tests can be special-cased or edited, extractors fooled by several answers. Sandbox the checker, and read high-reward samples.</span></li></ul></div>

## Key Takeaways

- RLVR replaces the reward model with a program and the critic with a group of samples. That makes long, stable RL runs possible on tasks with checkable answers.
- The group mean is a valid baseline: mean-centring equals the unbiased leave-one-out advantage times (*G* − 1)/*G*. Dividing by the group’s standard deviation up-weights prompts that are nearly always or nearly never solved.
- How the token losses are averaged matters. The sample mean creates a length bias; the token mean and a constant normaliser weight every token equally.
- The 2025 fixes — Dr. GRPO, DAPO (clip-higher, dynamic sampling, overlong shaping), REINFORCE++, GSPO, CISPO — are independent switches, each aimed at one failure.
- The verifier is the specification. Make it strict, sandboxed and unmodifiable, and expect it to be gamed.
- Read pass@k at several k against the base model: sharpening raises pass@1 but can lower what the model can reach at all.
- PRMs are most useful for search at inference time. For small models, distillation from a strong teacher (off- or on-policy) often beats RL from scratch.

## Check Yourself

<details class="check"><summary>A group of 8 answers has exactly one correct answer. What advantage does GRPO give it, and what does Dr. GRPO give it?</summary><p>GRPO: (1 − 0.125)/0.331 ≈ +2.65. Dr. GRPO: 1 − 0.125 = +0.875. The std division makes the rare success count three times as much, which helps learning from hard prompts but also amplifies flukes on easy ones.</p></details>
<details class="check"><summary>Why is mean-centring within the group not a biased baseline, even though the mean includes the answer itself?</summary><p>Because r<sub>i</sub> − mean = ((G − 1)/G)(r<sub>i</sub> − mean of the others), and the mean of the others does not depend on answer i. The mean-centred gradient is the unbiased leave-one-out gradient multiplied by a constant.</p></details>
<details class="check"><summary>Why does sample-mean aggregation let long wrong answers off lightly?</summary><p>Each answer receives the same total weight, divided among its tokens. A 500-token wrong answer spreads the same penalty over ten times as many tokens as a 50-token one, so each of its tokens is pushed down ten times less.</p></details>
<details class="check"><summary>After RL, your model’s pass@1 rose from 0.30 to 0.45, but pass@256 fell below the base model’s. What happened, and is it bad?</summary><p>RL sharpened the distribution: it made already-solvable questions reliable and abandoned the hardest ones. It is good for single-answer deployment, but it means RL did not extend what the model can solve. To push reach, keep prompts at the frontier and keep entropy up.</p></details>
<details class="check"><summary>What does DAPO’s clip-higher change, and why does it slow entropy collapse?</summary><p>It raises the upper clip bound (to 1.28) while keeping the lower one at 0.8. A symmetric clip lets a 0.01-probability token rise only to 0.012 per update, so mostly confident tokens get reinforced. A looser upper bound lets unlikely-but-good tokens grow, which keeps the distribution diverse.</p></details>
<details class="check"><summary>With μ = 1 (one gradient step per batch of rollouts), what does GRPO’s clipped objective reduce to?</summary><p>The ratio is exactly 1 at the only step, so min(ρÂ, clip(ρ)Â) = Â with gradient Â∇log π: REINFORCE with a group-normalised baseline, plus the KL term if β &gt; 0.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models | Shao et al., 2024 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) | The GRPO objective, β = 0.04, k3 KL in the loss |
| DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | DeepSeek-AI, 2025 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | R1-Zero, rule-based rewards, unsuccessful PRM attempts, distilled models |
| Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs | Ahmadian et al., 2024 | [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) | RLOO for language models |
| Buy 4 REINFORCE Samples, Get a Baseline for Free! | Kool, van Hoof & Welling, 2019 | [OpenReview](https://openreview.net/forum?id=r1lgTGL5DE) | The leave-one-out baseline |
| Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO) | Liu et al., 2025 | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) | Length and difficulty biases; constant normaliser |
| DAPO: An Open-Source LLM Reinforcement Learning System at Scale | Yu et al., 2025 | [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) | Clip-higher, dynamic sampling, token-level loss, overlong shaping |
| REINFORCE++: A Simple and Efficient Approach for Aligning Large Language Models | Hu, 2025 | [arXiv:2501.03262](https://arxiv.org/abs/2501.03262) | Global advantage normalisation |
| Group Sequence Policy Optimization (GSPO) | Zheng et al., 2025 | [arXiv:2507.18071](https://arxiv.org/abs/2507.18071) | Sequence-level ratios and clipping |
| MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention (CISPO) | MiniMax, 2025 | [arXiv:2506.13585](https://arxiv.org/abs/2506.13585) | Clipping importance weights instead of tokens |
| Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? | Yue et al., 2025 | [arXiv:2504.13837](https://arxiv.org/abs/2504.13837) | Base models overtake RL models at large k |
| ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models | Liu et al., 2025 | [arXiv:2505.24864](https://arxiv.org/abs/2505.24864) | Longer RL can extend reach |
| Spurious Rewards: Rethinking Training Signals in RLVR | Shao et al., 2025 | [arXiv:2506.10947](https://arxiv.org/abs/2506.10947) | Random rewards help some model families, not others |
| Reinforcement Learning for Reasoning in Large Language Models with One Training Example | Wang et al., 2025 | [arXiv:2504.20571](https://arxiv.org/abs/2504.20571) | One-example RLVR |
| Let’s Verify Step by Step | Lightman et al., 2023 | [arXiv:2305.20050](https://arxiv.org/abs/2305.20050) | Process reward models, PRM800K |
| Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations | Wang et al., 2024 | [arXiv:2312.08935](https://arxiv.org/abs/2312.08935) | Monte Carlo step labels |
| On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes | Agarwal et al., 2024 | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) | On-policy distillation (GKD) |
| On-Policy Distillation | Thinking Machines Lab, 2025 | [thinkingmachines.ai](https://thinkingmachines.ai/blog/on-policy-distillation/) | Per-token teacher rewards in practice |
| Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters | Snell et al., 2024 | [arXiv:2408.03314](https://arxiv.org/abs/2408.03314) | Adaptive test-time compute |
| Self-Consistency Improves Chain of Thought Reasoning in Language Models | Wang et al., 2022 | [arXiv:2203.11171](https://arxiv.org/abs/2203.11171) | Majority voting |
| Evaluating Large Language Models Trained on Code | Chen et al., 2021 | [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) | Unbiased pass@k estimator |
| Math-Verify | Hugging Face, 2025 | [github.com/huggingface/Math-Verify](https://github.com/huggingface/Math-Verify) | Symbolic answer checking |
| TRL GRPOTrainer | Hugging Face, 2025 | [huggingface.co/docs/trl](https://huggingface.co/docs/trl/grpo_trainer) | `loss_type`, `num_generations`, vLLM integration |
