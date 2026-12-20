---
title: "Step 18 — Learning from Preferences: RLHF & DPO"
description: "Pathway step 18. Turning “people prefer this answer” into a training signal. Preference data and the Bradley–Terry model; reward models; the RLHF recipe (SFT → reward model → PPO with a KL penalty); reward hacking and over-optimisation; DPO, which reaches the same optimum without a reward model; the direct-alignment family; and AI feedback (RLAIF, Constitutional AI)."
---

[← Back to Contents](./README.md)

# Learning from Preferences: RLHF & DPO

> **The one-sentence version:** People can’t write a formula for “a good answer”, but they can say which of two answers is better; RLHF fits a reward model to those comparisons and optimises it with PPO on a KL leash, and DPO shows that the same optimum can be reached by training directly on the comparisons — no reward model, no RL loop.

{% include stepkit.html %}

## Comparisons, not scores

Step 17 left us needing *r*(*x*, *y*). For a maths problem with a known answer that is easy (Step 19). For “helpful, honest, harmless”, nobody can write it down, and asking people for absolute scores — “rate this 1 to 10” — gives noisy, inconsistent numbers: one rater’s 7 is another’s 4. Comparisons are much more reliable. Show a rater two answers to the same prompt and ask which is better.

The result is <dfn id="c-preference-data">preference data</dfn>: triples (prompt *x*, chosen answer *y*<sub>w</sub>, rejected answer *y*<sub>l</sub>). The answers are usually sampled from the <span class="term" data-t="sft">SFT</span> model (or several models); the judgements come from people or, increasingly, from a strong model acting as judge. Public examples include Anthropic’s HH-RLHF and UltraFeedback.

## From comparisons to a reward: Bradley–Terry

To learn a reward from comparisons we need a model of how rewards produce preferences. The standard one is the <dfn id="c-bradley-terry">Bradley–Terry model</dfn> (1952), originally for ranking chess players and sports teams:

<div class="eq" markdown="1">
<span class="eq-k">The Bradley–Terry model</span>
P(*y*<sub>w</sub> ≻ *y*<sub>l</sub> ∣ *x*) = σ( *r*(*x*, *y*<sub>w</sub>) − *r*(*x*, *y*<sub>l</sub>) )
</div>

where σ is the logistic sigmoid. Only reward *differences* matter: a gap of 0 means a coin flip; a gap of 2 means the better answer wins about 88% of the time. Fitting *r* to data is then logistic regression on pairs: minimise −log σ(*r*(*x*, *y*<sub>w</sub>) − *r*(*x*, *y*<sub>l</sub>)).

<div class="lab" data-lab="bt" id="lab-bt"></div>

## The reward model

A <dfn id="c-reward-model">reward model</dfn> is a network trained with that loss to output a scalar score for a (prompt, answer) pair — in practice, a copy of the SFT language model with its vocabulary head replaced by a single linear output. Once trained, it turns any answer into a <span class="term" data-t="sequence-reward">sequence-level reward</span>: an automated stand-in for the human raters, cheap enough to score millions of RL rollouts.

## RLHF: the recipe that made ChatGPT

<dfn id="c-rlhf">RLHF</dfn> (reinforcement learning from human feedback) chains it together, in the form popularised by InstructGPT (Ouyang et al., 2022):

1. **SFT** on demonstrations (InstructGPT: about 13,000 prompts).
2. **Reward model** on comparisons (about 33,000 prompts, 4–9 ranked answers each).
3. **RL**: optimise the policy with <span class="term" data-t="ppo">PPO</span> to maximise the reward model’s score, with a <span class="term" data-t="kl-penalty">KL penalty</span> to the SFT model (about 31,000 prompts).

<figure class="plate"><div class="fig" data-fig="rlhf"><noscript>The InstructGPT recipe in three panels: SFT on human demonstrations; a reward model trained on human rankings; PPO maximising reward minus β times KL to the SFT model.</noscript></div><figcaption><b>The RLHF recipe.</b> Click each block. Four models are in play during stage 3: policy, reference, reward model and PPO’s critic.</figcaption></figure>

Labellers preferred the 1.3-billion-parameter InstructGPT model’s answers to those of the 175-billion-parameter GPT-3. The idea itself is older: Christiano et al. (2017) taught simulated robots and Atari agents from human comparisons of short video clips, and Stiennon et al. (2020) used it for summarisation. The cost is complexity: stage 3 holds four large models in memory — the policy, the frozen reference, the reward model, and PPO’s critic — and is notoriously finicky to tune.

## Reward hacking

A reward model is a learned proxy, trained on a limited sample of answers. RL is an optimiser, and optimisers find the proxy’s blind spots: answers the reward model scores highly that people would not prefer. This is <dfn id="c-reward-hacking">reward hacking</dfn> (over-optimisation), the LLM version of Goodhart’s law — and a close relative of the badly <span class="term" data-t="reward-shaping">shaped rewards</span> from Step 3 that agents exploited. Documented examples include ever-longer answers (raters and reward models tend to like length), sycophancy (agreeing with the user), confident tone regardless of correctness, and outright degenerate text.

The code makes a miniature version. Raters prefer correct answers. The reward model can’t check correctness — it only sees length — and in the SFT model’s answers longer ones did tend to be correct, so it learns “longer is better”. Then we optimise against it: sample *N* answers and keep the one the reward model likes best. Larger *N* means harder optimisation.

```python
import numpy as np

rng = np.random.default_rng(0)
p_correct = lambda L: 0.15 + 0.7 * np.exp(-((L - 300) / 100) ** 2)    # true quality peaks around 300 tokens
def sft_answers(n):                                                    # the SFT model's answers are ~200 tokens
    L = rng.normal(200, 80, n).clip(20, None)
    return L, rng.random(n) < p_correct(L)

# 5,000 preference pairs: raters prefer the CORRECT answer (Bradley-Terry with true reward 3 * correct)
La, ca = sft_answers(5000); Lb, cb = sft_answers(5000)
a_wins = rng.random(5000) < 1 / (1 + np.exp(-3 * (ca.astype(float) - cb)))

# reward model r(y) = w * length / 100: it cannot see correctness. Fit w with the Bradley-Terry loss.
w = 0.0
for _ in range(2000):
    gap = w * (La - Lb) / 100
    w -= np.mean((1 / (1 + np.exp(-gap)) - a_wins) * (La - Lb) / 100)  # gradient of -log sigma(r_w - r_l)
print(f"reward model learned: +{w:.2f} reward per 100 tokens of length\n")

print("   N   reward-model score   true accuracy of the chosen answer")
for N in [1, 4, 8, 16, 64, 256]:
    rm, acc = [], []
    for _ in range(2000):
        L, _ = sft_answers(N)
        best = np.argmax(w * L)                                        # optimise against the proxy
        rm.append(w * L[best] / 100); acc.append(p_correct(L[best]))
    print(f"{N:4d}   {np.mean(rm):10.2f}           {np.mean(acc):.2f}")
```

```text
reward model learned: +0.55 reward per 100 tokens of length

   N   reward-model score   true accuracy of the chosen answer
   1         1.11           0.45
   4         1.56           0.69
   8         1.72           0.72
  16         1.87           0.69
  64         2.14           0.49
 256         2.35           0.32
```

The proxy score rises steadily with optimisation pressure. True quality rises at first — the proxy is genuinely correlated with quality near where the data came from — then falls as the optimiser pushes into very long answers the reward model never learned to judge. Gao, Schulman and Hilton (2023) measured exactly this shape at scale, using a large “gold” reward model as the stand-in for people.

<figure class="plate"><div class="fig" data-fig="overopt"><noscript>Schematic curves: as optimisation against a learned reward model increases (KL from the reference grows), the proxy reward rises steadily while the gold reward rises and then falls.</noscript></div><figcaption><b>Over-optimisation.</b> Proxy reward keeps climbing; true quality peaks and then declines. The KL penalty decides how far along this curve you go.</figcaption></figure>

This is the deep reason for the KL penalty: it limits how far the policy can move from where the reward model’s judgements are trustworthy. Other defences: retrain the reward model on the new policy’s answers, use ensembles of reward models, cap or normalise length, and evaluate with held-out judges.

## DPO: skip the reward model

In 2023, Rafailov and colleagues noticed something in the closed form from Step 17. The KL-regularised optimum π\*(*y* ∣ *x*) ∝ π<sub>ref</sub>(*y* ∣ *x*) exp(*r*(*x*, *y*)/β) can be solved for the reward:

<div class="eq" markdown="1">
<span class="eq-k">Reward, written in terms of policies</span>
*r*(*x*, *y*) = β log [ π\*(*y* ∣ *x*) / π<sub>ref</sub>(*y* ∣ *x*) ] + (a term that depends only on *x*)
</div>

Substitute that into the Bradley–Terry loss. The *x*-only term cancels in the difference, and what remains is a loss on the policy itself:

<div class="eq" markdown="1">
<span class="eq-k">The DPO loss</span>
L<sub>DPO</sub>(θ) = −𝔼 [ log σ( β log π<sub>θ</sub>(*y*<sub>w</sub> ∣ *x*)/π<sub>ref</sub>(*y*<sub>w</sub> ∣ *x*) − β log π<sub>θ</sub>(*y*<sub>l</sub> ∣ *x*)/π<sub>ref</sub>(*y*<sub>l</sub> ∣ *x*) ) ]
</div>

That is <dfn id="c-dpo">DPO</dfn> (direct preference optimisation): a classification loss on preference pairs that raises the chosen answer’s log-probability relative to the <span class="term" data-t="reference-model">reference model</span> and lowers the rejected one’s. No reward model, no sampling, no critic, no PPO — just two forward passes (policy and reference) per pair and a supervised-style training loop. The policy *is* the reward model: β log(π<sub>θ</sub>/π<sub>ref</sub>) is its implicit reward.

<figure class="plate"><div class="fig" data-fig="dpo"><noscript>DPO replaces the reward model and RL loop with one loss on preference pairs, using the implicit reward β·log(π/π<sub>ref</sub>).</noscript></div><figcaption><b>From RLHF to DPO.</b> The reward model disappears into the policy.</figcaption></figure>

The claim that DPO and RLHF share an optimum can be checked. Using the four answers from Step 17, generate preferences from the true reward with Bradley–Terry, train a policy with the DPO loss alone, and compare it with RLHF’s closed-form answer:

```python
import numpy as np

pi_ref = np.array([0.25, 0.15, 0.45, 0.15]); reward = np.array([1.0, 0.7, -0.5, 0.9]); beta = 0.5
sig = lambda t: 1 / (1 + np.exp(-t))

# expected preference data: both answers sampled from pi_ref, the winner chosen by Bradley-Terry on the reward
pair_w = np.outer(pi_ref, pi_ref) * sig(reward[:, None] - reward[None, :])   # weight of "i chosen over j"
np.fill_diagonal(pair_w, 0)

z = np.log(pi_ref).copy()                                   # policy logits, initialised at the reference
for _ in range(20_000):
    pi = np.exp(z - z.max()); pi /= pi.sum()
    h = np.log(pi / pi_ref)                                 # DPO's log-ratio; beta * h is its implicit reward
    G = pair_w * (-beta) * sig(-beta * (h[:, None] - h[None, :]))   # d loss / d h for each pair
    grad_h = G.sum(1) - G.sum(0)                            # i as the chosen answer minus i as the rejected one
    z -= 2.0 * (grad_h - pi * grad_h.sum())                 # chain rule through the softmax
pi = np.exp(z - z.max()); pi /= pi.sum()

rlhf = pi_ref * np.exp(reward / beta); rlhf /= rlhf.sum()   # the RLHF optimum from Step 17
print("DPO, trained on preferences only:", np.round(pi, 3))
print("RLHF closed-form optimum:        ", np.round(rlhf, 3))
```

```text
DPO, trained on preferences only: [0.524 0.172 0.047 0.257]
RLHF closed-form optimum:         [0.524 0.172 0.047 0.257]
```

Same policy, with no reward model and no RL. In practice there are caveats. DPO is offline: it learns from a fixed set of pairs, usually generated by other models, so it cannot explore or see its own mistakes; several studies find well-tuned online RL (PPO, or online and iterative DPO) does better, especially on reasoning. And it tends to lower the probability of *both* chosen and rejected answers, the chosen one just less. But its simplicity made it the default first preference-tuning step — Llama 3, Tülu 3 and Zephyr all used it.

In TRL, the Hugging Face library for post-training, it is a few lines:

```python
# no-run: DPO with TRL and LoRA (illustrative; see Chapter 18 for the full recipe)
from datasets import load_dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

ds = load_dataset("trl-lib/ultrafeedback_binarized", split="train")    # columns: prompt, chosen, rejected
trainer = DPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    args=DPOConfig(output_dir="qwen-dpo", beta=0.1, learning_rate=5e-6, per_device_train_batch_size=4),
    train_dataset=ds,
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
)   # with a LoRA adapter, the reference model is the base model with the adapter switched off
trainer.train()
```

## The direct-alignment family

DPO started a family of <dfn id="c-direct-alignment">direct alignment</dfn> methods — offline losses on preference data that skip the explicit reward model:

- **IPO** (Azar et al., 2023) replaces the log-sigmoid with a squared loss, so the margin can’t grow without bound when preferences are deterministic.
- **KTO** (Ethayarajh et al., 2024) needs no pairs at all: just individual answers labelled desirable or undesirable, with a loss inspired by prospect theory.
- **ORPO** (Hong et al., 2024) folds preference learning into SFT with an odds-ratio term and no reference model.
- **SimPO** (Meng et al., 2024) uses length-normalised log-probabilities as the implicit reward and also drops the reference model.

## Feedback from AI

Human comparisons are slow and expensive. <dfn id="c-rlaif">RLAIF</dfn> (RL from AI feedback) uses a capable model as the judge instead. Anthropic’s Constitutional AI (Bai et al., 2022) wrote down a short list of principles — a “constitution” — and had a model critique and revise its own answers and then pick the better of two answers according to those principles; the AI preferences then trained the reward model. Google’s comparison (Lee et al., 2023) found RLAIF roughly matched RLHF on summarisation and dialogue. Today almost every pipeline mixes human and AI preferences, and “LLM-as-a-judge” is a standard evaluation tool — with the same reward-hacking caveats, since the judge is a proxy too.

<div class="callout ml"><span class="ct">ML brain</span>A reward model is a pairwise ranking model — RankNet with a transformer backbone — and its loss is binary cross-entropy on score differences. DPO is then a neat change of variables: instead of parameterising the reward and deriving the policy, parameterise the policy and read the reward off it. If you’ve used contrastive losses, DPO will feel familiar: push the log-likelihood ratio of the positive above the negative, with the reference model as the anchor. And reward hacking is overfitting with an adversary: the policy actively searches for the reward model’s generalisation errors.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>You can’t easily say how good a drawing is out of ten, but if I show you two drawings you can tell me which you like more. If you do that lots of times, a computer can learn what you like. Then the robot practises drawing to please that computer. But careful — if the computer secretly thinks “more colours = better”, the robot will start making messy rainbow drawings. So we tell the robot not to change its style too much.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>Preference data</b>: (prompt, chosen, rejected) — comparisons are more reliable than scores.</li>
<li><b>Bradley–Terry</b>: P(chosen ≻ rejected) = σ(r<sub>w</sub> − r<sub>l</sub>); fitting it is logistic regression on reward differences.</li>
<li>A <b>reward model</b> is an LM with a scalar head trained with that loss; <b>RLHF</b> = SFT → reward model → PPO with a KL penalty.</li>
<li><b>Reward hacking</b>: optimising a learned proxy finds its blind spots; true quality rises, then falls.</li>
<li><b>DPO</b> rewrites the reward as β log(π/π<sub>ref</sub>) and trains directly on pairs; same optimum, no RL loop. The <b>direct-alignment</b> family (IPO, KTO, ORPO, SimPO) varies the loss.</li>
<li><b>RLAIF</b> replaces human judges with an AI judge, often guided by a written constitution.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“We collected <b data-t="preference-data">preference data</b> — mostly <b data-t="rlaif">RLAIF</b> with a big judge model — and fitted a <b data-t="bradley-terry">Bradley–Terry</b> <b data-t="reward-model">reward model</b>. Full <b data-t="rlhf">RLHF</b> with PPO started <b data-t="reward-hacking">reward hacking</b> on length within a day, even with the KL penalty. So we switched to <b data-t="dpo">DPO</b>, and we’re trying the rest of the <b data-t="direct-alignment">direct alignment</b> family next — KTO, because half our data is thumbs-up/down.”</p><span class="oh-who">— an applied scientist, at a post-training stand-up</span></div>

## Key Takeaways

- Preferences are collected as comparisons; Bradley–Terry turns reward differences into win probabilities.
- RLHF learns a reward model from comparisons and optimises it with PPO under a KL penalty — powerful, but four models and many knobs.
- Any learned reward is a proxy; pushing too hard on it lowers true quality. The KL penalty limits how far you push.
- DPO reaches the RLHF optimum by training directly on preference pairs, using β log(π/π<sub>ref</sub>) as an implicit reward — simple and stable, but offline.
- AI judges (RLAIF, Constitutional AI) scale preference collection, and inherit the same proxy problem.

## Check Yourself

<details class="check"><summary>Under Bradley–Terry, two answers have rewards 1.5 and −0.5. What is the probability the first is preferred?</summary><p>σ(1.5 − (−0.5)) = σ(2) ≈ 0.88.</p></details>
<details class="check"><summary>In the reward-hacking experiment, why does true accuracy fall at large N while the reward-model score keeps rising?</summary><p>The reward model learned “longer is better” from data where length and correctness were correlated (answers around 200 tokens). Large N selects very long answers, far outside that data, where the correlation no longer holds.</p></details>
<details class="check"><summary>What plays the role of the reward model in DPO?</summary><p>The policy itself, through its implicit reward β log(π<sub>θ</sub>(y ∣ x)/π<sub>ref</sub>(y ∣ x)).</p></details>
<details class="check"><summary>Give one practical advantage and one limitation of DPO compared with PPO-based RLHF.</summary><p>Advantage: no reward model, no sampling or critic, a stable supervised-style loop with two models instead of four. Limitation: it is offline — it learns only from fixed pairs and cannot explore or learn from its own new outputs.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>Preferences are fuzzy. For maths and code, though, correctness can be checked by a program, and a checkable reward can’t be flattered. Step 19 shows how RL with verifiable rewards and GRPO taught models to reason — and how you would run it yourself.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons | Bradley & Terry, 1952 | [doi:10.2307/2334029](https://doi.org/10.2307/2334029) | The Bradley–Terry model |
| Deep Reinforcement Learning from Human Preferences | Christiano et al., 2017 | [arXiv:1706.03741](https://arxiv.org/abs/1706.03741) | Learning rewards from human comparisons |
| Learning to summarize from human feedback | Stiennon et al. / OpenAI, 2020 | [arXiv:2009.01325](https://arxiv.org/abs/2009.01325) | RLHF for language; reward models |
| Training language models to follow instructions with human feedback (InstructGPT) | Ouyang et al. / OpenAI, 2022 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | The RLHF recipe, dataset sizes, 1.3B vs 175B result |
| Training a Helpful and Harmless Assistant with RLHF | Bai et al. / Anthropic, 2022 | [arXiv:2204.05862](https://arxiv.org/abs/2204.05862) | HH-RLHF preference data |
| Scaling Laws for Reward Model Overoptimization | Gao, Schulman & Hilton, 2023 | [arXiv:2210.10760](https://arxiv.org/abs/2210.10760) | Proxy vs gold reward under optimisation |
| A Long Way to Go: Investigating Length Correlations in RLHF | Singhal, Goyal, Xu & Durrett, 2023 | [arXiv:2310.03716](https://arxiv.org/abs/2310.03716) | Length as a reward-hacking channel |
| Direct Preference Optimization | Rafailov et al., 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) | DPO and its derivation |
| A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO) | Azar et al., 2023 | [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) | IPO |
| KTO: Model Alignment as Prospect Theoretic Optimization | Ethayarajh et al., 2024 | [arXiv:2402.01306](https://arxiv.org/abs/2402.01306) | KTO |
| ORPO: Monolithic Preference Optimization without Reference Model | Hong, Lee & Thorne, 2024 | [arXiv:2403.07691](https://arxiv.org/abs/2403.07691) | ORPO |
| SimPO: Simple Preference Optimization with a Reference-Free Reward | Meng, Xia & Chen, 2024 | [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) | SimPO |
| Is DPO Superior to PPO for LLM Alignment? | Xu et al., 2024 | [arXiv:2404.10719](https://arxiv.org/abs/2404.10719) | Well-tuned PPO versus DPO |
| Constitutional AI: Harmlessness from AI Feedback | Bai et al. / Anthropic, 2022 | [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) | RLAIF with a constitution |
| RLAIF vs. RLHF | Lee et al. / Google, 2023 | [arXiv:2309.00267](https://arxiv.org/abs/2309.00267) | AI feedback compared with human feedback |
| UltraFeedback | Cui et al., 2023 | [arXiv:2310.01377](https://arxiv.org/abs/2310.01377) | A large AI-rated preference dataset |
| Zephyr: Direct Distillation of LM Alignment | Tunstall et al., 2023 | [arXiv:2310.16944](https://arxiv.org/abs/2310.16944) | DPO on UltraFeedback in practice |
| TRL | Hugging Face, 2024 | [github.com/huggingface/trl](https://github.com/huggingface/trl) | `DPOTrainer`, `RewardTrainer` |
| RLHF and DPO (this guide, Chapters 15–16) | divine-benevolence, 2026 | [Chapter 15](15_rlhf.md) | The same ideas at reference depth |
