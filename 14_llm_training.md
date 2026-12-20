---
title: "How LLMs Are Trained: Where RL Fits"
description: "The full training pipeline of a modern language model — pre-training, mid-training, supervised fine-tuning, preference optimisation, RL with verifiable rewards, distillation — and the precise sense in which a language model is a policy. The token-level MDP and the bandit view; the KL-regularised objective and its closed-form optimum; estimating KL from samples (k1, k2, k3) and where the penalty goes; sampling settings that keep RL on-policy; memory budgets, LoRA arithmetic and the reference model for free; and the systems shape of an RL run."
related:
  - { id: langmod, why: "The language-modelling guide covers the architecture and pre-training this chapter builds on." }
  - { id: langmod-pretrain, why: "Pre-training at scale in depth." }
  - { id: training-sft, why: "Supervised fine-tuning, the stage before RL." }
  - { id: mo-lora, why: "LoRA and QLoRA in depth." }
---

[← Back to Contents](./README.md)

# How LLMs Are Trained: Where RL Fits

> **The one-sentence version:** A language model is first trained to imitate text (pre-training, then supervised fine-tuning), and then treated as a policy whose actions are tokens: RL raises the probability of whole answers that a reward model, a preference dataset or a verifier scores highly, while a KL penalty keeps it close to the imitation-trained model it started from.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“After <b data-t="pretraining">pre-training</b> and <b data-t="sft">SFT</b>, <b data-t="post-training">post-training</b> treats the <b data-t="llm-policy">LLM as a policy</b> in a <b data-t="token-mdp">token MDP</b> with a <b data-t="sequence-reward">sequence-level reward</b>. You keep a frozen <b data-t="reference-model">reference model</b> and a <b data-t="kl-penalty">KL penalty</b> so it doesn’t drift — and with <b data-t="lora">LoRA</b> the reference is just the base weights with the adapter switched off.”</p><span class="oh-who">— a post-training engineer, explaining the stack to a vision team</span></div>

## The pipeline

<figure class="plate"><div class="fig" data-fig="llmpipeline"><noscript>The LLM training pipeline: pre-training on trillions of tokens; supervised fine-tuning on curated demonstrations; preference optimisation (RLHF or DPO); RL with verifiable rewards for reasoning; each stage starts from the previous checkpoint.</noscript></div><figcaption><b>The pipeline.</b> Each stage starts from the previous checkpoint; RL appears only at the end, but that is where much of the visible behaviour is shaped.</figcaption></figure>

| Stage | Data | Objective | What it gives |
|---|---|---|---|
| Pre-training | 10¹²–10¹³ tokens of web, books, code | Next-token cross-entropy | Knowledge, language, in-context learning |
| Mid-training | High-quality math, code, long documents, synthetic data | Next-token, at a decaying learning rate | Skills and long context; a better base for later stages |
| Supervised fine-tuning (SFT) | 10⁴–10⁶ prompt–response pairs in a chat template | Cross-entropy on the response tokens only | Format, instruction following, a reasonable assistant |
| Preference optimisation | Pairs of responses with a human or AI preference | RLHF (reward model + PPO) or DPO and relatives | Helpfulness, harmlessness, tone |
| RL with verifiable rewards | Prompts with checkable answers: math, code, puzzles, tool use | Policy gradient (GRPO and relatives) on pass/fail rewards | Reasoning: long chains of thought, self-checking |
| Distillation | Outputs or logits of a stronger model | Cross-entropy or KL to the teacher | Cheap transfer of all of the above to small models |

Two framings are worth holding onto. **Pre-training and SFT are behaviour cloning** (Chapter 12): they imitate text that humans wrote. They inherit imitation’s limits — they can’t exceed the demonstrations, and they can’t learn from a model’s own mistakes. **Post-training with RL** learns from the model’s *own* samples and a score, so it can push beyond the demonstrations. The cost is everything this guide has covered: exploration, credit assignment, reward hacking.

## The language model as a policy

<figure class="plate"><div class="fig" data-fig="tokenmdp"><noscript>An LLM answering a prompt as an MDP: the state is the prompt plus tokens generated so far; each action appends one token; the episode ends at the end-of-sequence token, where a single reward arrives.</noscript></div><figcaption><b>The token MDP.</b> State = everything so far; action = the next token; one reward at the end.</figcaption></figure>

The **token-level MDP** for a prompt *x* and response *y* = (*y*₁, …, *y*<sub>T</sub>):

- **State** *s*<sub>t</sub> = (*x*, *y*<sub><t</sub>): the prompt and everything generated so far.
- **Action** *a*<sub>t</sub> = *y*<sub>t</sub>: one of 32k–256k vocabulary tokens.
- **Transition**: append the token. It is deterministic and known, so there are no dynamics to learn and nothing to model.
- **Reward**: usually zero until the end-of-sequence token, then one scalar R(*x*, *y*) — a **sequence-level reward**. Rewards for individual steps (process rewards) are possible but rarer.
- **Policy**: π<sub>θ</sub>(*y*<sub>t</sub> ∣ *x*, *y*<sub><t</sub>), the model’s softmax output, so log π<sub>θ</sub>(*y* ∣ *x*) = Σ<sub>t</sub> log π<sub>θ</sub>(*y*<sub>t</sub> ∣ *x*, *y*<sub><t</sub>).
- **Discount**: γ = 1. Episodes are finite and short in RL terms (hundreds to tens of thousands of steps).

The alternative **bandit view** treats the whole response as one action: context *x*, arm *y*, reward R(*x*, *y*). Since transitions are deterministic and the reward comes at the end, both views give the same policy gradient for REINFORCE-style methods: ∇J = 𝔼[(R − *b*) Σ<sub>t</sub> ∇log π(*y*<sub>t</sub> ∣ ·)]. They differ when a method needs per-token values. PPO trains a critic over token states; GRPO and RLOO use the bandit view and a per-prompt baseline.

What makes this RL problem unusual compared with Atari or robots: the policy starts out extremely competent (it was pre-trained on human text), the action space is enormous but the policy concentrates on a few plausible tokens, the environment is free and perfectly known, and the reward model — when there is one — is a learned approximation that can be exploited.

## The KL-regularised objective

Post-training almost always optimises

<div class="eq" markdown="1">
<span class="eq-k">The KL-regularised objective</span>
J(π) = 𝔼<sub>x∼𝒟, y∼π(·∣x)</sub>[ R(*x*, *y*) ] − β 𝔼<sub>x∼𝒟</sub>[ KL(π(· ∣ *x*) ‖ π<sub>ref</sub>(· ∣ *x*)) ]
<span class="eq-w">Generate answers that score highly, but pay β for every nat of divergence from the reference model’s distribution.</span>
</div>

where π<sub>ref</sub> is a frozen copy of the starting model (usually the SFT checkpoint). The KL term does three jobs: it stops the policy from collapsing onto a few high-reward strings, it limits **reward hacking** by keeping the policy where the reward model was trained, and it preserves the general abilities of the base model.

The objective has a **closed-form optimum**. For each prompt, it is 𝔼<sub>π</sub>[R − β log(π/π<sub>ref</sub>)], and the Gibbs variational principle gives

<div class="eq" markdown="1">
<span class="eq-k">Its closed-form optimum</span>
π\*(*y* ∣ *x*) = π<sub>ref</sub>(*y* ∣ *x*) exp(R(*x*, *y*)/β) / Z(*x*),  Z(*x*) = Σ<sub>y</sub> π<sub>ref</sub>(*y* ∣ *x*) exp(R(*x*, *y*)/β)
<span class="eq-w">Take the reference model’s distribution and multiply each answer’s probability by exp(reward/β), then renormalise. RL can only reweight what the reference could already produce.</span>
</div>

The optimal policy is the reference **reweighted** by exponentiated reward. Large β barely moves it; small β concentrates it on the highest-reward responses the reference could produce. Two consequences follow. RL with a KL penalty can only redistribute probability among responses the reference already assigns some mass to — it sharpens rather than invents. And the equation can be inverted to express the reward in terms of the policy, which is the starting point of DPO (Chapter 16).

<div class="lab" data-lab="klreg" id="lab-klreg"></div>

### Estimating the KL from samples

The KL over all possible responses can’t be computed; it is estimated from the sampled tokens. With *ρ* = π<sub>ref</sub>(*y*<sub>t</sub>∣·)/π(*y*<sub>t</sub>∣·) at a sampled token, Schulman’s three estimators are:

- **k1** = −log *ρ*: unbiased, but noisy, and negative for individual tokens.
- **k2** = ½(log *ρ*)²: always positive and low-variance, but biased.
- **k3** = (*ρ* − 1) − log *ρ*: unbiased and always positive, with low variance *when π is close to π<sub>ref</sub>*.

```python
import numpy as np

# Estimating KL(pi || pi_ref) from samples y ~ pi, as RL code for LLMs does every step.
# Use a 50-token "vocabulary" and two nearby distributions over it.
rng = np.random.default_rng(0)
logits_ref = rng.normal(0, 2, 50)
print("true KL         k1 mean (sd)      k2 mean (sd)      k3 mean (sd)     sd = over batches of 16 tokens")
for shift in (0.1, 0.5, 1.5):                            # how far the policy has moved
    logits_pi = logits_ref + shift * rng.normal(0, 1, 50)
    pi = np.exp(logits_pi - logits_pi.max()); pi /= pi.sum()
    ref = np.exp(logits_ref - logits_ref.max()); ref /= ref.sum()
    true_kl = np.sum(pi * np.log(pi / ref))
    y = rng.choice(50, size=(10_000, 16), p=pi)          # 10,000 batches of 16 sampled tokens
    log_r = np.log(ref[y] / pi[y])                       # log(pi_ref / pi) at the samples
    k1 = -log_r                                          # unbiased, can be negative
    k2 = 0.5 * log_r ** 2                                # biased, low variance
    k3 = np.exp(log_r) - 1 - log_r                       # unbiased, always >= 0
    print(f"{true_kl:8.4f}  " + "  ".join(f"{k.mean():7.4f} ({k.mean(1).std():.4f})" for k in (k1, k2, k3)))
```

```text
true KL         k1 mean (sd)      k2 mean (sd)      k3 mean (sd)     sd = over batches of 16 tokens
  0.0061   0.0066 (0.0277)   0.0062 (0.0015)   0.0061 (0.0015)
  0.0796   0.0785 (0.0948)   0.0769 (0.0179)   0.0797 (0.0213)
  0.5936   0.5939 (0.2693)   0.7461 (0.3860)   0.5986 (0.4066)
```

When the policy is close to the reference (the first row — the regime KL-regularised training aims to stay in), k3 is unbiased with about a twentieth of k1’s noise, and k2 is nearly as good. Far from the reference (the last row), k2 is badly biased and k3’s advantage disappears: its variance overtakes k1’s.

**Where the penalty goes** matters too. Classic RLHF (InstructGPT; Chapter 15) subtracts β·k1 from the **reward** at every token, so the KL becomes part of the return that PPO maximises. GRPO (Chapter 17) adds β·k3 directly to the **loss**. These give different gradients, and recent analyses show that k3-in-the-loss does not follow the exact gradient of the reverse KL. Several reasoning-RL recipes drop the KL term entirely (β = 0) and rely on clipping and a short training run to stay near the reference.

## Sampling settings that keep RL on-policy

The policy gradient is only correct if the log-probabilities in the loss are those of the distribution that generated the samples. Three practical consequences:

- **Sample at temperature 1, without top-k or top-p truncation**, or compute log-probs under the same modified distribution. Truncated sampling makes the generated tokens off-policy with respect to the model’s true softmax.
- **Recompute log-probs with the training model.** Fast inference engines (vLLM, SGLang) use different kernels and precision, so their log-probs differ slightly from the trainer’s. Many frameworks recompute “old” log-probs in the trainer, and some add a truncated importance-sampling correction for the mismatch.
- **Mask the prompt and padding** out of the loss and the KL; only generated tokens are actions.

## Memory, LoRA and the reference model for free

RL fine-tuning holds several models at once: the policy being trained, the frozen reference, and depending on the method a reward model and a value model (PPO needs all four; GRPO two or three; DPO two). Full fine-tuning with AdamW costs about 16 bytes per parameter for weights, gradients, fp32 master weights and two optimiser moments. **LoRA** (Hu et al. 2022) freezes the base weights W₀ and learns a low-rank update:

<div class="eq" markdown="1">
<span class="eq-k">The LoRA update</span>
W = W₀ + (α/*r*) B A,  B ∈ ℝ<sup>d×r</sup>, A ∈ ℝ<sup>r×k</sup>, *r* ≪ min(*d*, *k*)
<span class="eq-w">Freeze W₀ and learn a correction that is the product of two thin matrices of rank <i>r</i>. B starts at zero, so training starts exactly at the base model.</span>
</div>

with B initialised to zero so training starts exactly at the base model. An adapter on a *d* × *k* matrix adds only *r*(*d* + *k*) trainable parameters:

```python
# LoRA on every linear layer of a decoder (q, k, v, o, gate, up, down): parameters and rough memory.
# A LoRA adapter on a d_in x d_out weight adds r * (d_in + d_out) parameters.
models = {  # name: (hidden, intermediate, layers, kv_dim, total params in billions)
    "Qwen2.5-0.5B": (896, 4864, 24, 128, 0.49),
    "Llama-3.2-1B": (2048, 8192, 16, 512, 1.24),
    "Qwen2.5-1.5B": (1536, 8960, 28, 256, 1.54),
    "Qwen2.5-7B":   (3584, 18944, 28, 512, 7.62),
}
r = 16
print(f"{'model':14s} {'LoRA r=16':>10s} {'% of model':>10s} {'full FT (AdamW)':>16s} {'LoRA (bf16 base)':>17s}")
for name, (h, ff, L, kv, total_b) in models.items():
    shapes = [(h, h), (h, kv), (h, kv), (h, h), (h, ff), (h, ff), (ff, h)]
    lora = L * r * sum(a + b for a, b in shapes)
    full_gb = total_b * 16                               # bf16 weights + grads, fp32 master + 2 Adam moments
    lora_gb = total_b * 2 + lora * 16 / 1e9              # frozen bf16 base + trainable adapter state
    print(f"{name:14s} {lora / 1e6:8.1f} M {100 * lora / (total_b * 1e9):9.2f}% {full_gb:13.0f} GB {lora_gb:14.1f} GB")
print("(weights and optimiser state only: activations, KV cache and the rollout engine come on top)")
```

```text
model           LoRA r=16 % of model  full FT (AdamW)  LoRA (bf16 base)
Qwen2.5-0.5B        8.8 M      1.80%             8 GB            1.1 GB
Llama-3.2-1B       11.3 M      0.91%            20 GB            2.7 GB
Qwen2.5-1.5B       18.5 M      1.20%            25 GB            3.4 GB
Qwen2.5-7B         40.4 M      0.53%           122 GB           15.9 GB
(weights and optimiser state only: activations, KV cache and the rollout engine come on top)
```

LoRA cuts the training state of a 1.5B-parameter model from about 25 GB to about 3.4 GB. It brings a second gift that RL in particular benefits from: **the reference model is free**. With the adapter disabled, the network *is* π<sub>ref</sub>, so one copy of the weights serves both (`with model.disable_adapter(): ref_logits = model(...)`). QLoRA goes further by storing the frozen base in 4-bit NF4. Recent evidence (Thinking Machines, 2025) suggests LoRA matches full fine-tuning for RL even at small ranks, plausibly because RL updates carry little information per episode — a scalar reward per sample — compared with SFT’s full token-level supervision.

## The shape of an RL run

An RL step for an LLM has two very different phases:

1. **Generation** (inference): sample *G* completions for each of *B* prompts, often thousands of tokens long. This is usually most of the wall-clock time. It runs in a dedicated rollout engine (vLLM, SGLang) with continuous batching and paged KV caches.
2. **Training**: score the completions (reward model forward pass, or a verifier running code or checking answers), compute advantages, and take one or a few gradient steps on the policy.

After each update the new weights must be synced to the rollout engine. Frameworks differ in how they arrange this: colocated on the same GPUs, split across GPU pools, or asynchronous with slightly stale policies, corrected by importance weights. TRL (Hugging Face), OpenRLHF, veRL and others implement the full loop. Chapter 18 builds a complete small run with TRL.

<div class="callout ml"><span class="ct">ML brain</span>From an optimisation point of view, RL post-training is a weighted SFT loop on self-generated data: generate, score, weight each sequence's log-likelihood by its advantage, step. The KL-regularised optimum π<sub>ref</sub>·exp(R/β) is the same object as a tempered posterior or an energy-based reweighting of a prior. β plays the role of temperature, and the "prior" is everything pre-training taught. That is also why RL post-training mostly <i>sharpens</i> existing abilities: reweighting can't put mass where the prior has none.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“RL is how language models learn language.”</span><span class="fix">Pre-training and SFT do almost all of that. RL post-training changes which of the behaviours the model already has get produced, using the model’s own samples and a score.</span></li><li><span class="myth">“The KL penalty is regularisation, like weight decay.”</span><span class="fix">It is measured on outputs — distributions over text — not on weights. It keeps the policy where the reward is trustworthy, and it fixes the optimum: π* ∝ π<sub>ref</sub> exp(R/β).</span></li><li><span class="myth">“Every token gets its own reward.”</span><span class="fix">Usually the whole response gets one score at the end. Per-token signals come from the per-token KL terms and from the advantage estimator (a critic in PPO, a group mean in GRPO).</span></li><li><span class="myth">“LoRA is a weaker kind of RL.”</span><span class="fix">LoRA mainly saves memory: you train, and keep optimiser state for, about 2% of the parameters or less (Qwen2.5-1.5B: about 25 GB of training state down to 3.4 GB). Recent evidence suggests it matches full fine-tuning for RL even at small ranks. As a bonus, switching the adapter off gives you the reference model for free.</span></li></ul></div>

## Key Takeaways

- The pipeline is pre-training → (mid-training) → SFT → preference optimisation → RL with verifiable rewards, with distillation to spread results to small models; the first stages are behaviour cloning, the last ones RL.
- An LLM is a policy in a token MDP with known deterministic transitions and a sequence-level reward; equivalently, a contextual bandit over whole responses.
- The KL-regularised objective has the optimum π\* ∝ π<sub>ref</sub> exp(R/β): RL reweights the reference rather than inventing new behaviour.
- KL is estimated from samples: k3 is unbiased and low-variance near the reference; the penalty can live in the reward (classic RLHF) or in the loss (GRPO), with different gradients.
- Sample at temperature 1 without truncation, recompute log-probs in the trainer, and mask prompt tokens, to stay on-policy.
- LoRA cuts memory by an order of magnitude and makes the reference model free (disable the adapter); generation dominates the cost of an RL step.

## Check Yourself

<details class="check"><summary>Why is pre-training "behaviour cloning", and what limit does that impose?</summary><p>It maximises the likelihood of human-written next tokens given the prefix — imitating a demonstrator's actions in its states. It can at best match the distribution of the demonstrations and never learns from the consequences of its own mistakes.</p></details>
<details class="check"><summary>What happens to the KL-regularised optimum as β → 0 and as β → ∞?</summary><p>As β → 0, π* concentrates on the highest-reward responses in the reference's support (pure reward maximisation, maximal hacking risk). As β → ∞, π* → π<sub>ref</sub> (no change at all).</p></details>
<details class="check"><summary>Why does top-p sampling during rollouts bias the policy gradient?</summary><p>Tokens are drawn from a truncated, renormalised distribution, but the loss uses log-probs from the full softmax. The samples aren't from the policy being differentiated, so the gradient estimate is off-policy without a correction.</p></details>
<details class="check"><summary>How does LoRA make the reference model free?</summary><p>The base weights are frozen, so turning the adapter off recovers the original model exactly. The same weights in memory compute both π_θ (adapter on) and π<sub>ref</sub> (adapter off).</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Language Models are Few-Shot Learners | Brown et al., 2020 | [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) | Pre-training and in-context learning |
| Training Compute-Optimal Large Language Models | Hoffmann et al., 2022 | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | Pre-training scale |
| Training language models to follow instructions with human feedback | Ouyang et al., 2022 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | SFT → RM → PPO pipeline; per-token KL in the reward |
| Fine-Tuning Language Models from Human Preferences | Ziegler et al., 2019 | [arXiv:1909.08593](https://arxiv.org/abs/1909.08593) | KL-regularised RL for LMs |
| DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL | DeepSeek-AI, 2025 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | RL with verifiable rewards; distillation to small models |
| Tülu 3: Pushing Frontiers in Open Language Model Post-Training | Lambert et al., 2024 | [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) | An open SFT → DPO → RLVR recipe |
| RL with KL penalties is better viewed as Bayesian inference | Korbak, Perez & Buckley, 2022 | [arXiv:2205.11275](https://arxiv.org/abs/2205.11275) | π\* ∝ π<sub>ref</sub> exp(R/β) as a posterior |
| Approximating KL Divergence | Schulman, 2020 | [joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html) | k1, k2, k3 estimators |
| On the Design of KL-Regularized Policy Gradient Algorithms for LLM Reasoning | Zhang et al., 2025 | [arXiv:2505.17508](https://arxiv.org/abs/2505.17508) | KL in reward versus in loss |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al., 2022 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | LoRA |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | 4-bit base weights |
| LoRA Without Regret | Schulman & Thinking Machines Lab, 2025 | [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/) | LoRA for RL; capacity argument |
| Efficient Memory Management for LLM Serving with PagedAttention (vLLM) | Kwon et al., 2023 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | Rollout engine |
| Qwen2.5 Technical Report | Qwen Team, 2024 | [arXiv:2412.15115](https://arxiv.org/abs/2412.15115) | Model dimensions in the LoRA table |
| The Llama 3 Herd of Models | Llama Team, Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Model dimensions; post-training pipeline |
| TRL: Transformer Reinforcement Learning | Hugging Face, 2024 | [github.com/huggingface/trl](https://github.com/huggingface/trl) | Training loop structure |
