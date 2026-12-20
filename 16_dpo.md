---
title: "DPO & Direct Alignment"
description: "Preference optimisation without a reward model or RL loop. The full DPO derivation from the KL-regularised optimum; the gradient and what it weights; the implicit reward and the token-level view; the family of direct-alignment losses (IPO, SLiC, KTO, ORPO, SimPO, RPO and others) compared by loss shape; likelihood displacement and why chosen-response probability falls; offline versus online and iterative DPO; DPO versus PPO; and practical hyperparameters."
related:
  - { id: training-pref, why: "Preference optimisation in the training guide." }
  - { id: langmod-align, why: "Where DPO sits in the language-model pipeline." }
---

[← Back to Contents](./README.md)

# DPO & Direct Alignment

> **The one-sentence version:** Because the KL-regularised RLHF objective has a closed-form optimum, the reward can be rewritten in terms of the optimal policy itself — and substituting that into the Bradley–Terry loss gives DPO, a simple classification loss on preference pairs that trains the policy directly, with no reward model, no sampling and no PPO.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“<b data-t="dpo">DPO</b> is the cheap baseline for <b data-t="preference-data">preference data</b>: two forward passes per pair, no <b data-t="reward-model">reward model</b>. But it’s <b data-t="offline-rl">offline</b>, so watch for likelihood displacement — chosen log-probs going down. If that bites, go online, or try another <b data-t="direct-alignment">direct-alignment</b> loss; or bite the bullet and do <b data-t="rlhf">RLHF</b>.”</p><span class="oh-who">— a post-training lead, choosing a recipe</span></div>

## The derivation

Start from the KL-regularised objective of Chapter 14 and its optimum:

<div class="eq" markdown="1">
<span class="eq-k">The optimum of the KL-regularised objective</span>
π\*(*y* ∣ *x*) = π<sub>ref</sub>(*y* ∣ *x*) exp(*r*(*x*, *y*)/β) / Z(*x*)
<span class="eq-w">The best policy is the reference reweighted by exp(reward/β). Z(<i>x</i>) only rescales so that probabilities sum to one.</span>
</div>

Take logs and solve for the reward:

<div class="eq" markdown="1">
<span class="eq-k">Reward in terms of the optimal policy</span>
*r*(*x*, *y*) = β log [ π\*(*y* ∣ *x*) / π<sub>ref</sub>(*y* ∣ *x*) ] + β log Z(*x*)
<span class="eq-w">Turned around: a response’s reward is β times how much more likely the optimal policy makes it than the reference, plus a term that depends only on the prompt.</span>
</div>

The partition function Z(*x*) is intractable — a sum over all possible responses — but it depends only on the prompt. The Bradley–Terry model (Chapter 15) only uses reward *differences* between two responses to the same prompt, so it cancels:

<div class="eq" markdown="1">
<span class="eq-k">The prompt-only term cancels</span>
*r*(*x*, *y*<sub>w</sub>) − *r*(*x*, *y*<sub>l</sub>) = β log [π\*(*y*<sub>w</sub>∣*x*)/π<sub>ref</sub>(*y*<sub>w</sub>∣*x*)] − β log [π\*(*y*<sub>l</sub>∣*x*)/π<sub>ref</sub>(*y*<sub>l</sub>∣*x*)]
<span class="eq-w">Compare two responses to the same prompt and β log Z(<i>x</i>) drops out. Reward differences can be written using policies alone.</span>
</div>

Now parametrise π\* by the policy π<sub>θ</sub> and maximise the Bradley–Terry likelihood of the observed preferences. That is **direct preference optimisation** (Rafailov et al. 2023):

<div class="eq" markdown="1">
<span class="eq-k">The DPO loss</span>
L<sub>DPO</sub>(θ) = −𝔼<sub>(x, y<sub>w</sub>, y<sub>l</sub>)∼𝒟</sub> [ log σ( β *h*<sub>θ</sub>(*x*, *y*<sub>w</sub>) − β *h*<sub>θ</sub>(*x*, *y*<sub>l</sub>) ) ],  *h*<sub>θ</sub>(*x*, *y*) = log π<sub>θ</sub>(*y*∣*x*) − log π<sub>ref</sub>(*y*∣*x*)
<span class="eq-w">Logistic regression on preferences, where the “score” of a response is β × its log-probability gain over the reference. Raise the chosen response’s gain above the rejected one’s.</span>
</div>

The argument is exact: under Bradley–Terry, the policy that minimises the DPO loss on infinite data is the RLHF optimum for the same β. Step 18 checked this numerically: DPO trained on preferences alone landed on the closed-form RLHF policy to three decimals.

<figure class="plate"><div class="fig" data-fig="dpo"><noscript>From RLHF to DPO: the reward model and PPO loop are replaced by a single classification loss on preference pairs, with the implicit reward β·log(π/π<sub>ref</sub>).</noscript></div><figcaption><b>The reward model disappears into the policy.</b> β log(π<sub>θ</sub>/π<sub>ref</sub>) is DPO’s implicit reward.</figcaption></figure>

Practically, one training step needs the summed log-probabilities of the chosen and rejected responses under the policy and under the frozen reference. That is four forward passes per pair (or two, with the reference log-probs precomputed once), one backward pass, and no generation at all. It is SFT-shaped, which is why DPO spread so fast.

## What the gradient does

Writing *m* = β*h*(*y*<sub>w</sub>) − β*h*(*y*<sub>l</sub>) for the implicit-reward margin, the gradient is

<div class="eq" markdown="1">
<span class="eq-k">The DPO gradient</span>
∇<sub>θ</sub>L<sub>DPO</sub> = −β 𝔼[ σ(−*m*) ( ∇log π<sub>θ</sub>(*y*<sub>w</sub>∣*x*) − ∇log π<sub>θ</sub>(*y*<sub>l</sub>∣*x*) ) ]
<span class="eq-w">Raise the chosen response’s log-likelihood and lower the rejected one’s, weighted by σ(−<i>m</i>): how wrong the implicit reward currently is about that pair.</span>
</div>

It raises the chosen response’s log-likelihood, lowers the rejected one’s, and weights each pair by σ(−*m*) — how wrong the implicit reward model currently is about that pair. Pairs the policy already ranks correctly by a wide margin contribute almost nothing. Without that weight, the loss would be “unlikelihood” training on rejected responses, which Rafailov et al. found degenerates.

Two further readings of the same loss. Since β*h*<sub>θ</sub> is a reward function the policy defines implicitly, DPO trains a reward model whose argmax policy is available without RL. And Rafailov et al. (2024) showed that per-token, β log(π<sub>θ</sub>/π<sub>ref</sub>) acts like an advantage function under a token-level soft-Q interpretation. DPO does credit assignment over tokens, not just over whole sequences.

## The direct-alignment family

DPO’s success produced many variants. They differ mostly in the loss applied to the margin, in whether a reference model is needed, and in the data they consume:

```python
import numpy as np

# Loss and gradient weight of four direct-alignment objectives, as functions of the
# implicit-reward margin m = beta * [log pi/pi_ref (chosen) - log pi/pi_ref (rejected)].
sig = lambda t: 1 / (1 + np.exp(-t))
margins = np.array([-2.0, 0.0, 1.0, 2.0, 5.0, 10.0])
tau = 0.5                                                  # IPO target margin 1/(2 tau) = 1
losses = {
    "DPO   -log sig(m)":       (-np.log(sig(margins)),          sig(-margins)),
    "IPO   (m - 1)^2":         ((margins - 1 / (2 * tau)) ** 2, -2 * (margins - 1 / (2 * tau))),
    "SLiC  max(0, 1 - m)":     (np.maximum(0, 1 - margins),     (margins < 1).astype(float)),
}
print(f"{'margin m':24s}" + "".join(f"{m:7.1f}" for m in margins))
for name, (L, g) in losses.items():
    print(f"{name:24s}" + "".join(f"{v:7.2f}" for v in L) + "   loss")
    print(f"{'':24s}" + "".join(f"{v + 0.0:7.2f}" for v in g) + "   push to widen the margin (-dL/dm)")
```

```text
margin m                   -2.0    0.0    1.0    2.0    5.0   10.0
DPO   -log sig(m)          2.13   0.69   0.31   0.13   0.01   0.00   loss
                           0.88   0.50   0.27   0.12   0.01   0.00   push to widen the margin (-dL/dm)
IPO   (m - 1)^2            9.00   1.00   0.00   1.00  16.00  81.00   loss
                           6.00   2.00   0.00  -2.00  -8.00 -18.00   push to widen the margin (-dL/dm)
SLiC  max(0, 1 - m)        3.00   1.00   0.00   0.00   0.00   0.00   loss
                           1.00   1.00   0.00   0.00   0.00   0.00   push to widen the margin (-dL/dm)
```

DPO keeps pushing the margin wider forever, with a push that decays but never reaches zero. On near-deterministic preferences — a pair labelled the same way every time — the optimal margin is infinite, and DPO overfits by driving π<sub>ref</sub>-relative probabilities to extremes. **IPO** (Azar et al. 2023) fixes a target margin and *pulls back* any pair that overshoots it, which regularises towards the reference. **SLiC**’s hinge stops pushing entirely once the margin passes 1.

| Method | Loss / data | Reference model? | Notes |
|---|---|---|---|
| DPO | −log σ(margin) on pairs | Yes | The baseline |
| IPO | (margin − 1/(2τ))² | Yes | Bounded target margin; robust to deterministic preferences |
| SLiC-HF | Hinge on margin + SFT term | Optional | Calibrates sequence likelihoods |
| cDPO / robust DPO | DPO with label smoothing ε | Yes | Assumes a fraction of labels are flipped |
| KTO | Unpaired: each response labelled good or bad; prospect-theory value function | Yes | Uses thumbs-up/down data directly |
| ORPO | SFT loss + log-odds-ratio term | No | One stage instead of SFT then DPO |
| SimPO | Length-normalised log-prob margin with a target γ | No | Counters length exploitation; strong on chat benchmarks |
| RPO / DPOP | DPO + NLL on the chosen response | Yes | Keeps chosen likelihood from falling |
| CPO | DPO-like, no reference, + NLL | No | Used for translation |

No variant dominates across tasks. Benchmark gains between them are often within tuning noise, and careful β and learning-rate sweeps matter more than the choice of loss.

## Likelihood displacement

The DPO loss depends only on the *difference* of log-ratios. It is satisfied as well by lowering both responses’ probabilities, the rejected one faster, as by raising the chosen one. In practice, the chosen response’s log-probability often *falls* during DPO training. Where does the probability mass go? To other responses, possibly ones nobody labelled. The effect is strongest when chosen and rejected are similar — a common case, since pairs are often two samples from the same model:

```python
import numpy as np

# Likelihood displacement. A tiny "language model" over 6 possible answers: logits = E @ theta,
# where each answer has an embedding. The chosen and rejected answers are near-duplicates
# (they share most of their embedding), as real preference pairs often are.
rng = np.random.default_rng(0)
E = rng.normal(size=(6, 8))
E[1] = 0.9 * E[0] + 0.1 * rng.normal(size=8)               # answer 1 (rejected) ~ answer 0 (chosen)
theta = np.zeros(8)
logp = lambda th: (E @ th) - np.log(np.exp(E @ th).sum())
ref, beta, sig = logp(theta), 0.1, lambda t: 1 / (1 + np.exp(-t))
print("step   P(chosen)  P(rejected)  P(everything else)  DPO margin")
for step in range(0, 3001):
    lp = logp(theta)
    if step in (0, 100, 500, 1000, 3000):
        p = np.exp(lp)
        print(f"{step:4d}   {p[0]:9.3f}  {p[1]:11.3f}  {p[2:].sum():18.3f}  {beta * ((lp[0] - ref[0]) - (lp[1] - ref[1])):10.2f}")
    m = beta * ((lp[0] - ref[0]) - (lp[1] - ref[1]))
    p = np.exp(lp)
    dlogp = lambda i: E[i] - p @ E                         # gradient of log pi(answer i) w.r.t. theta
    theta += 0.5 * sig(-m) * beta * (dlogp(0) - dlogp(1))  # gradient ascent on log sig(margin)
```

```text
step   P(chosen)  P(rejected)  P(everything else)  DPO margin
   0       0.167        0.167               0.667        0.00
 100       0.221        0.156               0.623        0.03
 500       0.103        0.019               0.877        0.17
1000       0.017        0.001               0.982        0.32
3000       0.000        0.000               1.000        0.83
```

The margin grows steadily, so by its own measure DPO is succeeding. But after a brief rise, the chosen answer’s probability collapses along with the rejected one’s, and almost all the mass ends up on answers that were never in the data. The gradient direction ∇log π(chosen) − ∇log π(rejected) is the small difference between two nearly parallel vectors, and following it also moves the shared component. Razin et al. (2024) call this **likelihood displacement**. They show it can unintentionally shift probability towards *undesirable* responses — for example, reducing refusals on harmful prompts — and propose filtering pairs whose embeddings are too similar. Adding an NLL term on the chosen response (RPO, DPOP) is the common practical fix.

## Offline, online and iterative

DPO is an **offline** method (Chapter 12): it learns from a fixed set of pairs, usually generated by other models, and can’t test its own new behaviours. Several careful comparisons — Xu et al. (2024), Ivison et al. (2024), Tajwar et al. (2024) — find that well-tuned PPO outperforms DPO, especially on reasoning and code. **On-policy data** — pairs sampled from the current policy and labelled by a reward model or judge — accounts for much of the gap.

That suggests a middle ground:

- **Iterative DPO**: sample pairs from the current policy, label them with a reward model or LLM judge, run DPO, repeat (Xiong et al. 2024; Llama 3 used rounds of rejection sampling and DPO).
- **Online DPO**: label fresh pairs every batch (Guo et al. 2024, “online AI feedback”).
- **Self-play variants** (SPIN, SPPO) generate pairs from the model itself against fixed references or itself.

These keep DPO’s simple loss while restoring the exploration that offline data lacks.

## Practical settings

- **β**: 0.01–0.5, 0.1 the common default. Smaller β lets the policy move further from the reference.
- **Learning rate**: very small for full fine-tuning (5×10⁻⁷ – 10⁻⁶); about 5×10⁻⁶ – 5×10⁻⁵ with LoRA. One to three epochs.
- **Start from a good SFT model** on the same response distribution as the pairs; DPO on top of a mismatched model performs poorly.
- **Monitor**: implicit-reward accuracy (fraction of pairs with positive margin), the margins themselves, and — importantly — the chosen and rejected log-probabilities, to catch displacement. Plus an external evaluation (a judge or benchmark), since the training loss can look great while generations get worse.
- **Length**: preference data often favours longer responses; check length drift and consider SimPO-style normalisation or length-controlled evaluation.

<div class="callout ml"><span class="ct">ML brain</span>DPO is a siamese-network pairwise ranking loss (RankNet) whose score function is the log-likelihood ratio of a generative model against a frozen copy — a contrastive objective, like InfoNCE with one negative and a temperature 1/β. Likelihood displacement is the familiar failure of contrastive losses with hard negatives: when positive and negative embeddings nearly coincide, pushing them apart moves both, and the easiest way to widen the gap can be to move everything somewhere else. The usual cure in representation learning — keep an anchoring term on the positives — is exactly RPO/DPOP's NLL term.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“DPO has no reward model, so it cannot be reward-hacked.”</span><span class="fix">DPO has an <i>implicit</i> reward, β log π/π<sub>ref</sub>, and over-optimises it like any other: longer answers, and probability mass pushed onto responses nobody labelled.</span></li><li><span class="myth">“DPO makes the chosen answer more likely.”</span><span class="fix">DPO widens the <i>margin</i> between chosen and rejected. Both can fall. In this chapter, P(chosen) went 0.167 → 0.221 → 0.103 → 0.017 → 0.000 while the margin kept growing — likelihood displacement.</span></li><li><span class="myth">“DPO is a kind of RL.”</span><span class="fix">It is a supervised loss on a fixed preference dataset, derived from the closed-form optimum of the KL-regularised RL objective. Nothing is sampled during training unless you run an online or iterative variant.</span></li><li><span class="myth">“β in DPO is like a learning rate.”</span><span class="fix">β is the strength of the implied KL to the reference. A smaller β allows larger deviations for the same preference margin. Tune the learning rate separately.</span></li></ul></div>

## Key Takeaways

- Inverting the KL-regularised optimum gives r = β log(π\*/π<sub>ref</sub>) + β log Z(x); Z cancels in Bradley–Terry differences, yielding the DPO loss on the policy alone.
- DPO's minimiser is the RLHF optimum for the same β; one step costs a few forward passes and no generation.
- The gradient raises the chosen and lowers the rejected log-likelihood, weighted by σ(−margin) — how wrong the implicit reward is on that pair.
- Variants change the margin loss (IPO, SLiC), the data (KTO's unpaired labels), or drop the reference (ORPO, SimPO); tuning matters more than the choice.
- DPO often lowers the chosen response's likelihood too (likelihood displacement), moving mass to unlabelled responses; an NLL term on chosen responses and filtering near-duplicate pairs help.
- Offline DPO can't explore; online and iterative DPO with fresh on-policy pairs close much of the gap to PPO.

## Check Yourself

<details class="check"><summary>Why does the intractable partition function Z(x) not appear in the DPO loss?</summary><p>It depends only on the prompt, and the Bradley–Terry model uses the difference of rewards of two responses to the same prompt, so β log Z(x) cancels.</p></details>
<details class="check"><summary>A pair already has a large positive margin. How much does it contribute to the DPO gradient?</summary><p>Very little: its weight is σ(−m), which goes to zero as m grows. DPO focuses on pairs it currently gets wrong.</p></details>
<details class="check"><summary>Both chosen and rejected log-probs are falling during DPO training. Is the loss broken?</summary><p>No — the loss only constrains their difference, so falling log-probs are consistent with a decreasing loss. It is a warning sign of likelihood displacement: check where the mass is going, and consider an NLL term on chosen responses, more dissimilar pairs, or online data.</p></details>
<details class="check"><summary>What does IPO change, and why?</summary><p>It replaces −log σ(m) with a squared loss towards a finite target margin. DPO's optimal margin is infinite for deterministic preferences, so it overfits; IPO's optimum is finite, which keeps the policy closer to the reference.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Direct Preference Optimization: Your Language Model is Secretly a Reward Model | Rafailov et al., 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) | DPO derivation and gradient |
| From r to Q\*: Your Language Model is Secretly a Q-Function | Rafailov et al., 2024 | [arXiv:2404.12358](https://arxiv.org/abs/2404.12358) | Token-level interpretation |
| A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO) | Azar et al., 2023 | [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) | IPO; DPO overfitting on deterministic preferences |
| SLiC-HF: Sequence Likelihood Calibration with Human Feedback | Zhao et al., 2023 | [arXiv:2305.10425](https://arxiv.org/abs/2305.10425) | Hinge-loss calibration |
| KTO: Model Alignment as Prospect Theoretic Optimization | Ethayarajh et al., 2024 | [arXiv:2402.01306](https://arxiv.org/abs/2402.01306) | Unpaired preference data |
| ORPO: Monolithic Preference Optimization without Reference Model | Hong, Lee & Thorne, 2024 | [arXiv:2403.07691](https://arxiv.org/abs/2403.07691) | ORPO |
| SimPO: Simple Preference Optimization with a Reference-Free Reward | Meng, Xia & Chen, 2024 | [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) | SimPO |
| Iterative Reasoning Preference Optimization (RPO) | Pang et al., 2024 | [arXiv:2404.19733](https://arxiv.org/abs/2404.19733) | DPO + NLL |
| Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive | Pal et al., 2024 | [arXiv:2402.13228](https://arxiv.org/abs/2402.13228) | Falling chosen likelihood; DPOP |
| Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization | Razin et al., 2024 | [arXiv:2410.08847](https://arxiv.org/abs/2410.08847) | Likelihood displacement |
| Contrastive Preference Optimization (CPO) | Xu et al., 2024 | [arXiv:2401.08417](https://arxiv.org/abs/2401.08417) | CPO |
| Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study | Xu et al., 2024 | [arXiv:2404.10719](https://arxiv.org/abs/2404.10719) | DPO vs PPO |
| Unpacking DPO and PPO | Ivison et al., 2024 | [arXiv:2406.09279](https://arxiv.org/abs/2406.09279) | Data and algorithm effects |
| Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data | Tajwar et al., 2024 | [arXiv:2404.14367](https://arxiv.org/abs/2404.14367) | On-policy sampling matters |
| Iterative Preference Learning from Human Feedback | Xiong et al., 2024 | [arXiv:2312.11456](https://arxiv.org/abs/2312.11456) | Iterative DPO |
| Direct Language Model Alignment from Online AI Feedback | Guo et al., 2024 | [arXiv:2402.04792](https://arxiv.org/abs/2402.04792) | Online DPO |
| Self-Play Fine-Tuning (SPIN) | Chen et al., 2024 | [arXiv:2401.01335](https://arxiv.org/abs/2401.01335) | Self-play preference learning |
| TRL DPOTrainer | Hugging Face, 2024 | [huggingface.co/docs/trl](https://huggingface.co/docs/trl/dpo_trainer) | Practical settings and loss variants |
