---
title: "RLHF: Reward Models & PPO for Language Models"
description: "Reinforcement learning from human feedback in full. Collecting preference data and how noisy it is; the Bradley–Terry model and Plackett–Luce rankings; training and evaluating reward models; the four-model PPO loop and the per-token KL-shaped reward; reward over-optimisation and its scaling laws; a catalogue of reward hacks and their mitigations; iterative and online RLHF; RLAIF, Constitutional AI and LLM-as-judge."
related:
  - { id: langmod-align, why: "The alignment stage from the language-modelling side." }
  - { id: training-pref, why: "Preference optimisation in the training guide." }
---

[← Back to Contents](./README.md)

# RLHF: Reward Models & PPO for Language Models

> **The one-sentence version:** People can’t write down a reward for “a good answer”, but they can say which of two answers is better; RLHF fits a reward model to those comparisons and then runs PPO against it, with a KL penalty to stop the policy from exploiting the reward model’s inevitable blind spots.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Classic <b data-t="rlhf">RLHF</b>: collect <b data-t="preference-data">preference data</b>, fit a <b data-t="bradley-terry">Bradley–Terry</b> <b data-t="reward-model">reward model</b>, then PPO with a <b data-t="kl-penalty">KL penalty</b> to the <b data-t="reference-model">reference</b>. Past a KL of about 10 nats the gold score falls — textbook <b data-t="reward-hacking">reward hacking</b>. We’re switching the labels to <b data-t="rlaif">RLAIF</b> with a constitution to iterate faster.”</p><span class="oh-who">— an alignment researcher, in a post-mortem</span></div>

## Comparisons, not scores

Asking annotators for absolute scores (“rate this answer 1–10”) produces inconsistent numbers: people anchor differently and drift over time. Asking “which of these two is better?” is easier and more reliable. Common protocols:

- **Pairwise**: two responses to the same prompt; pick the better (optionally with a strength, or “tie”).
- **Ranking**: K responses ranked best to worst; InstructGPT used K = 4–9, which yields K(K − 1)/2 pairs per prompt.
- **Multi-attribute**: separate judgements for helpfulness, correctness, harmlessness, verbosity (HelpSteer2).

Preferences are noisy. In InstructGPT, labellers agreed with each other about 73% of the time; on hard prompts agreement is closer to chance. That ceiling bounds any reward model’s achievable accuracy, and it should temper how hard you optimise against one. Public preference datasets include Anthropic HH-RLHF, UltraFeedback (AI-judged), HelpSteer2, Skywork-Reward-Preference and the Tülu 3 preference mixes.

## The Bradley–Terry model

The **Bradley–Terry** model (1952) assumes each response has a latent score *r*, and

<div class="eq" markdown="1">
<span class="eq-k">The Bradley–Terry model</span>
P(*y*<sub>w</sub> ≻ *y*<sub>l</sub> ∣ *x*) = σ(*r*(*x*, *y*<sub>w</sub>) − *r*(*x*, *y*<sub>l</sub>))
<span class="eq-w">The probability that a person prefers <i>y</i><sub>w</sub> is the logistic function of how much higher its score is. Equal scores give 50:50; a gap of 2 gives about 88:12.</span>
</div>

where σ is the logistic function. Fitting it by maximum likelihood gives the reward-model loss

<div class="eq" markdown="1">
<span class="eq-k">The reward-model loss</span>
L(φ) = −𝔼<sub>(x, y<sub>w</sub>, y<sub>l</sub>)</sub>[ log σ(*r*<sub>φ</sub>(*x*, *y*<sub>w</sub>) − *r*<sub>φ</sub>(*x*, *y*<sub>l</sub>)) ]
<span class="eq-w">Binary cross-entropy on score <i>differences</i>: make the chosen response’s score exceed the rejected one’s by as much as the data supports.</span>
</div>

which is binary cross-entropy on score *differences*. Only differences are identified, so any constant can be added to *r* per prompt — reward models are normalised afterwards, typically to mean zero over SFT samples. For rankings, the **Plackett–Luce** model generalises it: the probability of a full ranking is the product of “pick the best of the remaining” softmaxes.

<div class="lab" data-lab="bt" id="lab-bt"></div>

What does annotator noise do to a reward model? Fitting Bradley–Terry on synthetic preferences generated from a known reward shows the answer:

```python
import numpy as np

# Fit a Bradley-Terry reward model on synthetic preferences.
# Each response has 6 features; the "true" human reward is w_true . features.
rng = np.random.default_rng(0)
w_true = np.array([1.0, -0.5, 0.8, 0.0, 0.3, -1.0])
def make_pairs(n, label_noise):
    xa, xb = rng.normal(size=(n, 6)), rng.normal(size=(n, 6))
    p_a = 1 / (1 + np.exp(-(xa - xb) @ w_true))          # Bradley-Terry: P(a preferred)
    a_wins = rng.random(n) < p_a
    a_wins ^= rng.random(n) < label_noise                # careless annotators flip some labels
    chosen = np.where(a_wins[:, None], xa, xb); rejected = np.where(a_wins[:, None], xb, xa)
    return chosen, rejected

def train_rm(chosen, rejected, epochs=200, lr=0.5):
    w, d = np.zeros(6), chosen - rejected
    for _ in range(epochs):                              # loss = -log sigmoid(r_chosen - r_rejected)
        p = 1 / (1 + np.exp(-d @ w))
        w += lr * d.T @ (1 - p) / len(d)
    return w

test_c, test_r = make_pairs(20_000, 0.0)
for n, noise in [(200, 0.0), (2000, 0.0), (2000, 0.25), (20000, 0.25)]:
    w = train_rm(*make_pairs(n, noise))
    acc = np.mean((test_c - test_r) @ w > 0)
    cos = w @ w_true / np.linalg.norm(w) / np.linalg.norm(w_true)
    print(f"{n:6d} pairs, {noise:4.0%} flipped labels: test accuracy {acc:.3f}, "
          f"direction match {cos:.3f}, scale |w| = {np.linalg.norm(w):.2f} (true {np.linalg.norm(w_true):.2f})")
print(f"accuracy of the true reward itself: {np.mean((test_c - test_r) @ w_true > 0):.3f}")
```

```text
   200 pairs,   0% flipped labels: test accuracy 0.795, direction match 0.988, scale |w| = 2.03 (true 1.73)
  2000 pairs,   0% flipped labels: test accuracy 0.802, direction match 0.998, scale |w| = 1.79 (true 1.73)
  2000 pairs,  25% flipped labels: test accuracy 0.792, direction match 0.976, scale |w| = 0.52 (true 1.73)
 20000 pairs,  25% flipped labels: test accuracy 0.803, direction match 0.998, scale |w| = 0.50 (true 1.73)
accuracy of the true reward itself: 0.802
```

Three lessons. First, even the *true* reward only predicts 80% of preferences, because Bradley–Terry choices are themselves random — so a reward model at 70–80% accuracy may be near the ceiling, not broken. Second, flipping a quarter of the labels barely changes the reward model’s *direction*; with enough data it recovers the true ranking. Third, label noise **shrinks the scale** of the learned reward by a factor of three or more. The ranking is right, but the scores are compressed. Since the RL objective trades reward against β·KL, a compressed reward behaves like a larger β. This is one reason β must be tuned for each reward model rather than copied from a paper.

## Training reward models

- **Architecture**: the SFT model with its language-model head replaced by a linear head giving one scalar, read at the final token of the response.
- **Training**: usually one epoch (reward models overfit quickly), learning rate around 10⁻⁶–10⁻⁵, batch of comparisons from the same prompt kept together. Llama 2 added a margin term for “significantly better” labels.
- **Evaluation**: held-out preference accuracy (65–80% is typical), RewardBench across chat, safety and reasoning categories, and — most informative — best-of-N quality judged by a stronger model or humans.
- **Variants**: ensembles (their disagreement flags out-of-distribution answers), **generative reward models** and **LLM-as-judge** (a model writes a critique and then a verdict), and **process reward models** that score individual reasoning steps (Chapter 17).

## The PPO stage

<figure class="plate"><div class="fig" data-fig="rlhf"><noscript>The InstructGPT recipe: (1) supervised fine-tuning on demonstrations; (2) reward model trained on ranked comparisons; (3) PPO optimising the policy against the reward model with a KL penalty to the SFT model.</noscript></div><figcaption><b>The three-stage recipe</b> (Ouyang et al. 2022). Demonstrations, then comparisons, then reinforcement.</figcaption></figure>

PPO for RLHF keeps four networks:

| Model | Role | Trained? |
|---|---|---|
| Policy π<sub>θ</sub> | Generates responses | Yes |
| Reference π<sub>ref</sub> | The SFT model; anchors the KL | Frozen |
| Reward model *r*<sub>φ</sub> | Scores complete responses | Frozen |
| Value model V<sub>ψ</sub> | Per-token value estimates for GAE; often initialised from the reward model | Yes |

The reward fed to PPO is **per token**: the KL penalty at every generated token, plus the reward-model score at the last one.

<div class="eq" markdown="1">
<span class="eq-k">The per-token reward in PPO-based RLHF</span>
*r*<sub>t</sub> = −β [log π<sub>θ</sub>(*y*<sub>t</sub> ∣ ·) − log π<sub>ref</sub>(*y*<sub>t</sub> ∣ ·)] + 𝟙[*t* = *T*] · *r*<sub>φ</sub>(*x*, *y*)
<span class="eq-w">Every token pays a KL penalty for drifting from the reference; the last token also receives the reward model’s score for the whole response.</span>
</div>

```python
import numpy as np

# The per-token reward PPO actually maximises in classic RLHF (InstructGPT-style).
beta, rm_score = 0.05, 1.8
logp_policy = np.array([-0.2, -1.1, -0.4, -2.0, -0.3, -0.1])   # log pi(y_t | ...) for 6 generated tokens
logp_ref    = np.array([-0.3, -1.0, -1.6, -2.1, -0.4, -0.2])   # log pi_ref(y_t | ...) for the same tokens
kl_t = logp_policy - logp_ref                                    # k1 estimate, per token
rewards = -beta * kl_t
rewards[-1] += rm_score                                          # the reward model scores the whole answer
returns = np.cumsum(rewards[::-1])[::-1]                         # gamma = 1
np.set_printoptions(precision=3, suppress=True)
print("per-token KL      ", kl_t)
print("per-token reward  ", rewards)
print("return-to-go      ", returns)
print(f"sequence: RM {rm_score} - beta * KL {beta * kl_t.sum():.3f} = {returns[0]:.3f}")
```

```text
per-token KL       [ 0.1 -0.1  1.2  0.1  0.1  0.1]
per-token reward   [-0.005  0.005 -0.06  -0.005 -0.005  1.795]
return-to-go       [1.725 1.73  1.725 1.785 1.79  1.795]
sequence: RM 1.8 - beta * KL 0.075 = 1.725
```

The third token is one the policy now likes much more than the reference did (log-ratio 1.2), so it pays the largest KL toll. Summed over the response, the return is the reward-model score minus β times the sequence KL — the KL-regularised objective of Chapter 14, delivered token by token so that GAE can assign credit. Other standard ingredients: reward whitening (normalising rewards across the batch), an adaptive β controller that targets a fixed KL, and, in InstructGPT, **PPO-ptx**, which mixes in pre-training gradients to limit regressions on public NLP benchmarks (the “alignment tax”).

## Reward over-optimisation

A reward model is a proxy, trained on a finite set of comparisons of responses from the SFT model. As the policy moves away from that distribution, the proxy’s errors grow, and an optimiser will find them. Gao et al. (2023) measured this against a “gold” reward model. The gold score first rises with the KL from the reference, then falls, while the proxy score keeps rising. Larger reward models and more preference data push the peak further out but don’t remove it.

<figure class="plate"><div class="fig" data-fig="overopt"><noscript>Schematic curves of proxy and gold reward against KL from the reference: the proxy keeps rising while the gold reward peaks and declines.</noscript></div><figcaption><b>Goodhart’s law, measured.</b> The proxy keeps improving after the true objective has started getting worse.</figcaption></figure>

The KL-regularised optimum π ∝ π<sub>ref</sub> exp(*r*/β) from Chapter 14 reproduces the effect. Here a reward model is accurate on almost every answer, but a rare kind of answer fools it:

```python
import numpy as np

# Over-optimising a proxy reward. 200,000 candidate answers; the reference policy is uniform over them.
# The reward model is mostly right (small noise), but 0.5% of answers are "hacks" it scores very highly
# while their true quality is poor: flattery, confident nonsense, a format it was fooled by.
rng = np.random.default_rng(0)
n = 200_000
gold = rng.normal(size=n)
proxy = gold + 0.3 * rng.normal(size=n)
hack = rng.random(n) < 0.005
gold[hack] = -1.0 + 0.5 * rng.normal(size=hack.sum())
proxy[hack] = 3.5 + 0.5 * rng.normal(size=hack.sum())
print(" beta   KL(pi||ref)   proxy reward   gold reward   share of hacks")
for beta in [10, 3, 1, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1]:
    z = proxy / beta
    w = np.exp(z - z.max()); w /= w.sum()                # pi* proportional to ref * exp(proxy / beta)
    kl = np.sum(w * np.log(w * n + 1e-300))
    print(f"{beta:5}   {kl:10.2f}   {w @ proxy:12.2f}   {w @ gold:11.2f}   {w @ hack:13.0%}")
```

```text
 beta   KL(pi||ref)   proxy reward   gold reward   share of hacks
   10         0.01           0.13          0.09              1%
    3         0.07           0.41          0.31              2%
    1         0.71           1.36          0.81             10%
  0.7         1.65           2.13          0.84             25%
  0.5         3.40           3.15          0.46             52%
  0.4         4.79           3.77          0.02             72%
  0.3         6.36           4.33         -0.44             89%
  0.2         8.37           4.82         -0.71             98%
  0.1        10.62           5.16         -0.71            100%
```

As β falls, the KL grows and the proxy reward rises monotonically. The gold reward peaks at a moderate KL and then collapses below where it started, as the policy concentrates on the 0.5% of answers that exploit the reward model. The choice of β — or, equivalently, when to stop training — is a choice of where on this curve to land. It should be made with a held-out judge, never with the training reward model.

## A catalogue of reward hacks

| Hack | What the policy learns | Mitigation |
|---|---|---|
| Length | Longer answers score higher | Length penalty; length-controlled evaluation (AlpacaEval-LC); balanced preference data |
| Sycophancy | Agree with the user's stated view | Preference data that rewards correct disagreement; targeted evals |
| Formatting | Bullet lists, headers, bold text everywhere | Style-controlled judging; diverse data |
| Hedging or refusal | Refuse borderline requests (safe RMs) or over-qualify | Separate helpfulness and safety RMs (Llama 2); over-refusal evals |
| Confident fabrication | Assertive, specific, wrong details | Factuality rewards; verifiable tasks; retrieval |
| Exploiting the judge | Phrases or patterns the RM over-rewards | RM ensembles; KL; periodic RM retraining on policy samples |

The general defences are the KL penalty, reward-model ensembles (penalise disagreement or optimise the minimum), refreshing the reward model on the current policy’s outputs, constrained objectives, and early stopping chosen with an independent evaluation.

## Iterative and online RLHF

Reward models go stale as the policy moves. Llama 2 ran five rounds: collect new preferences on the latest policy’s samples, retrain the reward models, then improve the policy with rejection sampling (best-of-N fine-tuning) followed by PPO. **Online** RLHF collects or synthesises preferences continuously on the current policy’s outputs. The same idea drives online and iterative DPO (Chapter 16). Keeping the reward signal on-distribution is the most effective protection against over-optimisation.

## Feedback from AI

Human labels are slow and expensive. **RLAIF** replaces the annotator with an LLM judge. Lee et al. (2023) found it matched RLHF on summarisation and dialogue. **Constitutional AI** (Bai et al. 2022) uses a written list of principles in two stages: a supervised stage where the model critiques and revises its own responses against the principles, and an RL stage where an AI judge picks the response more consistent with the constitution, producing the preference data. Related ideas: **LLM-as-judge** with rubrics, **self-rewarding** models that judge their own outputs, and generative reward models.

AI judges bring their own biases: preferring the first-listed response (position bias), longer responses, and their own outputs (self-preference). Randomise order, control for length, and calibrate against human labels on a sample.

<div class="callout ml"><span class="ct">ML brain</span>The reward model is a pairwise ranking model — a learning-to-rank problem with a logistic (RankNet) loss — and everything you know about label noise, calibration and distribution shift in classifiers applies. Reward hacking is adversarial examples, found by gradient ascent through the policy instead of through the input: the policy is an optimiser searching for inputs on which a fixed classifier is confidently wrong. The usual defences carry over: ensembles, staying near the training distribution (KL), retraining on the adversary's examples (iterative RLHF).</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“The reward model knows what people want.”</span><span class="fix">It is a classifier fitted to a limited set of comparisons. Away from that data it is wrong in ways an optimiser will find. In this chapter’s simulation the true quality peaked at 0.84, then fell to −0.71 as optimisation pressure grew.</span></li><li><span class="myth">“Reward-model scores are absolute.”</span><span class="fix">Bradley–Terry pins down only <i>differences</i> between scores, so any constant offset is arbitrary. Normalise scores before using them as RL rewards.</span></li><li><span class="myth">“A smaller β is always better, because the policy can improve more.”</span><span class="fix">A smaller β lets the policy move further from the reference — and further from where the reward model is right. Gold reward peaked at β = 0.7, not at the smallest β.</span></li><li><span class="myth">“Noisy labels just slow learning down.”</span><span class="fix">With 25% of labels flipped, ranking accuracy barely moved, but the learned reward scale shrank from 1.73 to about 0.5. A compressed scale silently changes the effective strength of the KL penalty.</span></li></ul></div>

## Key Takeaways

- Humans compare responses more reliably than they score them; preference data is noisy (≈ 73% inter-annotator agreement in InstructGPT).
- Bradley–Terry turns comparisons into a reward via logistic regression on score differences; label noise mostly shrinks the reward's scale rather than its ranking, which changes the effective β.
- PPO for RLHF holds four models (policy, reference, reward, value) and maximises a per-token reward: −β·log-ratio at every token plus the reward-model score at the end.
- Optimising a proxy reward eventually lowers the true reward; the gold score peaks at moderate KL. Choose β and stopping points with an independent judge.
- Common hacks are length, sycophancy, formatting, refusal and confident fabrication; KL, ensembles, length control and iterative reward-model refreshes mitigate them.
- RLAIF and Constitutional AI replace human labels with AI judgements guided by written principles, trading cost for judge biases that need controlling.

## Check Yourself

<details class="check"><summary>Why does Bradley–Terry only identify reward differences?</summary><p>The likelihood depends only on σ(r<sub>w</sub> − r<sub>l</sub>). Adding any constant (per prompt) to every response's reward leaves all differences, and therefore the likelihood, unchanged.</p></details>
<details class="check"><summary>A reward model reaches 72% held-out accuracy. Is it bad?</summary><p>Not necessarily. If annotators agree only about 73% of the time, 72% may be close to the ceiling. Judge it by downstream effect (best-of-N quality, RL outcomes) and on RewardBench-style categories.</p></details>
<details class="check"><summary>Why is the KL penalty applied per token rather than once per sequence?</summary><p>The sequence KL is a sum of per-token log-ratios, so distributing it gives the same total while letting GAE attribute KL cost to the tokens that caused it — dense feedback instead of one number at the end.</p></details>
<details class="check"><summary>Why must the stopping point for RLHF be chosen with a different judge from the training reward model?</summary><p>The training reward model keeps improving even after true quality starts falling — that is what over-optimisation means. Only an independent signal (a gold model, humans, held-out evals) can show where the peak is.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Rank Analysis of Incomplete Block Designs | Bradley & Terry, 1952 | [doi:10.2307/2334029](https://doi.org/10.2307/2334029) | The Bradley–Terry model |
| The Analysis of Permutations | Plackett, 1975 | [doi:10.2307/2346567](https://doi.org/10.2307/2346567) | Plackett–Luce rankings |
| Deep Reinforcement Learning from Human Preferences | Christiano et al., 2017 | [arXiv:1706.03741](https://arxiv.org/abs/1706.03741) | Learning rewards from comparisons |
| Learning to summarize from human feedback | Stiennon et al., 2020 | [arXiv:2009.01325](https://arxiv.org/abs/2009.01325) | RLHF for summarisation; over-optimisation |
| Training language models to follow instructions with human feedback | Ouyang et al., 2022 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | InstructGPT; agreement rates; PPO-ptx |
| Training a Helpful and Harmless Assistant with RLHF | Bai et al., 2022 | [arXiv:2204.05862](https://arxiv.org/abs/2204.05862) | HH-RLHF; KL–reward relationship |
| Llama 2: Open Foundation and Fine-Tuned Chat Models | Touvron et al., 2023 | [arXiv:2307.09288](https://arxiv.org/abs/2307.09288) | Margin loss, separate RMs, iterative RLHF |
| Scaling Laws for Reward Model Overoptimization | Gao, Schulman & Hilton, 2023 | [arXiv:2210.10760](https://arxiv.org/abs/2210.10760) | Gold vs proxy reward curves |
| The N+ Implementation Details of RLHF with PPO | Huang et al., 2024 | [arXiv:2403.17031](https://arxiv.org/abs/2403.17031) | Implementation details |
| RewardBench: Evaluating Reward Models | Lambert et al., 2024 | [arXiv:2403.13787](https://arxiv.org/abs/2403.13787) | Reward-model evaluation |
| UltraFeedback | Cui et al., 2023 | [arXiv:2310.01377](https://arxiv.org/abs/2310.01377) | AI-judged preference data |
| HelpSteer2 | Wang et al., 2024 | [arXiv:2406.08673](https://arxiv.org/abs/2406.08673) | Multi-attribute preference data |
| Towards Understanding Sycophancy in Language Models | Sharma et al., 2023 | [arXiv:2310.13548](https://arxiv.org/abs/2310.13548) | Sycophancy from preference training |
| Length-Controlled AlpacaEval | Dubois et al., 2024 | [arXiv:2404.04475](https://arxiv.org/abs/2404.04475) | Controlling for length |
| Constitutional AI: Harmlessness from AI Feedback | Bai et al., 2022 | [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) | Constitutional AI |
| RLAIF: Scaling RL from Human Feedback with AI Feedback | Lee et al., 2023 | [arXiv:2309.00267](https://arxiv.org/abs/2309.00267) | RLAIF |
| Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena | Zheng et al., 2023 | [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | Judge biases |
| Self-Rewarding Language Models | Yuan et al., 2024 | [arXiv:2401.10020](https://arxiv.org/abs/2401.10020) | Self-rewarding |
| Reward Model Ensembles Help Mitigate Overoptimization | Coste et al., 2024 | [arXiv:2310.02743](https://arxiv.org/abs/2310.02743) | Ensembles |
