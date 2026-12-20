---
title: "Policy Gradients"
description: "Optimising the policy directly. Why parametrised policies; the objective; the log-derivative trick and why the environment's dynamics drop out; the policy gradient theorem; causality and reward-to-go; baselines, why they are unbiased, and the variance-optimal baseline; log-probability gradients for categorical, Gaussian and token-sequence policies; the entropy bonus; REINFORCE as advantage-weighted maximum likelihood; the discounting subtlety; and the natural gradient that leads to TRPO and PPO."
related:
  - { id: training-loss, why: "Cross-entropy and log-likelihood — policy gradients are weighted versions of both." }
  - { id: langmod-align, why: "Policy gradients applied to language models." }
---

[← Back to Contents](./README.md)

# Policy Gradients

> **The one-sentence version:** Write the policy as a differentiable distribution over actions, and the gradient of expected return is the expected value of “how good this action turned out” times “the direction that makes this action more likely” — so training is maximum likelihood on your own samples, weighted by advantage.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“<b data-t="reinforce">REINFORCE</b> is just the <b data-t="log-derivative-trick">log-derivative trick</b> on sampled <b data-t="rollout">rollouts</b>. Use reward-to-go, subtract a <b data-t="baseline">baseline</b>, add an <b data-t="entropy-bonus">entropy bonus</b>, and it works — for a <b data-t="categorical-policy">categorical policy</b> or a <b data-t="gaussian-policy">Gaussian</b>. That’s the whole of <b data-t="policy-gradient">policy gradient</b>; actor-critic just learns the baseline.”</p><span class="oh-who">— an ML engineer, explaining RLOO to a colleague</span></div>

## Why optimise the policy directly

Value-based methods learn Q and act greedily. **Policy-based** methods parametrise the policy π<sub>θ</sub>(*a* ∣ *s*) and adjust θ to increase expected return. Reasons to prefer them:

- **Large or continuous action spaces.** argmaxₐ Q(*s*, *a*) is hard over a continuous range and impossible over all possible 500-token answers. Sampling from π<sub>θ</sub> is easy in both cases.
- **Stochastic optimal policies.** In partially observed problems and games (rock–paper–scissors), the best policy can be random. Greedy value-based policies are deterministic.
- **Smoothness.** A small change in θ changes action probabilities a little. A small change in Q can flip the argmax and change behaviour abruptly.
- **The policy is the product.** An LLM *is* a policy over tokens. Fine-tuning it means changing θ, not building a Q-function on top.

The price is variance: gradient estimates from sampled returns are noisy, and much of this chapter — and the next two — is about reducing that noise.

## The objective and the log-derivative trick

Let τ = (*s*₀, *a*₀, *r*₀, *s*₁, …) be a trajectory and R(τ) its return. The objective is J(θ) = 𝔼<sub>τ∼p<sub>θ</sub></sub>[R(τ)]. Differentiating an expectation whose *distribution* depends on θ uses the **log-derivative (score-function) trick**, ∇p = p ∇log p:

<div class="eq" markdown="1">
<span class="eq-k">The log-derivative trick</span>
∇J(θ) = ∫ R(τ) ∇p<sub>θ</sub>(τ) dτ = 𝔼<sub>τ∼p<sub>θ</sub></sub>[ R(τ) ∇log p<sub>θ</sub>(τ) ]
<span class="eq-w">The gradient of the average return equals the average of “return × gradient of the log-probability”. Both can be estimated from samples, and the return itself is never differentiated.</span>
</div>

The trajectory probability factorises into the start distribution, the policy and the dynamics:

<div class="eq" markdown="1">
<span class="eq-k">A trajectory’s probability, factorised</span>
log p<sub>θ</sub>(τ) = log ρ(*s*₀) + Σ<sub>t</sub> log π<sub>θ</sub>(*a*<sub>t</sub> ∣ *s*<sub>t</sub>) + Σ<sub>t</sub> log *p*(*s*<sub>t+1</sub> ∣ *s*<sub>t</sub>, *a*<sub>t</sub>)
<span class="eq-w">Start state × the policy’s choices × the environment’s transitions. Only the middle term depends on θ.</span>
</div>

Only the middle term depends on θ, so the dynamics vanish from the gradient:

<div class="eq" markdown="1">
<span class="eq-k">The REINFORCE gradient</span>
∇J(θ) = 𝔼[ R(τ) Σ<sub>t</sub> ∇log π<sub>θ</sub>(*a*<sub>t</sub> ∣ *s*<sub>t</sub>) ]
<span class="eq-w">Push up the log-probability of every action in a trajectory, in proportion to how good the whole trajectory was.</span>
</div>

This is why policy gradients are model-free. You never need ∂*s*<sub>t+1</sub>/∂*a*<sub>t</sub>, and the reward needn’t be differentiable — it can be a game score, a unit-test result or a human’s click.

<figure class="plate"><div class="fig" data-fig="pg"><noscript>A policy's action probabilities before and after a policy-gradient step: actions with positive advantage gain probability, actions with negative advantage lose it.</noscript></div><figcaption><b>A policy-gradient step.</b> Probability mass moves towards actions that did better than expected and away from those that did worse.</figcaption></figure>

## The policy gradient theorem

Rearranging terms and taking expectations gives the **policy gradient theorem** (Sutton et al. 2000):

<div class="eq" markdown="1">
<span class="eq-k">The policy gradient theorem</span>
∇J(θ) ∝ Σ<sub>s</sub> *d*<sup>π</sup>(*s*) Σ<sub>a</sub> Q<sup>π</sup>(*s*, *a*) ∇π<sub>θ</sub>(*a* ∣ *s*) = 𝔼<sub>s∼d<sup>π</sup>, a∼π</sub>[ Q<sup>π</sup>(*s*, *a*) ∇log π<sub>θ</sub>(*a* ∣ *s*) ]
<span class="eq-w">Over the states the policy actually visits, push each action’s probability up in proportion to its value. No derivative of the state distribution is needed.</span>
</div>

where *d*<sup>π</sup> is the on-policy state distribution. The remarkable part is what is *missing*: changing θ changes which states are visited, yet the gradient has no ∇*d*<sup>π</sup> term. You can sample states from the current policy and treat them as fixed.

Two refinements follow directly:

1. **Causality (reward-to-go).** An action can’t affect rewards that came before it. Replacing R(τ) with G<sub>t</sub> = Σ<sub>k≥t</sub> γ<sup>k−t</sup>*r*<sub>k</sub> for the term at step *t* removes terms with zero mean but nonzero variance.
2. **Baselines.** For any *b*(*s*) that doesn’t depend on the action, 𝔼<sub>a∼π</sub>[*b*(*s*) ∇log π(*a* ∣ *s*)] = *b*(*s*) ∇Σₐ π(*a* ∣ *s*) = *b*(*s*) ∇1 = 0. Subtracting it keeps the gradient unbiased and can greatly reduce its variance. With *b* = V<sup>π</sup>(*s*), the weight becomes the **advantage** A(*s*, *a*) = Q(*s*, *a*) − V(*s*).

```python
import numpy as np

# A 10-step task: at step t the policy picks a in {0, 1} with P(a=1) = sigmoid(theta[t]).
# Reward at step t is 1 if a matches a hidden target bit, plus N(0, 1) noise.
rng, T, n = np.random.default_rng(0), 10, 200_000
theta = rng.normal(0, 0.5, T)
target = rng.integers(0, 2, T)
p = 1 / (1 + np.exp(-theta))

a = (rng.random((n, T)) < p).astype(float)              # n episodes at once
r = (a == target).astype(float) + rng.normal(0, 1, (n, T))
score = a - p                                           # d log pi(a_t) / d theta_t, per step
G0 = r.sum(1, keepdims=True)                            # whole-episode return
Gt = np.cumsum(r[:, ::-1], 1)[:, ::-1]                  # reward-to-go from each step
bt = Gt.mean(0)                                         # a baseline per step (here: the average return-to-go)

estimators = {
    "total return x sum of scores": score * G0,
    "reward-to-go": score * Gt,
    "reward-to-go minus baseline": score * (Gt - bt),
}
exact = p * (1 - p) * np.where(target == 1, 1, -1)      # true gradient: d/dtheta of P(match)
print("true gradient (first 3 steps):", np.round(exact[:3], 3))
for name, g in estimators.items():
    print(f"{name:29s} mean {np.round(g.mean(0)[:3], 3)}  variance (summed over steps) {g.var(0).sum():7.2f}")
```

```text
true gradient (first 3 steps): [-0.25   0.25   0.244]
total return x sum of scores  mean [-0.252  0.252  0.252]  variance (summed over steps)   88.62
reward-to-go                  mean [-0.252  0.253  0.251]  variance (summed over steps)   38.14
reward-to-go minus baseline   mean [-0.248  0.252  0.25 ]  variance (summed over steps)   16.25
```

All three estimators have the same mean — the true gradient, up to sampling noise — but very different variance. Reward-to-go removes more than half of it by dropping rewards an action couldn’t have caused. A baseline more than halves it again. Lower variance means fewer samples for the same gradient accuracy, or larger safe steps with the same samples.

**The variance-optimal baseline.** Minimising the variance of *g* = ∇log π · (G − *b*) over constant *b* gives

<div class="eq" markdown="1">
<span class="eq-k">The variance-optimal baseline</span>
*b*\* = 𝔼[‖∇log π‖² G] / 𝔼[‖∇log π‖²]
<span class="eq-w">The best constant to subtract is an average of returns, weighted by how large the gradient is on each sample.</span>
</div>

an average of returns weighted by squared gradient magnitude. In practice V(*s*) — or, for LLMs, the mean reward of other samples for the same prompt — is close enough and much simpler.

<div class="lab" data-lab="reinforce" id="lab-reinforce"></div>

## Log-probability gradients you will actually use

| Policy | log π(*a* \| *s*) | Gradient |
|---|---|---|
| Categorical over logits **z** (Atari, discrete control) | *z*ₐ − log Σ<sub>b</sub> exp *z*<sub>b</sub> | ∂/∂**z** = onehot(*a*) − π |
| Diagonal Gaussian, mean μ, std σ (robot joints) | −(*a* − μ)²/(2σ²) − log σ − ½ log 2π | ∂/∂μ = (*a* − μ)/σ²;  ∂/∂log σ = (*a* − μ)²/σ² − 1 |
| Token sequence *y* given prompt *x* (LLMs) | Σ<sub>t</sub> log π(*y*<sub>t</sub> \| *x*, *y*<sub><t</sub>) | Sum of per-token categorical gradients |

Read the categorical row closely: onehot(*a*) − π is exactly the gradient of the negative cross-entropy loss with label *a*. A policy-gradient step with advantage A is a supervised step on the model’s own sampled action, scaled by A. Positive A: “do more of this”. Negative A: push probability away from it. That is why REINFORCE is often described as **advantage-weighted maximum likelihood**, and why RL fine-tuning code for LLMs looks like SFT code with a weight in the loss.

For the Gaussian, the mean moves towards actions that did better than expected. The standard deviation grows when good actions were far from the mean (&#124;*a* − μ&#124; > σ) and shrinks when they were close.

## REINFORCE and the entropy bonus

REINFORCE (Williams 1992) is the plain Monte Carlo estimator: collect complete episodes, compute G<sub>t</sub>, step along Σ<sub>t</sub> (G<sub>t</sub> − *b*) ∇log π(*a*<sub>t</sub> ∣ *s*<sub>t</sub>). It is unbiased, on-policy (data must come from the current θ), and noisy. Standard practice:

- **Normalise advantages** within a batch to zero mean and unit variance — a scale-free learning rate.
- **Entropy bonus**: add β·H(π(· ∣ *s*)) to the objective to stop the policy collapsing to near-determinism before it has explored. Typical coefficients are 0.01 for Atari and 0 to 10⁻³ for continuous control and LLMs.
- **Large batches**: variance falls as 1/N.

For a language model, the same estimator in PyTorch looks like this — a weighted log-likelihood of the model’s own completions:

```python
# no-run: REINFORCE for a language model = advantage-weighted log-likelihood of its own samples
import torch
k = 4                                                     # samples per prompt
out = model.generate(**prompts, do_sample=True, max_new_tokens=256, num_return_sequences=k)
logits = model(out).logits[:, :-1]                        # predict token t+1 from tokens <= t
logp_tok = torch.log_softmax(logits.float(), -1).gather(-1, out[:, 1:, None]).squeeze(-1)
mask = completion_mask[:, 1:]                             # 1 on generated tokens, 0 on prompt and padding
seq_logp = (logp_tok * mask).sum(1)                       # log pi(y | x)
r = reward_fn(out).view(-1, k)                            # one scalar per completion
adv = (r - (r.sum(1, keepdim=True) - r) / (k - 1)).view(-1)   # leave-one-out baseline (RLOO)
loss = -(adv.detach() * seq_logp).mean()
loss.backward(); opt.step(); opt.zero_grad()
```

Chapter 17 refines this into GRPO and its variants. The core — sample, score, subtract a baseline, weight the log-likelihood — doesn’t change.

## A subtlety about discounting

The theorem for the discounted objective has a γ<sup>t</sup> factor on the term for step *t*: later states count less. Almost every implementation drops it, using γ only inside G<sub>t</sub>. The resulting update is not the gradient of any objective (Nota & Thomas 2020). It is better understood as optimising the undiscounted return with γ as a variance-reduction device. It works well in practice. Know that it is there when a theory paper and your code disagree by a factor of γ<sup>t</sup>.

## The natural gradient

The plain gradient depends on how the policy is parametrised: rescale a parameter and the step changes. The **natural policy gradient** (Kakade 2001) instead asks for the steepest ascent direction among policies a fixed KL distance away:

<div class="eq" markdown="1">
<span class="eq-k">The natural policy gradient</span>
Δθ ∝ F(θ)⁻¹ ∇J(θ),  F(θ) = 𝔼[∇log π ∇log πᵀ] (the Fisher information matrix)
<span class="eq-w">Precondition the gradient with the Fisher matrix, so that step size is measured in how much the policy’s behaviour changes, not how much its parameters change.</span>
</div>

A step measured in KL — in how much the *behaviour* changes, not the weights — is parametrisation-invariant and naturally cautious where the policy is sensitive. TRPO (Chapter 10) solves this with conjugate gradients and a hard KL constraint. PPO approximates it with clipping. The KL penalty in RLHF (Chapter 15) is the same idea, measured against a fixed reference instead of the previous policy.

<div class="callout ml"><span class="ct">ML brain</span>If you have trained with sample weights or focal loss, you already know the mechanics: REINFORCE is cross-entropy on self-generated labels with a per-example weight equal to the advantage, and the weights can be negative. The baseline plays the role of centring the weights so the update has a sensible direction. Because the labels come from the model itself, there is no fixed dataset to overfit — the failure modes are instead variance (fix with baselines and batch size) and collapse (fix with entropy or KL regularisation).</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“The policy gradient differentiates the reward.”</span><span class="fix">The reward is never differentiated — it can be a game score, a unit test or a human’s choice. The gradient flows through log π of the actions that were taken (the log-derivative trick), and the reward only weights it.</span></li><li><span class="myth">“If the loss goes down, the policy is getting better.”</span><span class="fix">The surrogate −Σ <i>G</i> log π is rebuilt from fresh samples every batch. Its value is not a measure of performance and can rise while returns improve. Watch the returns.</span></li><li><span class="myth">“A baseline changes what the algorithm learns.”</span><span class="fix">Any baseline that does not depend on the action leaves the expected gradient unchanged; it only cuts the variance. In this chapter the estimator’s variance fell from 88.62 to 38.14 to 16.25 while the mean stayed the same.</span></li><li><span class="myth">“REINFORCE is just supervised learning on the good samples.”</span><span class="fix">It is a cross-entropy on the model’s own samples weighted by their score — but negative weights push probability <i>down</i>, and the samples must come from the current policy. Reuse yesterday’s samples and the gradient is biased.</span></li></ul></div>

## Key Takeaways

- Policy-based methods parametrise π<sub>θ</sub> directly; they handle continuous and combinatorial actions and stochastic optima, at the cost of high-variance gradients.
- The log-derivative trick gives ∇J = 𝔼[R ∇log p<sub>θ</sub>(τ)], and the dynamics drop out — no model and no differentiable reward needed.
- The policy gradient theorem weights ∇log π by Q<sup>π</sup>, with no gradient through the state distribution.
- Reward-to-go and baselines leave the gradient unbiased and cut its variance; with b = V, the weight is the advantage.
- ∇log π for a categorical policy is onehot − π: a policy-gradient step is a cross-entropy step on the model's own sample, weighted by its advantage.
- The natural gradient measures step size in KL between policies; TRPO, PPO and the RLHF KL penalty all descend from it.

## Check Yourself

<details class="check"><summary>Why don't the transition probabilities appear in the policy gradient?</summary><p>log p_θ(τ) is a sum of log-policy terms and log-dynamics terms; the dynamics terms don't depend on θ, so their gradient is zero.</p></details>
<details class="check"><summary>Prove that a state-dependent baseline doesn't bias the gradient.</summary><p>𝔼<sub>a∼π</sub>[b(s)∇log π(a∣s)] = b(s) Σₐ π(a∣s) ∇log π(a∣s) = b(s) Σₐ ∇π(a∣s) = b(s) ∇Σₐ π(a∣s) = b(s) ∇1 = 0.</p></details>
<details class="check"><summary>An action had advantage −2. What does the REINFORCE update do to its probability, and to the other actions'?</summary><p>It lowers that action's logit (the gradient is onehot − π, scaled by −2), so its probability falls and the freed probability mass goes to the other actions in proportion to their current probabilities.</p></details>
<details class="check"><summary>Why does a baseline that depends on the action introduce bias?</summary><p>The zero-mean argument needs b to come out of the sum over actions. If b depends on a, Σₐ ∇π(a∣s) b(s, a) is generally nonzero, so the expectation changes.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Simple statistical gradient-following algorithms for connectionist RL | Williams, 1992 | [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696) | REINFORCE and baselines |
| Policy Gradient Methods for RL with Function Approximation | Sutton, McAllester, Singh & Mansour, 2000 | [NeurIPS 1999](https://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation) | The policy gradient theorem |
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 13: policy gradient methods |
| Variance Reduction Techniques for Gradient Estimates in RL | Greensmith, Bartlett & Baxter, 2004 | [jmlr.org](https://www.jmlr.org/papers/v5/greensmith04a.html) | Optimal baselines |
| A Natural Policy Gradient | Kakade, 2001 | [NeurIPS 2001](https://papers.nips.cc/paper/2073-a-natural-policy-gradient) | The natural gradient |
| Is the Policy Gradient a Gradient? | Nota & Thomas, 2020 | [arXiv:1906.07073](https://arxiv.org/abs/1906.07073) | The missing γᵗ factor |
| Spinning Up in Deep RL: Intro to Policy Optimization | OpenAI (Achiam), 2018 | [spinningup.openai.com](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) | Reward-to-go derivation; log-prob formulas |
| Buy 4 REINFORCE Samples, Get a Baseline for Free! | Kool, van Hoof & Welling, 2019 | [openreview.net](https://openreview.net/forum?id=r1lgTGL5DE) | Leave-one-out baselines |
| Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs | Ahmadian et al., 2024 | [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) | RLOO for LLMs |
