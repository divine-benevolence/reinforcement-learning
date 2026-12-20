---
title: "Step 13 — PPO: Small, Safe Policy Steps"
description: "Pathway step 13. Reusing a batch for several gradient steps is efficient but can wreck the policy. KL divergence measures how far a policy moved; trust regions and TRPO bound it; PPO approximates the bound with a clipped probability ratio. The PPO loop, its loss, and the diagnostics — approximate KL, clip fraction, entropy, explained variance — that tell you whether it is healthy."
---

[← Back to Contents](./README.md)

# PPO: Small, Safe Policy Steps

> **The one-sentence version:** To squeeze several gradient steps out of each batch without the policy running away from the data that justified them, PPO weights each action’s update by the ratio of new to old probability and simply stops rewarding that ratio once it leaves [1 − ε, 1 + ε] — a crude, cheap trust region that became the default algorithm for robots in simulation and for RLHF.

{% include stepkit.html %}

## The problem: one step per batch is wasteful

Actor-critic methods collect a batch of <span class="term" data-t="rollout">rollouts</span>, take one gradient step, and throw the data away. Data are expensive, so the obvious move is to take many steps on the same batch. But the <span class="term" data-t="policy-gradient">policy gradient</span> is only valid for data from the policy being updated. After a few steps the policy has changed; keep going and you are optimising a policy the data no longer describe. A single bad, large step can collapse performance, and since an on-policy agent learns from its own behaviour, a collapsed policy collects useless data and may never recover.

We need a way to say how far the policy has moved, and a way to stop before it moves too far.

## Measuring how far a policy moved

The standard measure of how different two probability distributions are is the <dfn id="c-kl-divergence">KL divergence</dfn>:

<div class="eq" markdown="1">
<span class="eq-k">KL divergence</span>
KL(*p* ‖ *q*) = Σₓ *p*(*x*) log [ *p*(*x*) / *q*(*x*) ]
</div>

It is zero exactly when the distributions are equal and grows as they differ. It is not symmetric: KL(*p* ‖ *q*) ≠ KL(*q* ‖ *p*) in general. For two policies, the KL between π<sub>old</sub>(· ∣ *s*) and π<sub>new</sub>(· ∣ *s*), averaged over the states in the batch, measures how much the update changed behaviour — in units of the policy’s own probabilities, not of its parameters. That matters: a tiny change to one weight can swing a softmax from 50/50 to 99/1, while a large change elsewhere might do nothing.

## Trust regions and TRPO

A <dfn id="c-trust-region">trust region</dfn> is a neighbourhood of the current policy within which we trust our estimate of how good a new policy would be. The update becomes a constrained problem: maximise the estimated improvement, subject to the average KL between old and new policy staying below a small δ.

<dfn id="c-trpo">TRPO</dfn> (trust region policy optimisation; Schulman et al., 2015) solves that problem fairly exactly: a natural-gradient direction computed with conjugate gradients and Fisher-vector products, then a line search that backtracks until the KL constraint holds and the objective actually improved. It works, with monotonic-improvement guarantees in theory, but it is complicated, second-order, and awkward with shared actor-critic networks, dropout or very large models.

## The probability ratio

To estimate a new policy’s performance from old data, reweight by how much more likely each action is under the new policy — <span class="term" data-t="importance-sampling">importance sampling</span> again, as in Step 8. The weight is the <dfn id="c-probability-ratio">probability ratio</dfn>:

<div class="eq" markdown="1">
<span class="eq-k">The probability ratio</span>
*r*ₜ(θ) = π<sub>θ</sub>(*a*ₜ ∣ *s*ₜ) / π<sub>θ<sub>old</sub></sub>(*a*ₜ ∣ *s*ₜ)
</div>

It is 1 before any update. The *surrogate objective* 𝔼[*r*ₜ(θ) Âₜ] estimates the new policy’s improvement over the old one, and at θ = θ<sub>old</sub> its gradient is exactly the policy gradient (because ∇*r* = *r* ∇ log π and *r* = 1). Maximise it without limit, though, and nothing stops *r* from running to 100 for one lucky action.

## PPO: clip the ratio

<dfn id="c-ppo">PPO</dfn> (proximal policy optimisation; Schulman et al., 2017) keeps the trust-region idea and drops the second-order machinery. Its key ingredient is the <dfn id="c-clipped-objective">clipped objective</dfn>:

<div class="eq" markdown="1">
<span class="eq-k">PPO’s clipped objective</span>
L<sup>CLIP</sup>(θ) = 𝔼ₜ [ min( *r*ₜ(θ) Âₜ , clip(*r*ₜ(θ), 1 − ε, 1 + ε) Âₜ ) ]  with ε ≈ 0.2
</div>

Read it case by case. If an action was **better than expected** (Â > 0), raising its probability helps — until the ratio reaches 1 + ε; beyond that the objective is flat, so there is no gradient pushing further. If it was **worse than expected** (Â < 0), lowering its probability helps until the ratio reaches 1 − ε, then stops. The `min` makes it a pessimistic bound: clipping can only ever remove incentive, never add it, so if an update has already made things *worse* for some action, that term is not clipped and the gradient pulls it back.

<figure class="plate"><div class="fig" data-fig="ppoclip"><noscript>Two plots of the PPO objective against the ratio r. For A > 0 the objective rises with r and goes flat after 1 + ε. For A < 0 it rises as r falls and goes flat below 1 − ε.</noscript></div><figcaption><b>PPO’s clipped objective.</b> Solid: what PPO maximises. Dashed: the unclipped surrogate. The shaded band is [1 − ε, 1 + ε].</figcaption></figure>

<div class="lab" data-lab="ppoclip" id="lab-ppoclip"></div>

The effect is easiest to see on a single batch optimised for many steps. Below, a four-action policy starts uniform, samples sixteen actions, and action 2 turns out to be good. We run 200 gradient steps on the same batch — once on the plain surrogate, once on the clipped one:

```python
import numpy as np

rng = np.random.default_rng(0)
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
p_old = softmax(np.zeros(4))                                    # uniform policy over 4 actions
actions = rng.choice(4, size=16, p=p_old)                       # one batch of samples
advantages = np.where(actions == 2, 1.0, -0.3) + rng.normal(0, 0.2, size=16)   # action 2 was good

def optimise(eps, steps=200, lr=0.5):
    theta = np.zeros(4)
    for _ in range(steps):                                      # many epochs on the SAME batch
        p = softmax(theta)
        ratio = p[actions] / p_old[actions]
        # the clipped term is flat (zero gradient) once the ratio has moved past 1 +/- eps in the helpful direction
        active = ((advantages > 0) & (ratio < 1 + eps)) | ((advantages < 0) & (ratio > 1 - eps))
        grad = sum(r * A * (np.eye(4)[a] - p) for a, r, A, on in zip(actions, ratio, advantages, active) if on)
        theta += lr * grad / len(actions)
    p = softmax(theta)
    return p, np.sum(p_old * np.log(p_old / p))                 # KL(old || new)

for name, eps in [("unclipped surrogate", np.inf), ("PPO clip, eps = 0.2", 0.2)]:
    p, kl = optimise(eps)
    print(f"{name}: new policy {np.round(p, 3)}  KL(old||new) = {kl:.3f}")
```

```text
unclipped surrogate: new policy [0.002 0.002 0.995 0.002]  KL(old||new) = 3.345
PPO clip, eps = 0.2: new policy [0.196 0.199 0.406 0.2  ]  KL(old||new) = 0.054
```

Unclipped, one batch of sixteen samples is enough to make the policy almost deterministic. Clipped, the policy moves towards action 2 and then stops; the next batch, collected with the new policy, decides whether it should move further.

Look closely, though: action 2’s ratio ended at 0.406 / 0.25 ≈ 1.6, beyond 1 + ε. Its own samples stopped pushing at 1.2, but the bad actions kept being pushed down until *their* ratios reached 0.8, and the softmax handed the freed probability to action 2. The clip removes each sample’s incentive; it is not a hard limit on how far the policy can move. That is why practitioners also watch the KL (below), and why many implementations stop the epoch loop early once it passes a target.

## The PPO loop

A PPO iteration has four stages, and the numbers in the figure are the common defaults.

<figure class="plate"><div class="fig" data-fig="ppoloop"><noscript>One PPO iteration: collect 8 environments × 128 steps; compute GAE advantages; optimise for 4 epochs of 4 minibatches with the clipped loss plus value loss minus entropy bonus; set π<sub>old</sub> to π and repeat. Data is discarded after each round.</noscript></div><figcaption><b>One PPO iteration.</b> Click each stage. PPO is still on-policy: every round collects fresh data.</figcaption></figure>

The full loss is the actor-critic loss from Step 12 with the policy term replaced by the clipped one: −L<sup>CLIP</sup> + 0.5 · value loss − 0.01 · entropy. Advantages come from <span class="term" data-t="gae">GAE</span> with λ = 0.95. Here is the inner loop in PyTorch, CleanRL-style:

```python
# no-run: PPO's update phase in PyTorch (illustrative; batch holds obs, actions, logp_old, adv, returns)
for epoch in range(4):
    for mb in batch.minibatches(4):                               # shuffled
        logits, v = net(mb.obs)
        dist = torch.distributions.Categorical(logits=logits)
        log_ratio = dist.log_prob(mb.actions) - mb.logp_old         # logp_old was stored at collection time
        ratio = log_ratio.exp()
        adv = (mb.adv - mb.adv.mean()) / (mb.adv.std() + 1e-8)
        pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(0.8, 1.2)).mean()    # = -min(r*A, clip(r)*A)
        v_loss = 0.5 * (v - mb.returns).pow(2).mean()
        loss = pg_loss + 0.5 * v_loss - 0.01 * dist.entropy().mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        with torch.no_grad():                                        # diagnostics, logged every update
            approx_kl = ((ratio - 1) - log_ratio).mean()             # a low-variance estimator of KL(old || new)
            clip_frac = ((ratio - 1).abs() > 0.2).float().mean()
```

PPO is not the most sample-efficient algorithm, nor the best on every benchmark. It became the default because it is simple, first-order, works with any network, scales to thousands of parallel environments, and is forgiving of hyperparameters. It trained OpenAI Five to play Dota 2, it is the standard algorithm for legged robots trained in GPU simulators, and it was the RL algorithm in InstructGPT, the recipe behind the first ChatGPT.

## Is it healthy? The diagnostics

RL losses don’t go steadily down the way supervised losses do — the data change as the policy changes — so the loss curve tells you little. A small set of <dfn id="c-ppo-diagnostics">PPO diagnostics</dfn> tells you much more:

- **Approximate KL** per update should be small, roughly 0.01–0.05. Spikes mean steps are too big: lower the learning rate, use fewer epochs, or stop the epoch loop early when KL passes a target.
- **Clip fraction** — the share of samples whose ratio left [1 − ε, 1 + ε] — is typically around 0.1–0.2. Climbing towards 0.3 or more says the same as a KL spike.
- **Entropy** should fall gradually. A crash to near zero means the policy became deterministic too early.
- **Explained variance** of the critic (1 − Var[returns − V] / Var[returns]) should rise towards 1. Near zero or negative means the critic is useless and the advantages are noise.

<figure class="plate"><div class="fig" data-fig="diagnostics"><noscript>Four small plots — policy entropy, approximate KL, clip fraction, explained variance — each with a healthy (green) and an unhealthy (red) curve.</noscript></div><figcaption><b>PPO diagnostics.</b> Schematic healthy and unhealthy patterns; log these four on every run.</figcaption></figure>

<div class="callout ml"><span class="ct">ML brain</span>The clip is a per-sample, data-dependent learning-rate limiter: once a sample has moved the policy “enough”, it stops contributing gradient, like gradient clipping applied in probability space rather than parameter space. Approximate KL is the RL equivalent of watching the update-to-weight ratio in supervised training. And the same machinery transfers unchanged to language models: the actions are tokens, π<sub>old</sub> is the model that generated the batch, and the ratio is computed per token. GRPO (Step 19) is PPO’s clipped loss with the critic replaced by a group average.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>You’re learning to ride a bike. When something works, you do a bit more of it — but not too much at once, or you’ll wobble and fall. PPO is the rule “change a little bit each time, then try again.” If you notice you’ve already changed a lot since your last try, you stop and go practise before changing more.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>Reusing a batch for many steps can move the policy away from the data that justified the update.</li>
<li>The <b>KL divergence</b> measures how far a policy moved; a <b>trust region</b> bounds it; <b>TRPO</b> enforces that bound with second-order optimisation.</li>
<li>The <b>probability ratio</b> π<sub>new</sub>/π<sub>old</sub> reweights old data; the surrogate 𝔼[r Â] has the policy gradient as its gradient at r = 1.</li>
<li><b>PPO</b>’s <b>clipped objective</b> removes the incentive to move r beyond [1 − ε, 1 + ε]; it runs a few epochs of minibatch SGD per batch.</li>
<li><b>PPO diagnostics</b>: approx KL ≈ 0.01–0.05, clip fraction ≈ 0.1–0.2, entropy falling gradually, explained variance rising.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“<b data-t="trpo">TRPO</b> enforces a proper <b data-t="trust-region">trust region</b> on the <b data-t="kl-divergence">KL divergence</b>; <b data-t="ppo">PPO</b> just clips the <b data-t="probability-ratio">probability ratio</b> and calls it a day. The <b data-t="clipped-objective">clipped objective</b> is crude, but it works — as long as you watch the <b data-t="ppo-diagnostics">diagnostics</b>. If approx KL hits 0.2 and clip fraction is 0.4, your learning rate is too high, whatever the loss says.”</p><span class="oh-who">— a robotics engineer, reviewing a training dashboard</span></div>

## Key Takeaways

- Several epochs on one batch is efficient, but the policy must stay close to the one that collected the data.
- KL divergence measures policy change in probability space; TRPO constrains it exactly, PPO approximately.
- PPO maximises 𝔼[min(r Â, clip(r, 1 − ε, 1 + ε) Â)]: no incentive to push a ratio past the band, ε ≈ 0.2.
- Store log π<sub>old</sub> at collection time; compute ratios as exp(log π − log π<sub>old</sub>).
- Judge a PPO run by approximate KL, clip fraction, entropy and explained variance, not by the loss.

## Check Yourself

<details class="check"><summary>An action had advantage +2 and the ratio for it is already 1.35 (ε = 0.2). What gradient does that sample contribute?</summary><p>None. The clipped term clip(1.35) · 2 = 1.2 · 2 = 2.4 is smaller than 1.35 · 2 = 2.7, so the min picks the clipped, flat term, whose gradient with respect to θ is zero.</p></details>
<details class="check"><summary>The same action, but the advantage is −2 and the ratio is 1.35. Now what?</summary><p>The unclipped term 1.35 · (−2) = −2.7 is smaller than the clipped −2.4, so the min picks the unclipped term and the gradient pushes the ratio down. Clipping never protects an update that made things worse.</p></details>
<details class="check"><summary>Why is PPO still on-policy if it takes several steps per batch?</summary><p>All of its steps stay close to the policy that collected the batch (that is what the clip enforces), and the batch is discarded after a few epochs. It never learns from data generated by much older policies.</p></details>
<details class="check"><summary>Explained variance of your critic stays near zero. What does that mean for the actor?</summary><p>The critic’s values don’t predict returns, so GAE advantages are mostly noise; the actor is learning from a very poor baseline.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>You now have the full shared core: values, TD, policy gradients, actor-critic, PPO. The road now forks. Leg D follows it into robotics — continuous actions, simulation, the real world. Leg E follows it into language models. Step 14 starts with what changes when an action is a real number.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Trust Region Policy Optimization | Schulman, Levine, Moritz, Jordan & Abbeel, 2015 | [arXiv:1502.05477](https://arxiv.org/abs/1502.05477) | Trust regions, TRPO |
| Proximal Policy Optimization Algorithms | Schulman, Wolski, Dhariwal, Radford & Klimov, 2017 | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) | The clipped objective, PPO loop and defaults |
| The 37 Implementation Details of PPO | Huang, Dossa, Raffin, Kanervisto & Wang, 2022 | [iclr-blog-track.github.io](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | Practical PPO: minibatches, advantage normalisation, approx KL, clip fraction |
| Approximating KL Divergence | Schulman, 2020 | [joschu.net/blog](http://joschu.net/blog/kl-approx.html) | The (r − 1) − log r estimator |
| Implementation Matters in Deep Policy Gradients | Engstrom et al., 2020 | [arXiv:2005.12729](https://arxiv.org/abs/2005.12729) | How much PPO’s performance depends on code-level details |
| Dota 2 with Large Scale Deep RL (OpenAI Five) | Berner et al. / OpenAI, 2019 | [arXiv:1912.06680](https://arxiv.org/abs/1912.06680) | PPO at scale |
| Learning to Walk in Minutes Using Massively Parallel Deep RL | Rudin, Hoeller, Reist & Hutter, 2022 | [arXiv:2109.11978](https://arxiv.org/abs/2109.11978) | PPO for legged robots in GPU simulation |
| Training language models to follow instructions with human feedback (InstructGPT) | Ouyang et al. / OpenAI, 2022 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | PPO as the RL algorithm in RLHF |
| CleanRL | Huang et al., 2022 | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Single-file PPO reference implementation |
| PPO (this guide, Chapter 10) | divine-benevolence, 2026 | [Chapter 10](10_ppo.md) | The same ideas at reference depth |
