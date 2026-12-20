---
title: "Trust Regions, TRPO & PPO"
description: "Why policy updates must be small, and the two ways to enforce it. The monotonic-improvement bound and the surrogate objective; TRPO with conjugate gradients and a line search; PPO's clipped objective case by case, its adaptive-KL sibling, and why clipping is not a true trust region; the complete PPO loop as a working script with the implementation details that matter; hyperparameter tables for Atari, MuJoCo and LLMs; and how to read the diagnostics."
related:
  - { id: training-optim, why: "Learning-rate schedules, Adam ε and gradient clipping, which PPO depends on." }
  - { id: langmod-align, why: "PPO as the optimiser of classic RLHF." }
---

[← Back to Contents](./README.md)

# Trust Regions, TRPO & PPO

> **The one-sentence version:** Reusing a batch of experience for many gradient steps is efficient but dangerous, because the data were collected by the old policy; TRPO limits each update to a small KL ball around the old policy, and PPO gets most of the same safety with a one-line change — clip the probability ratio so the objective stops rewarding moves beyond ±ε.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“<b data-t="trpo">TRPO</b> enforces a real <b data-t="trust-region">trust region</b> on the <b data-t="kl-divergence">KL</b>; <b data-t="ppo">PPO</b> fakes it with a <b data-t="clipped-objective">clipped objective</b> on the <b data-t="probability-ratio">probability ratio</b>. Fine — but watch the <b data-t="ppo-diagnostics">diagnostics</b>: approx-KL over 0.05 or clip fraction over 0.3 means your learning rate or epoch count is too high.”</p><span class="oh-who">— an RL lead, reviewing a training dashboard</span></div>

## The problem: one batch, many steps

An on-policy method collects a batch with policy π<sub>old</sub>, takes one gradient step, and throws the batch away. That wastes most of the information in expensive samples. Taking many steps on the same batch is tempting, but after the first step the data no longer come from the policy being updated. The plain policy-gradient objective then gives the wrong direction, and a few large steps can collapse a policy irreversibly — a collapsed policy collects bad data, which produces bad updates.

## The surrogate objective and the improvement bound

The performance difference lemma (Kakade & Langford 2002) writes the return of a new policy π̃ exactly in terms of the old policy’s advantages:

<div class="eq" markdown="1">
<span class="eq-k">The performance difference lemma</span>
J(π̃) = J(π) + 𝔼<sub>s∼d<sup>π̃</sup>, a∼π̃</sub>[ A<sup>π</sup>(*s*, *a*) ] / (1 − γ)
<span class="eq-w">A new policy’s return equals the old policy’s return plus the old policy’s advantages, averaged over the states and actions the <i>new</i> policy would produce and scaled by the effective horizon 1/(1 − γ).</span>
</div>

The expectation is over the *new* policy’s states, which we don’t have. Replacing *d*<sup>π̃</sup> with *d*<sup>π</sup> and reweighting actions by importance sampling gives the **surrogate objective**

<div class="eq" markdown="1">
<span class="eq-k">The surrogate objective</span>
L<sub>π</sub>(π̃) = 𝔼<sub>s∼d<sup>π</sup>, a∼π</sub>[ *r*(θ) A<sup>π</sup>(*s*, *a*) ],  *r*(θ) = π<sub>θ</sub>(*a* ∣ *s*) / π<sub>old</sub>(*a* ∣ *s*)
<span class="eq-w">Estimate the same thing using the old policy’s samples. Each sample’s advantage is reweighted by how much more (or less) likely the new policy makes its action.</span>
</div>

which matches J to first order at θ = θ<sub>old</sub>. Schulman et al. (2015) bounded the error of the approximation:

<div class="eq" markdown="1">
<span class="eq-k">The improvement bound</span>
J(π̃) ≥ J(π) + L<sub>π</sub>(π̃) − *C* · max<sub>s</sub> KL(π(· ∣ *s*) ‖ π̃(· ∣ *s*))
<span class="eq-w">The new policy’s true return is at least the surrogate’s prediction, minus a penalty that grows with how far the two policies differ in the worst state. Stay close, and improving the surrogate improves the real thing.</span>
</div>

so maximising the surrogate minus a KL penalty guarantees improvement. The penalty coefficient *C* that the theory demands is far too large in practice, which motivates a constraint instead.

## TRPO

**Trust region policy optimisation** maximises the surrogate subject to an average-KL constraint:

<div class="eq" markdown="1">
<span class="eq-k">The TRPO constraint</span>
max<sub>θ</sub> L(θ)  subject to  𝔼<sub>s</sub>[ KL(π<sub>old</sub>(· ∣ *s*) ‖ π<sub>θ</sub>(· ∣ *s*)) ] ≤ δ,  with δ ≈ 0.01
<span class="eq-w">Improve the surrogate as much as possible, as long as the new policy’s average KL from the old one stays below δ.</span>
</div>

Linearising L and taking a quadratic approximation of the KL gives the natural gradient direction F⁻¹**g** (Chapter 8). TRPO computes it without ever forming the Fisher matrix F: **conjugate gradient** needs only Fisher-vector products, which cost one extra backward pass each. It then scales the step to the KL boundary and runs a **backtracking line search** until the true KL constraint holds and the surrogate actually improves. TRPO is reliable but complex, hard to combine with shared actor-critic networks, dropout or recurrent policies, and expensive per update.

## PPO’s clipped objective

PPO (Schulman et al. 2017) keeps the first-order optimiser and changes the objective:

<div class="eq" markdown="1">
<span class="eq-k">PPO’s clipped objective</span>
L<sup>CLIP</sup>(θ) = 𝔼<sub>t</sub>[ min( *r*<sub>t</sub>(θ) Â<sub>t</sub>, clip(*r*<sub>t</sub>(θ), 1 − ε, 1 + ε) Â<sub>t</sub> ) ],  ε ≈ 0.2
<span class="eq-w">Take the smaller of two numbers: the plain surrogate, and the surrogate with the probability ratio clipped to [1 − ε, 1 + ε]. Once an action’s probability has moved ε in the direction its advantage favours, it earns nothing more.</span>
</div>

The min makes the objective a pessimistic bound. For each sample, once the ratio has moved ε in the direction the advantage favours, the objective goes flat and the gradient for that sample is zero. Moves in the *unfavoured* direction are never clipped — if an update accidentally made a good action less likely, the full gradient pushes back.

```python
import numpy as np

eps = 0.2
ratios = np.array([0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5])
print("ratio r = pi_new / pi_old:   " + "".join(f"{r:7.2f}" for r in ratios))
for A in (+1.0, -1.0):
    obj = np.minimum(ratios * A, np.clip(ratios, 1 - eps, 1 + eps) * A)
    # gradient of the objective w.r.t. r: A where the unclipped term is the minimum, 0 where the clip is
    grad = np.where(ratios * A <= np.clip(ratios, 1 - eps, 1 + eps) * A, A, 0.0)
    print(f"A = {A:+.0f}  objective          " + "".join(f"{o:7.2f}" for o in obj))
    print(f"        d objective / d r  " + "".join(f"{g:7.0f}" for g in grad))
```

```text
ratio r = pi_new / pi_old:      0.50   0.80   0.90   1.00   1.10   1.20   1.50
A = +1  objective             0.50   0.80   0.90   1.00   1.10   1.20   1.20
        d objective / d r        1      1      1      1      1      1      0
A = -1  objective            -0.80  -0.80  -0.90  -1.00  -1.10  -1.20  -1.50
        d objective / d r        0     -1     -1     -1     -1     -1     -1
```

Read the four cases from the table. With **A > 0**, the gradient pushes the ratio up until it passes 1 + ε, then switches off. Below 1 it is never clipped, because making a good action less likely is a mistake to undo. With **A < 0**, the gradient pushes the ratio down until it passes 1 − ε, and is never clipped above 1. (At exactly 1 ± ε the two branches meet, and either gradient is valid.)

<figure class="plate"><div class="fig" data-fig="ppoclip"><noscript>The PPO objective as a function of the ratio for positive and negative advantages: flat beyond 1 + ε for positive advantages and below 1 − ε for negative ones.</noscript></div><figcaption><b>The clipped objective.</b> Flat regions mean zero gradient: those samples stop contributing.</figcaption></figure>

<div class="lab" data-lab="ppoclip" id="lab-ppoclip"></div>

**PPO-penalty** is the sibling variant: maximise 𝔼[*r*Â] − β·KL with β adapted after each update (doubled if KL > 1.5 × target, halved if KL < target / 1.5). It is less popular for control, but it is the ancestor of the KL penalty in RLHF.

**Clipping is not a trust region.** Clipping removes the incentive to move a sample’s ratio further. It doesn’t stop the ratio from moving, because other samples’ gradients move the shared parameters too. Ratios routinely end up outside [1 − ε, 1 + ε] (Step 13 showed one reaching 1.6), and with many epochs the KL can grow without bound (Wang et al. 2019; Engstrom et al. 2020). Practical PPO therefore leans on a small number of epochs, minibatch noise, gradient clipping and, optionally, **early stopping when approx-KL exceeds a target**.

## The PPO loop

<figure class="plate"><div class="fig" data-fig="ppoloop"><noscript>One PPO iteration: N environments × T steps of rollouts; compute GAE advantages and returns; K epochs of shuffled minibatch updates on the clipped loss; repeat.</noscript></div><figcaption><b>One PPO iteration.</b> Collect, compute advantages once, then several epochs of minibatch updates on the frozen batch.</figcaption></figure>

Huang et al. (2022) catalogued **37 implementation details** in the reference PPO code and showed that many matter as much as the algorithm. The core ones:

| Detail | What | Why |
|---|---|---|
| Vectorised environments | N parallel envs, fixed T steps each | Batched inference; diverse data |
| Orthogonal init | √2 for hidden layers, 0.01 for the policy head, 1 for the value head | Near-uniform initial policy; stable early training |
| Adam ε = 10⁻⁵ | Instead of 10⁻⁸ | Avoids huge steps on tiny second-moment estimates |
| Linear LR annealing | lr → 0 over training | Smaller late updates |
| GAE | λ = 0.95 | Chapter 9 |
| Minibatch epochs | K epochs × M shuffled minibatches | Sample reuse |
| Per-minibatch advantage normalisation | Zero mean, unit std | Scale-free learning rate |
| Clipped surrogate | ε = 0.1–0.2 | The method |
| Value clipping | Optional; often neutral or harmful | Kept for parity with the original code |
| Global gradient clipping | max norm 0.5 | Robustness to outlier batches |
| Diagnostics | approx-KL, clip fraction, explained variance | Catch problems early |
| Continuous control | State-independent log σ, observation normalisation and clipping, reward scaling | Chapter 11 |

Here is the whole algorithm as one runnable PyTorch script for discrete actions, in CleanRL’s single-file style. It includes correct truncation bootstrapping, which several popular implementations get wrong:

```python
# no-run: complete PPO-clip for discrete actions (CartPole by default). pip install gymnasium torch
import numpy as np, torch, torch.nn as nn
import gymnasium as gym

env_id, N, T, total = "CartPole-v1", 8, 128, 500_000          # envs, steps per env per rollout, env steps
lr, gamma, lam, epochs, n_mb, clip = 2.5e-4, 0.99, 0.95, 4, 4, 0.2
ent_coef, vf_coef, max_norm, target_kl = 0.01, 0.5, 0.5, 0.02
batch, mb_size, n_updates = N * T, N * T // n_mb, total // (N * T)

envs = gym.make_vec(env_id, num_envs=N, vectorization_mode="sync",
                    vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
                    wrappers=[gym.wrappers.RecordEpisodeStatistics])
obs_dim, n_act = envs.single_observation_space.shape[0], envs.single_action_space.n

def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o); nn.init.orthogonal_(l.weight, std); nn.init.zeros_(l.bias); return l

class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.critic = nn.Sequential(layer(obs_dim, 64), nn.Tanh(), layer(64, 64), nn.Tanh(), layer(64, 1, 1.0))
        self.actor = nn.Sequential(layer(obs_dim, 64), nn.Tanh(), layer(64, 64), nn.Tanh(), layer(64, n_act, 0.01))
    def value(self, x):
        return self.critic(x).squeeze(-1)
    def act(self, x, a=None):
        dist = torch.distributions.Categorical(logits=self.actor(x))
        a = dist.sample() if a is None else a
        return a, dist.log_prob(a), dist.entropy(), self.value(x)

agent = Agent()
opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
obs_b = torch.zeros(T, N, obs_dim); act_b = torch.zeros(T, N, dtype=torch.long)
logp_b, rew_b, done_b, val_b = (torch.zeros(T, N) for _ in range(4))

obs = torch.tensor(envs.reset(seed=0)[0], dtype=torch.float32)
for update in range(n_updates):
    opt.param_groups[0]["lr"] = lr * (1 - update / n_updates)              # linear annealing
    for t in range(T):                                                      # ---- 1. collect
        with torch.no_grad():
            a, logp, _, v = agent.act(obs)
        nxt, r, term, trunc, info = envs.step(a.numpy())
        r = torch.tensor(r, dtype=torch.float32)
        cut = np.flatnonzero(trunc & ~term)                                 # time limit: bootstrap
        if len(cut):
            final = torch.tensor(np.stack(info["final_obs"][cut]), dtype=torch.float32)
            with torch.no_grad():
                r[cut] += gamma * agent.value(final)
        obs_b[t], act_b[t], logp_b[t], val_b[t], rew_b[t] = obs, a, logp, v, r
        done_b[t] = torch.tensor(term | trunc, dtype=torch.float32)
        obs = torch.tensor(nxt, dtype=torch.float32)                        # already reset where done
        if "final_info" in info:
            for i in np.flatnonzero(info["final_info"]["_episode"]):
                print(f"update {update:4d}  return {info['final_info']['episode']['r'][i]:6.1f}")

    with torch.no_grad():                                                   # ---- 2. GAE
        next_v = agent.value(obs)
    adv, last = torch.zeros(T, N), torch.zeros(N)
    for t in reversed(range(T)):
        nv = next_v if t == T - 1 else val_b[t + 1]
        live = 1.0 - done_b[t]
        delta = rew_b[t] + gamma * nv * live - val_b[t]
        last = delta + gamma * lam * live * last
        adv[t] = last
    ret = adv + val_b

    b_obs, b_act, b_logp = obs_b.reshape(-1, obs_dim), act_b.reshape(-1), logp_b.reshape(-1)
    b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), val_b.reshape(-1)
    for epoch in range(epochs):                                             # ---- 3. update
        perm = torch.randperm(batch)
        for s in range(0, batch, mb_size):
            mb = perm[s:s + mb_size]
            _, newlogp, ent, newv = agent.act(b_obs[mb], b_act[mb])
            logratio = newlogp - b_logp[mb]
            ratio = logratio.exp()
            mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
            pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - clip, 1 + clip)).mean()
            v_loss = 0.5 * (newv - b_ret[mb]).pow(2).mean()
            loss = pg_loss + vf_coef * v_loss - ent_coef * ent.mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_norm)
            opt.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - logratio).mean().item()
                clip_frac = ((ratio - 1).abs() > clip).float().mean().item()
        if target_kl is not None and approx_kl > target_kl:                 # early stop this update
            break
    ev = 1 - torch.var(b_ret - b_val) / torch.var(b_ret)
    print(f"  kl {approx_kl:.4f}  clipfrac {clip_frac:.2f}  entropy {ent.mean():.3f}  explained var {ev:.2f}")
```

For Atari, swap in the wrappers and shared Nature CNN from Chapter 7 (with obs / 255). For continuous actions, replace the categorical head with a Gaussian (Chapter 11).

## Hyperparameters

| Setting | Atari (PPO paper / CleanRL) | MuJoCo (PPO paper / CleanRL) | LLM RLHF (InstructGPT-style, TRL) |
|---|---|---|---|
| Parallel envs × steps | 8 × 128 | 1 × 2048 | batch of 64–512 prompts, 1–8 completions each |
| Epochs × minibatches | 3–4 × 4 | 10 × 32 | 1–4 × 1–4 |
| Learning rate | 2.5×10⁻⁴, annealed | 3×10⁻⁴, annealed | 10⁻⁶ – 10⁻⁵ (full) / 10⁻⁵ – 10⁻⁴ (LoRA) |
| Clip ε | 0.1 (paper, annealed) – 0.2 | 0.2 | 0.2 |
| γ, λ | 0.99, 0.95 | 0.99, 0.95 | 1.0, 0.95 |
| Entropy coef. | 0.01 | 0.0 | 0 (the KL penalty regularises instead) |
| Value coef. / max grad norm | 0.5–1.0 / 0.5 | 0.5 / 0.5 | 0.1–0.5 / 1.0 |
| Extras | Reward clipping, frame stack | Obs & reward normalisation | Per-token KL penalty to the reference (β ≈ 0.01–0.1), reward whitening |

## Reading the diagnostics

<figure class="plate"><div class="fig" data-fig="diagnostics"><noscript>Four small plots: approx-KL per update, clip fraction, policy entropy, and value explained variance, each with healthy ranges shaded.</noscript></div><figcaption><b>PPO’s vital signs.</b> Log these every update; most failures show up here before they show up in the return.</figcaption></figure>

| Signal | Healthy | If too high | If too low |
|---|---|---|---|
| approx-KL per update | 0.005 – 0.03 | Steps too big: lower lr or epochs, or early-stop at target KL | Barely learning: raise lr |
| Clip fraction | 0.05 – 0.25 | Same as high KL | Clipping is irrelevant; updates may be too small |
| Entropy | Declines slowly | Policy isn't committing: lower the entropy coef. | Premature collapse: raise the entropy coef., check reward scale |
| Explained variance | Rises towards 0.5 – 1 | — | Critic useless (≤ 0): check returns, normalisation, value lr |
| Value loss | Bounded | Return scale changed: normalise rewards | — |

`approx_kl` uses the estimator 𝔼[(*r* − 1) − log *r*], which is unbiased for KL(π<sub>old</sub> ‖ π<sub>new</sub>) and always non-negative (Chapter 14 compares the estimators).

## PPO for language models

In RLHF the “environment” is a prompt, each token is an action, and the reward arrives at the end (Chapter 14). PPO then needs four models in memory — policy, reference, reward model and value model — and a **per-token reward** *r*<sub>t</sub> = −β log(π<sub>θ</sub>(*y*<sub>t</sub>∣·)/π<sub>ref</sub>(*y*<sub>t</sub>∣·)), with the reward-model score added at the last token. GAE runs over tokens with γ = 1. This works (InstructGPT, early ChatGPT), but the value model is expensive and hard to train. That is why most open reasoning-model work moved to critic-free methods such as GRPO and RLOO (Chapter 17), which keep PPO’s clipped ratio and drop its critic.

<div class="callout ml"><span class="ct">ML brain</span>PPO's inner loop is a few epochs of minibatch SGD on a fixed dataset — the part you already know how to tune. The outer loop then regenerates the dataset from the new model. Two consequences: more epochs mean more overfitting to stale data (visible as rising KL and clip fraction, just as rising train/val gap signals overfitting), and the learning rate interacts with the batch size and epochs much as it does in supervised training — except that a bad step changes your future data, so mistakes compound instead of averaging out.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“The clip limits how far the parameters move.”</span><span class="fix">It limits how much the probability of each <i>sampled action</i> is pushed, and only in the direction that helps the objective. Shared parameters can still move a lot, so ratios routinely leave [1 − ε, 1 + ε]. That is why practitioners also watch approx-KL and stop early.</span></li><li><span class="myth">“Outside the clip range the gradient is always zero.”</span><span class="fix">Only on the side that would profit. With A = −1 and a ratio of 1.5 — an action made more likely that should have been made less likely — the gradient is still −1. The min() keeps the pessimistic branch.</span></li><li><span class="myth">“PPO reuses data, so it is off-policy.”</span><span class="fix">It takes a few epochs on a batch from the current policy, and the ratio corrects the small drift within those epochs. Data from many updates ago is not valid PPO data.</span></li><li><span class="myth">“Approx-KL and clip fraction are just logging.”</span><span class="fix">They are the first health checks. Approx-KL above about 0.05, or a clip fraction above about 0.3, means the updates are too large: lower the learning rate or the number of epochs.</span></li></ul></div>

## Key Takeaways

- Reusing on-policy data for many steps needs a constraint: the surrogate objective is only accurate near the old policy.
- The improvement bound J(π̃) ≥ J(π) + L(π̃) − C·KL justifies trust regions; TRPO enforces an average-KL constraint with conjugate gradients and a line search.
- PPO clips the ratio: per sample, the gradient switches off once the ratio has moved ε in the direction the advantage favours, and never in the unfavoured direction.
- Clipping is not a hard trust region; few epochs, gradient clipping and early stopping on approx-KL keep it safe.
- Implementation details (orthogonal init, Adam ε, LR annealing, advantage normalisation, truncation handling) matter as much as the objective.
- Watch approx-KL, clip fraction, entropy and explained variance every update.
- For LLMs, PPO adds a per-token KL penalty and a value model; critic-free successors keep the clip and drop the value model.

## Check Yourself

<details class="check"><summary>A sample has A > 0 and its ratio has fallen to 0.6. Does the clipped objective still give it a gradient?</summary><p>Yes. For A > 0 the clip only applies above 1 + ε. At 0.6 the unclipped term rA is the minimum, so the gradient A·∇r pushes the ratio back up.</p></details>
<details class="check"><summary>Why does TRPO need conjugate gradients rather than inverting the Fisher matrix?</summary><p>F has one row and column per parameter — millions, for a neural network — so it can't be formed or inverted. Conjugate gradient solves Fx = g using only Fisher-vector products, each computable with one extra backward pass.</p></details>
<details class="check"><summary>Your clip fraction is 0.45 and approx-KL is 0.12. What do you change?</summary><p>The updates are too large for the clip to control. Lower the learning rate or the number of epochs, increase the number of minibatches, or set a target KL (e.g. 0.02) for early stopping.</p></details>
<details class="check"><summary>Why is PPO-penalty's adaptive β the ancestor of the RLHF KL penalty?</summary><p>Both subtract β·KL from the objective. PPO-penalty measures KL to the previous policy to keep steps small. RLHF measures KL to a fixed reference model, to keep the policy close to its pretrained behaviour and limit reward hacking.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Approximately Optimal Approximate Reinforcement Learning | Kakade & Langford, 2002 | [ICML 2002](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf) | Performance difference lemma; conservative policy iteration |
| Trust Region Policy Optimization | Schulman et al., 2015 | [arXiv:1502.05477](https://arxiv.org/abs/1502.05477) | Surrogate objective, improvement bound, TRPO |
| Proximal Policy Optimization Algorithms | Schulman et al., 2017 | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) | PPO-clip, PPO-penalty, hyperparameters |
| The 37 Implementation Details of Proximal Policy Optimization | Huang et al., 2022 | [iclr-blog-track.github.io](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | Implementation details table |
| CleanRL: High-quality Single-file Implementations of Deep RL Algorithms | Huang et al., 2022 | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Script structure and defaults |
| Implementation Matters in Deep Policy Gradients | Engstrom et al., 2020 | [arXiv:2005.12729](https://arxiv.org/abs/2005.12729) | Clipping is not a trust region; code-level optimisations |
| Truly Proximal Policy Optimization | Wang, He & Tan, 2019 | [arXiv:1903.07940](https://arxiv.org/abs/1903.07940) | Ratios escaping the clip range |
| What Matters in On-Policy Reinforcement Learning? | Andrychowicz et al., 2021 | [arXiv:2006.05990](https://arxiv.org/abs/2006.05990) | Hyperparameter sensitivity |
| Training language models to follow instructions with human feedback | Ouyang et al., 2022 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | PPO for RLHF |
| The N+ Implementation Details of RLHF with PPO | Huang et al., 2024 | [arXiv:2403.17031](https://arxiv.org/abs/2403.17031) | LLM PPO details |
| Approximating KL Divergence | Schulman, 2020 | [joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html) | The approx-KL estimator |
| TRL PPOTrainer | Hugging Face, 2024 | [huggingface.co/docs/trl](https://huggingface.co/docs/trl/ppo_trainer) | LLM PPO hyperparameters |
