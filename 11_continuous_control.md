---
title: "Continuous Control: DDPG, TD3 & SAC"
description: "RL when actions are vectors of real numbers. Gaussian policies and the tanh-squash correction; the deterministic policy gradient and DDPG; how actors exploit critic errors and TD3's three fixes; maximum-entropy RL, soft Bellman backups, the reparameterisation trick and SAC with automatic temperature; PPO for continuous actions; benchmarks, hyperparameter tables, a complete SAC script; and the newer high-update-ratio methods."
related:
  - { id: training-optim, why: "Polyak averaging and target networks resemble EMA weights in supervised training." }
  - { id: model-optimization, why: "Small MLP policies on robots are deployment targets for compression and quantisation." }
---

[← Back to Contents](./README.md)

# Continuous Control: DDPG, TD3 & SAC

> **The one-sentence version:** When an action is a vector of torques, you can’t take a max over actions, so you learn an actor that outputs good actions directly — trained by climbing a learned Q-function (DDPG, TD3) or by maximising Q plus policy entropy (SAC) — and the main engineering problem is stopping the actor from exploiting the critic’s mistakes.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“For <b data-t="continuous-action">continuous actions</b> on <b data-t="mujoco">MuJoCo</b>, start with <b data-t="sac">SAC</b>: <b data-t="max-entropy-rl">max-entropy</b>, auto-tuned α, twin critics. <b data-t="ddpg">DDPG</b> is too brittle; <b data-t="td3">TD3</b> is fine. If you use PPO, it’s a <b data-t="gaussian-policy">Gaussian policy</b> with a state-independent log-std — and don’t forget the tanh log-prob correction in SAC.”</p><span class="oh-who">— a robotics researcher, onboarding a new student</span></div>

## Actions that are numbers

A robot arm’s action might be seven joint torques; a quadruped’s, twelve target joint angles. Each lies in a box such as [−1, 1]<sup>*d*</sup>. Q-learning’s argmaxₐ Q(*s*, *a*) is now an optimisation problem in *d* dimensions at every step, and discretising doesn’t scale (10 levels for each of 12 joints is 10¹² actions). Two families remain:

- **Stochastic policy gradients** with a continuous distribution — usually a **Gaussian** — trained on-policy (PPO, Chapter 10).
- **Off-policy actor-critic** methods that learn Q(*s*, *a*) and train an actor to output actions that Q rates highly (DDPG, TD3, SAC). Replay makes them far more sample-efficient, which matters when samples come from a real robot.

<figure class="plate"><div class="fig" data-fig="gauss"><noscript>A Gaussian policy over a one-dimensional action: the mean and standard deviation are outputs of the network; actions are sampled and squashed into the valid range.</noscript></div><figcaption><b>A Gaussian policy.</b> The network outputs a mean and a spread per action dimension; learning moves the mean and shrinks or widens the spread.</figcaption></figure>

## Gaussian policies and the tanh squash

A diagonal Gaussian policy outputs a mean μ<sub>θ</sub>(*s*) and a log standard deviation per dimension. PPO implementations usually make log σ a free parameter that doesn’t depend on the state, and clip sampled actions to the bounds. SAC instead samples *u* ∼ 𝒩(μ, σ) and **squashes** it with *a* = tanh(*u*) so actions are always in range. Squashing changes the density, and the log-probability needs the change-of-variables correction:

<div class="eq" markdown="1">
<span class="eq-k">The tanh change of variables</span>
log π(*a* ∣ *s*) = log 𝒩(*u*; μ, σ) − Σ<sub>i</sub> log(1 − tanh²(*u*<sub>i</sub>))
<span class="eq-w">Sample <i>u</i> from the Gaussian and squash it with <i>a</i> = tanh(<i>u</i>). Squashing piles probability up near ±1, so the log-density of <i>a</i> is the Gaussian’s log-density minus the log of how much tanh compresses space at <i>u</i>.</span>
</div>

Forgetting the correction is a classic bug. The entropy term in SAC then rewards the wrong thing: it pushes actions to the bounds, where the uncorrected density looks small. A quick check that the formula is right:

```python
import numpy as np

# A tanh-squashed Gaussian: u ~ N(mu, sigma), action a = tanh(u) in (-1, 1).
# Change of variables: log pi(a) = log N(u; mu, sigma) - log(1 - tanh(u)^2).
rng, mu, sigma = np.random.default_rng(0), 0.8, 1.0
u = rng.normal(mu, sigma, 2_000_000)
a = np.tanh(u)

def log_gauss(u):
    return -0.5 * ((u - mu) / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)

h = 0.002                                               # half-width of a narrow bin
for x in (-0.9, -0.5, 0.0, 0.5, 0.9, 0.99):
    ux = np.arctanh(x)
    naive = np.exp(log_gauss(ux))                        # forgetting the correction
    correct = np.exp(log_gauss(ux) - np.log(1 - x ** 2))
    hx = np.mean(np.abs(a - x) < h) / (2 * h)           # empirical density near x
    print(f"a = {x:5.2f}: sampled {hx:6.3f}   corrected formula {correct:6.3f}   uncorrected {naive:6.3f}")
```

```text
a = -0.90: sampled  0.153   corrected formula  0.159   uncorrected  0.030
a = -0.50: sampled  0.207   corrected formula  0.214   uncorrected  0.161
a =  0.00: sampled  0.288   corrected formula  0.290   uncorrected  0.290
a =  0.50: sampled  0.531   corrected formula  0.515   uncorrected  0.387
a =  0.90: sampled  1.674   corrected formula  1.675   uncorrected  0.318
a =  0.99: sampled  3.647   corrected formula  3.644   uncorrected  0.073
```

The corrected density matches the samples everywhere. The uncorrected one is fine at *a* = 0 and wrong by a factor of 50 at *a* = 0.99, exactly where a near-saturated policy lives.

## DDPG: the deterministic policy gradient

For a deterministic actor *a* = μ<sub>θ</sub>(*s*), Silver et al. (2014) showed

<div class="eq" markdown="1">
<span class="eq-k">The deterministic policy gradient</span>
∇<sub>θ</sub>J = 𝔼<sub>s∼𝒟</sub>[ ∇<sub>a</sub>Q(*s*, *a*)&#124;<sub>a=μ<sub>θ</sub>(s)</sub> ∇<sub>θ</sub>μ<sub>θ</sub>(*s*) ]
<span class="eq-w">Ask the critic which way to nudge the action to raise Q, then change θ so that the actor produces that nudge — the chain rule through the critic.</span>
</div>

the chain rule through the critic. Move the action in the direction that increases Q, and move θ to produce that action. No integral over actions is needed, so it is off-policy and has low variance. **DDPG** (Lillicrap et al. 2016) is DQN’s recipe applied to it: a replay buffer, target networks for both actor and critic updated by **Polyak averaging** (θ⁻ ← τθ + (1 − τ)θ⁻, τ = 0.005), and exploration by adding noise to the actor’s output (Ornstein–Uhlenbeck in the paper; plain Gaussian works as well).

DDPG learns fast when it works and is notoriously brittle: performance collapses, and results swing widely across seeds and hyperparameters.

## Actors exploit critic errors

The reason is overestimation, in a stronger form than in DQN. The actor is *optimised* against the critic, so it actively seeks out actions where the critic happens to be too high. Here is an actor following one noisy critic, compared with following the minimum of two independently noisy critics:

```python
import numpy as np

# An actor that climbs a noisy critic. True Q(a) = -a^2 on [-1, 1] (best action 0, value 0).
# Each critic = truth + a random smooth error. How much does the chosen action's critic value overstate the truth?
rng = np.random.default_rng(0)
a = np.linspace(-1, 1, 401)
true_q = -a ** 2

def noisy_critic():
    k = rng.normal(0, 3, 8); ph = rng.uniform(0, 2 * np.pi, 8); amp = rng.normal(0, 0.1, 8)
    return true_q + (amp[:, None] * np.sin(k[:, None] * a + ph[:, None])).sum(0)

over_single, over_min, regret_single, regret_min = [], [], [], []
for _ in range(5000):
    q1, q2 = noisy_critic(), noisy_critic()
    i = q1.argmax()                                     # DDPG: follow one critic uphill
    over_single.append(q1[i] - true_q[i]); regret_single.append(-true_q[i])
    qmin = np.minimum(q1, q2)                           # TD3/SAC: the minimum of two critics
    j = qmin.argmax()
    over_min.append(qmin[j] - true_q[j]); regret_min.append(-true_q[j])
print(f"one critic : estimate exceeds the true value by {np.mean(over_single):+.3f} on average")
print(f"min of two : estimate exceeds the true value by {np.mean(over_min):+.3f} on average")
print(f"true value lost by the chosen action: one critic {np.mean(regret_single):.3f}, min of two {np.mean(regret_min):.3f}")
```

```text
one critic : estimate exceeds the true value by +0.121 on average
min of two : estimate exceeds the true value by +0.001 on average
true value lost by the chosen action: one critic 0.050, min of two 0.044
```

Following one critic, the value the agent *believes* it is getting is systematically too high. That error becomes the bootstrap target for earlier states and compounds through the Bellman backup. Taking the minimum of two critics removes the bias almost completely and also picks slightly better actions. It errs on the side of underestimation, which is far less harmful, because the actor isn’t drawn towards underestimated actions.

## TD3: three fixes

**TD3** (Fujimoto et al. 2018) — *twin delayed DDPG* — adds three changes, each targeting overestimation or its consequences:

1. **Clipped double-Q learning**: two critics; the target uses min(Q<sub>1</sub><sup>−</sup>, Q<sub>2</sub><sup>−</sup>).
2. **Delayed policy updates**: update the actor (and targets) every second critic update, so the actor climbs a critic that has settled.
3. **Target policy smoothing**: compute the target at *a*′ = μ<sup>−</sup>(*s*′) + clip(𝒩(0, 0.2), −0.5, 0.5). Q is smoothed over nearby actions, so the actor can’t exploit a narrow spike.

The ablations show clipped double-Q matters most. TD3 is simple, deterministic at test time, and a strong baseline.

## Maximum-entropy RL and SAC

**Maximum-entropy RL** changes the objective to reward randomness as well as return:

<div class="eq" markdown="1">
<span class="eq-k">The maximum-entropy objective</span>
J(π) = 𝔼[ Σ<sub>t</sub> γ<sup>t</sup> ( *r*<sub>t</sub> + α H(π(· ∣ *s*<sub>t</sub>)) ) ]
<span class="eq-w">Collect reward, and also get paid α for every nat of randomness the policy keeps in each state it visits.</span>
</div>

The optimal policy is as random as possible while still collecting reward. It keeps exploring, it learns *every* good way to solve a task rather than one, and it is more robust to perturbations. The corresponding **soft Bellman backup** is

<div class="eq" markdown="1">
<span class="eq-k">The soft Bellman backup</span>
Q(*s*, *a*) ← *r* + γ 𝔼<sub>a′∼π</sub>[ Q(*s*′, *a*′) − α log π(*a*′ ∣ *s*′) ]
<span class="eq-w">The usual target, except that the next state’s value includes an entropy bonus: −α log π of the action you would take there.</span>
</div>

and for a fixed Q the best policy is π(*a* ∣ *s*) ∝ exp(Q(*s*, *a*)/α) — the same Boltzmann form as the KL-regularised optimum for LLMs (Chapter 14), with the uniform distribution playing the role of the reference.

**SAC** (Haarnoja et al. 2018) puts this together off-policy:

- **Twin critics with the min**, as in TD3, and Polyak-averaged targets.
- **Actor loss** 𝔼<sub>s∼𝒟</sub>[ α log π(*ã* ∣ *s*) − min<sub>i</sub> Q<sub>i</sub>(*s*, *ã*) ], with *ã* = tanh(μ + σ ⊙ ε), ε ∼ 𝒩(0, I). This is the **reparameterisation trick**: sampling noise is moved outside the network, so gradients flow through the sampled action into θ, as in a VAE.
- **Automatic temperature**: α is learned to keep the policy’s entropy near a target H̄ = −dim(𝒜), by minimising 𝔼[−α(log π(*a* ∣ *s*) + H̄)]. That removes the most sensitive hyperparameter.
- At test time, act with the mean tanh(μ).

## A complete SAC script

```python
# no-run: SAC for continuous control. pip install "gymnasium[mujoco]" torch
import copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import gymnasium as gym

env = gym.wrappers.RecordEpisodeStatistics(gym.make("HalfCheetah-v5"))
obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
a_scale = torch.tensor((env.action_space.high - env.action_space.low) / 2, dtype=torch.float32)
a_bias = torch.tensor((env.action_space.high + env.action_space.low) / 2, dtype=torch.float32)
gamma, tau, batch, start, total = 0.99, 0.005, 256, 5_000, 1_000_000

def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, o))

class Actor(nn.Module):
    def __init__(self):
        super().__init__(); self.net = mlp(obs_dim, 2 * act_dim)
    def forward(self, s):
        mu, log_std = self.net(s).chunk(2, dim=-1)
        std = log_std.clamp(-5, 2).exp()
        u = mu + std * torch.randn_like(mu)                       # reparameterisation trick
        a = torch.tanh(u)
        logp = torch.distributions.Normal(mu, std).log_prob(u)
        logp = (logp - torch.log(a_scale * (1 - a.pow(2)) + 1e-6)).sum(-1)   # tanh + scaling correction
        return a * a_scale + a_bias, logp, torch.tanh(mu) * a_scale + a_bias

actor, q1, q2 = Actor(), mlp(obs_dim + act_dim, 1), mlp(obs_dim + act_dim, 1)
q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
log_alpha = torch.zeros(1, requires_grad=True); target_entropy = -act_dim
opt_q = torch.optim.Adam([*q1.parameters(), *q2.parameters()], lr=3e-4)
opt_pi = torch.optim.Adam(actor.parameters(), lr=3e-4)
opt_a = torch.optim.Adam([log_alpha], lr=3e-4)

N = total; buf = {k: np.zeros((N, d), np.float32) for k, d in
                  [("s", obs_dim), ("a", act_dim), ("r", 1), ("s2", obs_dim), ("d", 1)]}
Q = lambda net, s, a: net(torch.cat([s, a], -1)).squeeze(-1)

s, _ = env.reset(seed=0)
for step in range(total):
    if step < start:
        a = env.action_space.sample()                             # random warm-up data
    else:
        with torch.no_grad():
            a = actor(torch.as_tensor(s, dtype=torch.float32)[None])[0][0].numpy()
    s2, r, term, trunc, info = env.step(a)
    for k, v in zip(("s", "a", "r", "s2", "d"), (s, a, r, s2, float(term))):   # store term, not trunc
        buf[k][step] = v
    s = s2
    if term or trunc:
        print(f"step {step:>8,}  return {info['episode']['r']:8.1f}")
        s, _ = env.reset()
    if step < start:
        continue

    idx = np.random.randint(0, step + 1, batch)
    sb, ab, rb, s2b, db = (torch.as_tensor(buf[k][idx]) for k in ("s", "a", "r", "s2", "d"))
    rb, db, alpha = rb.squeeze(-1), db.squeeze(-1), log_alpha.exp().detach()
    with torch.no_grad():                                         # soft, clipped double-Q target
        a2, logp2, _ = actor(s2b)
        y = rb + gamma * (1 - db) * (torch.min(Q(q1_t, s2b, a2), Q(q2_t, s2b, a2)) - alpha * logp2)
    q_loss = F.mse_loss(Q(q1, sb, ab), y) + F.mse_loss(Q(q2, sb, ab), y)
    opt_q.zero_grad(); q_loss.backward(); opt_q.step()

    a_new, logp, _ = actor(sb)                                    # actor: maximise min Q + entropy
    pi_loss = (alpha * logp - torch.min(Q(q1, sb, a_new), Q(q2, sb, a_new))).mean()
    opt_pi.zero_grad(); pi_loss.backward(); opt_pi.step()

    a_loss = -(log_alpha.exp() * (logp.detach() + target_entropy)).mean()   # temperature
    opt_a.zero_grad(); a_loss.backward(); opt_a.step()

    with torch.no_grad():                                         # Polyak-averaged targets
        for net, tgt in ((q1, q1_t), (q2, q2_t)):
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.lerp_(p, tau)
```

## Hyperparameters

| Setting | DDPG | TD3 | SAC |
|---|---|---|---|
| Networks | 2 × 256 (orig. 400–300) | 2 × 256 | 2 × 256 |
| Learning rate | 10⁻³ (actor 10⁻⁴ orig.) | 3×10⁻⁴ | 3×10⁻⁴ |
| Batch / buffer | 256 / 10⁶ | 256 / 10⁶ | 256 / 10⁶ |
| γ, τ | 0.99, 0.005 | 0.99, 0.005 | 0.99, 0.005 |
| Exploration | 𝒩(0, 0.1) on actions | 𝒩(0, 0.1) on actions | The policy's own entropy |
| Specific | — | Policy delay 2; target noise 0.2, clipped at 0.5 | Auto-α, target entropy −dim(𝒜) |
| Random warm-up | 25k steps | 25k steps | 5k–10k steps |

## PPO for continuous actions

On-policy PPO with a Gaussian head is less sample-efficient but scales perfectly with parallel simulation. With thousands of GPU-simulated robots (Isaac Gym, MuJoCo Playground), samples are nearly free and wall-clock time is what counts, so most legged-locomotion policies are trained with PPO (Chapter 13). The continuous-action implementation details: state-independent log σ initialised near 0, separate actor and critic MLPs, observation normalisation with running statistics (clipped to ±10), reward scaling by the running return standard deviation, and actions clipped to bounds only when sent to the environment, not in the log-probability.

## Benchmarks and what came next

The Gymnasium MuJoCo tasks (`HalfCheetah-v5`, `Hopper-v5`, `Walker2d-v5`, `Ant-v5`, `Humanoid-v5`) and the DeepMind Control Suite are the standard benchmarks. Report the return at a fixed number of environment steps (typically 1M), across 5–10 seeds, with confidence intervals (Chapter 22).

The main direction since SAC has been more learning per environment step — a higher **update-to-data (UTD) ratio**:

- **REDQ** (Chen et al. 2021): an ensemble of 10 critics with a min over a random pair; UTD 20.
- **DroQ** (Hiraoka et al. 2022): dropout and layer norm instead of a big ensemble.
- **CrossQ** (Bhatt et al. 2024): batch normalisation and no target networks, at UTD 1.
- **BRO / SimBa** (2024–2025): larger, normalised residual critics with periodic resets — scaling networks finally helps, once plasticity loss is handled.

Model-based methods (TD-MPC2, DreamerV3; Chapter 12) are the other route to sample efficiency, and pixel inputs need the augmentation techniques of Chapter 19.

<div class="callout ml"><span class="ct">ML brain</span>The reparameterisation trick is exactly the one from VAEs: sample ε outside the graph, compute a = f_θ(s, ε), and backpropagate through f. Polyak-averaged target networks are EMA weights — the same idea as the EMA teacher in BYOL or the EMA weights used for evaluation in diffusion training. And "the actor exploits the critic" is adversarial optimisation against a learned model, which you know from GANs: an optimiser pointed at a learned evaluator finds its blind spots, so you make the evaluator pessimistic (min of two critics) or smooth (target smoothing).</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“A tanh-squashed Gaussian has the Gaussian’s log-probability.”</span><span class="fix">Squashing changes the density. Without the change-of-variables correction, the log-probability near the action limits is badly wrong — by a factor of 50 at <i>a</i> = 0.99 in this chapter’s check — and SAC’s entropy term breaks.</span></li><li><span class="myth">“DDPG is a policy-gradient method like PPO.”</span><span class="fix">It is closer to Q-learning: an off-policy critic trained from replay, and an actor that follows the critic’s gradient with respect to the action. No likelihood ratios, no on-policy batches.</span></li><li><span class="myth">“Maximum-entropy RL just adds noise to the actions.”</span><span class="fix">The entropy is part of the objective, so the value function itself rewards keeping options open. The temperature α sets the trade-off, and SAC tunes it automatically to hit a target entropy.</span></li><li><span class="myth">“Twin critics are an ensemble for accuracy.”</span><span class="fix">They exist to be pessimistic. Taking the smaller of two estimates cancels the upward bias of the max: in this chapter’s test, overestimation fell from +0.121 to +0.001.</span></li></ul></div>

## Key Takeaways

- Continuous actions rule out argmax over Q; use a stochastic policy gradient (PPO with a Gaussian) or an off-policy actor trained through a learned critic.
- Squashed Gaussians need the change-of-variables term log(1 − tanh²u) in the log-probability.
- The deterministic policy gradient chains ∇<sub>a</sub>Q into ∇<sub>θ</sub>μ; DDPG is DQN's recipe applied to it, with Polyak-averaged targets.
- Actors seek out critic overestimates; the minimum of two critics removes most of that bias, and TD3 adds delayed actor updates and target smoothing.
- SAC maximises return plus entropy with twin critics, the reparameterisation trick and an automatically tuned temperature; it is the default off-policy baseline.
- PPO dominates when simulation is massively parallel; high-UTD methods (REDQ, DroQ, CrossQ, BRO) push off-policy sample efficiency further.

## Check Yourself

<details class="check"><summary>Why can't DQN handle a 12-dimensional continuous action space?</summary><p>It needs maxₐ Q(s, a) at every step and in every target. Over a continuous 12-dimensional box that is a non-convex optimisation each time, and discretising explodes combinatorially (10 levels per joint is 10¹² actions).</p></details>
<details class="check"><summary>What goes wrong in SAC if you forget the tanh correction?</summary><p>The log-probabilities are wrong — too low near the action bounds. The entropy term then mistakenly rewards saturated actions, so the policy drifts to the bounds and the temperature tuning targets the wrong quantity.</p></details>
<details class="check"><summary>Why is underestimation less harmful than overestimation for an actor-critic?</summary><p>The actor maximises the critic, so it is drawn to actions whose values are overestimated, and those errors are reinforced through bootstrapping. Underestimated actions are simply avoided; the error doesn't attract the policy or compound in the same way.</p></details>
<details class="check"><summary>What does the reparameterisation trick give SAC that REINFORCE lacks?</summary><p>A low-variance pathwise gradient: ∇θ flows through the sampled action into ∇ₐQ, using the critic's slope, instead of the score-function estimator that weights ∇log π by a noisy return.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Deterministic Policy Gradient Algorithms | Silver et al., 2014 | [proceedings.mlr.press/v32/silver14](https://proceedings.mlr.press/v32/silver14.html) | The deterministic policy gradient theorem |
| Continuous control with deep reinforcement learning (DDPG) | Lillicrap et al., 2016 | [arXiv:1509.02971](https://arxiv.org/abs/1509.02971) | DDPG, Polyak targets |
| Addressing Function Approximation Error in Actor-Critic Methods (TD3) | Fujimoto, van Hoof & Meger, 2018 | [arXiv:1802.09477](https://arxiv.org/abs/1802.09477) | Clipped double-Q, delayed updates, target smoothing |
| Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor | Haarnoja et al., 2018 | [arXiv:1801.01290](https://arxiv.org/abs/1801.01290) | SAC; the tanh correction |
| Soft Actor-Critic Algorithms and Applications | Haarnoja et al., 2018 | [arXiv:1812.05905](https://arxiv.org/abs/1812.05905) | Automatic temperature tuning; hyperparameters |
| Reinforcement Learning with Deep Energy-Based Policies | Haarnoja et al., 2017 | [arXiv:1702.08165](https://arxiv.org/abs/1702.08165) | Soft Bellman backups; Boltzmann policies |
| Auto-Encoding Variational Bayes | Kingma & Welling, 2014 | [arXiv:1312.6114](https://arxiv.org/abs/1312.6114) | The reparameterisation trick |
| MuJoCo: A physics engine for model-based control | Todorov, Erez & Tassa, 2012 | [doi:10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109) | The simulator |
| DeepMind Control Suite | Tassa et al., 2018 | [arXiv:1801.00690](https://arxiv.org/abs/1801.00690) | Benchmark tasks |
| Randomized Ensembled Double Q-Learning (REDQ) | Chen et al., 2021 | [arXiv:2101.05982](https://arxiv.org/abs/2101.05982) | High update-to-data ratios |
| Dropout Q-Functions for Doubly Efficient RL (DroQ) | Hiraoka et al., 2022 | [arXiv:2110.02034](https://arxiv.org/abs/2110.02034) | DroQ |
| CrossQ: Batch Normalization in Deep RL for Greater Sample Efficiency and Simplicity | Bhatt et al., 2024 | [arXiv:1902.05605](https://arxiv.org/abs/1902.05605) | CrossQ |
| Bigger, Regularized, Optimistic (BRO) | Nauman et al., 2024 | [arXiv:2405.16158](https://arxiv.org/abs/2405.16158) | Scaling critics |
| CleanRL SAC and TD3 | Huang et al., 2022 | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Script structure |
| Gymnasium MuJoCo environments | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/environments/mujoco/) | v5 tasks |
