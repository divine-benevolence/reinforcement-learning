---
title: "Step 14 — Continuous Control: DDPG, TD3, SAC"
description: "Pathway step 14. When an action is a vector of real numbers — joint torques — the policy outputs a distribution's parameters. Gaussian policies, the MuJoCo simulator, DDPG's deterministic actor, TD3's three fixes, and maximum-entropy RL with SAC, the off-policy workhorse for robot learning."
---

[← Back to Contents](./README.md)

# Continuous Control: DDPG, TD3, SAC

> **The one-sentence version:** For a robot, an action is a vector of real numbers, so the policy outputs the mean and spread of a bell curve instead of one probability per button; on-policy PPO handles that directly, and for data efficiency the off-policy family — DDPG, then TD3, then SAC, which is rewarded for staying as random as it can — reuses every transition many times.

{% include stepkit.html %}

*Leg D follows the shared core into robotics. Steps 14–16 are mostly “robots & agents” ideas — green tags — though several of them come back in the training-models world.*

## Actions that are numbers

An Atari joystick has 18 positions. A robot arm’s <span class="term" data-t="action">action</span> is a torque for each of its seven joints: seven real numbers, each anywhere in a range. That is a <dfn id="c-continuous-action">continuous action space</dfn> — in Gymnasium, a `Box`. You cannot output one Q-value or one probability per action, because there are infinitely many actions.

For a <span class="term" data-t="policy-gradient">policy-gradient</span> method the fix is simple: let the network output the *parameters* of a distribution over actions and sample from it. The standard choice is a <dfn id="c-gaussian-policy">Gaussian policy</dfn>: the network outputs a mean μ(*s*) for each action dimension, and a standard deviation σ (either a separate learned parameter or a second output), and the action is sampled from N(μ, σ²). It is a <span class="term" data-t="stochastic-policy">stochastic policy</span>, so exploration comes built in, and its log-probability has a closed form, so the policy gradient works unchanged. This is exactly how PPO controls robots: same algorithm, Gaussian head instead of softmax.

<figure class="plate"><div class="fig" data-fig="gauss"><noscript>Two bell curves over motor torque from −1 to +1: a narrow one (PPO late in training) and a wide one (SAC, kept wide on purpose).</noscript></div><figcaption><b>A Gaussian policy.</b> The network outputs μ(s) and σ; the action is a sample. How wide σ stays is a design decision.</figcaption></figure>

The code below learns a one-dimensional Gaussian policy with REINFORCE. The reward is −(*a* − 0.7)², so the best action is 0.7. Watch what happens to σ with and without a bonus for keeping the distribution wide:

```python
import numpy as np

def train(alpha, steps=3000, batch=64, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    mu, log_sigma = -1.0, 0.0                                 # start far from the target, and wide
    for _ in range(steps):
        sigma = np.exp(log_sigma)
        a = mu + sigma * rng.standard_normal(batch)            # sample actions from N(mu, sigma^2)
        r = -(a - 0.7) ** 2                                    # reward: get close to 0.7
        adv = r - r.mean()                                     # baseline: the batch mean
        mu += lr * np.mean(adv * (a - mu) / sigma**2)          # d log N / d mu
        log_sigma += lr * (np.mean(adv * ((a - mu)**2 / sigma**2 - 1))   # d log N / d log sigma
                           + alpha)                            # entropy of N(mu, sigma^2) = log sigma + const
    return mu, np.exp(log_sigma)

for alpha in [0.0, 0.1]:
    mu, sigma = train(alpha)
    print(f"entropy weight {alpha}: mu = {mu:.3f}, sigma = {sigma:.3f}   "
          f"(theory for the entropy-regularised optimum: sigma = sqrt(alpha/2) = {np.sqrt(alpha / 2):.3f})")
```

```text
entropy weight 0.0: mu = 0.700, sigma = 0.041   (theory for the entropy-regularised optimum: sigma = sqrt(alpha/2) = 0.000)
entropy weight 0.1: mu = 0.700, sigma = 0.225   (theory for the entropy-regularised optimum: sigma = sqrt(alpha/2) = 0.224)
```

Without the bonus, σ keeps shrinking towards zero: the policy becomes deterministic. With it, σ settles where the reward lost by being random balances the entropy gained — and the analytic answer, σ = √(α/2), matches.

## The simulator: MuJoCo

Continuous-control research runs mostly on <dfn id="c-mujoco">MuJoCo</dfn> (Multi-Joint dynamics with Contact; Todorov et al., 2012), a fast physics engine for articulated bodies with contacts. DeepMind acquired it in 2021 and open-sourced it in 2022. Gymnasium wraps it in the standard <span class="term" data-t="gym-api">Gym API</span>: HalfCheetah (6 action dimensions), Hopper (3), Walker2d (6), Ant (8), Humanoid (17). Results are usually reported after one million environment steps. MJX, its JAX port, runs thousands of copies on a GPU — which Step 15 will need.

## DDPG: a deterministic actor

Off-policy methods can reuse a <span class="term" data-t="replay-buffer">replay buffer</span>, which matters when every sample is expensive. But Q-learning’s maxₐ Q(*s*, *a*) is now an optimisation over a continuous space. <dfn id="c-ddpg">DDPG</dfn> (deep deterministic policy gradient; Lillicrap et al., 2016) trains a network to do that maximisation. It is an <span class="term" data-t="actor-critic">actor-critic</span>:

- the **critic** Q(*s*, *a*; φ) takes the state *and* the action as input and is trained like DQN, with a replay buffer and a slowly-updated <span class="term" data-t="target-network">target network</span>;
- the **actor** μ(*s*; θ) outputs one deterministic action, and is trained to maximise the critic: gradient ascent on Q(*s*, μ(*s*; θ)), backpropagating *through the critic* into the actor (the deterministic policy gradient of Silver et al., 2014).

Exploration comes from adding noise to the actor’s output when acting. DDPG works, but it is brittle: the critic overestimates, the actor exploits those overestimates, and runs can collapse.

## TD3: three fixes

<dfn id="c-td3">TD3</dfn> (twin delayed DDPG; Fujimoto et al., 2018) attacks exactly that failure:

1. **Twin critics.** Learn two Q-networks and use the *smaller* of their target estimates — the clipped double-Q idea, an aggressive cousin of <span class="term" data-t="double-dqn">Double DQN</span> against <span class="term" data-t="maximization-bias">maximisation bias</span>.
2. **Delayed actor updates.** Update the actor (and targets) only every second critic update, so the actor chases a critic that has had time to settle.
3. **Target policy smoothing.** Add small clipped noise to the action used in the target, so the critic cannot develop a sharp, exploitable spike at one action.

## Maximum-entropy RL and SAC

The experiment above hinted at a different philosophy. In <dfn id="c-max-entropy-rl">maximum-entropy RL</dfn> the objective itself includes the policy’s entropy at every step:

<div class="eq" markdown="1">
<span class="eq-k">The maximum-entropy objective</span>
J(π) = 𝔼[ Σₜ γᵗ ( *r*ₜ + α · H(π(· ∣ *s*ₜ)) ) ]
</div>

Unlike the small <span class="term" data-t="entropy-bonus">entropy bonus</span> added to a loss for exploration, this changes what “optimal” means: the best policy is the one that gets high reward *while acting as randomly as possible*. It explores broadly, keeps several good options alive instead of committing to one, and tends to be robust to disturbances. The temperature α sets the trade-off.

<dfn id="c-sac">SAC</dfn> (soft actor-critic; Haarnoja et al., 2018) is the practical algorithm. It is off-policy with a replay buffer and TD3’s twin critics; the actor is a Gaussian policy squashed through tanh into the action bounds; the critics’ targets include the entropy term; and in the standard version α is tuned automatically to hold the entropy near a target. SAC is sample-efficient and forgiving of hyperparameters, which is why it is the usual choice when a robot learns on real hardware — quadrupeds have learned to walk in the real world in hours, and in one study about twenty minutes, with SAC-style methods.

```python
# no-run: the SAC losses in PyTorch (illustrative; actor returns a tanh-squashed sample and its log-prob)
with torch.no_grad():
    a2, logp2 = actor.sample(s2)                                   # fresh action from the CURRENT policy
    q_next = torch.min(q1_targ(s2, a2), q2_targ(s2, a2))           # twin critics: take the smaller
    y = r + gamma * (1 - terminated) * (q_next - alpha * logp2)    # soft target: reward + entropy
critic_loss = (q1(s, a) - y).pow(2).mean() + (q2(s, a) - y).pow(2).mean()

a_new, logp = actor.sample(s)                                      # reparameterised: a = tanh(mu + sigma * eps)
actor_loss = (alpha * logp - torch.min(q1(s, a_new), q2(s, a_new))).mean()
alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()    # auto-tune alpha; target = -dim(A)
# then: soft-update the target critics, theta_targ <- 0.995 * theta_targ + 0.005 * theta
```

So which to use? With a fast simulator and thousands of parallel copies, on-policy PPO is simple and scales (Step 15). With expensive data — a real robot, a slow simulator — off-policy SAC or TD3 squeeze far more out of each step.

<div class="callout ml"><span class="ct">ML brain</span>The SAC actor uses the reparameterisation trick from VAEs: write the action as a = tanh(μ + σ·ε) with ε ~ N(0, 1), so gradients flow from the critic, through the sampled action, into μ and σ. That gives far lower-variance gradients than the score-function (log-derivative) estimator REINFORCE uses — but it needs a differentiable critic, which is exactly what DDPG, TD3 and SAC learn. And twin critics with a min are an ensemble used pessimistically: the same instinct as taking a lower confidence bound.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>Pressing a button is easy: you press it or you don’t. Pushing a swing is different: you can push a tiny bit, a lot, or anything in between. A robot has to choose how hard to push with every joint. So instead of picking a button, it picks a “roughly how hard” and wiggles around it to see what works. One clever robot is told: “do well, but keep wiggling as much as you can” — so it never gets stuck doing just one thing.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>A <b>continuous action</b> is a vector of real numbers; a <b>Gaussian policy</b> outputs μ(s) and σ and samples. PPO with a Gaussian head is the on-policy option.</li>
<li><b>MuJoCo</b> is the standard physics simulator for continuous control (HalfCheetah, Ant, Humanoid…).</li>
<li><b>DDPG</b>: off-policy actor-critic with a deterministic actor trained by backpropagating through the critic.</li>
<li><b>TD3</b>: twin critics (take the min), delayed actor updates, target policy smoothing.</li>
<li><b>Maximum-entropy RL</b> rewards randomness inside the objective; <b>SAC</b> implements it off-policy with automatic temperature tuning.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“For the arm it’s a seven-dimensional <b data-t="continuous-action">continuous action</b>, so <b data-t="ppo">PPO</b> with a <b data-t="gaussian-policy">Gaussian policy</b> is fine in <b data-t="mujoco">MuJoCo</b>. On the real robot we can’t afford that many samples, so we use <b data-t="sac">SAC</b>. <b data-t="ddpg">DDPG</b> kept overestimating; <b data-t="td3">TD3</b> fixed that, but I like that <b data-t="max-entropy-rl">maximum-entropy RL</b> keeps exploring on its own.”</p><span class="oh-who">— a robot-learning engineer, choosing an algorithm</span></div>

## Key Takeaways

- Continuous actions need a policy that outputs distribution parameters; the Gaussian is standard, often tanh-squashed into the action bounds.
- PPO works unchanged with a Gaussian head and is the choice when simulation is cheap and parallel.
- DDPG trains a deterministic actor through a learned critic; TD3 stabilises it with twin critics, delayed updates and target smoothing.
- Maximum-entropy RL makes randomness part of the objective; SAC is its off-policy, sample-efficient, robust implementation.

## Check Yourself

<details class="check"><summary>Why can’t DQN be applied directly to a seven-joint robot arm?</summary><p>DQN needs one output per action and a max over them. With seven continuous torques there are infinitely many actions, so the max becomes an optimisation problem at every step.</p></details>
<details class="check"><summary>How does the DDPG actor get its gradient?</summary><p>It maximises the critic’s estimate Q(s, μ(s)): the gradient of Q with respect to the action is backpropagated through the action into the actor’s parameters.</p></details>
<details class="check"><summary>What does TD3 take the minimum of, and why?</summary><p>The two critics’ target estimates. Function approximation errors make a single critic overestimate, and the actor exploits overestimates; the minimum is a pessimistic estimate that counters this.</p></details>
<details class="check"><summary>In the experiment, why does σ settle at about 0.22 with α = 0.1?</summary><p>The expected reward is −(μ − 0.7)² − σ², and the entropy bonus is α log σ. Maximising −σ² + α log σ gives σ² = α/2, so σ = √0.05 ≈ 0.224.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>Even SAC needs hours of robot time, and an exploring robot breaks things. Step 15 trains in simulation instead — thousands of robots on one GPU — and asks how a policy trained in a simulator can work on a real machine.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| MuJoCo: A physics engine for model-based control | Todorov, Erez & Tassa, 2012 | [doi:10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109) | The simulator |
| MuJoCo (open source) | Google DeepMind, 2022 | [github.com/google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | Open-source MuJoCo and MJX |
| Deterministic Policy Gradient Algorithms | Silver et al., 2014 | [ICML 2014 (PMLR)](https://proceedings.mlr.press/v32/silver14.html) | The deterministic policy gradient |
| Continuous control with deep RL (DDPG) | Lillicrap et al., 2016 | [arXiv:1509.02971](https://arxiv.org/abs/1509.02971) | DDPG |
| Addressing Function Approximation Error in Actor-Critic Methods (TD3) | Fujimoto, van Hoof & Meger, 2018 | [arXiv:1802.09477](https://arxiv.org/abs/1802.09477) | TD3’s three fixes |
| Soft Actor-Critic | Haarnoja, Zhou, Abbeel & Levine, 2018 | [arXiv:1801.01290](https://arxiv.org/abs/1801.01290) | Maximum-entropy RL and SAC |
| Soft Actor-Critic Algorithms and Applications | Haarnoja et al., 2018 | [arXiv:1812.05905](https://arxiv.org/abs/1812.05905) | Automatic temperature tuning; real-robot results |
| Learning to Walk via Deep Reinforcement Learning | Haarnoja et al., 2019 | [arXiv:1812.11103](https://arxiv.org/abs/1812.11103) | SAC on a real quadruped |
| A Walk in the Park: Learning to Walk in 20 Minutes With Model-Free RL | Smith, Kostrikov & Levine, 2022 | [arXiv:2208.07860](https://arxiv.org/abs/2208.07860) | Fast real-world learning with SAC-style methods |
| Spinning Up in Deep RL | Achiam / OpenAI, 2018 | [spinningup.openai.com](https://spinningup.openai.com/en/latest/algorithms/sac.html) | Clear pseudo-code for DDPG, TD3 and SAC |
| Continuous control (this guide, Chapter 11) | divine-benevolence, 2026 | [Chapter 11](11_continuous_control.md) | The same ideas at reference depth |
