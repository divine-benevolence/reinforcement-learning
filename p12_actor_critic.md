---
title: "Step 12 — Actor-Critic & GAE"
description: "Pathway step 12. A policy (the actor) and a learned value function (the critic) train together: the critic supplies the baseline and a low-variance advantage estimate, the actor follows it. A2C, vectorised environments, and generalised advantage estimation — the λ knob between TD and Monte Carlo that PPO uses by default."
---

[← Back to Contents](./README.md)

# Actor-Critic & GAE

> **The one-sentence version:** Train two heads at once — an actor that chooses actions and a critic that predicts how good states are — and use the critic’s predictions to score each action as soon as its next state is seen, with one knob, λ, choosing how much to trust the critic versus the actual rewards.

{% include stepkit.html %}

## Two networks that help each other

Step 11 ended with the best <span class="term" data-t="baseline">baseline</span>: b(*s*) = V(*s*). But REINFORCE still uses the full Monte Carlo return *G*ₜ, which is noisy, and still has to wait for the episode to end.

<span class="term" data-t="td-learning">TD learning</span> from Step 7 offers both fixes. Learn V(*s*; **w**) with a TD update, and use the <span class="term" data-t="td-error">TD error</span> as the advantage estimate:

<div class="eq" markdown="1">
<span class="eq-k">The TD error as an advantage estimate</span>
δₜ = *r*ₜ₊₁ + γV(*s*ₜ₊₁) − V(*s*ₜ)  ≈  A(*s*ₜ, *a*ₜ)
</div>

If V were exact, the expected value of δₜ given *s*ₜ and *a*ₜ would be exactly the <span class="term" data-t="advantage">advantage</span>. It uses one real reward plus the critic’s guess about the rest: lower variance than *G*ₜ, available after one step.

That gives the <dfn id="c-actor-critic">actor-critic</dfn> architecture. The **actor** is the policy π(*a* ∣ *s*; θ), updated with the policy gradient using the critic’s advantage estimate. The **critic** is the value function V(*s*; **w**), updated by regression onto TD targets. The actor decides; the critic judges; each improves the other. In deep RL they usually share an encoder — a CNN for pixels, an MLP for joint angles — with two small heads on top.

<figure class="plate"><div class="fig" data-fig="ac"><noscript>An observation enters a shared encoder; the actor head outputs π(a ∣ s); the critic head outputs V(s); the advantage r + γV(s′) − V(s) is computed from the critic and scales the actor’s update.</noscript></div><figcaption><b>An actor-critic network.</b> Click a block. One encoder, two heads, three loss terms.</figcaption></figure>

The total loss for one batch has three terms, and you will see this exact combination in every implementation:

<div class="eq" markdown="1">
<span class="eq-k">The actor-critic loss</span>
loss = −𝔼[ Â · log π(*a* ∣ *s*) ] + *c*<sub>v</sub> · 𝔼[ (V(*s*) − V<sup>target</sup>)² ] − *c*<sub>e</sub> · 𝔼[ H(π(· ∣ *s*)) ]
</div>

the policy-gradient term, the value regression (with *c*<sub>v</sub> ≈ 0.5), and the <span class="term" data-t="entropy-bonus">entropy bonus</span> (with *c*<sub>e</sub> ≈ 0.01).

## A2C and many environments at once

In 2016, A3C (asynchronous advantage actor-critic) ran many actor-learners in parallel CPU threads, each updating a shared network whenever it liked. Researchers at OpenAI soon found that a synchronous version did just as well and used GPUs better: step all the copies, wait for all of them, make one batched update. That synchronous version is <dfn id="c-a2c">A2C</dfn> (advantage actor-critic). Each update uses short <span class="term" data-t="rollout">rollouts</span> — typically 5 to 128 steps per copy — and bootstraps the remainder from the critic, with <span class="term" data-t="n-step">n-step</span> returns.

The copies are a <dfn id="c-vectorized-env">vectorised environment</dfn>: *N* independent instances of the environment behind one <span class="term" data-t="gym-api">Gym-style interface</span> that takes a batch of *N* actions and returns a batch of *N* observations, rewards and done flags. Two benefits. The policy network runs one batched forward pass instead of *N* small ones — essential on a GPU. And at any moment the *N* copies are in different situations, so a batch is far less correlated than *N* consecutive steps of one game. That diversity does for on-policy methods what the replay buffer does for DQN, which on-policy methods cannot use.

```python
import numpy as np
import gymnasium as gym

envs = gym.make_vec("CartPole-v1", num_envs=8, vectorization_mode="sync")
obs, _ = envs.reset(seed=0)
envs.action_space.seed(0)
print("one observation batch:", obs.shape)                 # (num_envs, obs_dim)

finished = 0
for step in range(200):
    actions = envs.action_space.sample()                    # one action per copy, shape (8,)
    obs, rewards, terminated, truncated, _ = envs.step(actions)
    finished += int(np.sum(terminated | truncated))         # copies reset themselves automatically
print(f"200 steps x 8 copies = {200 * 8} transitions, {finished} episodes finished along the way")
envs.close()
```

```text
one observation batch: (8, 4)
200 steps x 8 copies = 1600 transitions, 68 episodes finished along the way
```

## GAE: one knob from TD to Monte Carlo

Step 7 found that the <span class="term" data-t="td-lambda">λ-return</span> blends one-step TD and Monte Carlo targets. Apply the same idea to advantages. With TD errors δₜ = *r*ₜ₊₁ + γV(*s*ₜ₊₁) − V(*s*ₜ), define

<div class="eq" markdown="1">
<span class="eq-k">Generalised advantage estimation</span>
Âₜ = δₜ + (γλ) δₜ₊₁ + (γλ)² δₜ₊₂ + …
</div>

This is <dfn id="c-gae">generalised advantage estimation (GAE)</dfn> (Schulman et al., 2016). At λ = 0 it is the one-step TD error: low variance, but biased whenever the critic is wrong. At λ = 1 the critic’s guesses cancel in a telescoping sum and it becomes *G*ₜ − V(*s*ₜ), the Monte Carlo advantage: unbiased, high variance. In between, it is a weighted average of all *n*-step advantage estimates. λ = 0.95 with γ = 0.99 is the default in most PPO code — a direct dial on the <span class="term" data-t="bias-variance">bias–variance</span> trade-off.

<figure class="plate"><div class="fig" data-fig="gaelambda"><noscript>Bars showing the weight GAE gives to TD errors 0, 1, 2, … steps ahead, for λ = 0 (only the first), λ = 0.9, λ = 0.95 and λ = 1 (slowly decaying with γ only).</noscript></div><figcaption><b>How GAE weights future TD errors.</b> Larger λ looks further ahead: less reliance on the critic, more on real rewards.</figcaption></figure>

It is computed backwards through a rollout in a few lines. The `dones` mask stops the sum at episode boundaries; the extra value at the end bootstraps from wherever the rollout was cut off.

```python
import numpy as np

def gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """values has one more entry than rewards: V(s_T) at the end of the rollout, for bootstrapping."""
    T, adv, running = len(rewards), np.zeros(len(rewards)), 0.0
    for t in reversed(range(T)):
        alive = 1.0 - dones[t]                                       # 0 if the episode ended at step t
        delta = rewards[t] + gamma * values[t + 1] * alive - values[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
    return adv, adv + np.asarray(values[:-1])                        # advantages, and the critic's targets

rewards, values, dones = [0, 0, 1], [0.5, 0.6, 0.8, 0.0], [0, 0, 1]
for lam in [0.0, 0.95, 1.0]:
    adv, ret = gae(rewards, values, dones, lam=lam)
    print(f"lambda={lam:<4}  advantages {np.round(adv, 3)}   critic targets {np.round(ret, 3)}")
```

```text
lambda=0.0   advantages [0.094 0.192 0.2  ]   critic targets [0.594 0.792 1.   ]
lambda=0.95  advantages [0.451 0.38  0.2  ]   critic targets [0.951 0.98  1.   ]
lambda=1.0   advantages [0.48 0.39 0.2 ]   critic targets [0.98 0.99 1.  ]
```

At λ = 0 each critic target is the one-step TD target *r* + γV(*s*′); at λ = 1 the targets are exactly the discounted returns 0.99², 0.99 and 1, and the critic’s own guesses have cancelled out. The middle row is the PPO default, and the same numbers appear in the lab below.

<div class="lab" data-lab="gae" id="lab-gae"></div>

The second return value matters as much as the first: Â + V(*s*) is the λ-return, and it is what the critic regresses onto. Advantages are then usually normalised per batch (subtract the mean, divide by the standard deviation) before they scale the policy gradient.

Here is the A2C loss in PyTorch, ready for any encoder:

```python
# no-run: an actor-critic network and the A2C loss in PyTorch (illustrative)
class ActorCritic(nn.Module):
    def __init__(self, encoder, feat_dim, n_actions):
        super().__init__()
        self.encoder = encoder                                 # e.g. the Nature CNN without its head
        self.actor = nn.Linear(feat_dim, n_actions)            # logits of pi(a | s)
        self.critic = nn.Linear(feat_dim, 1)                   # V(s)
    def forward(self, obs):
        h = self.encoder(obs)
        return self.actor(h), self.critic(h).squeeze(-1)

logits, v = net(obs)                                           # obs: (T * N, ...) from the vectorised rollout
dist = torch.distributions.Categorical(logits=logits)
adv = (adv - adv.mean()) / (adv.std() + 1e-8)                  # adv, ret: from gae(), no gradient
loss = (-(dist.log_prob(actions) * adv).mean()
        + 0.5 * (v - ret).pow(2).mean()
        - 0.01 * dist.entropy().mean())
opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
```

<div class="callout ml"><span class="ct">ML brain</span>An actor-critic network is a multi-task model: a shared backbone with a classification head (the actor) and a regression head (the critic), trained with a weighted sum of losses — like a detector’s classification and box-regression heads. The usual multi-task worries apply: the value loss can dominate the shared features, which is why its coefficient is 0.5 and why some implementations (and most LLM setups) use separate networks. The critic in LLM PPO is a whole second language model; GRPO (Step 19) became popular largely by getting rid of it.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>A footballer plays, and a coach watches. After every kick the coach says “that was better than I expected” or “worse than I expected.” The player does more of the kicks the coach liked. Meanwhile the coach is learning too, getting better at guessing how well things will go. They both improve together, and the player gets feedback after every kick instead of only at the end of the match.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>An <b>actor-critic</b> trains a policy (actor) with advantages estimated by a learned value function (critic).</li>
<li>The TD error δ = r + γV(s′) − V(s) is a one-step advantage estimate; the critic is trained by regression onto TD or λ-returns.</li>
<li><b>A2C</b> steps a <b>vectorised environment</b> of N copies in lockstep: batched forward passes, decorrelated data, short rollouts with bootstrapping.</li>
<li><b>GAE</b> sums TD errors weighted by (γλ)ᵏ: λ = 0 is TD (biased, low variance), λ = 1 is Monte Carlo (unbiased, high variance); 0.95 is the default.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“It’s a standard <b data-t="actor-critic">actor-critic</b>: shared CNN trunk, policy and value heads. We started with <b data-t="a2c">A2C</b> on a <b data-t="vectorized-env">vectorised env</b> of 16 copies, five-step <b data-t="rollout">rollouts</b>, and switched the advantage to <b data-t="gae">GAE</b> with λ = 0.95 — the TD-error advantages were too <b data-t="bias-variance">biased</b> while the critic was still bad.”</p><span class="oh-who">— a PhD student, describing their baseline</span></div>

## Key Takeaways

- The critic is a learned baseline that also gives a low-variance, per-step advantage estimate; the actor follows it.
- The standard loss is policy gradient + 0.5 × value MSE − 0.01 × entropy, often with gradient clipping.
- Vectorised environments make on-policy learning efficient: batched inference and decorrelated data.
- GAE’s λ trades bias (trust the critic) against variance (trust the rewards); compute it backwards with a done mask, and regress the critic onto Â + V.

## Check Yourself

<details class="check"><summary>Why does the TD-error advantage have lower variance than G − V(s)?</summary><p>It contains only one random reward and one random next state; the rest of the future is replaced by the critic’s estimate V(s′). G − V(s) contains every future random reward and action.</p></details>
<details class="check"><summary>With γ = 0.99 and λ = 0.95, roughly how far ahead does GAE look?</summary><p>The weights decay as (0.9405)ᵏ, so the effective horizon is about 1/(1 − 0.9405) ≈ 17 steps.</p></details>
<details class="check"><summary>Why can’t A2C just use a replay buffer instead of many parallel environments?</summary><p>A2C is on-policy: its gradient is only valid for data from the current policy. A replay buffer is full of data from older policies.</p></details>
<details class="check"><summary>In the GAE code, what does the <code>alive</code> mask prevent?</summary><p>It stops the advantage from adding TD errors (and bootstrapped values) from the next episode across an episode boundary.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>Actor-critic methods use each batch of fresh data for a single gradient step, then throw it away — wasteful. Take several big steps on the same batch, though, and the policy can change so much that the data no longer describe it, and performance collapses. Step 13 is about taking the largest step that is still safe: PPO.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Asynchronous Methods for Deep RL (A3C) | Mnih et al., 2016 | [arXiv:1602.01783](https://arxiv.org/abs/1602.01783) | Advantage actor-critic with parallel actors; n-step returns; entropy bonus |
| OpenAI Baselines: ACKTR & A2C | Wu, Mansimov, Liao, Radford & Schulman / OpenAI, 2017 | [openai.com/research](https://openai.com/index/openai-baselines-acktr-a2c/) | The synchronous A2C variant |
| High-Dimensional Continuous Control Using Generalized Advantage Estimation | Schulman, Moritz, Levine, Jordan & Abbeel, 2016 | [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) | GAE |
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 13.5: actor-critic methods |
| Gymnasium vector environments | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/api/vector/) | `make_vec`, autoreset |
| The 37 Implementation Details of PPO | Huang et al., 2022 | [iclr-blog-track.github.io](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | GAE with done masks, advantage normalisation, loss coefficients, gradient clipping |
| Actor-critic (this guide, Chapter 9) | divine-benevolence, 2026 | [Chapter 9](09_actor_critic.md) | The same ideas at reference depth |
