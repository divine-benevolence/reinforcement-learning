---
title: "Function Approximation & Deep Q-Networks"
description: "From tables to networks. The value-prediction objective, semi-gradient TD and why it is not true gradient descent, linear TD's convergence bound, Baird's counterexample and the deadly triad; then DQN in full detail — the Nature CNN, Atari preprocessing, the hyperparameter table, Huber loss, replay and target networks — and every component of Rainbow: overestimation and Double DQN, dueling heads, prioritised replay with importance weights, n-step returns, distributional C51 and QR-DQN, noisy nets. Ends with the Atari evaluation protocol and a complete PyTorch training script."
related:
  - { id: training-cnn, why: "The convolutional backbone, from the image-classification side." }
  - { id: training-loss, why: "Huber loss and regression targets." }
  - { id: training-optim, why: "Adam, RMSProp and gradient clipping as used by DQN." }
---

[← Back to Contents](./README.md)

# Function Approximation & Deep Q-Networks

> **The one-sentence version:** DQN is Q-learning with a convolutional network in place of the table, made stable enough to train by two devices — a replay buffer that turns a stream of correlated experience into shuffled minibatches, and a frozen target network that keeps the regression label from chasing itself — and Rainbow is DQN plus six independently useful fixes.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“It’s the <b data-t="deadly-triad">deadly triad</b>: <b data-t="function-approximation">function approximation</b>, <b data-t="bootstrapping">bootstrapping</b>, <b data-t="off-policy">off-policy</b> data. <b data-t="dqn">DQN</b> survives it with a <b data-t="replay-buffer">replay buffer</b> and a <b data-t="target-network">target network</b>. Then <b data-t="double-dqn">Double DQN</b> for overestimation, <b data-t="dueling-network">dueling</b>, <b data-t="prioritized-replay">PER</b>, n-step, C51, noisy nets — that’s <b data-t="rainbow">Rainbow</b>. And please report sticky-action <b data-t="ale">ALE</b> numbers.”</p><span class="oh-who">— an RL engineer, reviewing an Atari paper</span></div>

## Why tables are not enough

A table has one independent entry per state. That fails twice over: Atari screens have more possible states than atoms in the universe, so the table can’t be stored; and nothing learned about one screen transfers to a nearly identical one, so it couldn’t be filled even if it could be stored. **Function approximation** replaces the table with a parametrised function V̂(*s*; **w**) or Q̂(*s*, *a*; **w**) with far fewer parameters than states. Changing **w** to fix one state’s value changes the values of similar states — that is generalisation, and it is also what makes things unstable.

<figure class="plate"><div class="fig" data-fig="fa"><noscript>Left: a table of values, one independent bar per state. Right: a smooth curve fitted by a few parameters; adjusting one state's value moves its neighbours too.</noscript></div><figcaption><b>Table versus approximator.</b> A network shares parameters across states: one update moves many values.</figcaption></figure>

For prediction, the natural objective is the **mean squared value error** weighted by how often states are visited, μ(*s*):

<div class="eq" markdown="1">
<span class="eq-k">Mean squared value error</span>
VE(**w**) = Σ<sub>s</sub> μ(*s*) [V<sup>π</sup>(*s*) − V̂(*s*; **w**)]²
<span class="eq-w">The average squared gap between the true value and the network’s prediction, weighted by how often each state is visited.</span>
</div>

We can’t compute V<sup>π</sup>, so we substitute a target U<sub>t</sub>: the Monte Carlo return, giving true SGD on VE, or the TD target, giving **semi-gradient TD**:

**w** ← **w** + α [ *R*<sub>t+1</sub> + γ V̂(*S*<sub>t+1</sub>; **w**) − V̂(*S*<sub>t</sub>; **w**) ] ∇V̂(*S*<sub>t</sub>; **w**).

It is “semi” because the target also depends on **w**, but we don’t differentiate through it. That makes it not the gradient of *any* objective. It usually learns faster than the true gradient, but loses gradient descent’s guarantees.

## What is guaranteed, and what isn’t

- **Linear, on-policy TD converges.** With features **x**(*s*) and V̂ = **w**ᵀ**x**(*s*), TD(0) under the on-policy distribution converges to the *TD fixed point*. Its error is within a factor 1/(1 − γ) of the best linear fit (Tsitsiklis & Van Roy 1997).
- **Off-policy linear TD can diverge.** Baird’s counterexample (1995) has seven states, linear features and exact expected updates, yet the weights grow without bound.
- **Nonlinear TD can diverge** even on-policy, and does so in practice when nothing is done about it.

Sutton and Barto call the dangerous combination the **deadly triad**: function approximation + bootstrapping + off-policy training. Any two are safe; all three can diverge. Gradient-TD methods (GTD2, TDC) and emphatic TD restore convergence for linear functions but are rarely used with deep networks. Deep RL instead uses engineering that weakens each leg.

<figure class="plate"><div class="fig" data-fig="triad"><noscript>Three overlapping circles — function approximation, bootstrapping, off-policy — with instability where all three meet; DQN's replay and target network mitigate it.</noscript></div><figcaption><b>The deadly triad.</b> DQN has all three and needs engineering to survive.</figcaption></figure>

## DQN in detail

DQN (Mnih et al. 2013, 2015) learns Q̂(*s*, *a*; θ) with a CNN and minimises

<div class="eq" markdown="1">
<span class="eq-k">The DQN loss</span>
L(θ) = 𝔼<sub>(s,a,r,s′)∼𝒟</sub> [ Huber( *r* + γ maxₐ′ Q̂(*s*′, *a*′; θ⁻) − Q̂(*s*, *a*; θ) ) ]
<span class="eq-w">Regress Q(<i>s</i>, <i>a</i>) towards a one-step target computed with the frozen target network, on transitions drawn at random from the replay buffer. Huber instead of squared error, so that a rare huge error cannot blow up the gradient.</span>
</div>

where 𝒟 is the **replay buffer** and θ⁻ are the **target network** parameters, copied from θ every C updates.

<figure class="plate"><div class="fig" data-fig="naturecnn"><noscript>The Nature CNN: input 4×84×84; conv 32 8×8 stride 4; conv 64 4×4 stride 2; conv 64 3×3 stride 1; fully connected 512; one output per action.</noscript></div><figcaption><b>The Nature DQN network.</b> 1.69 million parameters, no pooling, one Q-value per action.</figcaption></figure>

**Preprocessing**, as introduced in the Nature paper and standardised in Gymnasium’s `AtariPreprocessing`:

| Step | What | Why |
|---|---|---|
| Frame skip 4 | Repeat each action for 4 frames, sum rewards | 4× less computation; human-like reaction time |
| Max-pool last 2 frames | Pixel-wise max of the final two frames of each skip | Some sprites flicker on alternate frames |
| Grayscale, resize to 84×84 | 210×160×3 → 84×84×1 | Colour rarely matters; 7,056 pixels per frame instead of 100,800 values |
| Stack 4 frames | Input is (4, 84, 84) | Velocity and direction become observable (restores the Markov property) |
| Clip rewards to {−1, 0, +1} | sign(*r*) | One learning rate works across games with very different score scales |
| No-op starts | Up to 30 random no-ops at reset | Varied start states, so the agent can’t memorise one action sequence |
| Life loss as terminal (training only) | Optional | Faster credit assignment; disallowed in the modern protocol |

**Hyperparameters** from the Nature paper (Extended Data Table 1):

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| Minibatch | 32 | Discount γ | 0.99 |
| Replay size | 1,000,000 | Replay start | 50,000 frames of random play |
| Update every | 4 actions | Target update C | every 10,000 updates |
| Optimiser | RMSProp, lr 2.5×10⁻⁴, momentum 0.95 | Exploration ε | 1.0 → 0.1 over the first 1M frames |
| Loss | Huber (TD error clipped to [−1, 1] in the gradient) | Evaluation ε | 0.05 |

Modern implementations (CleanRL, Dopamine) typically use Adam with lr 10⁻⁴ and ε = 1.5×10⁻⁴, ε-greedy decayed to 0.01, and a target update every 1,000 steps.

The **Huber loss** is quadratic for &#124;δ&#124; ≤ 1 and linear beyond, so its gradient is the TD error clipped to [−1, 1]. Large, noisy TD errors early in training can’t produce huge updates. This matters more in RL than in supervised learning because the targets themselves are unreliable.

<figure class="plate"><div class="fig" data-fig="dqnloop"><noscript>The DQN loop: the agent acts ε-greedily in the emulator, transitions go into the replay buffer, random minibatches train the online network against targets from the frozen target network, which is periodically refreshed.</noscript></div><figcaption><b>The DQN loop.</b> Acting and learning are decoupled by the buffer; the target network is refreshed every C steps.</figcaption></figure>

## Overestimation and Double DQN

Q-learning’s max over noisy estimates is biased upwards (Chapter 6), and with function approximation the noise is everywhere. Thrun and Schwartz (1993) computed the size of the effect: if all true action values are equal and each estimate has independent uniform noise in [−*e*, *e*], the max over *m* actions overestimates by *e*(*m* − 1)/(*m* + 1).

```python
import numpy as np

# Thrun & Schwartz (1993): all true action values are equal (0), but each estimate has
# independent noise uniform in [-e, e]. How far above the truth does the max land?
rng, e = np.random.default_rng(0), 1.0
for m in [2, 4, 18]:                                    # 18 = the full Atari action set
    q1 = rng.uniform(-e, e, size=(200_000, m))          # one noisy estimate per action
    q2 = rng.uniform(-e, e, size=(200_000, m))          # an independent second estimate
    single = q1.max(1).mean()                           # Q-learning / DQN: max of one estimate
    double = q2[np.arange(len(q1)), q1.argmax(1)].mean()   # Double: pick with q1, score with q2
    print(f"{m:2d} actions: max of noisy estimates = {single:+.3f} "
          f"(theory e(m-1)/(m+1) = {e * (m - 1) / (m + 1):+.3f}), double estimator = {double:+.3f}")
```

```text
 2 actions: max of noisy estimates = +0.333 (theory e(m-1)/(m+1) = +0.333), double estimator = -0.001
 4 actions: max of noisy estimates = +0.600 (theory e(m-1)/(m+1) = +0.600), double estimator = -0.001
18 actions: max of noisy estimates = +0.894 (theory e(m-1)/(m+1) = +0.895), double estimator = +0.000
```

With 18 actions the max lands almost the full noise amplitude *e* above the truth, and the bias is then *bootstrapped*: it is fed into the targets of the preceding states and compounds over the horizon. Selecting with one estimate and scoring with an independent one removes it entirely. **Double DQN** (van Hasselt et al. 2016) implements this with the networks DQN already has:

<div class="eq" markdown="1">
<span class="eq-k">The Double DQN target</span>
*y* = *r* + γ Q̂(*s*′, argmaxₐ′ Q̂(*s*′, *a*′; θ); θ⁻)
<span class="eq-w">The online network chooses the next action; the target network says how good it is.</span>
</div>

The two networks aren’t truly independent (θ⁻ is an old copy of θ), so the fix is partial — but it is a one-line change, and it reduced overestimation and improved scores across Atari.

## Dueling networks

The **dueling architecture** (Wang et al. 2016) splits the head after the convolutional trunk into a value stream V(*s*) and an advantage stream A(*s*, *a*), combined as

<div class="eq" markdown="1">
<span class="eq-k">The dueling aggregation</span>
Q(*s*, *a*) = V(*s*) + A(*s*, *a*) − (1/&#124;𝒜&#124;) Σₐ′ A(*s*, *a*′)
<span class="eq-w">Q is the value of the state plus how much better each action is than the average action. Subtracting the mean advantage stops value leaking between the two streams.</span>
</div>

Subtracting the mean makes the decomposition identifiable: without it, any constant could move between V and A. In many states the action barely matters — no enemy is near — and the V stream learns that from every transition, instead of each action’s value being learned separately.

## Prioritised experience replay

Uniform replay spends most updates on transitions the network already predicts well. **PER** (Schaul et al. 2016) samples transition *i* with probability P(*i*) = *p*ᵢ<sup>α</sup> / Σ *p*ₖ<sup>α</sup>, where *p*ᵢ = &#124;δᵢ&#124; + ε (proportional variant; a rank-based variant uses 1/rank). Non-uniform sampling changes the data distribution and so biases the update. Each sample’s loss is therefore weighted by an importance-sampling correction *w*ᵢ = (N · P(*i*))<sup>−β</sup>, normalised by its maximum, with β annealed from 0.4 to 1 over training:

```python
import numpy as np

# prioritised replay on a toy buffer of 8 transitions
td_err = np.array([0.01, 0.02, 0.05, 0.1, 0.1, 0.2, 0.5, 2.0])
alpha, beta, eps = 0.6, 0.4, 1e-6
p = (np.abs(td_err) + eps) ** alpha                     # priority
P = p / p.sum()                                         # sampling probability
w = (len(P) * P) ** -beta                               # importance-sampling correction
w /= w.max()                                            # normalised so the largest weight is 1
np.set_printoptions(precision=3, suppress=True)
print("|TD error|      ", td_err)
print("P(sample)       ", P, " uniform would be", 1 / len(P))
print("IS weight       ", w)
print("effective weight", P * w / (P * w).sum())
```

```text
|TD error|       [0.01 0.02 0.05 0.1  0.1  0.2  0.5  2.  ]
P(sample)        [0.019 0.028 0.049 0.074 0.074 0.113 0.195 0.448]  uniform would be 0.125
IS weight        [1.    0.847 0.68  0.575 0.575 0.487 0.391 0.28 ]
effective weight [0.045 0.057 0.08  0.102 0.102 0.131 0.182 0.3  ]
```

The most surprising transition is sampled 45% of the time instead of 12.5%, but its loss is down-weighted (0.28), so its effective share of the gradient is 30%. With β = 1 the correction would be complete. α = 0.6 keeps some diversity: α = 0 is uniform, α = 1 is fully greedy. Priorities live in a **sum tree**, so sampling and updating cost O(log N) in a million-entry buffer.

## n-step returns, distributions and noise

- **n-step targets**: *y* = Σ<sub>k=0</sub><sup>n−1</sup> γᵏ *r*<sub>t+k</sub> + γⁿ maxₐ Q̂(*s*<sub>t+n</sub>, *a*; θ⁻), with n = 3 in Rainbow. Reward propagates n times faster. Strictly the target is now slightly on-policy for the stored behaviour, which is usually ignored without harm.
- **Distributional RL** predicts the whole distribution of the return Z(*s*, *a*), not just its mean. **C51** (Bellemare et al. 2017) uses 51 fixed atoms on [−10, 10]. The target distribution *r* + γZ(*s*′, *a*\*) is projected back onto the atoms and fitted with cross-entropy. **QR-DQN** (Dabney et al. 2018) instead learns quantile locations by quantile regression, and IQN samples quantiles. Why it helps is still debated: the extra prediction targets may act as auxiliary tasks that shape the representation.
- **Noisy nets** (Fortunato et al. 2018) replace the final linear layers with ones whose weights are μ + σ ⊙ ε, with learned σ and fresh noise ε. Exploration becomes state-dependent and learned, replacing ε-greedy.

## Rainbow

Rainbow (Hessel et al. 2018) combined all six with DQN and ran an ablation, removing one component at a time:

| Removed component | Effect on median human-normalised score |
|---|---|
| Prioritised replay | Large drop — one of the two most important |
| Multi-step returns | Large drop — the other most important |
| Distributional head | Clear drop, mostly later in training |
| Noisy nets | Drop on some games, gains on others |
| Dueling | Small effect |
| Double Q-learning | Small effect (the distributional head already reduces overestimation) |

## Evaluating on Atari

Atari results are only comparable under the same protocol. Machado et al. (2018) recommend:

| Choice | Recommendation |
|---|---|
| Stochasticity | **Sticky actions**: with probability 0.25 the previous action repeats (`ALE/…-v5` default) |
| Episode end | Game over, not life loss; cap at 108,000 frames (30 minutes) |
| Action set | Full 18 actions |
| Budget | Report frames *and* agent steps (frames = 4 × steps with frame skip 4); 200M frames is the classic budget, 100k steps (Atari 100k) the data-efficient one |
| Score | Human-normalised: (agent − random) / (human − random); aggregate with IQM and confidence intervals over seeds (Chapter 22) |

Later milestones: **R2D2** (recurrent, distributed replay), **Agent57** (above the human baseline on all 57 games, 2020), **MuZero** (a learned model, Chapter 12) and **BBF** (2023: human-level on Atari 100k with a larger ResNet encoder, periodic network resets and a high replay ratio).

## A complete DQN script

This puts the pieces together — Gymnasium’s Atari wrappers, the Nature CNN with an optional dueling head, a uint8 replay buffer, Double DQN targets and Huber loss — following the CleanRL single-file style:

```python
# no-run: complete Double/Dueling DQN for Atari. pip install "gymnasium[atari]" torch
# Breakout reaches a few hundred points in ~10M frames on one GPU.
import random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import gymnasium as gym, ale_py

gym.register_envs(ale_py)

def make_env(env_id="ALE/Breakout-v5", seed=0):
    env = gym.make(env_id, frameskip=1, repeat_action_probability=0.25)   # sticky actions
    env = gym.wrappers.RecordEpisodeStatistics(env)                       # logs the true score
    env = gym.wrappers.AtariPreprocessing(env, noop_max=30, frame_skip=4, screen_size=84,
                                          terminal_on_life_loss=False, grayscale_obs=True)
    env = gym.wrappers.TransformReward(env, lambda r: float(np.sign(r)))  # reward clipping
    env = gym.wrappers.FrameStackObservation(env, 4)                      # obs: (4, 84, 84) uint8
    env.action_space.seed(seed)
    return env

class QNet(nn.Module):
    def __init__(self, n_actions, dueling=True):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(), nn.Flatten())
        self.dueling = dueling
        self.adv = nn.Sequential(nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, n_actions))
        self.val = nn.Sequential(nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, 1))
    def forward(self, x):
        h = self.trunk(x.float() / 255.0)
        a = self.adv(h)
        return self.val(h) + a - a.mean(1, keepdim=True) if self.dueling else a

class Replay:                                   # 100k transitions ≈ 5.6 GB as uint8; 1M needs frame de-duplication
    def __init__(self, size, shape):
        self.s, self.s2 = np.zeros((size, *shape), np.uint8), np.zeros((size, *shape), np.uint8)
        self.a, self.r, self.d = np.zeros(size, np.int64), np.zeros(size, np.float32), np.zeros(size, np.float32)
        self.size, self.i, self.n = size, 0, 0
    def add(self, s, a, r, s2, d):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i], self.d[self.i] = s, a, r, s2, d
        self.i, self.n = (self.i + 1) % self.size, min(self.n + 1, self.size)
    def sample(self, k, dev):
        idx = np.random.randint(0, self.n, k)
        return [torch.as_tensor(x[idx], device=dev) for x in (self.s, self.a, self.r, self.s2, self.d)]

dev = "cuda" if torch.cuda.is_available() else "cpu"
env = make_env()
q, q_targ = QNet(env.action_space.n).to(dev), QNet(env.action_space.n).to(dev)
q_targ.load_state_dict(q.state_dict())
opt = torch.optim.Adam(q.parameters(), lr=1e-4, eps=1.5e-4)
rb = Replay(100_000, (4, 84, 84))
total, learn_start, gamma = 2_500_000, 80_000, 0.99      # agent steps (= 10M frames)

obs, _ = env.reset(seed=0)
for step in range(total):
    eps = max(0.01, 1.0 - 0.99 * step / (0.1 * total))    # 1.0 -> 0.01 over the first 10%
    if random.random() < eps:
        a = env.action_space.sample()
    else:
        with torch.no_grad():
            a = q(torch.as_tensor(np.asarray(obs), device=dev)[None]).argmax(1).item()
    obs2, r, term, trunc, info = env.step(a)
    rb.add(obs, a, r, obs2, float(term))                  # bootstrap through truncation, not termination
    obs = obs2
    if term or trunc:
        if "episode" in info:
            print(f"step {step:>9,}  score {info['episode']['r']:.0f}  eps {eps:.2f}")
        obs, _ = env.reset()

    if step > learn_start and step % 4 == 0:              # one update every 4 agent steps
        s, a_b, r_b, s2, d = rb.sample(32, dev)
        with torch.no_grad():                             # Double DQN target
            a2 = q(s2).argmax(1, keepdim=True)
            y = r_b + gamma * (1 - d) * q_targ(s2).gather(1, a2).squeeze(1)
        q_sa = q(s).gather(1, a_b.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_sa, y)                  # Huber
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        opt.step()
    if step % 1000 == 0:
        q_targ.load_state_dict(q.state_dict())
```

Things to watch while it trains: the mean of Q(*s*, *a*) over a fixed set of held-out states (it should rise smoothly — a steep, sustained climb signals overestimation), the TD loss (it doesn’t need to fall — targets change), and episode score evaluated with ε = 0.05 on separate seeds. Games such as Breakout need FIRE to launch the ball; many implementations add a `FireReset` wrapper to save the agent from discovering that by chance.

<div class="callout ml"><span class="ct">ML brain</span>Three supervised-learning instincts transfer badly here. A falling loss is not progress: the labels move, so the TD loss can rise while the policy improves. Bigger is not automatically better: deep Q-networks lose plasticity and overfit to early data, which is why BBF resets layers periodically. And the training data distribution is created by the model itself, so a bug in the policy shows up as a data problem. What does transfer: the CNN encoder, Adam, gradient clipping, mixed precision for the forward pass, and — as Chapter 19 shows — image augmentation.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“DQN works because of the CNN.”</span><span class="fix">The CNN gives it eyes; replay and the target network make it stable. Together they turn each update into something close to supervised regression on a slowly moving target. Without them, Q-learning with a neural network often diverges — the deadly triad.</span></li><li><span class="myth">“The target network is a second model that is also trained.”</span><span class="fix">It is a frozen snapshot of the online network, copied over every few thousand steps. It receives no gradient. Its only job is to keep the regression target still for a while.</span></li><li><span class="myth">“The replay buffer is only there to reuse data.”</span><span class="fix">Reuse helps sample efficiency, but the bigger win is breaking the correlation between consecutive frames. Training on a random mix of old transitions makes the mini-batches look closer to i.i.d.</span></li><li><span class="myth">“Double DQN trains two networks.”</span><span class="fix">It reuses the two it already has: the online network picks the best next action, and the target network scores it. That one-line change removes most of the overestimation.</span></li></ul></div>

## Key Takeaways

- Function approximation generalises across states; semi-gradient TD regresses V̂ towards a target built from V̂ itself, which is not the gradient of any objective.
- Linear on-policy TD converges near the best linear fit; off-policy or nonlinear TD can diverge — the deadly triad.
- DQN survives the triad with a replay buffer (decorrelated, reused, off-policy data) and a target network (a frozen label), plus Huber loss and reward clipping.
- The max over noisy estimates overestimates by roughly e(m − 1)/(m + 1) and the bias compounds through bootstrapping; Double DQN selects with the online network and evaluates with the target network.
- Dueling heads separate V and A; PER samples by &#124;TD error&#124; with importance-weight correction; n-step, distributional and noisy nets complete Rainbow, where PER and n-step matter most.
- Compare Atari results only under the same protocol: sticky actions, full action set, stated frame budget, human-normalised IQM over seeds.

## Check Yourself

<details class="check"><summary>Why is semi-gradient TD called “semi”?</summary><p>The target R + γV̂(S′; w) depends on w, but the update ignores that dependence and differentiates only V̂(S; w). It follows part of a gradient, and the result is not the gradient of any fixed objective.</p></details>
<details class="check"><summary>Which leg of the deadly triad does each DQN device weaken?</summary><p>The target network weakens bootstrapping's instability by holding the target fixed between copies. The replay buffer doesn't remove off-policy data — it creates it — but its broad, slowly changing data distribution stabilises function approximation by breaking temporal correlations.</p></details>
<details class="check"><summary>Why must the dueling head subtract the mean advantage?</summary><p>Q = V + A is unidentifiable: adding a constant to V and subtracting it from A gives the same Q. Forcing the advantages to average zero pins down V as the state's value.</p></details>
<details class="check"><summary>Why does PER need importance-sampling weights?</summary><p>The update is an expectation over the replay distribution. Sampling high-error transitions more often changes that distribution and biases the solution; weighting each loss by (N·P(i))<sup>−β</sup> undoes the change, fully at β = 1.</p></details>
<details class="check"><summary>A paper reports Atari results with life-loss terminals and no sticky actions. What is the problem?</summary><p>Both make the task easier and more deterministic, so the numbers aren't comparable with results under the Machado et al. protocol — and deterministic environments reward memorising action sequences rather than learning a policy.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 9–11: VE, semi-gradient TD, the deadly triad, Baird's counterexample |
| An analysis of temporal-difference learning with function approximation | Tsitsiklis & Van Roy, 1997 | [doi:10.1109/9.580874](https://doi.org/10.1109/9.580874) | Linear TD convergence and error bound |
| Residual Algorithms: RL with Function Approximation | Baird, 1995 | [doi:10.1016/B978-1-55860-377-6.50013-X](https://doi.org/10.1016/B978-1-55860-377-6.50013-X) | Baird's counterexample |
| Fast gradient-descent methods for TD learning with linear FA | Sutton et al., 2009 | [doi:10.1145/1553374.1553501](https://doi.org/10.1145/1553374.1553501) | GTD2 and TDC |
| Issues in Using Function Approximation for Reinforcement Learning | Thrun & Schwartz, 1993 | [ri.cmu.edu](https://www.ri.cmu.edu/pub_files/pub1/thrun_sebastian_1993_1/thrun_sebastian_1993_1.pdf) | The overestimation formula |
| Playing Atari with Deep Reinforcement Learning | Mnih et al., 2013 | [arXiv:1312.5602](https://arxiv.org/abs/1312.5602) | DQN |
| Human-level control through deep reinforcement learning | Mnih et al., 2015 | [doi:10.1038/nature14236](https://doi.org/10.1038/nature14236) | Nature CNN, preprocessing, hyperparameters |
| Deep Reinforcement Learning with Double Q-learning | van Hasselt, Guez & Silver, 2016 | [arXiv:1509.06461](https://arxiv.org/abs/1509.06461) | Double DQN |
| Dueling Network Architectures for Deep RL | Wang et al., 2016 | [arXiv:1511.06581](https://arxiv.org/abs/1511.06581) | Dueling heads |
| Prioritized Experience Replay | Schaul et al., 2016 | [arXiv:1511.05952](https://arxiv.org/abs/1511.05952) | PER, IS weights, sum tree |
| A Distributional Perspective on Reinforcement Learning | Bellemare, Dabney & Munos, 2017 | [arXiv:1707.06887](https://arxiv.org/abs/1707.06887) | C51 |
| Distributional RL with Quantile Regression | Dabney et al., 2018 | [arXiv:1710.10044](https://arxiv.org/abs/1710.10044) | QR-DQN |
| Noisy Networks for Exploration | Fortunato et al., 2018 | [arXiv:1706.10295](https://arxiv.org/abs/1706.10295) | Noisy nets |
| Rainbow: Combining Improvements in Deep RL | Hessel et al., 2018 | [arXiv:1710.02298](https://arxiv.org/abs/1710.02298) | Rainbow and its ablation |
| Revisiting the Arcade Learning Environment | Machado et al., 2018 | [arXiv:1709.06009](https://arxiv.org/abs/1709.06009) | Sticky actions and the evaluation protocol |
| The Arcade Learning Environment | Bellemare et al., 2013 | [arXiv:1207.4708](https://arxiv.org/abs/1207.4708) | The ALE |
| Recurrent Experience Replay in Distributed RL (R2D2) | Kapturowski et al., 2019 | [openreview.net](https://openreview.net/forum?id=r1lyTjAqYX) | R2D2 |
| Agent57: Outperforming the Atari Human Benchmark | Badia et al., 2020 | [arXiv:2003.13350](https://arxiv.org/abs/2003.13350) | Agent57 |
| Bigger, Better, Faster: Human-level Atari with human-level efficiency | Schwarzer et al., 2023 | [arXiv:2305.19452](https://arxiv.org/abs/2305.19452) | BBF |
| CleanRL | Huang et al., 2022 | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Single-file DQN structure and modern hyperparameters |
| Gymnasium Atari wrappers | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.AtariPreprocessing) | AtariPreprocessing, FrameStackObservation |
