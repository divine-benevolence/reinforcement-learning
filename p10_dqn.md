---
title: "Step 10 — DQN: A CNN Learns Atari"
description: "Pathway step 10. The deep Q-network: Q-learning with a convolutional network on raw Atari screens. The Arcade Learning Environment, the Nature CNN encoder, frame stacking, the replay buffer, the target network, sample efficiency, and the improvements — Double DQN, dueling heads, prioritised replay — that Rainbow combined."
---

[← Back to Contents](./README.md)

# DQN: A CNN Learns Atari

> **The one-sentence version:** DQN is Q-learning with a convolutional network as the Q-function, made stable by two tricks — a replay buffer that shuffles old experience into i.i.d.-looking minibatches, and a frozen target network that stops the regression target from moving every step — and it was the first method to learn dozens of games straight from pixels with one set of hyperparameters.

{% include stepkit.html %}

## Q-learning with a convolutional network

In 2013, and in a 2015 *Nature* paper, Volodymyr Mnih and colleagues at DeepMind took <span class="term" data-t="q-learning">Q-learning</span> and replaced the table with a deep convolutional network: <span class="term" data-t="function-approximation">function approximation</span> at full strength. They called the result the <dfn id="c-dqn">deep Q-network (DQN)</dfn>. The network reads the screen and outputs one Q-value per joystick action; the agent picks the largest (with <span class="term" data-t="epsilon-greedy">ε-greedy</span> exploration), and the network is trained by regressing Q(*s*, *a*) towards the Q-learning target *r* + γ maxₐ′ Q(*s*′, *a*′).

The testbed was the <dfn id="c-ale">Arcade Learning Environment (ALE)</dfn>: an emulator of the 1977 Atari 2600 console exposing dozens of games through one interface — screen in, joystick action out, score change as reward. Breakout, Pong, Space Invaders and Montezuma’s Revenge are all there. The same network architecture and the same hyperparameters were used for all 49 games, and DQN reached at least 75% of a professional human tester’s score on 29 of them. Nothing about any game was built in.

## The CNN that reads the screen

The front of the network is a small convolutional stack that turns pixels into a feature vector; the back is a fully connected head that turns features into Q-values. That convolutional front end is the <dfn id="c-cnn-encoder">CNN encoder</dfn> — the backbone, in your vocabulary. DQN’s is now called the *Nature CNN*: three conv layers, no pooling, then one 512-unit dense layer.

<figure class="plate"><div class="fig" data-fig="naturecnn"><noscript>The Nature DQN network: input 4 × 84 × 84; conv 8×8 stride 4 to 32 × 20 × 20; conv 4×4 stride 2 to 64 × 9 × 9; conv 3×3 stride 1 to 64 × 7 × 7; fully connected 3136 to 512; output 18 Q-values. About 1.69 million parameters, 95% in the fully connected layer.</noscript></div><figcaption><b>The Nature CNN.</b> Click each layer for its arithmetic. Small by vision standards; almost all of its parameters are in the one dense layer.</figcaption></figure>

You can check the arithmetic yourself:

```python
def conv_out(size, k, stride):
    return (size - k) // stride + 1

size, ch, total = 84, 4, 0
for name, out_ch, k, stride in [("conv1", 32, 8, 4), ("conv2", 64, 4, 2), ("conv3", 64, 3, 1)]:
    params = ch * k * k * out_ch + out_ch                    # weights + biases
    size, ch, total = conv_out(size, k, stride), out_ch, total + params
    print(f"{name}:  {ch:3d} x {size:2d} x {size:2d}   {params:>9,} params")
flat = ch * size * size
for name, n_in, n_out in [("fc", flat, 512), ("q-head", 512, 18)]:
    params = n_in * n_out + n_out
    total += params
    print(f"{name:6s}: {n_in:4d} -> {n_out:3d}    {params:>9,} params")
print(f"total {total:,} parameters")
```

```text
conv1:   32 x 20 x 20       8,224 params
conv2:   64 x  9 x  9      32,832 params
conv3:   64 x  7 x  7      36,928 params
fc    : 3136 -> 512    1,606,144 params
q-head:  512 ->  18        9,234 params
total 1,693,362 parameters
```

Why no pooling? Pooling buys translation invariance, which is what you want when the question is “is there a cat?”. For control, the question is “where exactly is the ball?”, and pooling throws that away. The strided convolutions downsample instead.

## Four frames, not one

A single frame is not enough. From one still image of Pong you cannot tell whether the ball is moving left or right, so the <span class="term" data-t="observation">observation</span> does not satisfy the <span class="term" data-t="markov-property">Markov property</span> — a <span class="term" data-t="pomdp">POMDP</span>. DQN’s fix is <dfn id="c-frame-stacking">frame stacking</dfn>: the input is the last four frames, converted to greyscale and resized to 84 × 84, stacked as four channels. Velocity is now visible as the difference between channels. Alongside it comes *frame skip*: the agent chooses an action every fourth frame and the action is repeated in between (with a max over the last two frames to remove sprite flicker). Fewer decisions, and each one matters more.

The full set of Atari preprocessing steps — skip, max-pool over two frames, greyscale, resize, stack, clip rewards to [−1, 1] — is so standard it ships as library wrappers (`AtariPreprocessing` and `FrameStackObservation` in Gymnasium).

## Trick one: the replay buffer

Plain online Q-learning updates on each transition as it arrives and then throws it away. With a neural network this is bad twice over. Consecutive frames are almost identical, so successive gradient steps are strongly correlated — the opposite of the i.i.d. minibatches that SGD assumes. And each expensive transition is used once.

DQN stores the last million transitions (*s*, *a*, *r*, *s*′, done) in a <dfn id="c-replay-buffer">replay buffer</dfn> and trains on random minibatches of 32 drawn from it. Sampling at random breaks the correlation; reuse means each transition contributes to about eight updates on average. It works only because Q-learning is <span class="term" data-t="off-policy">off-policy</span>: the buffer is full of actions chosen by older versions of the policy, and Q-learning does not care who chose them.

```python
import numpy as np
import gymnasium as gym
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity, seed=0):
        self.buf = deque(maxlen=capacity)                    # the oldest transitions fall off the end
        self.rng = np.random.default_rng(seed)
    def add(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))
    def sample(self, n):
        idx = self.rng.choice(len(self.buf), size=n, replace=False)
        s, a, r, s2, d = zip(*(self.buf[i] for i in idx))
        return np.array(s), np.array(a), np.array(r, np.float32), np.array(s2), np.array(d, np.float32)

env = gym.make("CartPole-v1")
env.action_space.seed(0)
buf = ReplayBuffer(10_000)
s, _ = env.reset(seed=0)
for t in range(5_000):
    a = env.action_space.sample()
    s2, r, terminated, truncated, _ = env.step(a)
    buf.add(s, a, r, s2, terminated)                         # store "terminated", not "truncated"
    s = env.reset()[0] if (terminated or truncated) else s2

def neighbour_corr(states):                                  # how alike is each sample to the next one?
    x = states[:, 2]                                          # pole angle
    return np.corrcoef(x[:-1], x[1:])[0, 1]

recent = np.array([tr[0] for tr in list(buf.buf)[-32:]])     # the 32 most recent states, in order
batch = buf.sample(32)[0]                                    # 32 states drawn at random
print(f"buffer holds {len(buf.buf):,} transitions")
print(f"correlation between neighbouring samples: last 32 steps {neighbour_corr(recent):.2f}, "
      f"random minibatch {neighbour_corr(batch):.2f}")
```

```text
buffer holds 5,000 transitions
correlation between neighbouring samples: last 32 steps 0.76, random minibatch -0.23
```

Neighbouring states in time are strongly correlated; a random minibatch from the buffer is close to uncorrelated (with only 32 samples, a value like −0.2 is noise around zero).

Note the done flag. A time-limit cut-off (`truncated`) is not a real ending, so the target should still bootstrap from *s*′; only a true <span class="term" data-t="terminal-state">terminal state</span> (`terminated`) zeroes it. Mixing the two up is one of the most common bugs in hand-written DQNs.

## Trick two: the target network

Step 9 warned that a bootstrapped target computed by the network being trained is a <span class="term" data-t="moving-target">moving target</span>. DQN keeps a second copy of the network, the <dfn id="c-target-network">target network</dfn> with weights θ⁻, and computes the target with it: *y* = *r* + γ maxₐ′ Q(*s*′, *a*′; θ⁻). The copy is frozen and only refreshed — θ⁻ ← θ — every 10,000 steps. Between refreshes, the regression problem holds still, so each stretch of training is ordinary supervised learning on fixed labels. (Many later methods use a slowly moving average instead: θ⁻ ← τθ + (1 − τ)θ⁻ with τ ≈ 0.005 — a “soft” update.)

<figure class="plate"><div class="fig" data-fig="dqnloop"><noscript>The DQN loop: the emulator sends transitions to the replay buffer; minibatches go to the online Q-network; a frozen target network computes the TD target; the loss trains the online network only; every 10,000 steps the online weights are copied into the target network.</noscript></div><figcaption><b>The DQN training loop.</b> Click each block. Data flows through the replay buffer; targets come from the frozen copy.</figcaption></figure>

Together, replay and the target network weaken two legs of the <span class="term" data-t="deadly-triad">deadly triad</span> without removing any: the data are still off-policy and the target still bootstraps, but the update distribution is smoother and the target moves in slow, discrete steps. Here is the core of the update in PyTorch, in the style of the CleanRL single-file implementation:

```python
# no-run: the heart of DQN in PyTorch (needs torch; Atari also needs gymnasium[atari])
import torch, torch.nn as nn, torch.nn.functional as F

class NatureCNN(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
            nn.Linear(512, n_actions))
    def forward(self, x):                                  # x: uint8 frames, shape (B, 4, 84, 84)
        return self.net(x.float() / 255.0)

q, q_target = NatureCNN(n_actions), NatureCNN(n_actions)
q_target.load_state_dict(q.state_dict())
opt = torch.optim.Adam(q.parameters(), lr=1e-4)

def dqn_update(s, a, r, s2, terminated, gamma=0.99, double=True):
    with torch.no_grad():                                  # semi-gradient: no gradient into the target
        if double:                                         # Double DQN: online net picks, target net scores
            a2 = q(s2).argmax(dim=1, keepdim=True)
            q_next = q_target(s2).gather(1, a2).squeeze(1)
        else:                                              # original DQN: max over the target net
            q_next = q_target(s2).max(dim=1).values
        y = r + gamma * (1 - terminated) * q_next
    q_sa = q(s).gather(1, a.long().unsqueeze(1)).squeeze(1)    # Q(s, a) for the actions actually taken
    loss = F.smooth_l1_loss(q_sa, y)                       # Huber loss, as in the Nature paper
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

# training loop: every 4 env steps        -> dqn_update(*buffer.sample(32))
#                every 1,000-10,000 steps -> q_target.load_state_dict(q.state_dict())
```

## The price: data

The Nature DQN trained on 200 million frames per game — about 38 days of continuous play at 60 frames per second — to reach scores a human reaches in minutes or hours. How much interaction an algorithm needs to reach a given level of performance is its <dfn id="c-sample-efficiency">sample efficiency</dfn>, and it is one of the main axes along which RL algorithms are compared. Replay improves it (each transition is reused); the Atari 100k benchmark, which allows only 100,000 agent steps (about two hours of play), exists to measure it. For a simulator, poor sample efficiency costs compute. For a real robot, it costs months and broken hardware — which is why Step 15 trains robots in simulation.

## The improvements

DQN was quickly improved, and the improvements are worth knowing by name because they recur everywhere:

- **<dfn id="c-double-dqn">Double DQN</dfn>** (van Hasselt et al., 2016) fixes <span class="term" data-t="maximization-bias">maximisation bias</span>: the online network chooses the best next action and the target network evaluates it — the double Q-learning idea from Step 8, using the two networks DQN already has. It is the `double=True` branch above.
- **<dfn id="c-dueling-network">Dueling network</dfn>** (Wang et al., 2016) splits the head into two streams, one estimating V(*s*) and one estimating the <span class="term" data-t="advantage">advantage</span> A(*s*, *a*), recombined as Q = V + (A − mean A). In many states the action barely matters; the V stream can learn that without learning every action separately.
- **<dfn id="c-prioritized-replay">Prioritised experience replay</dfn>** (Schaul et al., 2016) samples transitions in proportion to their &#124;<span class="term" data-t="td-error">TD error</span>&#124; — learn most from what surprised you — and corrects the resulting bias with importance-sampling weights.

Combine those three with <span class="term" data-t="n-step">n-step</span> returns, a distributional value head (predicting the whole distribution of returns rather than its mean), and noisy layers for exploration, and you get <dfn id="c-rainbow">Rainbow</dfn> (Hessel et al., 2018). Each piece helped; together they were much better than any one, and the ablation in that paper showed prioritised replay and multi-step returns mattered most.

<div class="callout ml"><span class="ct">ML brain</span>DQN is your CNN classifier with three changes: the labels are made by a frozen copy of the model (like a teacher in distillation, refreshed every 10,000 steps), the dataset is a FIFO queue the model fills itself, and the loss only touches the logit of the action that was taken (`gather`). The Nature CNN is a tiny, pool-free backbone; Step 20 shows that swapping in a ResNet-style encoder — the IMPALA CNN — helps a lot, and that the augmentations you use for images help RL too.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>A computer watched the TV screen of an old video game and pressed buttons. At first it pressed them at random. It kept a diary of everything that happened, and at night it re-read random pages of the diary to learn which buttons led to points. It also wrote its homework answers using last week’s notes, so its answers didn’t keep wobbling. After a lot of playing, it got better than most people at many games.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>DQN</b> = Q-learning + a CNN that maps four stacked 84 × 84 frames to one Q-value per action; tested on the <b>ALE</b> (Atari).</li>
<li>The <b>CNN encoder</b> (Nature CNN) has three strided convs and no pooling; <b>frame stacking</b> makes motion visible, restoring the Markov property.</li>
<li>A <b>replay buffer</b> decorrelates and reuses data (it needs an off-policy learner); a <b>target network</b> freezes the TD target between copies.</li>
<li><b>Sample efficiency</b> — interaction needed for a given performance — is DQN’s weak point and RL’s main currency.</li>
<li><b>Double DQN</b>, <b>dueling</b> heads and <b>prioritised replay</b>, plus n-step, distributional and noisy nets, make <b>Rainbow</b>.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“It’s a vanilla <b data-t="dqn">DQN</b> on the <b data-t="ale">ALE</b>: Nature <b data-t="cnn-encoder">CNN encoder</b>, four-frame <b data-t="frame-stacking">frame stacking</b>, a one-million <b data-t="replay-buffer">replay buffer</b> and a hard <b data-t="target-network">target network</b> copy every 10k steps. If you want better <b data-t="sample-efficiency">sample efficiency</b>, turn on <b data-t="double-dqn">Double DQN</b>, a <b data-t="dueling-network">dueling</b> head and <b data-t="prioritized-replay">prioritised replay</b> — at that point you’ve basically rebuilt <b data-t="rainbow">Rainbow</b>.”</p><span class="oh-who">— a research engineer, setting up an Atari baseline</span></div>

## Key Takeaways

- DQN learns Q(s, a; θ) with a CNN from pixels by regressing onto r + γ max Q(s′, ·; θ⁻); one architecture and one set of hyperparameters played 49 Atari games.
- Frame stacking turns a non-Markov single frame into a (nearly) Markov state; frame skip repeats each action four times.
- Replay buffers break correlation and reuse data, and require an off-policy algorithm. Store `terminated`, not `truncated`, as the done flag.
- Target networks hold the TD target still between periodic copies (or move it slowly with soft updates).
- Rainbow’s ingredients — Double, dueling, prioritised, n-step, distributional, noisy — are the standard DQN toolkit.

## Check Yourself

<details class="check"><summary>Why can’t a policy-gradient method that must learn from its current policy’s data use a big replay buffer the way DQN does?</summary><p>Data in the buffer came from older policies. DQN’s Q-learning target is off-policy — it does not care which policy chose the actions — so old data are fine. An on-policy method’s gradient is only correct for data from the current policy.</p></details>
<details class="check"><summary>Why does DQN stack four frames as input?</summary><p>A single frame does not show motion (direction and speed of the ball), so it is not a Markov state. The difference between stacked frames encodes velocity.</p></details>
<details class="check"><summary>What would happen if you computed the target with the online network instead of the target network?</summary><p>Every gradient step would change the targets as well as the predictions — a moving target — making training much less stable and more prone to divergence.</p></details>
<details class="check"><summary>In Double DQN, which network chooses the next action and which evaluates it?</summary><p>The online network chooses (argmax); the target network evaluates the chosen action.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>DQN outputs one number per action and acts by taking the max. That breaks down for continuous actions (a joint torque) and for enormous action spaces (a vocabulary of 150,000 tokens). Step 11 takes the other road: learn the policy directly.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Playing Atari with Deep Reinforcement Learning | Mnih et al., 2013 | [arXiv:1312.5602](https://arxiv.org/abs/1312.5602) | The first DQN; replay buffer |
| Human-level control through deep reinforcement learning | Mnih et al., 2015 | [doi:10.1038/nature14236](https://doi.org/10.1038/nature14236) | Nature CNN, target network, preprocessing, 49-game results and hyperparameters |
| The Arcade Learning Environment | Bellemare et al., 2013 | [arXiv:1207.4708](https://arxiv.org/abs/1207.4708) | The ALE |
| Revisiting the ALE: Evaluation Protocols and Open Problems | Machado et al., 2018 | [arXiv:1709.06009](https://arxiv.org/abs/1709.06009) | Sticky actions and standard Atari evaluation |
| Deep Reinforcement Learning with Double Q-learning | van Hasselt, Guez & Silver, 2016 | [arXiv:1509.06461](https://arxiv.org/abs/1509.06461) | Double DQN |
| Dueling Network Architectures for Deep RL | Wang et al., 2016 | [arXiv:1511.06581](https://arxiv.org/abs/1511.06581) | Dueling heads |
| Prioritized Experience Replay | Schaul et al., 2016 | [arXiv:1511.05952](https://arxiv.org/abs/1511.05952) | Prioritised replay with importance-sampling correction |
| Rainbow: Combining Improvements in Deep RL | Hessel et al., 2018 | [arXiv:1710.02298](https://arxiv.org/abs/1710.02298) | Rainbow and its ablation |
| Model-Based RL for Atari (SimPLe) | Kaiser et al., 2020 | [arXiv:1903.00374](https://arxiv.org/abs/1903.00374) | The Atari 100k sample-efficiency benchmark |
| CleanRL | Huang et al., 2022 | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Single-file DQN reference implementation (`dqn_atari.py`) |
| Gymnasium wrappers | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/api/wrappers/) | `AtariPreprocessing`, `FrameStackObservation` |
| DQN (this guide, Chapter 7) | divine-benevolence, 2026 | [Chapter 7](07_dqn.md) | The same ideas at reference depth |
