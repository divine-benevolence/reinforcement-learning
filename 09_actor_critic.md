---
title: "Actor-Critic Methods & GAE"
description: "Learning a critic to reduce policy-gradient variance. One-step actor-critic; A3C and A2C with vectorised environments; the combined loss and its coefficients; termination versus truncation; generalised advantage estimation derived, implemented with correct episode-boundary handling, and its λ trade-off measured; value-function training, clipping and normalisation; IMPALA and V-trace for off-policy correction at scale; phasic policy gradient; and what the critic becomes when the actor is a language model."
related:
  - { id: training-optim, why: "Multi-loss optimisation, shared trunks and gradient clipping." }
---

[← Back to Contents](./README.md)

# Actor-Critic Methods & GAE

> **The one-sentence version:** An actor-critic method trains two functions at once — a policy (the actor) that chooses actions, and a value function (the critic) that predicts how well the actor will do — and uses the critic’s predictions to turn noisy returns into low-variance advantage estimates, with GAE’s λ choosing how much to trust the critic.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“It’s a plain <b data-t="a2c">A2C</b> <b data-t="actor-critic">actor-critic</b>: 64 <b data-t="vectorized-env">vectorised envs</b>, 128-step <b data-t="rollout">rollouts</b>, <b data-t="gae">GAE</b> with λ = 0.95, value coefficient 0.5, <b data-t="entropy-bonus">entropy</b> 0.01. Your bug is truncation — you’re zeroing the <b data-t="bootstrapping">bootstrap</b> at the time limit, so the critic thinks every episode ends in a wall.”</p><span class="oh-who">— a senior engineer, reading a junior’s training curves</span></div>

## The actor and the critic

REINFORCE (Chapter 8) weights ∇log π by a Monte Carlo return: unbiased but noisy. An **actor-critic** method learns a **critic** V<sub>φ</sub>(*s*) alongside the **actor** π<sub>θ</sub>(*a* ∣ *s*) and uses it to build the weight. The simplest version uses the one-step TD error as an advantage estimate:

<div class="eq" markdown="1">
<span class="eq-k">The TD error — the critic’s surprise</span>
δ<sub>t</sub> = *r*<sub>t</sub> + γV<sub>φ</sub>(*s*<sub>t+1</sub>) − V<sub>φ</sub>(*s*<sub>t</sub>)
<span class="eq-w">What actually happened one step later (the reward plus the critic’s view of the new state), minus what the critic predicted before acting. Positive means “better than expected”.</span>
</div>

<div class="eq" markdown="1">
<span class="eq-k">One actor-critic step</span>
θ ← θ + α<sub>θ</sub> δ<sub>t</sub> ∇log π<sub>θ</sub>(*a*<sub>t</sub> ∣ *s*<sub>t</sub>),  φ ← φ + α<sub>φ</sub> δ<sub>t</sub> ∇V<sub>φ</sub>(*s*<sub>t</sub>)
<span class="eq-w">The same surprise δ drives both updates. The actor makes the action it took more likely if δ > 0 and less likely if δ < 0. The critic nudges its prediction for this state towards what actually happened.</span>
</div>

𝔼[δ<sub>t</sub> ∣ *s*<sub>t</sub>, *a*<sub>t</sub>] = A<sup>π</sup>(*s*<sub>t</sub>, *a*<sub>t</sub>) when V<sub>φ</sub> = V<sup>π</sup>, so with a perfect critic this is an unbiased advantage with only one step of randomness in it. With an imperfect critic it is biased. This is generalised policy iteration again: the critic evaluates, the actor improves, both at once.

<figure class="plate"><div class="fig" data-fig="ac"><noscript>Actor-critic: the actor (policy) sends actions to the environment; the critic (value function) receives states and rewards, computes the TD error, and sends it to both the actor (as the advantage) and itself (as the regression error).</noscript></div><figcaption><b>Actor and critic.</b> The TD error is both the critic’s regression error and the actor’s advantage signal.</figcaption></figure>

## A3C, A2C and vectorised environments

Deep actor-critic became practical with **A3C** (Mnih et al. 2016): many CPU workers, each with its own environment copy, compute gradients on short n-step rollouts and apply them asynchronously to shared parameters. Parallel workers decorrelate the data — without a replay buffer, so the method stays on-policy. **A2C** is the synchronous version: step *N* environments in lockstep, batch their transitions, take one update. It uses GPUs better and is as good or better in practice, and it is the structure PPO kept.

A **vectorised environment** steps *N* copies together and returns batched arrays. When one copy’s episode ends it resets automatically, so the rollout buffer has shape (*T*, *N*) with episode boundaries scattered through it.

The combined loss for a shared-trunk network, per batch:

L = −𝔼[Â<sub>t</sub> log π<sub>θ</sub>(*a*<sub>t</sub> ∣ *s*<sub>t</sub>)] + *c*<sub>v</sub> 𝔼[(V<sub>φ</sub>(*s*<sub>t</sub>) − V̂<sub>t</sub><sup>target</sup>)²] − *c*<sub>e</sub> 𝔼[H(π<sub>θ</sub>(· ∣ *s*<sub>t</sub>))],

with typical *c*<sub>v</sub> = 0.5 and *c*<sub>e</sub> = 0.01. Advantages are treated as constants (`.detach()`) in the policy term. Whether to share a trunk is a trade-off: sharing halves the computation and lets the value loss shape the features, but the two losses can interfere. Continuous-control implementations usually keep separate networks, and Atari ones usually share a CNN.

## Termination versus truncation

Episodes stop for two different reasons, and confusing them is one of the most common actor-critic bugs (Pardo et al. 2018):

- **Termination**: the MDP really ended — the pole fell, the game is over. The value of what comes next is zero, so the target is just *r*.
- **Truncation**: a time limit cut the episode short; the task would have continued. The next state still has value, so the target must **bootstrap**: *r* + γV(*s*<sub>t+1</sub>), using the real next observation.

Gymnasium reports the two separately (`terminated`, `truncated`). If you treat truncation as termination, the critic learns that states near the time limit are worthless. If the time isn’t in the observation, it can’t even tell which states those are, so its estimates become noisy everywhere.

## Generalised advantage estimation

Between δ<sub>t</sub> (low variance, biased by the critic) and G<sub>t</sub> − V(*s*<sub>t</sub>) (unbiased, high variance) lie the *k*-step advantages Â<sub>t</sub><sup>(k)</sup> = Σ<sub>l=0</sub><sup>k−1</sup> γ<sup>l</sup>δ<sub>t+l</sub>. **GAE** (Schulman et al. 2016) averages all of them with weights (1 − λ)λ<sup>k−1</sup>, which telescopes into a single sum:

<div class="eq" markdown="1">
<span class="eq-k">Generalised advantage estimation</span>
Â<sub>t</sub><sup>GAE(γ, λ)</sup> = Σ<sub>l≥0</sub> (γλ)<sup>l</sup> δ<sub>t+l</sub>
<span class="eq-w">Add up the critic’s surprises from now on, each one discounted a little more than the last. λ sets how far ahead you keep listening: λ = 0 hears only the first surprise, λ = 1 hears all of them.</span>
</div>

λ = 0 gives δ<sub>t</sub>; λ = 1 gives G<sub>t</sub> − V(*s*<sub>t</sub>). It is TD(λ) (Chapter 5) applied to advantages. It is computed backwards in one pass: Â<sub>t</sub> = δ<sub>t</sub> + γλ Â<sub>t+1</sub>, with the recursion cut at every episode boundary. The critic’s regression target is Â<sub>t</sub> + V(*s*<sub>t</sub>), the λ-return.

<figure class="plate"><div class="fig" data-fig="gaelambda"><noscript>GAE weights over future TD errors for several values of λ: λ = 0 uses only the first, λ = 1 weights all of them by γ^l.</noscript></div><figcaption><b>GAE’s weights.</b> λ sets how far into the future the advantage looks before trusting the critic.</figcaption></figure>

Here is GAE with both kinds of boundary handled. Step 2 is truncated: the sum stops there, but δ still bootstraps from the real next state. Step 4 is terminal: no bootstrap at all.

```python
import numpy as np

def gae(rewards, values, next_values, terminated, truncated, gamma=0.99, lam=0.95):
    """Advantages for one rollout of length T from one environment.
    values[t] = V(s_t); next_values[t] = V(s_{t+1}) (the real next state, even after truncation)."""
    T = len(rewards)
    adv, last = np.zeros(T), 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] * (1 - terminated[t]) - values[t]
        cont = 1 - (terminated[t] | truncated[t])         # stop the sum at any episode boundary
        last = delta + gamma * lam * cont * last
        adv[t] = last
    return adv, adv + values                              # advantages and value targets ("returns")

r    = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
v    = np.array([2.0, 1.8, 1.5, 3.0, 2.5])
v2   = np.array([1.8, 1.5, 9.0, 2.5, 2.0])                # V(s') for each step
term = np.array([0, 0, 0, 0, 1])                          # step 4 ends a game: no bootstrap
trunc= np.array([0, 0, 1, 0, 0])                          # step 2 hit the time limit: bootstrap from V(s')=9
for lam in (0.0, 0.95, 1.0):
    a, ret = gae(r, v, v2, term, trunc, gamma=0.9, lam=lam)
    print(f"lambda={lam:4}: advantages {np.round(a, 3)}")
```

```text
lambda= 0.0: advantages [ 0.62  0.55  7.6   0.25 -1.5 ]
lambda=0.95: advantages [ 6.646  7.048  7.6   -1.032 -1.5  ]
lambda= 1.0: advantages [ 7.271  7.39   7.6   -1.1   -1.5  ]
```

The truncated step’s advantage is 1 + 0.9 × 9 − 1.5 = 7.6 for every λ — its bootstrap is the only information about the future. With λ > 0 that good news also flows back to steps 0 and 1, but not across the boundary into step 3, which belongs to the next episode. Setting `truncated` to count as terminal would have turned 7.6 into −0.5.

<div class="lab" data-lab="gae" id="lab-gae"></div>

### What λ trades, measured

Why does the default sit near λ = 0.95 rather than at either end? It depends on how good the critic is — and the critic starts out bad. In a 10-cell corridor the policy steps right with probability 0.7. Each step costs 0.1 plus noise, and the right end pays +1, so stepping right is clearly better. Below: how well each λ’s advantage estimates separate “right” from “left” in the same cell (the signal the policy gradient needs), and how noisy they are.

```python
import numpy as np

# Does the advantage estimate tell "right" from "left"? A corridor of 10 cells; the policy steps right
# with prob 0.7, left with 0.3; each step costs 0.1 (plus noise); reaching the right end pays +1.
rng, L, gamma, p_right, noise = np.random.default_rng(0), 10, 0.99, 0.7, 0.3
M, b = np.eye(L), np.zeros(L)                           # exact V under this policy (Bellman equations)
for s in range(L):
    for s2, p in ((min(s + 1, L), p_right), (max(s - 1, 0), 1 - p_right)):
        b[s] += p * (-0.1 + (1.0 if s2 == L else 0.0))
        if s2 < L:
            M[s, s2] -= gamma * p
V = np.append(np.linalg.solve(M, b), 0.0)               # V[L] = 0: the terminal state
Q = lambda s, s2: -0.1 + (s2 == L) + gamma * V[s2]
true_gap = np.mean([Q(s, s + 1) - Q(s, max(s - 1, 0)) for s in range(1, L)])

def episode():
    s, S, S2, Rw = 0, [], [], []
    while s < L:
        s2 = min(s + 1, L) if rng.random() < p_right else max(s - 1, 0)
        S.append(s); S2.append(s2); Rw.append(-0.1 + (s2 == L) + noise * rng.normal()); s = s2
    return np.array(S), np.array(S2), np.array(Rw)

data = [episode() for _ in range(3000)]
lams = (0.0, 0.5, 0.9, 0.95, 1.0)
critics = {"untrained: V = 0": 0 * V, "half-trained: V/2": V / 2, "perfect": V}
print(f"true A(right) - A(left), averaged over cells: {true_gap:.2f}")
print(f"{'critic':18s}" + "".join(f"{'λ = ' + str(l):>14}" for l in lams))
for name, Vh in critics.items():
    row = []
    for lam in lams:
        S_all, right_all, adv_all = [], [], []
        for S, S2, Rw in data:
            delta = Rw + gamma * Vh[S2] - Vh[S]
            adv, last = np.zeros(len(S)), 0.0
            for t in reversed(range(len(S))):           # GAE: discounted sum of TD errors
                last = delta[t] + gamma * lam * last; adv[t] = last
            S_all.append(S); right_all.append(S2 > S); adv_all.append(adv)
        S_all, right_all, adv_all = map(np.concatenate, (S_all, right_all, adv_all))
        gaps = [adv_all[(S_all == s) & right_all].mean() - adv_all[(S_all == s) & ~right_all].mean()
                for s in range(1, L)]
        cell_mean = np.array([adv_all[S_all == s].mean() for s in range(L)])
        spread = np.std(adv_all - cell_mean[S_all])      # noise around each cell's average
        row.append(f"{np.mean(gaps):.2f} ± {spread:.2f}")
    print(f"{name:18s}" + "".join(f"{c:>14}" for c in row))
```

```text
true A(right) - A(left), averaged over cells: 0.45
critic                   λ = 0.0       λ = 0.5       λ = 0.9      λ = 0.95       λ = 1.0
untrained: V = 0     0.11 ± 0.32   0.16 ± 0.37   0.31 ± 0.68   0.36 ± 0.86   0.44 ± 1.24
half-trained: V/2    0.28 ± 0.33   0.30 ± 0.38   0.38 ± 0.70   0.40 ± 0.87   0.44 ± 1.24
perfect              0.45 ± 0.36   0.45 ± 0.41   0.45 ± 0.73   0.44 ± 0.89   0.44 ± 1.24
```

Each entry is “average gap between right and left ± noise of the individual estimates”. With an **untrained critic**, λ = 0 sees only about a quarter of the real gap: it trusts a critic that knows nothing, so it barely notices that stepping right moves towards the goal. λ = 1 sees all of it but with roughly four times the noise. With a **perfect critic**, every λ gets the gap right and λ = 0 is the quietest. Training moves from the first row towards the last, so an intermediate λ — 0.9 to 0.97 in most codebases — is the compromise: enough of the real signal early, not too much noise late.

## Training the critic

- **Target**: the λ-return Â<sub>t</sub> + V<sub>old</sub>(*s*<sub>t</sub>), computed once per rollout and held fixed during the update epochs.
- **Value clipping** (PPO implementations): limit how far V can move from its old prediction in one update, analogous to the policy clip. Engstrom et al. (2020) and Andrychowicz et al. (2021) found it doesn’t help and can hurt — many libraries keep it only for compatibility.
- **Normalisation**: returns vary in scale across tasks and over training. Normalising rewards by a running estimate of the return’s standard deviation (Gymnasium’s `NormalizeReward`) or normalising targets adaptively (**PopArt**, van Hasselt et al. 2016) keeps the value loss on a sensible scale.
- **Capacity and learning rate**: a lagging critic produces biased advantages, so critics often get as many or more parameters, and their own optimiser settings.

## Off-policy correction at scale: IMPALA and V-trace

**IMPALA** (Espeholt et al. 2018) separates many actors that only generate trajectories from a central GPU learner. Actors use a slightly stale copy of the policy *μ*, so the learner’s data are off-policy by a few updates. **V-trace** corrects for this with truncated importance weights. The value target for state *s* is

<div class="eq" markdown="1">
<span class="eq-k">The V-trace target</span>
*v*<sub>s</sub> = V(*s*) + Σ<sub>t≥s</sub> γ<sup>t−s</sup> (∏<sub>i=s</sub><sup>t−1</sup> *c*<sub>i</sub>) ρ<sub>t</sub> δ<sub>t</sub>,  ρ<sub>t</sub> = min(ρ̄, π(*a*<sub>t</sub>∣*s*<sub>t</sub>)/μ(*a*<sub>t</sub>∣*s*<sub>t</sub>)),  *c*<sub>i</sub> = min(*c̄*, π/μ)
<span class="eq-w">An n-step return built from TD errors, where each error is reweighted by how much more the current policy π likes the action than the slightly stale actor μ did — with every weight capped at 1, so no single sample can dominate.</span>
</div>

Usually ρ̄ = *c̄* = 1. Truncating the weights at 1 bounds the variance that made ordinary importance sampling explode in Chapter 6, at the price of a small bias towards *μ*’s values. If π = μ, V-trace reduces to the n-step return. IMPALA also introduced the residual CNN encoder that became a default for pixel-based RL (Chapter 19).

## Phasic policy gradient

Sharing a trunk between actor and critic causes interference, and separating them loses the useful features value learning provides. **PPG** (Cobbe et al. 2021) alternates two phases: a policy phase (PPO updates with separate networks) and an auxiliary phase that distils value predictions into the policy network’s features, with a KL term keeping the policy itself unchanged. It improved sample efficiency on Procgen and shows that the shared-versus-separate question has a better answer than choosing one.

## Critics for continuous control and for LLMs

- **Q-function critics.** DDPG, TD3 and SAC (Chapter 11) learn Q<sub>φ</sub>(*s*, *a*) instead of V and differentiate through it with respect to the action. They are off-policy, use replay, and are much more sample-efficient on robots.
- **LLM critics.** PPO for RLHF (Chapter 15) needs V(*prompt, tokens so far*). That means a second network the size of the policy, initialised from the reward model or the policy, trained on per-token targets. It doubles memory and is hard to train because the reward arrives only at the end. GRPO and RLOO (Chapter 17) remove it: they replace the learned critic with the mean reward of other samples for the same prompt. That is a Monte Carlo baseline — the λ = 1 corner of this chapter — which works because answers are short episodes with one reward.

<div class="callout ml"><span class="ct">ML brain</span>The critic is an auxiliary regression head whose predictions become per-example weights for the main loss. Think of it like a learned baseline in variance-reduced gradient estimators, or a teacher model scoring the student's outputs. Two habits from multi-task learning apply: balance the loss weights (c<sub>v</sub>) and watch for gradient interference in shared trunks. One habit doesn't apply: you can't evaluate the critic on a fixed validation set, because the policy it describes keeps changing. Track explained variance, 1 − Var(target − V)/Var(target), instead — near 1 is good; near or below 0 means the critic is useless.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“The critic decides what to do.”</span><span class="fix">The actor decides; the critic only predicts how good states are. Its job is to give the actor a lower-variance learning signal than the raw return.</span></li><li><span class="myth">“The advantage is a learned network.”</span><span class="fix">Only V is learned. The advantage is <i>computed</i> from rewards and V — the TD error, or GAE’s weighted sum of TD errors.</span></li><li><span class="myth">“Higher λ is always better (or always worse).”</span><span class="fix">λ trades the critic’s bias against the return’s variance. With an untrained critic, large λ leans on real rewards and is safer. With a good critic, small λ gives the same answer with less noise.</span></li><li><span class="myth">“The end of the rollout is the end of the episode.”</span><span class="fix">A rollout is cut every <i>n</i> steps for batching. Only a true terminal state has zero future value; at a cut, bootstrap from V(<i>s</i><sub>T</sub>), as the truncation-aware GAE code does.</span></li></ul></div>

## Key Takeaways

- An actor-critic learns a value function to turn returns into advantages: the TD error δ is the critic's regression error and the actor's advantage.
- A2C batches synchronous rollouts from vectorised environments; the loss combines policy, value (c<sub>v</sub> ≈ 0.5) and entropy (c<sub>e</sub> ≈ 0.01) terms.
- Termination means "no future value"; truncation means "bootstrap from the real next state". Mixing them up silently corrupts the critic.
- GAE = Σ (γλ)ˡ δ<sub>t+l</sub>: λ = 0 trusts the critic, λ = 1 trusts the returns; since the critic starts out bad, λ ≈ 0.95 is the usual compromise.
- V-trace (IMPALA) corrects slightly stale, off-policy data with truncated importance weights; PPG separates actor and critic and distils value features back into the policy.
- For LLMs, PPO's critic is a second LLM-sized network; GRPO and RLOO replace it with group-mean baselines.

## Check Yourself

<details class="check"><summary>When is the one-step TD error an unbiased estimate of the advantage?</summary><p>When the critic equals V<sup>π</sup> exactly: then 𝔼[r + γV(s′) − V(s) ∣ s, a] = Q<sup>π</sup>(s, a) − V<sup>π</sup>(s) = A<sup>π</sup>(s, a).</p></details>
<details class="check"><summary>A CartPole agent's episodes are truncated at 500 steps. What goes wrong if truncation is treated as termination?</summary><p>The critic is told that the value after step 500 is zero, so it learns that states late in an episode are worth little. The observation doesn't include time, so the same states look worthless or valuable at random. The resulting noisy, biased advantages slow or destabilise learning — especially once the agent is good enough to reach the time limit regularly.</p></details>
<details class="check"><summary>Why compute GAE backwards?</summary><p>Â<sub>t</sub> = δ<sub>t</sub> + γλÂ<sub>t+1</sub>: each advantage needs the next one, so one backward pass computes all of them in O(T).</p></details>
<details class="check"><summary>What does truncating V-trace's importance weights at 1 buy, and what does it cost?</summary><p>It bounds the variance from products of ratios (no explosion when π favours actions μ rarely took). The cost is bias: the values learned lie somewhere between V<sup>π</sup> and V<sup>μ</sup>.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Neuronlike adaptive elements that can solve difficult learning control problems | Barto, Sutton & Anderson, 1983 | [doi:10.1109/TSMC.1983.6313077](https://doi.org/10.1109/TSMC.1983.6313077) | The original actor-critic |
| Actor-Critic Algorithms | Konda & Tsitsiklis, 2000 | [NeurIPS 1999](https://papers.nips.cc/paper/1786-actor-critic-algorithms) | Two-timescale actor-critic analysis |
| Asynchronous Methods for Deep Reinforcement Learning | Mnih et al., 2016 | [arXiv:1602.01783](https://arxiv.org/abs/1602.01783) | A3C; n-step actor-critic; entropy regularisation |
| OpenAI Baselines: ACKTR & A2C | Wu et al. (OpenAI), 2017 | [openai.com/research/openai-baselines-acktr-a2c](https://openai.com/index/openai-baselines-acktr-a2c/) | Synchronous A2C |
| High-Dimensional Continuous Control Using Generalized Advantage Estimation | Schulman et al., 2016 | [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) | GAE derivation; λ range |
| Time Limits in Reinforcement Learning | Pardo et al., 2018 | [arXiv:1712.00378](https://arxiv.org/abs/1712.00378) | Termination versus truncation |
| IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures | Espeholt et al., 2018 | [arXiv:1802.01561](https://arxiv.org/abs/1802.01561) | V-trace; the IMPALA encoder |
| Learning values across many orders of magnitude (PopArt) | van Hasselt et al., 2016 | [arXiv:1602.07714](https://arxiv.org/abs/1602.07714) | Adaptive target normalisation |
| Phasic Policy Gradient | Cobbe, Hilton, Klimov & Schulman, 2021 | [arXiv:2009.04416](https://arxiv.org/abs/2009.04416) | PPG |
| Implementation Matters in Deep Policy Gradients | Engstrom et al., 2020 | [arXiv:2005.12729](https://arxiv.org/abs/2005.12729) | Value clipping and other code-level details |
| What Matters in On-Policy Reinforcement Learning? | Andrychowicz et al., 2021 | [arXiv:2006.05990](https://arxiv.org/abs/2006.05990) | Large-scale study of actor-critic design choices |
| Gymnasium vector environments | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/api/vector/) | Vectorised environments; terminated/truncated |
