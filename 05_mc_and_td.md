---
title: "Monte Carlo & Temporal-Difference Learning"
description: "Learning values from experience without a model. First-visit and every-visit Monte Carlo, MC control with exploring starts and ε-soft policies, TD(0) and the TD error, what batch MC and batch TD actually converge to (and why TD is usually more data-efficient), n-step returns, the λ-return, eligibility traces in the forward and backward views, and the direct line from TD(λ) to GAE in modern policy-gradient methods."
related:
  - { id: training-loss, why: "TD learning is regression onto a target that is itself an estimate." }
---

[← Back to Contents](./README.md)

# Monte Carlo & Temporal-Difference Learning

> **The one-sentence version:** Monte Carlo methods learn a state’s value by averaging the returns that actually followed it, which is unbiased but noisy and needs complete episodes; temporal-difference methods update a guess towards the next reward plus the next guess, which is biased but far less noisy and works online — and n-step returns and λ interpolate between the two.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“<b data-t="monte-carlo">Monte Carlo</b> is unbiased but the <b data-t="bias-variance">variance</b> kills you on long episodes. <b data-t="td-learning">TD</b> <b data-t="bootstrapping">bootstraps</b> off its own estimate, so the <b data-t="td-error">TD error</b> is low-variance but biased. Use an <b data-t="n-step">n-step</b> return, or <b data-t="td-lambda">TD(λ)</b> — which is what GAE is, applied to advantages.”</p><span class="oh-who">— a TA, explaining week four of the RL course</span></div>

## Learning without a model

Dynamic programming (Chapter 3) needs *p*(*s*′, *r* ∣ *s*, *a*). **Model-free** methods replace the expectation over next states with **samples** — transitions the agent actually experienced. Two questions organise everything that follows: *what target* does an update move towards, and *when* is it available?

## Monte Carlo methods

The value V<sup>π</sup>(*s*) is the expected return from *s*. Monte Carlo estimates it the obvious way: run episodes under π, record the return G<sub>t</sub> following each visit to *s*, and average.

- **First-visit MC** averages the returns after the first visit to *s* in each episode; **every-visit MC** uses all visits. Both converge to V<sup>π</sup>.
- Incrementally: V(*S*<sub>t</sub>) ← V(*S*<sub>t</sub>) + α [G<sub>t</sub> − V(*S*<sub>t</sub>)]. The target G<sub>t</sub> is an unbiased sample of V<sup>π</sup>(*S*<sub>t</sub>).
- Properties: no bootstrapping (estimates don’t depend on other estimates), works in non-Markov settings, needs **complete episodes**, and has **high variance**: G<sub>t</sub> sums many random rewards.

**MC control.** Without a model, state values are not enough to act — choosing argmaxₐ needs *p* to look one step ahead. So control methods estimate **action values** Q(*s*, *a*) and act greedily on them. To keep estimating all actions, the policy must keep exploring. Two classic devices: **exploring starts** (every state-action pair has a nonzero chance of starting an episode) and **ε-soft policies** (every action has probability at least ε/&#124;𝒜&#124;). On-policy MC control with ε-greedy improvement converges to the best ε-soft policy — an instance of generalised policy iteration.

## Temporal-difference learning

TD(0) updates after a single step, towards a target that uses the current estimate of the next state:

<div class="eq" markdown="1">
<span class="eq-k">The TD(0) update</span>
V(*S*<sub>t</sub>) ← V(*S*<sub>t</sub>) + α [ *R*<sub>t+1</sub> + γV(*S*<sub>t+1</sub>) − V(*S*<sub>t</sub>) ]
<span class="eq-w">Move the estimate for the state you just left a fraction α of the way towards what you saw one step later: the reward, plus the discounted estimate of the state you reached.</span>
</div>

The bracketed quantity is the **TD error** δ<sub>t</sub>. The target *R*<sub>t+1</sub> + γV(*S*<sub>t+1</sub>) is a sample of the Bellman expectation backup — DP’s update with the expectation over next states replaced by one sample. TD learns online, from incomplete episodes and in continuing tasks. Its target is biased (V(*S*<sub>t+1</sub>) is only an estimate), but it contains just one random reward and one random transition, so its variance is far lower than G<sub>t</sub>.

<figure class="plate"><div class="fig" data-fig="mctd"><noscript>Driving home: predicted total travel time at each checkpoint. Monte Carlo shifts every prediction towards the final actual time; TD shifts each prediction towards the next prediction.</noscript></div><figcaption><b>Driving home</b> (after Sutton &amp; Barto, Example 6.1). Monte Carlo waits for the final outcome; TD learns from each change in prediction as it happens.</figcaption></figure>

A useful identity links the two. If V is held fixed during an episode, the MC error is the discounted sum of TD errors:

<div class="eq" markdown="1">
<span class="eq-k">Monte Carlo error as a sum of TD errors</span>
G<sub>t</sub> − V(*S*<sub>t</sub>) = Σ<sub>k=t</sub><sup>T−1</sup> γ<sup>k−t</sup> δ<sub>k</sub>
<span class="eq-w">The whole-episode surprise is the one-step surprises added up, each discounted by how far ahead it happened.</span>
</div>

## What batch MC and batch TD converge to

Give both methods the same finite batch of episodes and replay it until convergence. They give **different answers**, and the difference explains why TD is usually more data-efficient. Sutton and Barto’s Example 6.4 has eight episodes: one is A → B with rewards 0, 0; six are just B with reward 1; one is B with reward 0.

```python
import numpy as np

# Sutton & Barto Example 6.4: eight episodes, observed once each
episodes = [[("A", 0), ("B", 0)]] + [[("B", 1)]] * 6 + [[("B", 0)]]

# batch Monte Carlo: average of observed returns from each state
returns = {"A": [], "B": []}
for ep in episodes:
    G = 0
    for s, r in reversed(ep):
        G = r + G
        returns[s].append(G)
V_mc = {s: np.mean(g) for s, g in returns.items()}

# batch TD(0): sweep the same data until the values stop changing
V = {"A": 0.0, "B": 0.0}
for _ in range(2000):
    for ep in episodes:
        for i, (s, r) in enumerate(ep):
            nxt = V[ep[i + 1][0]] if i + 1 < len(ep) else 0.0
            V[s] += 0.01 * (r + nxt - V[s])
print("batch Monte Carlo: V(A) = %.2f, V(B) = %.2f" % (V_mc["A"], V_mc["B"]))
print("batch TD(0):       V(A) = %.2f, V(B) = %.2f" % (V["A"], V["B"]))
```

```text
batch Monte Carlo: V(A) = 0.00, V(B) = 0.75
batch TD(0):       V(A) = 0.75, V(B) = 0.75
```

Both agree that V(B) = 0.75. For A they disagree. Monte Carlo saw A once, followed by a return of 0, so it says 0: it minimises squared error on the observed returns. TD says 0.75: A always led to B, and B is worth 0.75. TD computes the values of the **maximum-likelihood Markov model** of the data — the *certainty-equivalence* estimate — without ever building the model. If the process really is Markov, the TD answer generalises better; that is why TD typically learns faster from the same experience. If it isn’t (a POMDP, say), MC’s refusal to assume structure can win.

## n-step returns

Between one step (TD) and the whole episode (MC) lie **n-step returns**:

<div class="eq" markdown="1">
<span class="eq-k">The n-step return</span>
G<sub>t:t+n</sub> = *R*<sub>t+1</sub> + γ*R*<sub>t+2</sub> + … + γ<sup>n−1</sup>*R*<sub>t+n</sub> + γ<sup>n</sup>V(*S*<sub>t+n</sub>)
<span class="eq-w">Use n real rewards, then plug in the estimate for wherever you are after n steps. n = 1 is TD; n long enough to reach the end of the episode is Monte Carlo.</span>
</div>

Larger n means less bias from the bootstrap and more variance from the extra random rewards. Intermediate values usually work best. Here is the 19-state random walk (rewards −1 and +1 at the two ends), with the best step size for each n:

```python
import numpy as np

def nstep_error(n, alpha, n_states=19, episodes=10, runs=50, seed=0):
    rng = np.random.default_rng(seed)
    true_v = np.arange(-n_states + 1, n_states + 1, 2) / (n_states + 1)   # -0.9 ... 0.9
    err = 0.0
    for _ in range(runs):
        V = np.zeros(n_states + 2)                       # indices 0 and n+1 are terminal
        for _ in range(episodes):
            s, states, rewards = n_states // 2 + 1, [n_states // 2 + 1], [0.0]
            while 0 < s < n_states + 1:
                s += rng.choice((-1, 1))
                states.append(s); rewards.append(-1.0 if s == 0 else 1.0 if s == n_states + 1 else 0.0)
            T = len(states) - 1
            for t in range(T):                           # n-step return: n rewards, then bootstrap
                end = min(t + n, T)
                G = sum(rewards[t + 1:end + 1]) + (V[states[end]] if end < T else 0.0)
                V[states[t]] += alpha * (G - V[states[t]])
        err += np.sqrt(np.mean((V[1:-1] - true_v) ** 2)) / runs
    return err

print("RMS error after 10 episodes (19-state walk), best step size for each n:")
for n in [1, 2, 4, 8, 16, 32, 512]:
    errs = {a: nstep_error(n, a) for a in (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)}
    a = min(errs, key=errs.get)
    print(f"  n = {n:3d}: {errs[a]:.3f}  (step size {a})")
```

```text
RMS error after 10 episodes (19-state walk), best step size for each n:
  n =   1: 0.217  (step size 0.8)
  n =   2: 0.172  (step size 0.4)
  n =   4: 0.195  (step size 0.2)
  n =   8: 0.208  (step size 0.2)
  n =  16: 0.240  (step size 0.1)
  n =  32: 0.304  (step size 0.05)
  n = 512: 0.425  (step size 0.02)
```

The error is lowest at a small intermediate n, and n = 512 — effectively Monte Carlo, since episodes are rarely that long — is the worst. The best step size also falls as n grows: noisier targets need smaller steps. (These updates are applied after each episode, which makes them the offline version; the online version gives similar curves.)

<div class="lab" data-lab="tdwalk" id="lab-tdwalk"></div>

## The λ-return and eligibility traces

Rather than pick one n, average all of them with geometrically decaying weights. The **λ-return** is

<div class="eq" markdown="1">
<span class="eq-k">The λ-return</span>
G<sub>t</sub><sup>λ</sup> = (1 − λ) Σ<sub>n≥1</sub> λ<sup>n−1</sup> G<sub>t:t+n</sub>
<span class="eq-w">Average every n-step return: the 1-step return gets weight (1 − λ), the 2-step return (1 − λ)λ, and so on. λ slides the mix from pure TD (λ = 0) to pure Monte Carlo (λ = 1).</span>
</div>

so λ = 0 gives the TD(0) target and λ = 1 gives the Monte Carlo return. Updating towards G<sub>t</sub><sup>λ</sup> is the **forward view** of TD(λ). It needs future rewards, so it isn’t online.

The **backward view** gets the same result online. Keep an **eligibility trace** *e*(*s*) per state that records how recently and how often *s* was visited:

<div class="eq" markdown="1">
<span class="eq-k">Eligibility traces — the backward view</span>
*e*(*s*) ← γλ *e*(*s*) + 𝟙[*s* = *S*<sub>t</sub>],  V(*s*) ← V(*s*) + α δ<sub>t</sub> *e*(*s*) for every *s*
<span class="eq-w">Every state keeps a fading memory of how recently and how often it was visited. Each new TD error is shared out to all states in proportion to that memory.</span>
</div>

Each TD error is broadcast backwards to recently visited states in proportion to their trace. For offline updates the two views are exactly equivalent. True online TD(λ) and *dutch traces* make them exactly equivalent online too. With function approximation the trace becomes a vector over parameters: **e** ← γλ**e** + ∇V(*S*<sub>t</sub>).

## From TD(λ) to GAE

Modern policy-gradient methods use the same construction for **advantages**. **Generalised advantage estimation** (Schulman et al. 2016) defines

<div class="eq" markdown="1">
<span class="eq-k">Generalised advantage estimation</span>
Â<sub>t</sub> = Σ<sub>k≥0</sub> (γλ)<sup>k</sup> δ<sub>t+k</sub>,  δ<sub>t</sub> = *r*<sub>t</sub> + γV(*s*<sub>t+1</sub>) − V(*s*<sub>t</sub>)
<span class="eq-w">Add up the future TD errors, shrinking each by γλ per step. The result is the λ-return minus the current value: how much better things went than the critic expected.</span>
</div>

which is the λ-return minus V(*s*<sub>t</sub>), computed backwards over a rollout in one pass. λ ≈ 0.95 is the default in PPO. The bias–variance dial you just met on the random walk is the same dial PPO practitioners turn (Chapter 9).

<div class="callout ml"><span class="ct">ML brain</span>TD learning is regression with a <i>moving</i> label: the target r + γV(s′) is produced by the model being trained. That is why DQN freezes a target network, and why TD with neural networks can diverge (Chapter 7). Batch TD finding the certainty-equivalence solution is like fitting a structured model instead of memorising outcomes: it shares statistical strength across episodes that pass through the same states.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“TD is an approximation of Monte Carlo, so MC is always more accurate.”</span><span class="fix">MC is unbiased but noisy; TD is biased (it trusts its own estimate of the next state) but far less noisy, and it usually learns faster. On the A/B example, batch MC says V(A) = 0, which fits the one episode it saw; TD says 0.75, which is the answer that generalises.</span></li><li><span class="myth">“Bootstrapping means resampling the data.”</span><span class="fix">Not in RL. Here, bootstrapping means updating an estimate towards <i>another estimate</i> — the target <i>r</i> + γV(<i>s</i>′) contains V itself. It is unrelated to the statistician’s bootstrap.</span></li><li><span class="myth">“One step (or full returns) is always best.”</span><span class="fix">On the 19-state random walk the lowest error came from intermediate lookahead: n = 2 reached 0.172, against 0.217 for n = 1 and 0.425 for n = 512. That is why GAE and λ-returns mix many step lengths.</span></li><li><span class="myth">“λ and γ are the same kind of thing.”</span><span class="fix">γ is part of the <i>problem</i>: how much future rewards are worth. λ is part of the <i>algorithm</i>: how far to trust real rewards before switching to the estimate. Changing λ trades bias for variance; changing γ changes what is optimal.</span></li></ul></div>

## Key Takeaways

- Monte Carlo averages complete returns: unbiased, high-variance, needs episodes to end.
- TD(0) updates towards r + γV(s′): biased, low-variance, online, and works in continuing tasks.
- Model-free control estimates Q(s, a), because acting greedily on V needs a model; it keeps exploring with exploring starts or ε-soft policies.
- On a fixed batch, MC minimises error on observed returns; TD finds the values of the maximum-likelihood Markov model — usually the better generalisation.
- n-step returns and the λ-return interpolate between TD and MC; intermediate settings learn fastest.
- Eligibility traces implement TD(λ) online; GAE is TD(λ) applied to advantages.

## Check Yourself

<details class="check"><summary>Why does model-free control learn Q rather than V?</summary><p>To act greedily on V you must compute Σ p(s′, r ∣ s, a)[r + γV(s′)] for each action, which needs the model. With Q, the greedy action is simply argmaxₐ Q(s, a).</p></details>
<details class="check"><summary>In the A/B example, which estimate of V(A) is “right”?</summary><p>If the process is Markov, TD’s 0.75 is the better estimate: A has always led to B, and B’s value is estimated from eight episodes rather than one. MC’s 0 fits only the single return observed after A.</p></details>
<details class="check"><summary>What do λ = 0 and λ = 1 give in TD(λ) and in GAE?</summary><p>λ = 0 gives the one-step TD target (in GAE, Â = δₜ: low variance, biased by the critic). λ = 1 gives the Monte Carlo return (in GAE, discounted return minus V: unbiased, high variance).</p></details>
<details class="check"><summary>Why does the best step size fall as n grows?</summary><p>Longer n-step returns contain more random rewards, so the target has higher variance. Smaller steps average over more noisy targets.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 5–7 and 12: MC, TD, batch updating (Example 6.4), n-step methods, the 19-state walk, λ-returns, traces |
| Learning to predict by the methods of temporal differences | Sutton, 1988 | [doi:10.1007/BF00115009](https://doi.org/10.1007/BF00115009) | TD(λ) |
| Reinforcement learning with replacing eligibility traces | Singh & Sutton, 1996 | [doi:10.1007/BF00114726](https://doi.org/10.1007/BF00114726) | Replacing traces; first-visit vs every-visit MC |
| True Online TD(λ) | van Seijen & Sutton, 2014 | [proceedings.mlr.press/v32/seijen14](https://proceedings.mlr.press/v32/seijen14.html) | Exact online equivalence; dutch traces |
| High-Dimensional Continuous Control Using Generalized Advantage Estimation | Schulman et al., 2016 | [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) | GAE as TD(λ) for advantages |
