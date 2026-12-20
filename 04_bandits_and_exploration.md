---
title: "Bandits & Exploration"
description: "The exploration–exploitation dilemma in its purest form. Action-value estimates and incremental updates, ε-greedy and optimistic initial values, UCB and its Hoeffding derivation, Thompson sampling with Beta and Gaussian posteriors, gradient bandits (the first policy gradient), regret and the Lai–Robbins lower bound, contextual bandits and LinUCB, and exploration in deep RL: count bonuses, curiosity, RND, the noisy-TV problem, noisy networks and entropy — including what exploration means when the policy is an LLM."
related:
  - { id: langmod-sampling, why: "Temperature, top-p and other decoding choices: exploration knobs for a language-model policy." }
  - { id: training-optim, why: "Bayesian optimisation and hyperparameter search are bandit problems." }
---

[← Back to Contents](./README.md)

# Bandits & Exploration

> **The one-sentence version:** When rewards are only revealed for the actions you take, you must spend some actions learning instead of earning, and the best strategies explore in proportion to their *uncertainty* — which yields regret that grows only logarithmically with time.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“<b data-t="epsilon-greedy">ε-greedy</b> has linear <b data-t="regret">regret</b>; <b data-t="ucb">UCB</b> and <b data-t="thompson-sampling">Thompson sampling</b> are logarithmic. For the recommender it’s a <b data-t="contextual-bandit">contextual bandit</b>, so LinUCB. For Montezuma you need an <b data-t="intrinsic-reward">intrinsic reward</b> — RND, not counts.”</p><span class="oh-who">— a research scientist, summarising a week of exploration papers</span></div>

## The k-armed bandit

A **k-armed bandit** is an MDP with one state: pull one of *k* arms, receive a reward drawn from that arm’s unknown distribution, repeat. There is no credit assignment over time and no state to track. What remains is the **exploration–exploitation dilemma** in its purest form: every pull either *exploits* (chooses the arm that currently looks best) or *explores* (tries another arm to learn more). You cannot do both with one pull.

<figure class="plate"><div class="fig" data-fig="bandit"><noscript>Ten reward distributions, one per arm, each centred on its true mean.</noscript></div><figcaption><b>The ten-armed testbed.</b> The agent sees only the payouts of arms it pulls.</figcaption></figure>

The value of an arm is its expected reward, *q*(*a*) = 𝔼[R ∣ A = *a*]. The **sample-average estimate** is Q(*a*) = (sum of rewards from *a*) / N(*a*), maintained incrementally:

<div class="eq" markdown="1">
<span class="eq-k">The incremental sample average</span>
Q ← Q + (1/N)(R − Q)
<span class="eq-w">Nudge the estimate towards the newest reward by 1/N of the gap. After N rewards this is exactly their average — without storing any of them.</span>
</div>

This *estimate ← estimate + step size × (target − estimate)* form recurs throughout RL. With a constant step size α instead of 1/N, Q becomes an exponentially weighted average that tracks **non-stationary** rewards — the usual setting in RL, where the policy (and thus the data) keep changing. Stochastic-approximation theory (Robbins–Monro) gives the convergence conditions: Σαₙ = ∞ and Σαₙ² < ∞, which 1/N satisfies and a constant α does not.

## Simple strategies

- **Greedy** always exploits and gets stuck on whichever arm looked good early.
- **ε-greedy** explores uniformly with probability ε. Simple and robust; used by DQN with ε annealed from 1.0 to 0.1 (or 0.01).
- **Optimistic initial values**: start every Q(*a*) high (say +5 when rewards are around 0). Every arm disappoints, so a greedy agent tries them all. It is an effective trick for stationary problems and the conceptual ancestor of optimism-based exploration.
- **Boltzmann (softmax) exploration**: pick arm *a* with probability ∝ exp(Q(*a*)/τ). Temperature τ trades exploration for exploitation — exactly like sampling temperature in an LLM.

## Upper confidence bounds

UCB1 chooses

<div class="eq" markdown="1">
<span class="eq-k">UCB1</span>
*a*<sub>t</sub> = argmaxₐ [ Q(*a*) + √( 2 ln *t* / N(*a*) ) ]
<span class="eq-w">Pick the arm with the highest optimistic score: its average so far, plus a bonus that is large for arms tried rarely and grows slowly as time passes.</span>
</div>

The bonus comes from **Hoeffding’s inequality**: for rewards in [0, 1], the probability that the true mean exceeds the sample mean by more than *u* is at most exp(−2N*u*²). Setting that probability to *t*⁻⁴ and solving gives *u* = √(2 ln *t* / N). So the bonus is the upper end of a confidence interval that holds with ever-higher probability as time goes on. The principle is **optimism in the face of uncertainty**: act as if each arm is as good as it plausibly could be. Either the optimism is justified and you earn reward, or it isn’t and you quickly learn something.

## Thompson sampling

Keep a posterior over each arm’s mean; each round, sample one mean per arm from its posterior and pull the arm with the highest sample. For Bernoulli rewards (win/lose) with a Beta(1, 1) prior, the posterior after W wins in N pulls is Beta(W + 1, N − W + 1) — two counters per arm. For Gaussian rewards it is a Gaussian whose variance shrinks like 1/N. Thompson sampling selects each arm with exactly the posterior probability that it is optimal (*probability matching*). It is simple, needs no tuning constant, and in practice usually beats UCB1.

## Regret and the lower bound

**Regret** after *T* pulls is the expected shortfall against always pulling the best arm:

<div class="eq" markdown="1">
<span class="eq-k">Regret</span>
Regret(*T*) = *T* · *q*(*a*\*) − 𝔼[Σₜ *q*(*A*ₜ)] = Σₐ Δₐ · 𝔼[N<sub>T</sub>(*a*)],  with Δₐ = *q*(*a*\*) − *q*(*a*)
<span class="eq-w">The reward you gave up compared with always pulling the best arm. Equivalently: for each worse arm, how often you pulled it times how much worse it is.</span>
</div>

Lai and Robbins (1985) proved that any reasonable algorithm must pull each suboptimal arm at least about ln *T* / KL(*a*, *a*\*) times, so regret is at least logarithmic in *T*. UCB1 achieves O(Σₐ ln *T* / Δₐ); Thompson sampling matches the Lai–Robbins constant asymptotically. Fixed-ε greedy wastes a constant fraction of pulls forever: linear regret.

```python
import numpy as np

def regret(method, T=100_000, runs=50, k=10, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.2, 0.8, size=(runs, k))           # Bernoulli arms: win probabilities
    best = p.max(1)
    N, W = np.zeros((runs, k)), np.zeros((runs, k))     # pulls and wins per arm
    reg, out, R = np.zeros(runs), {}, np.arange(runs)
    for t in range(1, T + 1):
        if method == "eps-greedy (0.1)":
            Q = W / np.maximum(N, 1)
            a = np.where(rng.random(runs) < 0.1, rng.integers(k, size=runs), Q.argmax(1))
        elif method == "UCB1":
            with np.errstate(divide="ignore", invalid="ignore"):
                ucb = W / N + np.sqrt(2 * np.log(t) / N)
            a = np.where(N.min(1) == 0, N.argmin(1), np.nan_to_num(ucb, nan=np.inf).argmax(1))
        else:                                           # Thompson sampling with Beta(1, 1) priors
            a = rng.beta(W + 1, N - W + 1).argmax(1)
        r = rng.random(runs) < p[R, a]
        N[R, a] += 1; W[R, a] += r
        reg += best - p[R, a]
        if t in (100, 1000, 10_000, 100_000):
            out[t] = reg.mean()
    return out

print(f"{'pulls:':17s}", "  ".join(f"{t:>7,}" for t in (100, 1000, 10_000, 100_000)))
for m in ["eps-greedy (0.1)", "UCB1", "Thompson"]:
    o = regret(m)
    print(f"{m:17s}", "  ".join(f"{o[t]:7.0f}" for t in sorted(o)))
```

```text
pulls:                100    1,000   10,000  100,000
eps-greedy (0.1)       14       58      306     2462
UCB1                   19      117      442      991
Thompson               15       50       98      165
```

Read the table by how much regret grows per factor of ten in time. ε-greedy grows almost tenfold from 10,000 to 100,000 pulls: its regret is linear, because it keeps pulling random arms. UCB1 starts worse — its bonus is conservative, so it over-explores early — but its growth slows every decade (×3.8, then ×2.2), and by 100,000 pulls it has overtaken ε-greedy. Thompson sampling is best throughout and grows the slowest. That is the logarithmic-versus-linear distinction in numbers.

<div class="lab" data-lab="bandit" id="lab-bandit"></div>

## Gradient bandits: the first policy gradient

Instead of estimating values, learn a **preference** H(*a*) per arm and act with π(*a*) = softmax(H)(*a*). Stochastic gradient ascent on expected reward gives

<div class="eq" markdown="1">
<span class="eq-k">The gradient-bandit update</span>
H(*a*) ← H(*a*) + α (R − R̄) (𝟙[*a* = A] − π(*a*))
<span class="eq-w">If the reward beat the running average, raise the preference for the arm you pulled and lower the others in proportion to their probability. If it fell short, do the opposite.</span>
</div>

where R̄ is a running average reward. This is REINFORCE (Chapter 8) for a one-step problem. 𝟙[*a* = A] − π(*a*) is the gradient of log π(A) with respect to the logits, and R̄ is a **baseline** that leaves the gradient unbiased but reduces its variance. An LLM fine-tuned with one reward per answer is, mathematically, a gradient bandit over an astronomically large set of arms.

## Contextual bandits

A **contextual bandit** observes a context *x* (user features, a query, a prompt) before choosing. The best arm depends on *x*, but actions do not affect future contexts. **LinUCB** assumes each arm’s expected reward is linear in the context, *q*(*x*, *a*) = θₐ·*x*. It fits θₐ by ridge regression and adds a bonus α√(*x*ᵀAₐ⁻¹*x*) — the width of the confidence ellipsoid in the direction of *x*:

```python
import numpy as np

def contextual(method, T=3000, runs=20, d=5, k=4, alpha=1.0, seed=1):
    total = 0.0
    for run in range(runs):
        rng = np.random.default_rng(seed + run)
        theta = rng.normal(size=(k, d))                 # each arm's hidden weights
        A = np.stack([np.eye(d)] * k)                   # LinUCB: per-arm ridge statistics
        b = np.zeros((k, d))
        N, S = np.zeros(k), np.zeros(k)                 # context-blind UCB: counts and sums
        for t in range(1, T + 1):
            x = rng.normal(size=d) / np.sqrt(d)         # this round's context (user features)
            means = theta @ x
            if method == "LinUCB":
                Ainv = np.linalg.inv(A)
                th = np.einsum("kij,kj->ki", Ainv, b)   # ridge-regression estimate per arm
                bonus = np.sqrt(np.einsum("i,kij,j->k", x, Ainv, x))
                a = int((th @ x + alpha * bonus).argmax())
            else:                                       # ignores x: best arm on average
                a = t - 1 if t <= k else int((S / N + np.sqrt(2 * np.log(t) / N)).argmax())
            r = means[a] + 0.1 * rng.normal()
            A[a] += np.outer(x, x); b[a] += r * x
            N[a] += 1; S[a] += r
            total += (means.max() - means[a]) / runs
    return total

for m in ["context-blind UCB1", "LinUCB"]:
    print(f"{m:18s} regret over 3,000 rounds: {contextual(m):6.1f}")
```

```text
context-blind UCB1 regret over 3,000 rounds: 2935.5
LinUCB             regret over 3,000 rounds:   16.2
```

Ignoring the context costs about one unit of reward every round, because no single arm is best for everyone. Using it, LinUCB’s total regret over all 3,000 rounds is smaller than what the context-blind learner loses in its first twenty rounds. Contextual bandits run recommendation, ad selection, and adaptive experiments. They are also the right first mental model for an LLM that gets one reward for a whole answer (Chapter 14): the prompt is the context, the answer is the arm.

## Exploration in deep RL

In large MDPs the bandit ideas need to be adapted:

| Method | Idea | Notes |
|---|---|---|
| ε-greedy, annealed | Random actions | DQN; fails when rewards need long, specific action sequences |
| Entropy bonus | Reward the policy for staying stochastic | PPO/A2C (Chapter 8); SAC makes it part of the objective (Chapter 11) |
| Noisy networks | Learned parameter noise in the final layers | Part of Rainbow (Chapter 7) |
| Count-based bonuses | r⁺ = β/√N(*s*) | UCB for MDPs; needs pseudo-counts from a density model in large spaces |
| Curiosity (ICM) | Reward = error of a forward model predicting the next features | Pathak et al. 2017 |
| Random Network Distillation | Reward = error of a network predicting a fixed random network’s output | First to beat human scores on Montezuma’s Revenge (Burda et al. 2018) |
| Go-Explore | Remember promising states, return to them, explore from there | Solved Montezuma and Pitfall |

Prediction-error curiosity has a famous failure, the **noisy-TV problem**: a source of irreducible randomness (a TV showing static) is permanently unpredictable, so a curious agent stares at it forever. RND avoids it because its target is a *deterministic* function of the state: the prediction error eventually falls to zero for every state, once that state has been visited enough.

**Exploration for LLM policies.** A language model explores by sampling. The knobs are temperature, the number of samples per prompt (the group size in GRPO), and the starting policy’s own diversity. Reinforcement learning from verifiable rewards can only reinforce answers the model sometimes produces, so a model that never samples a correct answer to a prompt gets no signal from it. Policy **entropy collapse** — the model becoming too confident too early — is the main exploration failure in LLM RL (Chapter 17).

<div class="callout ml"><span class="ct">ML brain</span>Bayesian optimisation for hyperparameters <i>is</i> a bandit: GP-UCB picks the configuration with the highest upper confidence bound, and Thompson sampling over a GP is a standard acquisition function. Successive halving and Hyperband are best-arm-identification algorithms. If you have tuned learning rates with Optuna, you have run a bandit algorithm.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“Exploring means acting at random.”</span><span class="fix">Random actions (ε-greedy) are the crudest option: they keep wasting pulls on arms already known to be bad. UCB and Thompson sampling explore where the uncertainty is. In this chapter’s run, regret after 100,000 pulls was 2,462 for ε-greedy, 991 for UCB1 and 165 for Thompson sampling.</span></li><li><span class="myth">“Once an arm looks best, stop exploring.”</span><span class="fix">Early estimates are noise. A purely greedy agent can lock onto a mediocre arm that got lucky in its first few pulls and never learn better, because it never tries the alternatives again.</span></li><li><span class="myth">“Zero regret is the goal.”</span><span class="fix">No algorithm can avoid paying something to learn which arm is best: Lai and Robbins showed regret must grow at least like log <i>T</i>. The aim is regret that grows logarithmically, not linearly.</span></li><li><span class="myth">“Bandits have nothing to do with LLM fine-tuning.”</span><span class="fix">One prompt, one sampled answer, one score: that is a contextual bandit with an astronomically large set of arms. The gradient-bandit update in this chapter is exactly REINFORCE, the core of GRPO and RLOO.</span></li></ul></div>

## Key Takeaways

- Bandits isolate exploration vs exploitation: one state, unknown arm values, immediate rewards.
- Incremental estimate updates (estimate += step × error) are the template for all value learning; a constant step size tracks non-stationarity.
- UCB adds a Hoeffding confidence bonus (optimism); Thompson sampling samples from the posterior (probability matching).
- Regret is at least logarithmic (Lai–Robbins); UCB and Thompson achieve it, fixed-ε greedy is linear.
- Gradient bandits — softmax over preferences, updated by (R − baseline) × ∇log π — are REINFORCE in one step.
- Contextual bandits (LinUCB) cover recommendations and, approximately, single-reward LLM fine-tuning.
- Deep-RL exploration uses entropy, parameter noise, counts and curiosity (ICM, RND); LLM exploration is sampling temperature and group size.

## Check Yourself

<details class="check"><summary>Why does a constant step size α suit RL better than the sample average 1/N?</summary><p>RL targets are non-stationary: the policy changes, so the rewards and returns an estimate is chasing change too. A constant α weights recent data more heavily and keeps adapting; 1/N gives the first sample the same weight as the latest one forever.</p></details>
<details class="check"><summary>In UCB1, what does the bonus represent, and why does it grow (slowly) with t?</summary><p>It is the half-width of a Hoeffding confidence interval. The ln t term tightens the confidence level over time, so an arm that hasn't been tried in a while gradually becomes worth checking again.</p></details>
<details class="check"><summary>Why is the gradient-bandit baseline allowed to be any value that doesn't depend on the action?</summary><p>Because Σₐ π(a) ∇log π(a) = ∇Σₐ π(a) = ∇1 = 0, subtracting a constant times that sum changes nothing in expectation. It only changes the variance.</p></details>
<details class="check"><summary>Why does RND not get stuck on a noisy TV?</summary><p>Its prediction target is a fixed random network applied to the observation, a deterministic function of the input. With enough visits the predictor learns it and the bonus vanishes; random noise in the next state doesn't enter the target at all.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 2: testbed, incremental updates, optimistic values, UCB, gradient bandits |
| Bandit Algorithms | Lattimore & Szepesvári, 2020 | [tor-lattimore.com/downloads/book](https://tor-lattimore.com/downloads/book/book.pdf) | Regret, Hoeffding-based UCB, lower bounds |
| Asymptotically efficient adaptive allocation rules | Lai & Robbins, 1985 | [doi:10.1016/0196-8858(85)90002-8](https://doi.org/10.1016/0196-8858(85)90002-8) | The logarithmic regret lower bound |
| Finite-time analysis of the multiarmed bandit problem | Auer, Cesa-Bianchi & Fischer, 2002 | [doi:10.1023/A:1013689704352](https://doi.org/10.1023/A:1013689704352) | UCB1 |
| On the likelihood that one unknown probability exceeds another | Thompson, 1933 | [doi:10.2307/2332286](https://doi.org/10.2307/2332286) | Thompson sampling |
| A Tutorial on Thompson Sampling | Russo et al., 2018 | [arXiv:1707.02038](https://arxiv.org/abs/1707.02038) | Beta-Bernoulli and Gaussian posteriors |
| A Stochastic Approximation Method | Robbins & Monro, 1951 | [doi:10.1214/aoms/1177729586](https://doi.org/10.1214/aoms/1177729586) | Step-size conditions |
| A contextual-bandit approach to personalized news article recommendation | Li et al., 2010 | [arXiv:1003.0146](https://arxiv.org/abs/1003.0146) | LinUCB |
| Unifying Count-Based Exploration and Intrinsic Motivation | Bellemare et al., 2016 | [arXiv:1606.01868](https://arxiv.org/abs/1606.01868) | Pseudo-counts |
| Curiosity-driven Exploration by Self-supervised Prediction | Pathak et al., 2017 | [arXiv:1705.05363](https://arxiv.org/abs/1705.05363) | ICM |
| Exploration by Random Network Distillation | Burda et al., 2018 | [arXiv:1810.12894](https://arxiv.org/abs/1810.12894) | RND; the noisy-TV problem |
| Noisy Networks for Exploration | Fortunato et al., 2017 | [arXiv:1706.10295](https://arxiv.org/abs/1706.10295) | Parameter-noise exploration |
| First return, then explore (Go-Explore) | Ecoffet et al., 2021 | [arXiv:2004.12919](https://arxiv.org/abs/2004.12919) | Go-Explore |
