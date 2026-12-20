---
title: "Dynamic Programming: Planning With a Model"
description: "Solving an MDP when its dynamics are known. Iterative policy evaluation, the policy improvement theorem, policy iteration and value iteration, why they converge (the Bellman operator is a γ-contraction), asynchronous and real-time variants, generalised policy iteration as the template for all of RL, and the curse of dimensionality that forces sampling and approximation."
related:
  - { id: training-optim, why: "Fixed-point iteration and convergence rates from the optimisation side." }
---

[← Back to Contents](./README.md)

# Dynamic Programming: Planning With a Model

> **The one-sentence version:** If you know an MDP’s transition probabilities and rewards, you can compute optimal values and policies by repeatedly applying the Bellman equations as update rules — evaluation and improvement alternating until nothing changes — and every RL algorithm later in this guide is an approximate, sampled version of this loop.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“With a known <b data-t="model">model</b> it’s just <b data-t="dynamic-programming">dynamic programming</b>: <b data-t="value-iteration">value iteration</b> sweeps the <b data-t="bellman-optimality">Bellman optimality</b> <b data-t="backup">backup</b> until it stops changing; <b data-t="policy-iteration">policy iteration</b> alternates full <b data-t="policy-evaluation">policy evaluation</b> with greedy improvement. Everything model-free is <b data-t="gpi">GPI</b> with samples instead of sums.”</p><span class="oh-who">— a control theorist, comparing notes with ML colleagues</span></div>

## Bellman equations as update rules

Chapter 2 wrote V<sup>π</sup> as the solution of the Bellman expectation equation. Dynamic programming (DP) turns that equation — and its optimality counterpart — into **update rules** and iterates them. Each update is a **backup**: the value of a state is replaced by an expectation, over actions and next states, of the reward plus the discounted value of the next state.

<figure class="plate"><div class="fig" data-fig="backup"><noscript>Backup diagrams: from a state, branches to each action, then from each action to each possible next state with its reward; the value at the root is computed from the values at the leaves.</noscript></div><figcaption><b>A Bellman backup.</b> DP backs up from <i>all</i> successors weighted by their probabilities; sampling methods (Chapter 5) back up from one.</figcaption></figure>

Two operators on value functions do all the work. For a policy π, the **Bellman expectation operator** is

<div class="eq" markdown="1">
<span class="eq-k">The Bellman expectation operator 𝒯<sup>π</sup></span>
(𝒯<sup>π</sup>V)(*s*) = Σₐ π(*a* ∣ *s*) Σ<sub>*s*′,*r*</sub> *p*(*s*′, *r* ∣ *s*, *a*) [*r* + γV(*s*′)]
<span class="eq-w">Take any guess V. In every state, look one step ahead under π and replace the guess with “reward plus discounted guess at the next state”. Applied over and over, this converges to V<sup>π</sup>.</span>
</div>

and the **Bellman optimality operator** replaces the average over actions with a max:

<div class="eq" markdown="1">
<span class="eq-k">The Bellman optimality operator 𝒯\*</span>
(𝒯\*V)(*s*) = maxₐ Σ<sub>*s*′,*r*</sub> *p*(*s*′, *r* ∣ *s*, *a*) [*r* + γV(*s*′)]
<span class="eq-w">The same one-step look-ahead, but take the best action instead of averaging over the policy’s actions. Its fixed point is V\*.</span>
</div>

V<sup>π</sup> is the unique fixed point of 𝒯<sup>π</sup>, and V\* is the unique fixed point of 𝒯\*.

## Why iteration converges

Both operators are **γ-contractions** in the max-norm: for any two value functions U and V,

<div class="eq" markdown="1">
<span class="eq-k">The contraction property</span>
‖𝒯U − 𝒯V‖<sub>∞</sub> ≤ γ ‖U − V‖<sub>∞</sub>
<span class="eq-w">One application brings any two guesses at least a factor γ closer together, measured at the state where they differ most. Keep applying it and every starting guess is squeezed onto the same answer.</span>
</div>

Each application shrinks the distance between any two estimates by at least a factor γ. By the Banach fixed-point theorem, repeated application from *any* starting point converges to the unique fixed point, with error shrinking like γᵏ. Two practical consequences: convergence slows as γ → 1 (about 1/(1 − γ) sweeps per factor-of-*e* reduction), and you can stop when the largest change in a sweep falls below a tolerance θ — the remaining error is then at most θγ/(1 − γ).

## Policy evaluation, improvement and iteration

**Iterative policy evaluation** applies 𝒯<sup>π</sup> repeatedly: V ← 𝒯<sup>π</sup>V, sweep after sweep, until the values stop changing. It computes V<sup>π</sup> without the O(&#124;𝒮&#124;³) matrix inversion of Chapter 2.

**Policy improvement** rests on one theorem. If, for all states, choosing the greedy action π′(*s*) = argmaxₐ Q<sup>π</sup>(*s*, *a*) is at least as good as following π, then π′ is at least as good as π everywhere — and strictly better somewhere unless π is already optimal. Acting greedily with respect to your current values can never make things worse.

**Policy iteration** alternates the two: evaluate π fully, improve greedily, repeat. A finite MDP has finitely many deterministic policies and each iteration strictly improves until optimality, so it terminates — usually in surprisingly few iterations, because each one makes a large jump.

**Value iteration** truncates evaluation to a single sweep and folds the improvement into it: V ← 𝒯\*V. Each sweep is cheaper than a policy-iteration step; more sweeps are needed. In between lies *modified policy iteration*: a few evaluation sweeps per improvement.

Here are both on FrozenLake, whose dynamics Gymnasium exposes as `env.unwrapped.P`:

```python
import numpy as np
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=True)
P, nS, nA, gamma = env.unwrapped.P, 16, 4, 0.99      # P[s][a] = [(prob, next_state, reward, terminated), ...]

def q_from_v(V):
    Q = np.zeros((nS, nA))
    for s in range(nS):
        for a in range(nA):
            Q[s, a] = sum(p * (r + gamma * V[s2] * (not done)) for p, s2, r, done in P[s][a])
    return Q

def evaluate(pi, theta=1e-10):                       # iterative policy evaluation
    V, sweeps = np.zeros(nS), 0
    while True:
        Vn = q_from_v(V)[np.arange(nS), pi]; sweeps += 1
        if np.max(np.abs(Vn - V)) < theta:
            return Vn, sweeps
        V = Vn

# policy iteration
pi, rounds, total_sweeps = np.zeros(nS, dtype=int), 0, 0
while True:
    V, sw = evaluate(pi); total_sweeps += sw; rounds += 1
    new_pi = q_from_v(V).argmax(1)
    if np.array_equal(new_pi, pi):
        break
    pi = new_pi
print(f"policy iteration: {rounds} improvement rounds ({total_sweeps} evaluation sweeps in total), V*(start) = {V[0]:.4f}")

# value iteration
V, sweeps = np.zeros(nS), 0
while True:
    Vn = q_from_v(V).max(1); sweeps += 1
    if np.max(np.abs(Vn - V)) < 1e-10:
        break
    V = Vn
print(f"value iteration:  {sweeps} sweeps, V*(start) = {Vn[0]:.4f}")
print("same greedy policy:", np.array_equal(q_from_v(Vn).argmax(1), pi))
```

```text
policy iteration: 7 improvement rounds (1992 evaluation sweeps in total), V*(start) = 0.5420
value iteration:  571 sweeps, V*(start) = 0.5420
same greedy policy: True
```

Both reach the same answer: from the start square, the best possible policy reaches the goal about 54% of the time on the slippery ice. Policy iteration needs only 7 improvements, but evaluating each policy to full precision costs 1,992 sweeps in total. Value iteration needs 571 cheap sweeps. With γ = 0.99, each sweep is only guaranteed to cut the error by 1%, so both pay for the long horizon. Modified policy iteration (stopping evaluation after a few sweeps) usually beats both.

<div class="lab" data-lab="valueiter" id="lab-valueiter"></div>

## Asynchronous and real-time DP

Full sweeps over every state are not required. **Asynchronous DP** updates states in any order, one at a time, in place — as long as every state keeps being updated, convergence still holds. That freedom allows **prioritised sweeping** (update the states whose values would change most, an idea that resurfaces as prioritised replay in Chapter 7) and **real-time DP**, which updates only the states the agent actually visits while acting — DP focused on the relevant part of the state space.

## Generalised policy iteration

Policy iteration has two interacting processes: evaluation pushes the values towards consistency with the policy; improvement pushes the policy towards greediness with respect to the values. They compete — changing the policy invalidates the values, and vice versa — yet together converge to the one point where both are satisfied: the optimal values and policy.

<figure class="plate"><div class="fig" data-fig="gpi"><noscript>Generalised policy iteration: evaluation and improvement alternating, drawn as two lines that converge at V* and π*.</noscript></div><figcaption><b>Generalised policy iteration.</b> Evaluation and improvement, however partial and however interleaved, meet at the optimum.</figcaption></figure>

Sutton and Barto call this pattern **generalised policy iteration (GPI)**, and it describes almost every algorithm in this guide. SARSA and Q-learning interleave one-sample evaluation with ε-greedy improvement. Actor-critic methods run evaluation in the critic and improvement in the actor. PPO evaluates with GAE and improves with clipped gradient steps. What changes from chapter to chapter is how evaluation is approximated (samples instead of expectations, networks instead of tables) and how cautious improvement must be.

## The limits of DP

DP needs two things RL problems rarely provide:

1. **A known model.** Real environments — a robot’s physics, a human rater — don’t come with *p*(*s*′, *r* ∣ *s*, *a*). Chapters 5–6 replace expectations with samples; Chapter 12 learns a model.
2. **A small state space.** Each sweep costs O(&#124;𝒮&#124;²&#124;𝒜&#124;). Bellman’s *curse of dimensionality*: the number of states grows exponentially with the number of state variables — ten variables with 100 values each is 10²⁰ states. Chapter 7 replaces tables with function approximation.

DP remains the conceptual foundation, the right tool for small planning problems, and the inner loop of many model-based methods.

<div class="callout ml"><span class="ct">ML brain</span>Value iteration is fixed-point iteration — like running a recurrence until convergence — and the contraction argument is the same one that guarantees convergence of PageRank’s power iteration. Policy iteration resembles Newton’s method (few, expensive, large steps) while value iteration resembles gradient descent (many cheap ones). GPI is block-coordinate ascent on two coupled objectives, which is why “alternate critic and actor updates” feels natural.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“Dynamic programming learns from experience.”</span><span class="fix">DP never acts in the environment. It needs the full model <i>p</i>(<i>s</i>′, <i>r</i> ∣ <i>s</i>, <i>a</i>) and computes with it — that is <b>planning</b>. From Chapter 5 on, the model is replaced by sampled experience, and the same backups become learning algorithms.</span></li><li><span class="myth">“You must finish evaluating a policy before you improve it.”</span><span class="fix">Generalised policy iteration works with any amount of evaluation in between. Value iteration is the extreme case — one sweep, then improve — and on FrozenLake it needed 571 sweeps against policy iteration’s 1,992.</span></li><li><span class="myth">“The optimality equation can be solved with a matrix inverse, like the expectation equation.”</span><span class="fix">The max over actions makes it non-linear, so there is no closed form. That is why both operators are applied repeatedly until the values stop changing.</span></li><li><span class="myth">“Until the values converge, the greedy policy is wrong.”</span><span class="fix">The greedy policy usually becomes optimal long before the values settle. The remaining sweeps polish numbers, not decisions — which is why policy iteration stops when the policy stops changing.</span></li></ul></div>

## Key Takeaways

- DP computes V<sup>π</sup> and V\* by iterating the Bellman expectation and optimality operators as updates.
- Both operators are γ-contractions in the max-norm, so iteration converges from any start, geometrically, slower as γ → 1.
- Policy improvement theorem: acting greedily on Q<sup>π</sup> never makes the policy worse.
- Policy iteration = full evaluation + greedy improvement (few rounds); value iteration = one-sweep evaluation folded into a max (many cheap sweeps).
- Generalised policy iteration — interleaved, partial evaluation and improvement — is the template for nearly all RL.
- DP needs a known model and a small state space; sampling and approximation remove those requirements.

## Check Yourself

<details class="check"><summary>If one value-iteration sweep changes no value by more than θ = 0.001 and γ = 0.9, how far can the estimate be from V*?</summary><p>At most θγ/(1 − γ) = 0.001 × 0.9 / 0.1 = 0.009 in max-norm.</p></details>
<details class="check"><summary>Why does policy iteration terminate in a finite number of rounds?</summary><p>There are finitely many deterministic policies, and each round strictly improves the policy unless it is already optimal, so no policy repeats.</p></details>
<details class="check"><summary>Which part of GPI does the critic play in an actor-critic method?</summary><p>Evaluation: it estimates the current policy’s values, which the actor then uses for (partial, gradient-based) improvement.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 4: policy evaluation, improvement, iteration, value iteration, asynchronous DP, GPI |
| Dynamic Programming | Bellman, 1957 | [Princeton University Press](https://press.princeton.edu/books/paperback/9780691146683/dynamic-programming) | Bellman equations; the curse of dimensionality |
| Dynamic Programming and Markov Processes | Howard, 1960 | [MIT Press](https://mitpress.mit.edu/9780262080095/) | Policy iteration |
| Neuro-Dynamic Programming | Bertsekas & Tsitsiklis, 1996 | [Athena Scientific](http://www.athenasc.com/ndpbook.html) | Contraction arguments and convergence |
| Learning to Act Using Real-Time Dynamic Programming | Barto, Bradtke & Singh, 1995 | [doi:10.1016/0004-3702(94)00011-O](https://doi.org/10.1016/0004-3702(94)00011-O) | Real-time DP |
| Prioritized Sweeping | Moore & Atkeson, 1993 | [doi:10.1007/BF00993104](https://doi.org/10.1007/BF00993104) | Prioritised updates |
| Gymnasium FrozenLake | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) | The environment used in the code |
