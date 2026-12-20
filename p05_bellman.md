---
title: "Step 5 — The Bellman Equation & Planning"
description: "Pathway step 5. The Bellman equation links every state's value to the values one step later; its optimality version characterises the best policy. With a model of the environment, dynamic programming turns these equations into algorithms — policy evaluation, policy iteration and value iteration — and generalised policy iteration is the pattern behind almost every RL method."
---

[← Back to Contents](./README.md)

# The Bellman Equation & Planning

> **The one-sentence version:** A state’s value equals the reward you expect on the next step plus γ times the value of where you expect to land — a self-consistency rule called the Bellman equation — and if you know the environment’s rules you can solve it by sweeping over the states until values stop changing, which finds the optimal policy exactly.

{% include stepkit.html %}

Step 4 defined <span class="term" data-t="state-value">V</span> and <span class="term" data-t="action-value">Q</span> as averages over whole futures. Averaging over whole futures is expensive. The idea in this step is to break the future into “the next step” and “everything after” — which turns one impossible average into many small, local ones.

## One step, then the rest

Start from the return’s recursion (Step 3): *G*ₜ = *R*ₜ₊₁ + γ*G*ₜ₊₁. Take expectations under policy π, starting from state *s*:

<div class="eq" markdown="1">
<span class="eq-k">The Bellman expectation equation</span>
V<sup>π</sup>(*s*) = Σₐ π(*a* ∣ *s*) Σ<sub>*s*′, *r*</sub> p(*s*′, *r* ∣ *s*, *a*) [ *r* + γ V<sup>π</sup>(*s*′) ]
</div>

Read it right to left. For each place *s*′ you might land, the value of being there is the reward on the way plus the discounted value of *s*′. Average over where the <span class="term" data-t="transition">transition</span> might send you, then over which action the policy picks. That self-consistency condition is the <dfn id="c-bellman-equation">Bellman equation</dfn> (for V<sup>π</sup>; there is a matching one for Q<sup>π</sup>). It is not an algorithm yet — it is a statement every true value function must satisfy, a system of one equation per state.

Its power is **locality**: the value of a state depends only on the values of its immediate successors. Value can therefore be computed by passing information backwards, one step at a time, from rewards to the states that lead to them. The operation “compute a state’s value from its successors’ values” is called a <dfn id="c-backup">backup</dfn> — value is *backed up* from the future into the present. Diagrams of which successors feed a backup are called backup diagrams.

<figure class="plate"><div class="fig" data-fig="backup"><noscript>Two backup trees: a state branches into actions (weighted by the policy), each branching into next states (weighted by transition probabilities); the optimality version takes a max over actions.</noscript></div><figcaption><b>Backup diagrams.</b> Left: the Bellman equation for a fixed policy averages over actions. Right: the optimality equation takes the best action instead.</figcaption></figure>

## The equation for the best policy

For the <span class="term" data-t="optimal-policy">optimal policy</span> the average over actions becomes a max — the best policy takes the best action:

<div class="eq" markdown="1">
<span class="eq-k">For the optimal policy: a max instead of an average</span>
V\*(*s*) = maxₐ Σ<sub>*s*′, *r*</sub> p(*s*′, *r* ∣ *s*, *a*) [ *r* + γ V\*(*s*′) ]<br>Q\*(*s*, *a*) = Σ<sub>*s*′, *r*</sub> p(*s*′, *r* ∣ *s*, *a*) [ *r* + γ maxₐ′ Q\*(*s*′, *a*′) ]
</div>

This is the <dfn id="c-bellman-optimality">Bellman optimality equation</dfn>. Its solution is unique, and acting greedily with respect to it is optimal. Remember the Q\* version: Q-learning (Step 8) and DQN (Step 10) are nothing but ways of solving it from samples.

## When you know the rules

All of these equations contain p(*s*′, *r* ∣ *s*, *a*). If the agent knows that function — the rules of the world — it has a <dfn id="c-model">model</dfn> of the environment: something that predicts the next state and reward for any state and action. Board games and simulators come with models; the real world does not.

Given a model, the Bellman equations can be solved without ever acting. The family of methods that does this — breaking the problem into overlapping one-step subproblems and reusing their solutions — is <dfn id="c-dynamic-programming">dynamic programming</dfn> (DP), from Richard Bellman’s work in the 1950s. Three algorithms are worth knowing.

**Evaluating a policy.** To compute V<sup>π</sup> for a given π, start with V = 0 everywhere and repeatedly apply the Bellman equation as an update — replace each V(*s*) with the right-hand side, using the current estimates of its successors. Each sweep makes the estimate more accurate; it converges to V<sup>π</sup>. This is <dfn id="c-policy-evaluation">policy evaluation</dfn>.

**Improving a policy.** Once you know V<sup>π</sup>, act greedily with respect to it: in each state pick the action that maximises *r* + γV<sup>π</sup>(*s*′). The new policy is guaranteed to be at least as good (the *policy improvement theorem*). Evaluate the new policy, improve again, and repeat until nothing changes: that is <dfn id="c-policy-iteration">policy iteration</dfn>, and it reaches the optimal policy in a finite number of rounds.

**Skipping ahead.** Full evaluation is wasteful when the policy is about to change. <dfn id="c-value-iteration">Value iteration</dfn> applies the Bellman *optimality* equation directly as an update — V(*s*) ← maxₐ Σ p [ *r* + γV(*s*′) ] — one sweep at a time. It folds evaluation and improvement into a single step, and converges to V\*.

<div class="lab" data-lab="valueiter" id="lab-valueiter"></div>

Gymnasium’s FrozenLake ships with its model (`env.unwrapped.P`), so we can run value iteration on a real benchmark: a 4×4 frozen lake where the ice is slippery — you move in the intended direction only one time in three — and the only reward is +1 for reaching the goal.

```python
import numpy as np
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=True)
P, nS, nA, gamma = env.unwrapped.P, 16, 4, 0.99      # P[s][a] = [(prob, next_state, reward, terminated), ...]

def q_values(V, s):
    return [sum(p * (r + gamma * V[s2] * (not done)) for p, s2, r, done in P[s][a]) for a in range(nA)]

V = np.zeros(nS)
for sweep in range(1, 1000):
    V_new = np.array([max(q_values(V, s)) for s in range(nS)])
    delta = np.abs(V_new - V).max()
    V = V_new
    if delta < 1e-8:
        break
policy = np.array([int(np.argmax(q_values(V, s))) for s in range(nS)])
print(f"value iteration converged after {sweep} sweeps")
print("V* (4x4):\n", V.reshape(4, 4).round(2))
print("policy (0=left 1=down 2=right 3=up):\n", policy.reshape(4, 4))

# Does the computed policy actually work? Run it in the environment.
wins, episodes = 0, 2000
for ep in range(episodes):
    s, _ = env.reset(seed=ep)
    while True:
        s, r, terminated, truncated, _ = env.step(policy[s])
        if terminated or truncated:
            wins += r
            break
print(f"success rate of the planned policy: {wins / episodes:.1%}  (V*(start) = {V[0]:.3f})")
```

```text
value iteration converged after 438 sweeps
V* (4x4):
 [[0.54 0.5  0.47 0.46]
 [0.56 0.   0.36 0.  ]
 [0.59 0.64 0.62 0.  ]
 [0.   0.74 0.86 0.  ]]
policy (0=left 1=down 2=right 3=up):
 [[0 3 3 3]
 [0 0 0 0]
 [3 1 0 0]
 [0 2 1 0]]
success rate of the planned policy: 74.1%  (V*(start) = 0.542)
```

On slippery ice even the optimal policy fails often — it cannot control where it slides — but it fails as rarely as possible. Look at the policy: in several squares it deliberately aims *away* from the goal, because sliding sideways from that heading cannot drop it into a hole.

## The pattern behind everything

Policy iteration alternates two processes: make the value function consistent with the policy (evaluation), and make the policy greedy with respect to the value function (improvement). Value iteration interleaves them more finely. Almost every RL method does the same dance, with varying amounts of each and estimates instead of exact values. Sutton and Barto call the general pattern <dfn id="c-gpi">generalized policy iteration</dfn> (GPI). Actor-critic methods (Step 12) make it explicit: the critic evaluates, the actor improves.

<figure class="plate"><div class="fig" data-fig="gpi"><noscript>A zig-zag between two lines, evaluation and improvement, converging on the optimal policy and value.</noscript></div><figcaption><b>Generalized policy iteration.</b> Evaluate, improve, repeat — each step partly undoes the other, yet the two meet at the optimum.</figcaption></figure>

## Planning versus learning

Using a model to compute a good policy without acting in the real environment is <dfn id="c-planning">planning</dfn>. DP is planning by exhaustive sweeps; chess engines and AlphaGo plan by searching a tree of possible futures. Its limits are practical: you need a model, and you need to sweep or search a state space that, for anything interesting, is astronomically large. The rest of the pathway is largely about what to do when you have neither — when the agent must learn from its own experience.

<div class="callout ml"><span class="ct">ML brain</span>Value iteration is a fixed-point iteration: V ← 𝒯V, where the Bellman operator 𝒯 is a contraction (it shrinks the distance between any two value functions by a factor γ each sweep). That is why it converges, and why γ close to 1 converges slowly — the deltas shrink by only 1% per sweep at γ = 0.99. Deep RL’s “TD target” is this same operator applied to a single sample instead of the full sum.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>Imagine a treasure in a maze. The squares right next to the treasure are “one step away — great!” The squares next to <i>those</i> are “two steps away — pretty good”. Keep going, square by square, and soon every square knows how far it is from the treasure. Then you just walk downhill. That backwards spreading is what the Bellman equation does.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>The <b>Bellman equation</b>: a state’s value = expected next reward + γ × expected value of the next state. Computing that is a <b>backup</b>.</li>
<li>The <b>Bellman optimality equation</b> replaces the policy average with a max; its solution is V* / Q*.</li>
<li>With a <b>model</b> (the transition probabilities), <b>dynamic programming</b> solves these equations by sweeping over states.</li>
<li><b>Policy evaluation</b> computes V<sup>π</sup>; <b>policy iteration</b> alternates evaluation and greedy improvement; <b>value iteration</b> applies the optimality update directly.</li>
<li><b>GPI</b> — evaluate, improve, repeat — is the shape of almost every RL algorithm. Using a model to compute a policy is <b>planning</b>.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“We have a perfect <b data-t="model">model</b> of the warehouse, so skip learning — it’s a <b data-t="planning">planning</b> problem. Run <b data-t="value-iteration">value iteration</b> on the <b data-t="bellman-optimality">Bellman optimality equation</b>; it’s just <b data-t="dynamic-programming">DP</b>. If the action set is small, <b data-t="policy-iteration">policy iteration</b> may need fewer rounds, since each <b data-t="policy-evaluation">policy evaluation</b> uses the full <b data-t="bellman-equation">Bellman equation</b> for the current policy. Either way it’s <b data-t="gpi">GPI</b>, and every <b data-t="backup">backup</b> is one line of code.”</p><span class="oh-who">— an operations-research engineer, at a robotics start-up</span></div>

## Key Takeaways

- Bellman equation: V<sup>π</sup>(s) = Σₐ π(a∣s) Σ p(s′, r∣s, a)[r + γV<sup>π</sup>(s′)] — values are consistent with their one-step successors.
- The optimality version takes a max over actions; its solution Q\* gives the optimal policy by acting greedily.
- A model is p(s′, r ∣ s, a). With one, dynamic programming solves the Bellman equations exactly by repeated sweeps (backups).
- Policy evaluation → V<sup>π</sup>; policy iteration = evaluate + improve until stable; value iteration = apply the optimality update directly.
- Generalized policy iteration — evaluate, improve, repeat — is the template for almost all of RL.
- Planning needs a model and tractable state spaces; most real problems have neither, which is why the agent must learn from experience.

## Check Yourself

<details class="check"><summary>In the gridworld with γ = 0.9 and no slip, the ★ is 10 moves from the start and pays +1 on entry. What is V*(start), and why?</summary><p>0.9⁹ ≈ 0.387. The reward arrives on the 10th move, so it is discounted nine times.</p></details>
<details class="check"><summary>What does dynamic programming need that a real robot usually does not have?</summary><p>A model: the transition probabilities p(s′, r ∣ s, a) for every state and action.</p></details>
<details class="check"><summary>What is the difference between policy iteration and value iteration?</summary><p>Policy iteration fully evaluates the current policy before improving it. Value iteration does a single max-backup per sweep, combining a truncated evaluation with an improvement.</p></details>
<details class="check"><summary>Why does value iteration converge more slowly when γ is close to 1?</summary><p>Each sweep shrinks the error by a factor of γ. At γ = 0.99 the error falls by only 1% per sweep, so many more sweeps are needed.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>DP assumes the agent knows the world. Without a model, the agent must try actions to learn about them — and it immediately faces a dilemma: keep doing what looks best, or try something new? Step 6 studies that dilemma in its purest form, the multi-armed bandit.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 3.5–3.6 and Ch. 4: Bellman equations, DP, policy and value iteration, GPI |
| Dynamic Programming | Bellman, 1957 | [Princeton University Press](https://press.princeton.edu/books/paperback/9780691146683/dynamic-programming) | The principle of optimality |
| Gymnasium FrozenLake | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) | The environment and its transition model <code>P</code> |
| Dynamic programming (this guide, Chapter 3) | divine-benevolence, 2026 | [Chapter 3](03_dynamic_programming.md) | The same algorithms at reference depth |
