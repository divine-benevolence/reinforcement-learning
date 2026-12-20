---
title: "MDPs, Returns & Value Functions"
description: "The formal language of RL. Markov decision processes and the Markov property; episodic and continuing tasks; returns, discounting and horizons; the reward hypothesis and reward design; stochastic policies; state values, action values and advantages; the Bellman expectation equations solved exactly as a linear system; optimal values and policies; and partial observability."
related:
  - { id: training-loss, why: "Losses that define a target exactly — the contrast with RL’s scalar reward." }
---

[← Back to Contents](./README.md)

# MDPs, Returns & Value Functions

> **The one-sentence version:** A Markov decision process describes the world as states, actions, transition probabilities and rewards; a policy turns states into action probabilities; and value functions — V, Q and the advantage — measure how much discounted future reward a policy can expect from each state or action, which is what every RL algorithm estimates or improves.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Write the task down as an <b data-t="mdp">MDP</b> first. Is the <b data-t="state">state</b> really <b data-t="markov-property">Markov</b>, or is it a <b data-t="pomdp">POMDP</b>? What’s the <b data-t="discount">discount</b>, and so the effective <b data-t="horizon">horizon</b>? Then the <b data-t="state-value">value</b>, the <b data-t="action-value">Q-function</b> and the <b data-t="advantage">advantage</b> all have exact definitions — and you can tell which one your algorithm is actually estimating.”</p><span class="oh-who">— a theory-minded researcher, reviewing a project proposal</span></div>

## The Markov decision process

A (finite) **Markov decision process** is a tuple (𝒮, 𝒜, *p*, γ) together with a start-state distribution:

- 𝒮, a set of **states**; 𝒜(*s*), the **actions** available in state *s*;
- *p*(*s*′, *r* ∣ *s*, *a*), the probability of landing in state *s*′ with reward *r* after taking *a* in *s* — the **dynamics**, which include both the transition probabilities *p*(*s*′ ∣ *s*, *a*) and the reward distribution;
- γ ∈ [0, 1], the **discount factor**.

The defining assumption is the **Markov property**: the next state and reward depend only on the current state and action, not on how the agent got there. *p*(*s*ₜ₊₁, *r*ₜ₊₁ ∣ *s*ₜ, *a*ₜ, *s*ₜ₋₁, *a*ₜ₋₁, …) = *p*(*s*ₜ₊₁, *r*ₜ₊₁ ∣ *s*ₜ, *a*ₜ). It is a property of how you *define* the state: a single Atari frame is not Markov (no velocity), four stacked frames nearly are; the prompt plus all tokens so far is exactly Markov for a language model.

<figure class="plate"><div class="fig" data-fig="mdp"><noscript>The recycling robot MDP: two states (high and low battery); actions search, wait and recharge; search with a high battery stays high with probability α; search with a low battery risks running flat (probability 1−β) and being rescued with reward −3.</noscript></div><figcaption><b>The recycling robot</b> (Sutton &amp; Barto, Example 3.3). Click an action to see its transitions and rewards.</figcaption></figure>

Tasks come in two kinds. **Episodic** tasks end in a **terminal state** — a game is won or lost, an answer is finished — and restart. **Continuing** tasks go on indefinitely, like process control. A finite time limit on a continuing task is *truncation*, not termination: the state at the cut-off still has a future, and treating it as terminal biases value estimates (Chapter 7 shows the bug this causes).

In code, Gymnasium returns both flags: `obs, reward, terminated, truncated, info = env.step(action)`.

## Return, discount and horizon

The agent maximises the **return** from each time step:

<div class="eq" markdown="1">
<span class="eq-k">The return</span>
*G*ₜ = *r*ₜ₊₁ + γ *r*ₜ₊₂ + γ² *r*ₜ₊₃ + … = Σₖ γᵏ *r*ₜ₊ₖ₊₁ = *r*ₜ₊₁ + γ *G*ₜ₊₁
<span class="eq-w">Add up every reward from the next step on, shrinking each one by another factor of γ the further away it is. The last form says the same thing recursively: the return now is the next reward plus γ times the return from the next step.</span>
</div>

The recursion on the right is the seed of everything in Chapter 3. The discount γ has three readings, all useful:

1. **Preference for sooner rewards** — a reward *k* steps away is worth γᵏ of one now.
2. **An effective horizon** of about 1/(1 − γ) steps: γ = 0.9 looks ~10 steps ahead, 0.99 ~100, 0.999 ~1,000.
3. **A probability of continuing**: discounting is equivalent to the episode ending with probability 1 − γ at each step.

It also keeps infinite sums finite in continuing tasks. In LLM post-training episodes are short and the reward arrives at the end, so γ = 1 is standard.

<figure class="plate"><div class="fig" data-fig="discount"><noscript>Bars showing the weight γ^k given to a reward k steps ahead for γ = 0.5, 0.9 and 0.99, with the effective horizon marked.</noscript></div><figcaption><b>Discounting.</b> The weight on future rewards decays geometrically; γ sets how far ahead the agent effectively looks.</figcaption></figure>

<div class="lab" data-lab="discount" id="lab-discount"></div>

## Rewards: the hypothesis and the craft

The **reward hypothesis** (Sutton) states that all goals can be described as the maximisation of expected cumulative reward. Whether or not it is literally true, it is how RL works: whatever you want must be expressed as a scalar per step. Two practical consequences:

- **Sparse rewards** (+1 only on success) are faithful to the goal but give little signal; random exploration may never reach a reward at all.
- **Shaped rewards** add intermediate signal — distance to goal, forward velocity, partial credit — and speed up learning, but agents optimise exactly what you write, not what you meant. Ng, Harada and Russell (1999) showed that *potential-based* shaping, *F*(*s*, *s*′) = γΦ(*s*′) − Φ(*s*), is the one form guaranteed not to change the optimal policy.

Reward design is where most real RL projects spend their effort, in both worlds: a locomotion reward is a weighted sum of a dozen terms (velocity tracking, energy, foot slip, joint limits…); an LLM reward is a reward model, a verifier, or both.

## Policies and value functions

A **policy** π(*a* ∣ *s*) gives a probability for each action in each state; a deterministic policy is the special case with all probability on one action. Given a policy, three value functions describe its consequences:

- **State value:** V<sup>π</sup>(*s*) = 𝔼<sub>π</sub>[*G*ₜ ∣ *s*ₜ = *s*] — expected return starting in *s* and following π.
- **Action value:** Q<sup>π</sup>(*s*, *a*) = 𝔼<sub>π</sub>[*G*ₜ ∣ *s*ₜ = *s*, *a*ₜ = *a*] — take *a* first, then follow π.
- **Advantage:** A<sup>π</sup>(*s*, *a*) = Q<sup>π</sup>(*s*, *a*) − V<sup>π</sup>(*s*) — how much better *a* is than the policy’s average action in *s*. By construction 𝔼<sub>a∼π</sub>[A<sup>π</sup>(*s*, *a*)] = 0.

They are tied together in both directions:

<div class="eq" markdown="1">
<span class="eq-k">How V and Q relate</span>
V<sup>π</sup>(*s*) = Σₐ π(*a* ∣ *s*) Q<sup>π</sup>(*s*, *a*)<br>Q<sup>π</sup>(*s*, *a*) = Σ<sub>*s*′, *r*</sub> *p*(*s*′, *r* ∣ *s*, *a*) [*r* + γ V<sup>π</sup>(*s*′)]
<span class="eq-w">A state’s value is the policy’s average over its action values. An action’s value is the reward it brings plus the discounted value of wherever it leads.</span>
</div>

<figure class="plate"><div class="fig" data-fig="values"><noscript>A gridworld showing optimal state values V*, action values Q* and the optimal policy as arrows, with a slip-probability control.</noscript></div><figcaption><b>Values on a gridworld.</b> Toggle between V*, Q* and the greedy policy; add slip and watch the optimal route change.</figcaption></figure>

Why do algorithms care which one they estimate? Q lets you act without a model (take the argmax). V needs a model, or a one-step lookahead, to choose actions — but it is the natural baseline for policy gradients. The advantage is what the policy gradient really wants (Chapters 8–9), and what GRPO estimates with a group mean (Chapter 17).

## The Bellman expectation equation, solved exactly

Substituting the recursion *G*ₜ = *r*ₜ₊₁ + γ*G*ₜ₊₁ into the definition of V<sup>π</sup> gives the **Bellman expectation equation**:

<div class="eq" markdown="1">
<span class="eq-k">The Bellman expectation equation</span>
V<sup>π</sup>(*s*) = Σₐ π(*a* ∣ *s*) Σ<sub>*s*′, *r*</sub> *p*(*s*′, *r* ∣ *s*, *a*) [ *r* + γ V<sup>π</sup>(*s*′) ]
<span class="eq-w">A state’s value is an average — over the actions the policy might take and the outcomes the world might produce — of the immediate reward plus the discounted value of where you land.</span>
</div>

For a finite MDP this is a system of &#124;𝒮&#124; *linear* equations. In matrix form, with **P**<sup>π</sup> the state-to-state transition matrix under π and **r**<sup>π</sup> the expected one-step reward from each state, **v** = **r**<sup>π</sup> + γ**P**<sup>π</sup>**v**, so **v** = (**I** − γ**P**<sup>π</sup>)⁻¹ **r**<sup>π</sup>. For the recycling robot, with made-up parameters, we can evaluate a policy exactly — and, because there are only 2 × 3 = 6 deterministic policies, find the best one by checking them all:

```python
import itertools
import numpy as np

alpha, beta, r_search, r_wait, gamma = 0.8, 0.5, 2.0, 1.0, 0.9     # illustrative parameters
H, L = 0, 1                                                        # states: high, low battery
# (state, action) -> list of (probability, next_state, reward)
dynamics = {
    (H, "search"):   [(alpha, H, r_search), (1 - alpha, L, r_search)],
    (H, "wait"):     [(1.0, H, r_wait)],
    (L, "search"):   [(beta, L, r_search), (1 - beta, H, -3.0)],    # battery dies: rescued, put back on charge
    (L, "wait"):     [(1.0, L, r_wait)],
    (L, "recharge"): [(1.0, H, 0.0)],
}
actions = {H: ["search", "wait"], L: ["search", "wait", "recharge"]}

def evaluate(policy):                                  # policy: state -> {action: probability}
    P, r = np.zeros((2, 2)), np.zeros(2)
    for s in (H, L):
        for a, pa in policy[s].items():
            for prob, s2, rew in dynamics[(s, a)]:
                P[s, s2] += pa * prob
                r[s] += pa * prob * rew
    return np.linalg.solve(np.eye(2) - gamma * P, r)   # v = (I - gamma P)^-1 r

uniform = {s: {a: 1 / len(actions[s]) for a in actions[s]} for s in (H, L)}
print("uniform random policy:  V(high) = %.2f, V(low) = %.2f" % tuple(evaluate(uniform)))
for ah, al in itertools.product(actions[H], actions[L]):
    v = evaluate({H: {ah: 1.0}, L: {al: 1.0}})
    print(f"high->{ah:6s} low->{al:8s}  V(high) = {v[0]:6.2f}, V(low) = {v[1]:6.2f}")
```

```text
uniform random policy:  V(high) = 13.13, V(low) = 11.04
high->search low->search    V(high) =  13.84, V(low) =  10.41
high->search low->wait      V(high) =  13.57, V(low) =  10.00
high->search low->recharge  V(high) =  16.95, V(low) =  15.25
high->wait   low->search    V(high) =  10.00, V(low) =   7.27
high->wait   low->wait      V(high) =  10.00, V(low) =  10.00
high->wait   low->recharge  V(high) =  10.00, V(low) =   9.00
```

With these numbers, “search when the battery is high, recharge when it is low” has the highest value in both states at once (16.95 and 15.25): searching on a low battery risks the −3 rescue too often to be worth it. The best policy is the one whose values are highest in *every* state at once — such a policy always exists in a finite MDP. Direct inversion costs O(&#124;𝒮&#124;³), which is why Chapter 3 solves the same equations iteratively, and why larger problems need sampling (Chapters 5–6) and function approximation (Chapter 7).

## Optimality

A policy π is at least as good as π′ if V<sup>π</sup>(*s*) ≥ V<sup>π′</sup>(*s*) for all states. An **optimal policy** π\* is at least as good as every other; all optimal policies share the **optimal value functions** V\*(*s*) = max<sub>π</sub> V<sup>π</sup>(*s*) and Q\*(*s*, *a*) = max<sub>π</sub> Q<sup>π</sup>(*s*, *a*). Once you have Q\*, acting optimally is trivial: π\*(*s*) = argmaxₐ Q\*(*s*, *a*). They satisfy the **Bellman optimality equations** — the expectation equations with the average over actions replaced by a max — which are the subject of Chapter 3.

## When the state is hidden: POMDPs

In a **partially observable MDP** the agent receives observations *o*ₜ that carry only part of the state: a camera image without velocities, a robot that cannot see the friction under its feet, a card game with hidden hands. The optimal policy then depends on the whole history, or on a *belief* — a probability distribution over states. Practical remedies, in rough order of cost: stack recent observations (DQN’s four frames); feed a short history of observations and actions; use a recurrent or transformer policy that keeps its own memory; or learn a latent state with a world model (Chapter 12). Teacher–student training (Chapter 13) is another: a teacher that sees the full state trains a student that must infer it.

<div class="callout ml"><span class="ct">ML brain</span>The Bellman expectation equation is a fixed point you already know: v = r + γPv is the same structure as PageRank (with γ as the damping factor) and as the stationary equations of a Markov chain with rewards. The advantage is a centred score — exactly the “subtract the mean” you do before using a signal as a weight — and its zero mean under π is why the policy gradient can use it without bias.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“The state is whatever the environment returns.”</span><span class="fix">Being Markov is a property of the representation <i>you</i> choose. A single Atari frame is not Markov, because it shows no velocity; four stacked frames nearly are. If the observation leaves out something that matters, you are in a POMDP, and the policy needs memory.</span></li><li><span class="myth">“V and Q describe the environment.”</span><span class="fix">V<sup>π</sup> and Q<sup>π</sup> describe <i>a policy</i> acting in an environment. Change the policy and they change too: in the recycling-robot table, V(high) ranges from 10.00 to 16.95 depending on the policy. Only V* and Q* belong to the environment alone.</span></li><li><span class="myth">“Hitting the time limit ends the episode, so it is a terminal state.”</span><span class="fix">A time limit is <b>truncation</b>. The state still has a future, so the learning target should still include γV(<i>s</i>′). Treat it as terminal and the critic learns that the clock itself is a disaster.</span></li><li><span class="myth">“γ is a stability knob, like the learning rate.”</span><span class="fix">γ changes the problem. With γ = 0.9 a reward 30 steps away is worth 4% of one now, so the best policy for γ = 0.9 can differ from the best policy for γ = 0.99.</span></li><li><span class="myth">“A positive reward means a positive advantage.”</span><span class="fix">The advantage compares an action with what the policy <i>usually</i> gets from that state. A large reward can have a negative advantage if the policy normally does even better there.</span></li></ul></div>

## Key Takeaways

- An MDP is states, actions, dynamics p(s′, r ∣ s, a) and a discount; the Markov property is a property of the state you choose.
- Distinguish termination (no future) from truncation (a time limit): bootstrapping depends on it.
- The return G = r + γG′; γ sets an effective horizon of about 1/(1 − γ).
- V, Q and the advantage A = Q − V measure a policy’s expected return; A averages to zero under the policy.
- For a known finite MDP, V<sup>π</sup> solves a linear system; optimal policies exist and are greedy with respect to Q\*.
- Partial observability is handled with frame stacks, histories, recurrent memory or learned latent states.

## Check Yourself

<details class="check"><summary>With γ = 0.95, roughly how many steps ahead does the agent effectively look?</summary><p>About 1/(1 − 0.95) = 20 steps.</p></details>
<details class="check"><summary>Why is 𝔼<sub>a∼π</sub>[A<sup>π</sup>(s, a)] = 0?</summary><p>Because Σₐ π(a ∣ s) Q<sup>π</sup>(s, a) = V<sup>π</sup>(s), so Σₐ π(a ∣ s) [Q<sup>π</sup>(s, a) − V<sup>π</sup>(s)] = V<sup>π</sup>(s) − V<sup>π</sup>(s) = 0.</p></details>
<details class="check"><summary>A robot episode is cut off after 1,000 steps while it is still walking well. Should the value target at that step bootstrap from V(s′)?</summary><p>Yes. The time limit is truncation, not a real terminal state; the robot’s future still has value, so the target should be r + γV(s′).</p></details>
<details class="check"><summary>Why can potential-based shaping not change the optimal policy?</summary><p>The shaping terms γΦ(s′) − Φ(s) telescope along any trajectory, adding the same amount (−Φ(s₀) plus a vanishing tail) to the return of every policy from a given start state, so the ranking of policies is unchanged.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 3: MDPs, returns, the recycling robot, value functions, optimality |
| Markov Decision Processes: Discrete Stochastic Dynamic Programming | Puterman, 1994 | [doi:10.1002/9780470316887](https://doi.org/10.1002/9780470316887) | Formal MDP theory |
| Policy Invariance Under Reward Transformations | Ng, Harada & Russell, 1999 | [ICML 1999 (PDF)](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) | Potential-based reward shaping |
| Planning and Acting in Partially Observable Stochastic Domains | Kaelbling, Littman & Cassandra, 1998 | [doi:10.1016/S0004-3702(98)00023-X](https://doi.org/10.1016/S0004-3702(98)00023-X) | POMDPs and beliefs |
| Time Limits in Reinforcement Learning | Pardo, Tavakoli, Levdik & Kormushev, 2018 | [arXiv:1712.00378](https://arxiv.org/abs/1712.00378) | Termination versus truncation |
| Gymnasium | Towers et al. / Farama Foundation, 2024 | [arXiv:2407.17032](https://arxiv.org/abs/2407.17032) | The `terminated` / `truncated` API |
