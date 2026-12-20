---
title: "Step 4 — Policies & Value Functions"
description: "Pathway step 4. The policy is the agent's rule for acting — deterministic or stochastic. Value functions predict expected return: V(s) for a state, Q(s, a) for an action, and their difference, the advantage. Acting greedily with respect to values, and what makes a policy optimal (π*, V*, Q*)."
---

[← Back to Contents](./README.md)

# Policies & Value Functions

> **The one-sentence version:** A policy is the agent’s rule for choosing actions; a value function predicts how much return that policy will collect from a state (V) or from taking a particular action first (Q); and the advantage Q − V says how much better than usual an action is — the single quantity that almost every modern algorithm, including the ones used to train LLMs, pushes on.

{% include stepkit.html %}

We have the setting (Step 2) and the goal — the <span class="term" data-t="return">return</span> (Step 3). Two ideas remain before any learning algorithm can be written down: how the agent decides, and how it can judge, in advance, how well a decision will turn out.

## The policy

A <dfn id="c-policy">policy</dfn>, written π (pi), is the agent’s rule for picking an action in each <span class="term" data-t="state">state</span>. It is everything the agent “knows how to do”. A gridworld policy can be drawn as one arrow per square; a robot’s policy is a neural network from sensor readings to motor commands; a language model’s policy is the network’s distribution over the next token.

A policy can be deterministic — always the same action in the same state, written *a* = π(*s*) — or random. A <dfn id="c-stochastic-policy">stochastic policy</dfn> gives a probability for every action: π(*a* ∣ *s*) is the probability of choosing *a* in state *s*. “Turn left with probability 0.7, right with 0.3.” Stochastic policies matter for three reasons: they explore automatically (Step 6); in games against opponents, being predictable can be exploited; and they make the policy a smooth, differentiable function of network parameters — which is what lets us train it with gradients (Step 11). Every language model is a stochastic policy.

## How good is a state?

Suppose the agent follows policy π from state *s* onward. The return it will get is random — the policy may be random, the environment is random — but it has an average. The <dfn id="c-state-value">state-value function</dfn> of π is that average:

<div class="eq" markdown="1">
<span class="eq-k">The state value</span>
V<sup>π</sup>(*s*) = 𝔼<sub>π</sub>[ *G*ₜ ∣ *S*ₜ = *s* ]
</div>

“The return you can expect if you start in *s* and follow π.” A high value means a good place to be — for this policy. Values depend on the policy: the square next to the pit is fine for a careful agent and terrible for a random one.

## How good is an action?

Often we want to compare actions, not states. The <dfn id="c-action-value">action-value function</dfn> answers “what if I take action *a* now, then follow π?”:

<div class="eq" markdown="1">
<span class="eq-k">The action value</span>
Q<sup>π</sup>(*s*, *a*) = 𝔼<sub>π</sub>[ *G*ₜ ∣ *S*ₜ = *s*, *A*ₜ = *a* ]
</div>

V and Q are tightly linked. V is just Q averaged over what the policy would do: V<sup>π</sup>(*s*) = Σₐ π(*a* ∣ *s*) Q<sup>π</sup>(*s*, *a*).

## Better than usual: the advantage

Subtract the two and you get the most important quantity in modern RL. The <dfn id="c-advantage">advantage</dfn> of an action is

<div class="eq" markdown="1">
<span class="eq-k">The advantage</span>
A<sup>π</sup>(*s*, *a*) = Q<sup>π</sup>(*s*, *a*) − V<sup>π</sup>(*s*)
</div>

It answers: *how much better is this action than what the policy usually does here?* Positive advantage — do it more. Negative — do it less. Zero — it is exactly average. Notice the subtraction removes everything about how good the state is in general, leaving only the merit of the choice. PPO, RLHF and GRPO — the algorithms that train robots and language models — all boil down to “increase the probability of actions with positive advantage”. You will see this sentence again in Steps 11, 13 and 19.

Here are all three, estimated the simplest possible way — by running a policy many times and averaging what happens:

```python
import random

# Corridor of 6 squares; start in square 1; square 5 pays +1 and ends the episode; square 0 is a wall.
def run(first_action, policy, gamma=0.9, max_steps=100):
    pos, G, disc = 1, 0.0, 1.0
    for step in range(max_steps):
        a = first_action if step == 0 else policy()
        pos = min(5, max(0, pos + a))
        if pos == 5:
            return G + disc * 1.0
        disc *= gamma
    return G

random_policy = lambda: random.choice([-1, +1])
random.seed(1)
N = 20000
Q_left  = sum(run(-1, random_policy) for _ in range(N)) / N
Q_right = sum(run(+1, random_policy) for _ in range(N)) / N
V = 0.5 * Q_left + 0.5 * Q_right           # the random policy picks each action half the time
print(f"under the random policy, starting in square 1:")
print(f"  Q(left) = {Q_left:.3f}   Q(right) = {Q_right:.3f}   V = {V:.3f}")
print(f"  advantage(left) = {Q_left - V:+.3f}   advantage(right) = {Q_right - V:+.3f}")
```

```text
under the random policy, starting in square 1:
  Q(left) = 0.154   Q(right) = 0.267   V = 0.211
  advantage(left) = -0.056   advantage(right) = +0.056
```

Moving right is better than the random policy’s average; moving left is worse. That sign is all a learning algorithm needs to know which way to push.

## Acting greedily

If you knew Q, choosing well would be easy: in each state, pick the action with the highest Q. That action is the <dfn id="c-greedy">greedy</dfn> action, argmaxₐ Q(*s*, *a*), and a policy that always picks it is the greedy policy with respect to Q. Greedy means “best according to what I currently believe” — which, if the beliefs are wrong, may not be best at all (Step 6).

## The best policy

Is there a best policy? Yes. Say policy π is at least as good as π′ if its value is at least as high in *every* state. For any finite MDP there is always a policy at least as good as all others: an <dfn id="c-optimal-policy">optimal policy</dfn>, written π\*. Its value functions are written V\* and Q\*. There may be several optimal policies, but they all share the same V\* and Q\*, and any policy that is greedy with respect to Q\* is optimal. So **if you can find Q\*, you are done** — a fact Step 5 and Step 8 exploit.

<figure class="plate"><div class="fig" data-fig="values"><noscript>The gridworld coloured by optimal state values, with Q-values per action and the optimal policy's path.</noscript></div><figcaption><b>V*, Q* and π* on the gridworld</b> (γ = 0.9, reward +1 at the ★, −1 in the pit). Switch between the three views; tick “slippery” to see how randomness in the environment changes the values and the best path.</figcaption></figure>

<div class="callout ml"><span class="ct">ML brain</span>A value function is a learned regressor: input a state (or state and action), output a predicted return. In deep RL it is literally a network head trained with an MSE-style loss. The advantage is the same trick as centring a target — like subtracting a per-sample baseline so the gradient carries only the useful signal. When an LLM paper says “we normalise advantages per batch” it is doing what you would do to a regression target before training.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>The policy is your plan: “at the zebra crossing, look both ways then walk.” The value is how good a place is to be: standing at the school gate is great if you want to get to school. The advantage is whether a choice was better than what you usually do: taking the shortcut today was <i>better than usual</i>, so you might take it more often.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>A <b>policy</b> π maps states to actions; a <b>stochastic policy</b> gives probabilities π(a ∣ s).</li>
<li>The <b>state value</b> V<sup>π</sup>(s) is the expected return from s under π; the <b>action value</b> Q<sup>π</sup>(s, a) is the expected return after taking a first.</li>
<li>The <b>advantage</b> A = Q − V says how much better than average an action is — the signal modern algorithms push on.</li>
<li>The <b>greedy</b> action maximises Q. An <b>optimal policy</b> π* beats or ties every other policy in every state; being greedy with respect to Q* is optimal.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“The <b data-t="policy">policy</b> is a <b data-t="stochastic-policy">stochastic policy</b>, so don’t look at the argmax — look at the <b data-t="advantage">advantage</b>. <b data-t="action-value">Q</b> is high everywhere near the goal because <b data-t="state-value">V</b> is high there; what matters is Q minus V. And acting <b data-t="greedy">greedily</b> on a half-trained Q is not the <b data-t="optimal-policy">optimal policy</b>, it’s just the current guess.”</p><span class="oh-who">— a teaching assistant, explaining a confusing plot</span></div>

## Key Takeaways

- The policy π is the agent's behaviour: deterministic (a = π(s)) or stochastic (π(a ∣ s)). LLMs are stochastic policies.
- V<sup>π</sup>(s) is the expected return from s under π; Q<sup>π</sup>(s, a) the expected return after taking a first; V = Σₐ π(a∣s) Q(s, a).
- The advantage A = Q − V removes how good the state is and isolates the merit of the action.
- Greedy = pick argmax Q. Greedy with respect to Q\* is optimal, so finding Q\* solves the MDP.
- Values always belong to a policy: change the policy and the values change.

## Check Yourself

<details class="check"><summary>A policy picks action a with probability 0.5 and action b with probability 0.5. Q(s, a) = 2, Q(s, b) = 4. What are V(s) and the two advantages?</summary><p>V = 0.5·2 + 0.5·4 = 3. Advantage of a: 2 − 3 = −1. Advantage of b: 4 − 3 = +1.</p></details>
<details class="check"><summary>Why can the same square have a high value under one policy and a low value under another?</summary><p>Value is the expected return of <i>following that policy</i> from the square. A careful policy next to a pit avoids it; a random one sometimes falls in, so its expected return there is lower.</p></details>
<details class="check"><summary>Why does subtracting V from Q make a better learning signal?</summary><p>Q mixes two things: how good the state is and how good the action is. V captures the first, so Q − V leaves only the second — which is what a learner choosing between actions needs. It also centres the signal around zero.</p></details>
<details class="check"><summary>If you are given Q*, how do you act optimally?</summary><p>In every state, take the action with the highest Q*(s, a). Any policy that is greedy with respect to Q* is optimal.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>Values are useful, but how do you compute them without running a million episodes? Step 5 gives the Bellman equation — a self-consistency rule that links each state’s value to its neighbours’ — and two algorithms that use it to find the optimal policy exactly.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | §3.5–3.6: policies, value functions, optimal policies |
| High-Dimensional Continuous Control Using Generalized Advantage Estimation | Schulman et al., 2016 | [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) | The advantage as the policy-gradient signal |
| Spinning Up in Deep RL: Key Concepts | OpenAI (Achiam), 2018 | [spinningup.openai.com](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) | Value functions and the advantage, plainly |
| MDPs and values (this guide, Chapter 2) | divine-benevolence, 2026 | [Chapter 2](02_mdps_and_values.md) | The same ideas at reference depth |
