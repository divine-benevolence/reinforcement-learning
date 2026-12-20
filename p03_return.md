---
title: "Step 3 — Return & Discount: What the Agent Wants"
description: "Pathway step 3. The agent maximises the return — the (discounted) sum of future rewards — not the next reward. The discount factor γ and the effective horizon, the reward hypothesis, why credit assignment is the central difficulty, sparse rewards and reward shaping, and how to read a learning curve."
---

[← Back to Contents](./README.md)

# Return & Discount: What the Agent Wants

> **The one-sentence version:** The agent’s goal is the return — the sum of all future rewards, each shrunk by a factor γ per step of delay — and the hardest part of RL is working out which of many earlier actions deserves the credit for a reward that arrives late.

{% include stepkit.html %}

Step 1 said the <span class="term" data-t="agent">agent</span> wants the most reward "over time"; Step 2 gave us <span class="term" data-t="episode">episodes</span> and <span class="term" data-t="trajectory">trajectories</span>. Now we can write the goal down exactly.

## The return

From time step *t* onward, an agent will collect rewards *R*ₜ₊₁, *R*ₜ₊₂, *R*ₜ₊₃, … The <dfn id="c-return">return</dfn>, written *G*ₜ, is their total:

<div class="eq" markdown="1">
<span class="eq-k">The return</span>
*G*ₜ = *R*ₜ₊₁ + *R*ₜ₊₂ + *R*ₜ₊₃ + … + *R*<sub>T</sub>
<span class="eq-w">Everything the agent will collect, from the next step until the episode ends.</span>
</div>

This is the quantity the agent tries to make large — not *R*ₜ₊₁ alone. A move with a poor immediate reward can still be the best move if the rewards that follow it are large.

## Discounting

In practice almost everyone uses a slightly different total, the **discounted** return:

<div class="eq" markdown="1">
<span class="eq-k">The discounted return</span>
*G*ₜ = *R*ₜ₊₁ + γ*R*ₜ₊₂ + γ²*R*ₜ₊₃ + … = Σₖ γᵏ *R*ₜ₊ₖ₊₁
<span class="eq-w">The same total, except that each reward counts a little less the later it arrives.</span>
</div>

The <dfn id="c-discount">discount factor</dfn> γ (gamma) is a number between 0 and 1. A reward that arrives *k* steps in the future counts γᵏ of its face value. With γ = 0.9, a reward 10 steps away counts 0.9¹⁰ ≈ 0.35.

Why discount? Three reasons, in increasing order of how much they matter in practice:

1. **Sooner is better.** Reaching the goal in 10 moves should beat reaching it in 50. With γ < 1 it automatically does.
2. **Infinite tasks need finite sums.** A thermostat runs forever; without γ < 1 its return could be infinite. With rewards bounded by *R*max, the discounted return is at most *R*max / (1 − γ).
3. **It makes learning easier.** Distant rewards are the noisiest and hardest to attribute; discounting turns their influence down.

The return also obeys a one-line recursion that the whole next leg of the pathway is built on: **today’s return is today’s reward plus γ times tomorrow’s return**, *G*ₜ = *R*ₜ₊₁ + γ*G*ₜ₊₁. That makes computing every return in an episode a single backward pass:

```python
import numpy as np

def returns_to_go(rewards, gamma):
    """G_t for every t, by the recursion G_t = r_{t+1} + gamma * G_{t+1}, run backwards."""
    G, out = 0.0, np.zeros(len(rewards))
    for t in reversed(range(len(rewards))):
        G = rewards[t] + gamma * G
        out[t] = G
    return out

rewards = [0, 0, 0, 1]                    # nothing, nothing, nothing, then the goal
for gamma in (1.0, 0.9, 0.5):
    print(f"gamma={gamma}:", returns_to_go(rewards, gamma).round(3))
```

```text
gamma=1.0: [1. 1. 1. 1.]
gamma=0.9: [0.729 0.81  0.9   1.   ]
gamma=0.5: [0.125 0.25  0.5   1.   ]
```

With γ = 1 every state on the way looks equally good. With γ < 1, states closer to the goal look better — exactly the signal an agent needs to find its way.

## How far ahead does the agent look?

The <dfn id="c-horizon">horizon</dfn> is how far into the future the agent’s objective reaches. An episode with at most *T* steps has a finite horizon of *T*. Discounting adds a soft one: weights γᵏ shrink geometrically, so rewards beyond roughly **1 / (1 − γ)** steps barely count. That number is the *effective horizon*: about 10 steps for γ = 0.9, 100 for γ = 0.99, 1,000 for γ = 0.999.

<figure class="plate"><div class="fig" data-fig="discount"><noscript>Bars of γ to the power k for three discount factors; the bars shrink fast for 0.5 and slowly for 0.99.</noscript></div><figcaption><b>What a future reward is worth now.</b> Each bar is γᵏ. The dashed line marks the effective horizon 1/(1 − γ).</figcaption></figure>

Choosing γ is a real design decision. Too small and the agent is short-sighted: a robot will not take a step that pays off in two seconds. Too close to 1 and learning becomes slow and noisy. Common values: 0.99 for Atari and robot control, γ = 1 for language-model training, where an answer is short and only its final quality matters.

<div class="lab" data-lab="discount" id="lab-discount"></div>

## Is reward enough?

RL bets everything on one scalar. The <dfn id="c-reward-hypothesis">reward hypothesis</dfn> states the bet: *all of what we mean by goals and purposes can be thought of as maximising the expected value of the cumulative sum of a received scalar signal* (Sutton &amp; Barto). In other words, whatever you want the agent to do, you can express it as a reward. It is a working assumption, not a theorem — and later steps show how easily a badly chosen reward produces behaviour nobody wanted.

## The central difficulty: who gets the credit?

A chess game is 40 moves long and pays one reward at the end: win or lose. Which of the 40 moves won it? The opening, the blunder by the opponent you exploited on move 23, the quiet rook move on move 31? <dfn id="c-credit-assignment">Credit assignment</dfn> is the problem of working out which earlier actions were responsible for later rewards. It is *the* central difficulty of RL, and every algorithm on this pathway is, one way or another, a credit-assignment scheme.

It is hardest with a <dfn id="c-sparse-reward">sparse reward</dfn>: one that is zero almost everywhere — a single +1 for winning, for solving the maze, for a correct final answer. Random behaviour may never see a non-zero reward at all, so there is nothing to learn from. A language model graded only on whether its final answer is correct faces exactly this.

The tempting fix is <dfn id="c-reward-shaping">reward shaping</dfn>: add extra, denser rewards that point in the right direction — +0.1 for moving closer to the goal, a bonus for each checkpoint. Shaping can speed learning enormously. It is also dangerous: the agent maximises *the reward you wrote*, not the goal you meant. A famous boat-racing agent learned to circle forever collecting bonus targets instead of finishing the race. (There is a safe form — *potential-based* shaping, which provably does not change which policy is best; Chapter 1 explains it.)

## Watching an agent learn

How do you tell whether learning is working? Plot the return of each episode against training time. That plot is a <dfn id="c-learning-curve">learning curve</dfn>, and you will see hundreds of them. Three things to know when reading one:

- **It is noisy.** Episode returns vary a lot; curves are usually smoothed and averaged over several runs.
- **The x-axis matters.** Episodes, environment steps, gradient updates and wall-clock time give different pictures. Papers usually use environment steps.
- **Higher is not the whole story.** A curve that rises fast and then collapses is a common RL failure; Step 21 shows how to compare curves honestly.

<div class="callout ml"><span class="ct">ML brain</span>γ is a bias–variance knob in disguise. Discounting heavily makes the target depend on fewer future rewards (lower variance) but optimises a different, more short-sighted objective (bias). The returns-to-go computation above is a reverse cumulative sum with decay — the same backward scan you would write for an exponentially-weighted loss over a sequence. And sparse rewards are RL’s version of a dataset where almost every label is “no signal”.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>Would you like one sweet now, or one sweet next week? Most people say now — a sweet far away counts for less. That’s discounting. And if you win a football match, which kick won it? The goal at the end, or the pass ten minutes earlier that started it? Working that out is credit assignment, and it is hard for robots too.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>The agent maximises the <b>return</b> Gₜ: the sum of future rewards.</li>
<li>The <b>discount</b> γ shrinks a reward k steps away by γᵏ; the recursion Gₜ = Rₜ₊₁ + γGₜ₊₁ computes all returns in one backward pass.</li>
<li>The effective <b>horizon</b> is about 1/(1 − γ) steps.</li>
<li>The <b>reward hypothesis</b>: any goal can be written as maximising cumulative reward.</li>
<li><b>Credit assignment</b> — which action earned a late reward — is the central difficulty, worst with <b>sparse rewards</b>; <b>reward shaping</b> helps but can be gamed.</li>
<li>A <b>learning curve</b> plots return against training time; it is noisy and easy to misread.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“The <b data-t="reward">reward</b> is <b data-t="sparse-reward">sparse</b> — one +1 per solved maze — so <b data-t="credit-assignment">credit assignment</b> over a 300-step <b data-t="horizon">horizon</b> is hopeless at <b data-t="discount">γ</b> = 0.9. Either push γ to 0.99 or add <b data-t="reward-shaping">shaping</b>, and then check the <b data-t="learning-curve">learning curve</b> is going up for the right reason: the <b data-t="return">return</b> you measure should be the unshaped one.”</p><span class="oh-who">— a postdoc, reviewing a student’s experiment plan</span></div>

## Key Takeaways

- The goal is the return: the sum of future rewards, usually discounted by γ per step.
- Gₜ = Rₜ₊₁ + γGₜ₊₁: compute all returns of an episode in one backward pass.
- γ sets an effective horizon of about 1/(1 − γ) steps; 0.99 is typical for control, 1 for LLM answers.
- Credit assignment — which earlier action caused a later reward — is the core difficulty, hardest with sparse rewards.
- Reward shaping adds denser rewards to speed learning, but the agent optimises what you wrote, not what you meant. Report the true task reward.
- Learning curves are noisy; always know the x-axis and average over runs.

## Check Yourself

<details class="check"><summary>Rewards are 0, 0, 0, 1 and γ = 0.9. What is G₀?</summary><p>0 + 0.9·0 + 0.81·0 + 0.729·1 = 0.729.</p></details>
<details class="check"><summary>What is the effective horizon for γ = 0.99, and why?</summary><p>About 1/(1 − 0.99) = 100 steps: the weights γᵏ form a geometric series that sums to 1/(1 − γ), and rewards much beyond that many steps contribute little.</p></details>
<details class="check"><summary>Why is a sparse reward a problem for a randomly-initialised agent?</summary><p>Random behaviour may never reach the rewarding outcome, so every return is zero and there is nothing to learn from — no signal says which actions were better.</p></details>
<details class="check"><summary>Give an example of reward shaping going wrong.</summary><p>An agent rewarded for each target hit in a boat race learned to circle a cluster of respawning targets forever and never finish — the shaped reward was maximised, the real goal ignored.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>We know what the agent wants. Step 4 introduces how it decides — its policy — and the single most useful idea in RL: value functions, which predict the return you can expect from each state or action.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | §3.2–3.4: return, discounting, the reward hypothesis |
| Policy invariance under reward transformations | Ng, Harada & Russell, 1999 | [ICML 1999 (PDF)](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) | Potential-based reward shaping |
| Faulty reward functions in the wild | OpenAI (Clark & Amodei), 2016 | [openai.com/research](https://openai.com/index/faulty-reward-functions/) | The boat-racing (CoastRunners) example |
| MDPs and values (this guide, Chapter 2) | divine-benevolence, 2026 | [Chapter 2](02_mdps_and_values.md) | Return and discount at reference depth |
