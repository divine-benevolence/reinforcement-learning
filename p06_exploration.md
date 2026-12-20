---
title: "Step 6 — Exploration: Bandits"
description: "Pathway step 6. Without a model, the agent must try actions to learn about them. The multi-armed bandit isolates the explore–exploit dilemma: ε-greedy, upper confidence bounds and Thompson sampling, measured by regret; contextual bandits (recommendations, and a hint of how LLM training looks); and intrinsic rewards for curiosity."
---

[← Back to Contents](./README.md)

# Exploration: Bandits

> **The one-sentence version:** An agent that always picks what currently looks best can lock on to a mediocre choice forever, so it must sometimes try other actions to learn about them — and the multi-armed bandit is the simplest problem where this explore-or-exploit dilemma, and the classic ways to balance it, can be seen clearly.

{% include stepkit.html %}

Dynamic programming (Step 5) needed a <span class="term" data-t="model">model</span>. Take the model away and the agent has only one way to learn what an action is worth: take it and see. That raises a question DP never had to face.

## The one-state problem

Strip RL down to almost nothing. There is one state, and the episode lasts a single step: choose an action, get a random reward, done. Then repeat, many times. Each action is like the lever (“arm”) of a slot machine with its own unknown average payout. This is the <dfn id="c-bandit">multi-armed bandit</dfn> problem. There are no states to plan over and no delayed rewards — just the question of which arm to pull.

## Explore or exploit

After a few pulls the agent has an estimate of each arm’s average. The arm with the highest estimate is the <span class="term" data-t="greedy">greedy</span> choice. Pulling it is **exploiting** what you know. Pulling any other arm is **exploring**: probably worse right now, but it improves your estimates — and an arm that looked bad after two unlucky pulls might be the best one.

You cannot do both on the same pull. That tension is the <dfn id="c-exploration">exploration–exploitation</dfn> trade-off, and every RL agent faces it, at every step, in every state. Pure exploitation gets stuck; pure exploration never cashes in.

<figure class="plate"><div class="fig" data-fig="bandit"><noscript>Ten bell curves, one per arm, each centred on that arm's true average payout; one is highest.</noscript></div><figcaption><b>A ten-armed testbed</b> (Sutton &amp; Barto). Each arm pays a noisy reward around its own true average. The agent sees only the payouts of arms it pulls.</figcaption></figure>

## Three classic answers

**ε-greedy.** Exploit almost always, but with a small probability ε (say 0.1) pick an action uniformly at random. <dfn id="c-epsilon-greedy">ε-greedy</dfn> is crude — it explores obviously bad arms as often as promising ones, and it never stops — but it is one line of code, and it is what DQN uses on Atari, with ε decayed from 1.0 to 0.1 over training.

**Optimism under uncertainty.** Explore where you are *unsure*, not at random. An arm pulled only twice has a very uncertain estimate; an arm pulled a thousand times does not. The <dfn id="c-ucb">upper confidence bound</dfn> (**UCB**) rule picks the arm with the highest estimate *plus* a bonus that shrinks as the arm is tried:

<div class="eq" markdown="1">
<span class="eq-k">Upper confidence bound (UCB)</span>
*a* = argmaxₐ [ Q(*a*) + *c* √( ln *t* / N(*a*) ) ]
<span class="eq-w">The arm’s average so far, plus a bonus that shrinks as the arm gets tried more often.</span>
</div>

where N(*a*) is how often *a* has been pulled and *t* is the total number of pulls. Arms are tried until their optimistic upper bound falls below the best arm’s estimate. This idea — add a bonus for uncertainty — shows up again in curiosity-driven exploration below.

**Probability matching.** Keep a full belief (a probability distribution) over each arm’s average. Each round, draw one plausible value for every arm from its belief and pull the arm whose draw is highest. Arms you are unsure about sometimes produce high draws, so they get explored; arms you are confident are bad rarely do. This is <dfn id="c-thompson-sampling">Thompson sampling</dfn> (1933, the oldest of the three) — it picks each arm with the probability that it is the best. It is simple and often the strongest in practice.

```python
import numpy as np

def run(method, steps=1000, runs=300, k=10, seed=0):
    rng = np.random.default_rng(seed)
    best_frac = np.zeros(steps)
    for _ in range(runs):
        q_true = rng.normal(size=k)                     # each arm's true average
        best = q_true.argmax()
        N, Q, S = np.zeros(k), np.zeros(k), np.zeros(k)
        for t in range(steps):
            if method == "greedy":
                a = Q.argmax()
            elif method == "eps-greedy":
                a = rng.integers(k) if rng.random() < 0.1 else Q.argmax()
            elif method == "ucb":
                a = t if t < k else (Q + 2 * np.sqrt(np.log(t + 1) / N)).argmax()
            else:                                       # thompson: Gaussian posterior with unit noise, N(0,1) prior
                a = (S / (N + 1) + rng.normal(size=k) / np.sqrt(N + 1)).argmax()
            r = q_true[a] + rng.normal()
            N[a] += 1; S[a] += r; Q[a] += (r - Q[a]) / N[a]
            best_frac[t] += (a == best) / runs
    return best_frac

for m in ["greedy", "eps-greedy", "ucb", "thompson"]:
    f = run(m)
    print(f"{m:11s} picks the best arm {f[-100:].mean():.0%} of the time over pulls 900-1000")
```

```text
greedy      picks the best arm 34% of the time over pulls 900-1000
eps-greedy  picks the best arm 80% of the time over pulls 900-1000
ucb         picks the best arm 85% of the time over pulls 900-1000
thompson    picks the best arm 92% of the time over pulls 900-1000
```

The greedy agent picks the best arm only about a third of the time: in most runs it locks onto whichever arm looked good first and never finds out it was wrong. The other three keep learning, and the cleverer the exploration, the higher the score.

<div class="lab" data-lab="bandit" id="lab-bandit"></div>

## Keeping score: regret

How do you compare exploration strategies? By what they cost. <dfn id="c-regret">Regret</dfn> is the total reward you lost by not always pulling the best arm: after *T* pulls, *T* × (best arm’s average) minus what you actually expected to earn. Every learner has some regret — it has to try arms to find the best one. The question is how fast regret grows. With a fixed ε, ε-greedy wastes a constant fraction of every pull, so its regret grows linearly with *T*. UCB and Thompson sampling grow only logarithmically, which theory shows is the best possible.

## When the situation matters

In the plain bandit the best arm is the same every time. In a <dfn id="c-contextual-bandit">contextual bandit</dfn> each round first reveals a <span class="term" data-t="state">state</span> — the “context” — and the best arm depends on it. A news site picking which article to show *this* reader; an ad system picking an ad for *this* query. There is still one action and one reward per round, and no effect on future contexts, but now the agent needs a policy, not just a favourite arm.

Hold on to this. A language model answering a prompt, scored once at the end, can be viewed as a contextual bandit: the prompt is the context, the whole answer is the “arm”, and the score is the reward. Step 17 makes that view precise.

## Curiosity as a reward

In big environments with <span class="term" data-t="sparse-reward">sparse rewards</span>, random exploration is hopeless: in the Atari game *Montezuma’s Revenge* a random agent essentially never earns a point. One fix is to give the agent a reward of its own invention for visiting new or surprising states — an <dfn id="c-intrinsic-reward">intrinsic reward</dfn>, sometimes called curiosity. Count-based bonuses (rarely-visited states pay more, the UCB idea again), prediction-error bonuses (states the agent cannot yet predict pay more) and Random Network Distillation are the well-known versions; they cracked Montezuma’s Revenge. The external, task reward is then called extrinsic.

<div class="callout ml"><span class="ct">ML brain</span>You have met this trade-off in hyperparameter search: pure exploitation is “keep tuning around the best config so far”, pure exploration is random search, and Bayesian optimisation is UCB/Thompson sampling over configurations. A/B testing with adaptive traffic allocation is a bandit. And temperature sampling in an LLM is a soft form of ε-greedy: higher temperature, more exploration.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>You know one ice-cream flavour you like. Every time, do you order it again, or try a new one? If you never try new ones, you might never find your real favourite. If you always try new ones, you will often get something you don’t like. Clever people mostly order the favourite — but try a new flavour now and then, especially ones they know nothing about.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>A <b>bandit</b>: one state, many actions with unknown average rewards, one step per episode.</li>
<li>Every agent must balance <b>exploration</b> (learn more) against exploitation (use what you know).</li>
<li><b>ε-greedy</b> explores at random; <b>UCB</b> adds a bonus for uncertainty; <b>Thompson sampling</b> samples from its beliefs.</li>
<li><b>Regret</b> — reward lost versus always choosing the best — measures exploration; good methods keep it logarithmic.</li>
<li>A <b>contextual bandit</b> adds a state per round; an LLM answering a prompt can be seen as one.</li>
<li><b>Intrinsic rewards</b> pay the agent for novelty, to explore when task rewards are sparse.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Your recommender is a <b data-t="contextual-bandit">contextual bandit</b>, and <b data-t="epsilon-greedy">ε-greedy</b> with a fixed ε gives linear <b data-t="regret">regret</b>. Use <b data-t="thompson-sampling">Thompson sampling</b> or <b data-t="ucb">UCB</b> so <b data-t="exploration">exploration</b> goes where you’re actually uncertain. And no, you don’t need an <b data-t="intrinsic-reward">intrinsic reward</b> — this isn’t Montezuma, it’s a <b data-t="bandit">bandit</b>.”</p><span class="oh-who">— an applied scientist, reviewing a recommendation design doc</span></div>

## Key Takeaways

- Without a model, the only way to learn an action's worth is to try it — which creates the explore–exploit dilemma.
- The multi-armed bandit isolates that dilemma: one state, unknown arm averages, immediate rewards.
- ε-greedy explores at random (simple, used by DQN); UCB explores where uncertainty is highest; Thompson sampling picks arms with the probability they are best.
- Regret measures the price of learning; UCB and Thompson achieve the optimal logarithmic growth, fixed-ε greedy does not.
- Contextual bandits add a state per round — recommendations, ads, and (as a first approximation) an LLM answering a prompt.
- Intrinsic (curiosity) rewards help agents explore when the task reward is sparse.

## Check Yourself

<details class="check"><summary>Why does a purely greedy agent often get stuck on a bad arm?</summary><p>Its estimate of the best arm may be low just because of a few unlucky pulls. Having concluded another arm is better, it never pulls the true best arm again, so its wrong estimate is never corrected.</p></details>
<details class="check"><summary>In UCB, what happens to the bonus of an arm that is pulled many times?</summary><p>It shrinks like 1/√N(a), so the arm is judged more and more on its estimate alone. Rarely-pulled arms keep large bonuses and get tried.</p></details>
<details class="check"><summary>What makes a contextual bandit different from a full RL problem?</summary><p>Actions do not affect future contexts (states), and the reward is immediate. In full RL, actions change the next state, so credit must be assigned over time.</p></details>
<details class="check"><summary>Why is a fixed ε a poor long-run strategy?</summary><p>It keeps exploring at the same rate forever, wasting a fixed fraction of pulls on arms it already knows are bad, so regret grows linearly. Decaying ε, or using UCB/Thompson, fixes that.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>Bandits have one state. Real problems have many, and rewards that arrive late. Step 7 shows how an agent can estimate values in a full MDP from nothing but its own experience — by waiting for the outcome (Monte Carlo), or by updating a guess from the next guess (temporal-difference learning).</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 2: bandits, ε-greedy, UCB, the ten-armed testbed |
| Finite-time analysis of the multiarmed bandit problem | Auer, Cesa-Bianchi & Fischer, 2002 | [doi:10.1023/A:1013689704352](https://doi.org/10.1023/A:1013689704352) | UCB1 and logarithmic regret |
| A Tutorial on Thompson Sampling | Russo et al., 2018 | [arXiv:1707.02038](https://arxiv.org/abs/1707.02038) | Thompson sampling |
| A contextual-bandit approach to personalized news article recommendation | Li et al., 2010 | [arXiv:1003.0146](https://arxiv.org/abs/1003.0146) | Contextual bandits in practice (LinUCB) |
| Exploration by Random Network Distillation | Burda et al., 2018 | [arXiv:1810.12894](https://arxiv.org/abs/1810.12894) | Intrinsic rewards; Montezuma’s Revenge |
| Bandits and exploration (this guide, Chapter 4) | divine-benevolence, 2026 | [Chapter 4](04_bandits_and_exploration.md) | The same ideas at reference depth |
