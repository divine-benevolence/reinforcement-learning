---
title: "Step 7 — Learning From Experience: Monte Carlo & TD"
description: "Pathway step 7. Model-free value estimation from raw experience. Monte Carlo averages actual returns; temporal-difference learning updates a guess towards the next guess (bootstrapping), driven by the TD error. The bias–variance trade-off between them, n-step returns and TD(λ) — the bridge to GAE."
---

[← Back to Contents](./README.md)

# Learning From Experience: Monte Carlo & TD

> **The one-sentence version:** Without a model, an agent can learn values from experience in two ways — wait until the episode ends and average the actual returns (Monte Carlo), or after every single step nudge its guess for the last state towards “reward + γ × its guess for the next state” (temporal-difference learning) — and the trade-off between them, unbiased-but-noisy versus biased-but-steady, runs through all of modern RL.

{% include stepkit.html %}

Step 5 computed values by sweeping a <span class="term" data-t="model">model</span>. Step 6 showed that without one, the agent has to try things. Now we combine the two lessons: estimate <span class="term" data-t="state-value">V</span> in a full MDP using nothing but <span class="term" data-t="episode">episodes</span> of experience.

## Learning without a model

Methods that learn values or policies directly from experience, never building or using p(*s*′, *r* ∣ *s*, *a*), are <dfn id="c-model-free">model-free</dfn>. Everything from here to Step 15 is model-free. (Step 16 brings models back.) Model-free methods only need the environment to *run* — which a simulator, a game, a robot or a language-model grader can always do — not to be written down.

## Monte Carlo: wait for the outcome

The definition of V<sup>π</sup>(*s*) is an expected return. The most direct estimate of an expectation is an average of samples. So: run the policy, and every time you visit state *s*, record the return that actually followed; V(*s*) is the average of those returns. That is <dfn id="c-monte-carlo">Monte Carlo</dfn> (MC) estimation, named after the casino because it relies on random sampling. In incremental form, after each episode, for each visited state:

<div class="eq" markdown="1">
<span class="eq-k">The Monte Carlo update</span>
V(*Sₜ*) ← V(*Sₜ*) + α [ *Gₜ* − V(*Sₜ*) ]
<span class="eq-w">Move the estimate a step α towards the return that actually followed.</span>
</div>

where α is a step size (a learning rate). MC is simple and **unbiased** — *Gₜ* really is a sample of the quantity we want. But it has two drawbacks: it must wait until the episode ends before learning anything, and *Gₜ* sums many random rewards, so it is **noisy** (high variance).

## Temporal difference: correct a guess with a guess

Here is the idea Sutton called “the one idea central and novel to reinforcement learning”. The Bellman equation (Step 5) says V(*s*) should equal the expected *R*ₜ₊₁ + γV(*S*ₜ₊₁). So after a single step, use the reward you just got plus your *current estimate* of the next state as a target:

<div class="eq" markdown="1">
<span class="eq-k">The TD(0) update</span>
V(*Sₜ*) ← V(*Sₜ*) + α [ *R*ₜ₊₁ + γ V(*S*ₜ₊₁) − V(*Sₜ*) ]
<span class="eq-w">Move the estimate towards one real reward plus the estimate for the next state.</span>
</div>

That is <dfn id="c-td-learning">temporal-difference learning</dfn> — TD(0) in its simplest form. It learns after every step, needs no model, and works in tasks that never end.

The bracketed quantity has its own name. The <dfn id="c-td-error">TD error</dfn>,

<div class="eq" markdown="1">
<span class="eq-k">The TD error</span>
δₜ = *R*ₜ₊₁ + γV(*S*ₜ₊₁) − V(*Sₜ*)
</div>

measures surprise: how much better (δ > 0) or worse (δ < 0) things turned out than the agent expected one step ago. Neuroscientists found that dopamine neurons in the brain fire in a pattern that closely matches δ — a striking link between this algorithm and animal learning. The live gridworld on the home page explains every move in terms of exactly this number.

Updating an estimate from another estimate is called <dfn id="c-bootstrapping">bootstrapping</dfn> (pulling yourself up by your own bootstraps). It is what makes TD fast — information flows backwards one step at a time, during the episode — and also what makes it biased: if V(*S*ₜ₊₁) is wrong, the target is wrong.

<figure class="plate"><div class="fig" data-fig="mctd"><noscript>A drive home: predicted total travel time at each point. Monte Carlo moves every prediction towards the final 43 minutes; TD moves each towards the next prediction.</noscript></div><figcaption><b>Driving home</b> (Sutton &amp; Barto, Example 6.1). Toggle between the two methods and see which way each prediction is pulled.</figcaption></figure>

## Unbiased and noisy, or steady and biased

The two targets embody a trade-off you know from statistics. The <dfn id="c-bias-variance">bias–variance trade-off</dfn> in RL targets:

| | Monte Carlo target *G*ₜ | TD target *R*ₜ₊₁ + γV(*S*ₜ₊₁) |
|---|---|---|
| bias | none — a true sample of the return | biased while V is wrong |
| variance | high — sums every future random reward | low — one random reward and one estimate |
| when it learns | at the end of the episode | after every step |
| needs episodes to end? | yes | no |

In practice TD usually learns faster. On the classic five-state random walk, TD(0) ends up with lower error than Monte Carlo at every step size tried here:

```python
import numpy as np

TRUE = np.arange(1, 6) / 6            # true values of states A..E: 1/6 .. 5/6

def experiment(method, alpha, episodes=100, runs=100, seed=0):
    rng = np.random.default_rng(seed)
    err = np.zeros(episodes)
    for _ in range(runs):
        V = np.full(5, 0.5)
        for ep in range(episodes):
            s, visited = 2, []                      # start in the middle state, C
            while True:
                s2 = s + (1 if rng.random() < 0.5 else -1)
                r = 1.0 if s2 == 5 else 0.0         # stepping off the right end pays 1
                done = s2 in (-1, 5)
                if method == "TD":
                    V[s] += alpha * (r + (0 if done else V[s2]) - V[s])
                else:
                    visited.append(s)
                if done:
                    break
                s = s2
            if method == "MC":
                for st in visited:                 # undiscounted: the return is the final reward
                    V[st] += alpha * (r - V[st])
            err[ep] += np.sqrt(((V - TRUE) ** 2).mean()) / runs
    return err

for method, alpha in [("MC", 0.02), ("MC", 0.04), ("TD", 0.05), ("TD", 0.1)]:
    e = experiment(method, alpha)
    print(f"{method} alpha={alpha:<4}  RMS error after 10 episodes {e[9]:.3f}, after 100 episodes {e[-1]:.3f}")
```

```text
MC alpha=0.02  RMS error after 10 episodes 0.196, after 100 episodes 0.077
MC alpha=0.04  RMS error after 10 episodes 0.182, after 100 episodes 0.101
TD alpha=0.05  RMS error after 10 episodes 0.175, after 100 episodes 0.038
TD alpha=0.1   RMS error after 10 episodes 0.131, after 100 episodes 0.059
```

<div class="lab" data-lab="tdwalk" id="lab-tdwalk"></div>

## The space in between

MC and TD(0) are two ends of a spectrum. Why trust exactly one real reward before bootstrapping? The <dfn id="c-n-step">n-step return</dfn> uses *n* real rewards, then the estimate:

<div class="eq" markdown="1">
<span class="eq-k">The n-step return</span>
*G*ₜ⁽ⁿ⁾ = *R*ₜ₊₁ + γ*R*ₜ₊₂ + … + γⁿ⁻¹*R*ₜ₊ₙ + γⁿ V(*S*ₜ₊ₙ)
</div>

*n* = 1 is TD(0); *n* = ∞ (to the end of the episode) is Monte Carlo. Intermediate *n* often beats both. DQN’s successor Rainbow uses 3-step returns; A2C commonly uses 5 steps.

Rather than pick one *n*, average them all with geometrically decaying weights: (1 − λ) on the 1-step return, (1 − λ)λ on the 2-step, (1 − λ)λ² on the 3-step, and so on. That average is the **λ-return**, and learning towards it is <dfn id="c-td-lambda">TD(λ)</dfn>. λ = 0 recovers TD(0); λ = 1 recovers Monte Carlo. One knob slides smoothly between bias and variance. Remember it: Step 12’s generalised advantage estimation (GAE) — used by PPO and in RLHF — is exactly this idea applied to advantages.

<div class="callout ml"><span class="ct">ML brain</span>The TD target is a label your model makes for itself: regress V(s) towards r + γV(s′), where V(s′) comes from the same network. It is self-distillation with one real reward mixed in per step — so the targets move as you train (Step 9 shows why that is dangerous). MC is plain regression onto observed returns: stable, but the labels are very noisy. The λ knob is an ensemble of target horizons.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>You guess the walk home takes 30 minutes. Halfway, you see a traffic jam and think “now it’s 40”. You could wait until you get home to learn how wrong your first guess was — or you could fix your first guess right now, using your new guess. Fixing it right now, guess by guess, is TD learning.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>Model-free</b> methods learn from experience without knowing the transition probabilities.</li>
<li><b>Monte Carlo</b>: move V(s) towards the actual return — unbiased, noisy, waits for the episode to end.</li>
<li><b>TD learning</b>: move V(s) towards r + γV(s′) after every step; the difference is the <b>TD error</b> δ.</li>
<li>Using an estimate in the target is <b>bootstrapping</b>: fast and low-variance, but biased while estimates are wrong — the <b>bias–variance</b> trade-off.</li>
<li><b>n-step returns</b> and <b>TD(λ)</b> interpolate between TD(0) and Monte Carlo.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“It’s <b data-t="model-free">model-free</b>, so it’s <b data-t="monte-carlo">Monte Carlo</b> or <b data-t="td-learning">TD</b>. MC is unbiased but the variance kills you on long episodes; TD <b data-t="bootstrapping">bootstraps</b>, so you trade variance for bias — classic <b data-t="bias-variance">bias–variance</b>. Try an <b data-t="n-step">n-step return</b>, or <b data-t="td-lambda">TD(λ)</b> with λ around 0.9, and plot the <b data-t="td-error">TD error</b> — it should shrink as the values settle.”</p><span class="oh-who">— a lab’s RL old-timer, on a student’s noisy value estimates</span></div>

## Key Takeaways

- Model-free learning needs only to run the environment, not to know its probabilities.
- Monte Carlo: V(s) ← V(s) + α[Gₜ − V(s)] — unbiased, high variance, learns only at episode end.
- TD(0): V(s) ← V(s) + α[r + γV(s′) − V(s)] — learns every step, low variance, biased by its own estimates (bootstrapping).
- The TD error δ = r + γV(s′) − V(s) is the agent's surprise; it drives most of deep RL.
- n-step returns and TD(λ) blend the two; λ slides from TD (0) to MC (1) and reappears as GAE in PPO and RLHF.

## Check Yourself

<details class="check"><summary>V(s) = 0.5, the agent receives r = 0 and lands in s′ with V(s′) = 0.8, γ = 0.9. What is the TD error, and what is V(s) after an update with α = 0.1?</summary><p>δ = 0 + 0.9·0.8 − 0.5 = 0.22. New V(s) = 0.5 + 0.1·0.22 = 0.522.</p></details>
<details class="check"><summary>Why can Monte Carlo not be used directly on a task that never ends?</summary><p>Its target is the full return, which is only known when the episode terminates. TD only needs the next reward and state.</p></details>
<details class="check"><summary>Where does TD learning's bias come from?</summary><p>From bootstrapping: the target uses V(s′), the agent's own estimate, which is wrong early in learning.</p></details>
<details class="check"><summary>What are TD(λ) with λ = 0 and with λ = 1?</summary><p>λ = 0 is one-step TD(0); λ = 1 is Monte Carlo.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>We can now estimate values from experience — but only to evaluate a fixed policy. Step 8 applies TD to action values and closes the loop between learning and acting: SARSA and Q-learning, the first algorithms on the pathway that learn to act well from scratch.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 5–7 and 12: Monte Carlo, TD(0), Examples 6.1 and 6.2, n-step, TD(λ) |
| Learning to predict by the methods of temporal differences | Sutton, 1988 | [doi:10.1007/BF00115009](https://doi.org/10.1007/BF00115009) | The original TD paper |
| A neural substrate of prediction and reward | Schultz, Dayan & Montague, 1997 | [doi:10.1126/science.275.5306.1593](https://doi.org/10.1126/science.275.5306.1593) | Dopamine as a TD error |
| Monte Carlo and TD (this guide, Chapter 5) | divine-benevolence, 2026 | [Chapter 5](05_mc_and_td.md) | The same ideas at reference depth |
