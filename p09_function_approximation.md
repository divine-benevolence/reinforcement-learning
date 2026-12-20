---
title: "Step 9 — Function Approximation"
description: "Pathway step 9. When there are too many states for a table, fit a function instead: V(s; w) or Q(s, a; w). Generalisation, the semi-gradient (stop-gradient) TD update, why the target moves, and the deadly triad — function approximation plus bootstrapping plus off-policy data — that can make values diverge."
---

[← Back to Contents](./README.md)

# Function Approximation

> **The one-sentence version:** Replace the table with a function that has a fixed number of parameters — a linear model or a neural network — so that what is learned about one state carries over to similar states; but bootstrapped targets then move with every update, and combined with off-policy data the whole thing can blow up.

{% include stepkit.html %}

## Too many states for a table

A <span class="term" data-t="q-table">Q-table</span> needs one row per state. That works for a 4 × 12 cliff. It does not work for:

- an Atari screen: 210 × 160 pixels, 128 colours — more possible screens than atoms in the universe;
- a robot arm: seven joint angles and seven velocities, all real numbers — infinitely many states;
- a language model: every possible prompt plus partial answer.

Two things go wrong. The table cannot fit in memory. And even if it could, the agent would almost never see the same state twice, so each entry would be learned from almost no data.

The fix is the one you use every day. Instead of a table, use a parameterised function — <span class="term" data-t="state-value">V</span>(*s*; **w**) or Q(*s*, *a*; **w**) — with far fewer parameters **w** than there are states, and fit it to data. This is <dfn id="c-function-approximation">function approximation</dfn>. A linear model on hand-made features, tile coding, or a neural network all qualify.

<figure class="plate"><div class="fig" data-fig="fa"><noscript>Left: a bar chart of values, one bar per state; updating state 7 changes only that bar. Right: a smooth curve; updating at state 7 lifts the curve around state 7 too.</noscript></div><figcaption><b>Table versus function.</b> An update to one state changes only its own entry in a table; in a function it moves the shared parameters, so neighbouring states change too.</figcaption></figure>

The upside is *generalisation*: two screens that differ by one pixel get similar values without both being visited. The downside is the same fact read the other way: updating one state changes the values of others, including ones you did not intend to touch.

## The semi-gradient update

How do we train **w**? If we knew the true values, it would be ordinary regression: minimise (*v*<sub>true</sub>(*s*) − V(*s*; **w**))² by gradient descent. We don’t know them, so we use the same targets as before. With a Monte Carlo return *G* as the target, it really is regression — noisy labels, but labels.

With a TD target, something odd happens. The target *r* + γV(*s*′; **w**) depends on **w** itself. The update that works in practice treats the target as a fixed number and differentiates only the prediction:

**w** ← **w** + α · δ · ∇<sub>**w**</sub>V(*s*; **w**), where δ = *r* + γV(*s*′; **w**) − V(*s*; **w**) is the <span class="term" data-t="td-error">TD error</span>.

That is only *part* of the true gradient of (target − prediction)², because it ignores how the target changes with **w**. Hence the name: <dfn id="c-semi-gradient">semi-gradient</dfn> TD. In deep learning code it is one call — stop the gradient flowing into the target:

```python
# no-run: semi-gradient TD(0) in PyTorch (illustrative)
v_pred = value_net(s)                                    # V(s; w): gradients flow through this
with torch.no_grad():                                    # the target is treated as a constant
    target = r + gamma * value_net(s_next) * (1 - done)
loss = 0.5 * (target - v_pred).pow(2).mean()
loss.backward(); optimizer.step()
```

If you forget the `no_grad` (or `.detach()`), you get the “full” (residual) gradient instead. It sounds more correct, but it usually learns more slowly and, when transitions are random, settles on the wrong values (Sutton & Barto, §11.5): it pulls the next state’s value towards the current one as hard as the other way round.

## A target that moves

There is a cost to bootstrapping with a shared function. In supervised learning the labels sit still. Here, every gradient step changes **w**, which changes V(*s*′; **w**), which changes the target. You are chasing a <dfn id="c-moving-target">moving target</dfn>: the regression problem itself shifts underneath the optimiser, step by step. Worse, the states you see next depend on the current policy, so the *input* distribution moves too.

With a table, an update to *s* never changed the target at *s*′. With a network, it usually does — that is what generalisation means. Most of the stabilisation tricks in deep RL, starting with the target network in Step 10, exist to slow this target down.

## The deadly triad

Now put three ingredients together, each useful on its own:

1. **function approximation** (generalise across states);
2. **<span class="term" data-t="bootstrapping">bootstrapping</span>** (TD targets built from your own estimates);
3. **<span class="term" data-t="off-policy">off-policy</span> data** (learning about one policy from another’s experience, such as a replay of old data).

Any two are fine. All three together can make values grow without limit, even on tiny problems where a perfect answer is representable. Sutton and Barto named this the <dfn id="c-deadly-triad">deadly triad</dfn>.

<figure class="plate"><div class="fig" data-fig="triad"><noscript>Three overlapping circles labelled function approximation, bootstrapping and off-policy data; the centre is marked "deadly triad". Tabular Q-learning sits in the bootstrapping and off-policy overlap; Monte Carlo with a network sits outside bootstrapping; DQN sits in the centre.</noscript></div><figcaption><b>The deadly triad.</b> Click the labels: where well-known methods sit, and why only the centre is dangerous.</figcaption></figure>

You can watch it happen with one parameter. Two states share a weight *w*: V(A) = *w* and V(B) = 2*w*. From A the agent moves to B with reward 0; from B the episode ends with reward 0. The true values are both 0, so *w* should go to 0.

- **On-policy:** the agent updates at A and then at B, as it visits them. The update at B pulls *w* down hard, and *w* shrinks to 0.
- **Off-policy:** the behaviour data contain many A → B transitions but no updates at B (imagine the target policy goes to B, but the behaviour policy never takes B’s actions the target would take). Every update at A says “V(A) should be γ · V(B) = 2γ*w* > *w*” — so *w* grows, which raises V(B), which raises the next target…

```python
gamma, alpha = 0.99, 0.1
x_A, x_B = 1.0, 2.0                  # features: V(A) = w * 1, V(B) = w * 2 (one shared weight)

def semi_gradient_td(w, x, reward, x_next):
    v_next = 0.0 if x_next is None else w * x_next          # bootstrap from our own estimate
    delta = reward + gamma * v_next - w * x
    return w + alpha * delta * x                            # gradient of w*x is x; target held fixed

for name, visits in [("on-policy  (update A, then B)", ["A", "B"]),
                     ("off-policy (update A only)   ", ["A"])]:
    w = 1.0
    for round_ in range(50):
        for s in visits:
            w = semi_gradient_td(w, x_A, 0, x_B) if s == "A" else semi_gradient_td(w, x_B, 0, None)
    print(f"{name}: w after 50 rounds = {w:.3g}   (true answer: 0)")
```

```text
on-policy  (update A, then B): w after 50 rounds = 8.66e-10   (true answer: 0)
off-policy (update A only)   : w after 50 rounds = 107   (true answer: 0)
```

Nothing exotic is needed: one shared weight (function approximation), a TD target (bootstrapping), and an update distribution that doesn’t match the policy (off-policy). Remove any one — a separate weight per state, a Monte Carlo target, or on-policy updates — and *w* goes to 0.

DQN, next step, uses all three ingredients at once. The reason it works anyway is a pair of engineering tricks that weaken the triad without removing it.

<div class="callout ml"><span class="ct">ML brain</span>Semi-gradient TD is exactly a stop-gradient on the label, like the teacher branch in BYOL, the EMA target in self-distillation, or the momentum encoder in MoCo — all of which bootstrap a network from a (slowed-down) copy of itself, and all of which can collapse or diverge without that slowing. If you have trained a Mean Teacher or a DINO model, you already have intuition for why DQN freezes its target network.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>Imagine guessing how tall each child in a school is. A table means writing a separate guess for every child. Function approximation means using a rule like “older children are taller”: one rule covers everyone, even children you have never met. But if you keep changing the rule using your own guesses as the answers, you can talk yourself into believing everyone is three metres tall.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>Function approximation</b> fits V(s; w) or Q(s, a; w) with a model, so values generalise across similar states.</li>
<li>The <b>semi-gradient</b> update treats the TD target as a constant — a stop-gradient / <code>no_grad</code> on the target.</li>
<li>Because the target uses the same weights, it is a <b>moving target</b>: each update shifts the next label.</li>
<li>Function approximation + bootstrapping + off-policy data is the <b>deadly triad</b>: values can diverge. Any two are safe.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“The moment you swap the <b data-t="q-table">Q-table</b> for a network you have <b data-t="function-approximation">function approximation</b>. Train it with a <b data-t="semi-gradient">semi-gradient</b> TD loss — detach the target — and you’re chasing a <b data-t="moving-target">moving target</b>. Add a replay of old data, which is <b data-t="off-policy">off-policy</b>, and that’s the full <b data-t="deadly-triad">deadly triad</b>. Divergence isn’t a bug in your code; it’s the default.”</p><span class="oh-who">— a postdoc, explaining why their Q-values reached 10⁸</span></div>

## Key Takeaways

- Large or continuous state spaces need a function with shared parameters instead of a table; generalisation is the point and the danger.
- Semi-gradient TD differentiates only the prediction; in code, the target is computed under `no_grad`.
- Bootstrapping with a shared function makes the regression target move with every update.
- The deadly triad — function approximation, bootstrapping, off-policy data — can diverge even when a perfect solution exists. Any two are fine.

## Check Yourself

<details class="check"><summary>Why is Monte Carlo with a neural network “just regression”, while TD with a network is not?</summary><p>The Monte Carlo target G does not depend on the network’s weights; it is a (noisy) label. The TD target r + γV(s′; w) is computed by the network itself, so it changes as the network learns.</p></details>
<details class="check"><summary>In the two-state example, which single change would stop the divergence?</summary><p>Any one of: give A and B separate weights (no shared function approximation), use the Monte Carlo return 0 as the target (no bootstrapping), or also perform the update at B as the policy visits it (on-policy updates).</p></details>
<details class="check"><summary>What does “semi” refer to in semi-gradient?</summary><p>Only the gradient of the prediction is used; the dependence of the target on the weights is ignored.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>In 2013–2015 a team at DeepMind put a convolutional network inside Q-learning — all three triad ingredients — and made it learn dozens of Atari games from pixels. Step 10 shows the two tricks that made it work.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 9: function approximation and semi-gradient TD; Ch. 11.2–11.3: the w → 2w example and the deadly triad |
| An Analysis of Temporal-Difference Learning with Function Approximation | Tsitsiklis & Van Roy, 1997 | [doi:10.1109/9.580874](https://doi.org/10.1109/9.580874) | Convergence of on-policy linear TD; divergence off-policy |
| Residual Algorithms: Reinforcement Learning with Function Approximation | Baird, 1995 | [ICML 1995](https://doi.org/10.1016/B978-1-55860-377-6.50013-X) | Baird’s counterexample; full-gradient versus semi-gradient |
| Deep Reinforcement Learning and the Deadly Triad | van Hasselt et al., 2018 | [arXiv:1812.02648](https://arxiv.org/abs/1812.02648) | How often the triad causes divergence in deep RL in practice |
| DQN (this guide, Chapter 7) | divine-benevolence, 2026 | [Chapter 7](07_dqn.md) | The same ideas at reference depth |
