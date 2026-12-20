---
title: "Debugging RL and Reporting It Honestly"
description: "Why RL code fails silently and how to find the bug. Probe environments that localise a bug to the critic, the actor or the plumbing, tested against three injected bugs; the silent bugs that do not crash — terminal versus truncated, Gymnasium’s vector autoreset, stale log-probabilities, normalisation — with measured effects; reading the training dashboard; seeds and robust statistics, with a simulation of how often three seeds pick the right winner; debugging RL for language models, including how many groups carry no signal; and a debugging routine."
related:
  - { id: training, why: "Debugging ordinary training first: the habits carry over." }
  - { id: evals, why: "Evaluation methodology and statistics." }
  - { id: langmod-eval, why: "Evaluating language models trained with RL." }
---

[← Back to Contents](./README.md)

# Debugging RL and Reporting It Honestly

> **The one-sentence version:** RL bugs rarely crash — they make the agent learn a little worse — so debug from the bottom up with tiny probe environments whose right answers you know, check the handful of silent bugs that cause most failures (episode endings, resets, stale log-probabilities, normalisation), watch the diagnostics instead of the loss, and never believe a comparison until it holds over many seeds with robust statistics.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Your <b data-t="learning-curve">learning curve</b> went up, so something works — that proves very little. Run the probe environments first. Then check the <b data-t="env-wrapper">wrapper</b> stack: are you bootstrapping through time limits, and is the <b data-t="normalization">normalisation</b> frozen at evaluation? And three runs is not a result. With this much <b data-t="seed-variance">seed variance</b> I want ten, the <b data-t="iqm">IQM</b> and a bootstrap interval.”</p><span class="oh-who">— a senior engineer, reviewing a pull request</span></div>

## Why RL fails silently

In supervised learning, a bug usually shows up as a loss that will not fall or a validation accuracy far from what everyone else gets. RL removes most of those alarms.

- **There are no labels to check against.** The targets are produced by the agent itself — bootstrapped values, advantages, sampled answers — so a wrong target still produces a loss that falls.
- **The loss is not a measure of progress.** A policy-gradient loss is rebuilt from new data every batch, and a value loss can fall while the policy gets worse (Chapter 8).
- **The data depends on the policy.** A bug changes the behaviour, which changes the data, which hides the bug: an agent that cannot see part of its observation still learns *something* from the part it can see.
- **Bugs degrade rather than break.** A wrong discount or an unmasked terminal state costs maybe 30% of final performance, which looks like a hard environment or bad hyperparameters.

So debugging in RL has to be deliberate. The rest of this chapter is a toolkit for it: tests with known answers, a list of the usual suspects, a dashboard to read, and the statistics needed to believe a result.

## Start small: probe environments

The most effective technique is to test the agent on environments so simple that you know the exact right answer, each built to exercise one component (Andy Jones’s *probe environments*). Each episode lasts one or two steps:

| Probe | Observation | Actions | Reward | What a correct agent learns | What it tests |
|---|---|---|---|---|---|
| 1 | always 0 | one | +1, then the episode ends | V(0) = 1 | the critic can fit a constant, and stops at episode ends |
| 2 | −1 or +1 at random | one | equal to the observation | V(−1) = −1, V(+1) = +1 | the critic uses its input |
| 3 | 0, then 1 | one | 0, then +1 at the end of step 2 | V(0) = γ, V(1) = 1 | discounting and bootstrapping across steps |
| 4 | always 0 | two | +1 for action 1, −1 for action 0 | P(action 1) → 1 | the actor follows the advantage |
| 5 | −1 or +1 at random | two | +1 if the action matches the observation’s sign | the right action for each input | actor and critic working together |

Here are the probes run against a small linear actor-critic, once as written and three more times with a classic bug injected each time:

```python
import numpy as np

class Probe:
    """Andy Jones's five probe environments. reset() -> obs; step(action) -> (obs, reward, terminated)."""
    def __init__(self, k, rng): self.k, self.rng = k, rng
    def reset(self):
        self.t = 0
        self.o = float(self.rng.choice([-1, 1])) if self.k in (2, 5) else 0.0
        return self.o
    def step(self, a):
        k, o = self.k, self.o
        if k == 1: return 0.0, 1.0, True
        if k == 2: return 0.0, o, True
        if k == 3:
            if self.t == 0: self.t, self.o = 1, 1.0; return 1.0, 0.0, False
            return 0.0, 1.0, True
        if k == 4: return 0.0, (1.0 if a == 1 else -1.0), True
        if k == 5: return 0.0, (1.0 if (a == 1) == (o > 0) else -1.0), True

def train(k, bug=None, episodes=3000, gamma=0.9, seed=0):
    """One-step actor-critic with linear features [1, obs]; `bug` injects one classic mistake."""
    rng = np.random.default_rng(seed); env = Probe(k, rng)
    feats = lambda o: np.array([1.0, 0.0 if bug == "drop-obs" else o])    # bug: the observation never arrives
    w, theta = np.zeros(2), np.zeros((2, 2))
    for _ in range(episodes):
        o, done = env.reset(), False
        while not done:
            x = feats(o); z = theta @ x; p = np.exp(z - z.max()); p /= p.sum()
            a = rng.choice(2, p=p)
            o2, r, done = env.step(a)
            boot = 0.0 if (done and bug != "bootstrap-terminal") else gamma * w @ feats(o2)   # bug: ignore episode end
            adv = r + boot - w @ x
            w += 0.05 * adv * x
            sign = -1 if bug == "flip-sign" else 1                                          # bug: descend, not ascend
            theta += sign * 0.2 * adv * (np.eye(2)[a] - p)[:, None] * x[None, :]
            o = o2
    V = lambda o: w @ feats(o)
    P1 = lambda o: 1 / (1 + np.exp(-(theta[1] - theta[0]) @ feats(o)))
    return V, P1

def check(k, V, P1, gamma=0.9):
    if k == 1: return f"V(0) = {V(0):.2f} (want 1)", abs(V(0) - 1) < 0.05
    if k == 2: return f"V(-1), V(+1) = {V(-1):.2f}, {V(1):.2f} (want -1, 1)", abs(V(-1) + 1) < 0.05 and abs(V(1) - 1) < 0.05
    if k == 3: return f"V(0), V(1) = {V(0):.2f}, {V(1):.2f} (want 0.90, 1)", abs(V(0) - gamma) < 0.05 and abs(V(1) - 1) < 0.05
    if k == 4: return f"P(better action) = {P1(0):.2f}", P1(0) > 0.9
    if k == 5: return f"P(right action | -1), P(right action | +1) = {1 - P1(-1):.2f}, {P1(1):.2f}", 1 - P1(-1) > 0.9 and P1(1) > 0.9

bugs = [None, "bootstrap-terminal", "drop-obs", "flip-sign"]
results = {b: [check(k, *train(k, b)) for k in range(1, 6)] for b in bugs}
print(f"{'':20s} probe 1  probe 2  probe 3  probe 4  probe 5")
for b in bugs:
    print(f"{b or 'correct agent':20s}" + "".join(f"{'pass' if ok else 'FAIL':>9s}" for _, ok in results[b]))
for b in bugs[1:]:
    print(f"\n{b}:")
    for k, (msg, ok) in enumerate(results[b]):
        if not ok: print(f"  probe {k + 1}: {msg}")
```

```text
                     probe 1  probe 2  probe 3  probe 4  probe 5
correct agent            pass     pass     pass     pass     pass
bootstrap-terminal       FAIL     pass     FAIL     pass     pass
drop-obs                 pass     FAIL     FAIL     pass     FAIL
flip-sign                pass     pass     pass     FAIL     FAIL

bootstrap-terminal:
  probe 1: V(0) = 10.00 (want 1)
  probe 3: V(0), V(1) = 4.74, 5.26 (want 0.90, 1)

drop-obs:
  probe 2: V(-1), V(+1) = -0.20, -0.20 (want -1, 1)
  probe 3: V(0), V(1) = 0.91, 0.91 (want 0.90, 1)
  probe 5: P(right action | -1), P(right action | +1) = 0.01, 0.99

flip-sign:
  probe 4: P(better action) = 0.00
  probe 5: P(right action | -1), P(right action | +1) = 0.00, 0.00
```

Each bug leaves a different fingerprint, and the fingerprint tells you where to look:

- **Bootstrapping through the end of an episode** fails probes 1 and 3. With nothing to stop it, the critic adds the value of a “next state” that does not exist, and V(0) climbs to 1/(1 − γ) = 10 instead of 1. On probe 3, V(1) = 1 + γV(0) and V(0) = γV(1) give exactly the printed 5.26 and 4.74. Probe 2 still passes, because its rewards average to zero, so the spurious bootstrap term has nothing to add — a probe only catches bugs it exercises.
- **A dropped observation** fails every probe that needs the input (2, 3 and 5) and passes the rest. On probe 5 the actor learns to always press action 1, which is right half the time.
- **A flipped sign** in the policy update leaves the critic perfect and fails probes 4 and 5. The agent reliably learns the *worst* action — the most dramatic failure here, and the hardest to spot on a real task, where it just looks like an agent that will not learn.

Run the probes whenever you write or change an agent. They take seconds, and they turn “it doesn’t learn” into “the critic ignores its input”. After the probes, the next rung is an easy standard task: a correct DQN or PPO solves CartPole in a minute or two.

## The bugs that do not crash

Most broken RL runs come from a short list of mistakes. Each one leaves the code running and the curves moving.

| Bug | What happens | How to catch it |
|---|---|---|
| Bootstrapping past `terminated` | values inflate towards r/(1 − γ) | probes 1 and 3; log Q-values against their possible maximum |
| Treating `truncated` (a time limit) as terminal | values shrink; the agent behaves as if the world ends | the experiment below; check how your loop uses the two flags |
| Using the autoreset step as a real transition | a fake transition from an episode’s last state to the next episode’s first | mask it (below), or use same-step autoreset |
| Old log-probabilities recomputed after an update | PPO’s ratio is always 1, clipping never acts, epochs overshoot | the ratio and clip fraction in the first epoch must be exactly 1 and 0, then move |
| Gradient flowing into the target | the target chases the prediction; divergence | compute targets under `torch.no_grad()` or `.detach()` |
| Observation dropped, mis-scaled or mis-ordered | slow or no learning, no error | probes 2 and 5; render the exact tensor the network receives |
| Wrong sign in the policy loss | learns the worst action | probe 4 |
| Normalisation statistics updated during evaluation, or not saved | the deployed agent sees differently scaled inputs | freeze the statistics at evaluation and save them with the checkpoint |
| Logging scaled rewards instead of true returns | curves that cannot be compared across runs | episode statistics recorded innermost (Step 21) |
| Missing tanh correction in SAC’s log-probability | entropy estimate wrong; temperature drifts | log π must include −Σ log(1 − tanh<sup>2</sup>(u)) for squashed actions |
| Actions not rescaled to the environment’s bounds | actions pinned at the limits | normalise the action space to [−1, 1] and rescale in a wrapper |

### Terminated is not truncated

An episode can stop for two different reasons, and Gymnasium reports them separately. **Terminated** means the task really ended: the robot fell, the game was won. Nothing comes after, so the value of the next state is zero. **Truncated** means an outside limit cut the episode short — usually a time limit — while the task itself could have continued. The agent should still bootstrap from the next state.

<div class="eq" markdown="1">
<span class="eq-k">The TD target, with the right flag</span>
*y* = r + γ (1 − terminated) V(s′)
<span class="eq-w">Multiply the bootstrap term by “not terminated”, not by “not done”. A time limit sets truncated, and the next state still has a future, so its value stays in the target.</span>
</div>

How much does it matter? Consider a balancing robot that earns +1 for every step upright and never falls, with a 50-step time limit and a clock that is not part of its observation — the usual situation in Gymnasium tasks. Its true discounted value is 1/(1 − γ) = 100:

```python
import numpy as np

def learn_value(truncation_is_terminal, gamma=0.99, limit=50, episodes=4000, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    V = np.zeros(5)                                              # five states the robot wanders between
    for _ in range(episodes):
        s = rng.integers(5)
        for t in range(limit):
            s2, r = rng.integers(5), 1.0
            terminated, truncated = False, t == limit - 1        # the time limit truncates; nothing terminates
            stop = terminated or (truncated and truncation_is_terminal)
            V[s] += lr * (r + (0.0 if stop else gamma * V[s2]) - V[s])
            s = s2
    return V

for name, bug in [("bootstrap on truncation (correct)", False), ("treat truncation as terminal (bug)", True)]:
    print(f"{name:36s} V = {np.round(learn_value(bug), 1)}")
print(f"true value 1/(1-gamma) = {1 / (1 - 0.99):.0f};  fixed point of the bug: 1/(1 - 0.99*49/50) = {1 / (1 - 0.99 * 49 / 50):.1f}")
```

```text
bootstrap on truncation (correct)    V = [100. 100. 100. 100. 100.]
treat truncation as terminal (bug)   V = [34.  32.5 33.8 33.6 32.7]
true value 1/(1-gamma) = 100;  fixed point of the bug: 1/(1 - 0.99*49/50) = 33.6
```

Treating the time limit as an ending cuts every value to a third. Because the state does not show the clock, the agent cannot tell which step will be the “last”, so the 1-in-50 chance of a cut-off target is averaged into every state — exactly the fixed point printed on the last line. In a real task the damage is not uniform: states the agent tends to visit near the time limit look worse than they are, and the policy learns to avoid them (Pardo et al. 2018). The fix is one character in the target, or, if the time limit is genuinely part of the task, putting the remaining time into the observation.

### Gymnasium’s autoreset

Vectorised environments reset each sub-environment automatically when its episode ends. Since Gymnasium 1.0 the default is **next-step** autoreset: the step that ends an episode returns its final observation as usual, and the *following* call to `step` ignores the action, resets, and returns the new episode’s first observation with reward 0 and both flags false.

```python
import numpy as np
import gymnasium as gym

for mode in [gym.vector.AutoresetMode.NEXT_STEP, gym.vector.AutoresetMode.SAME_STEP]:
    envs = gym.make_vec("CartPole-v1", num_envs=1, vectorization_mode="sync", vector_kwargs={"autoreset_mode": mode})
    obs, _ = envs.reset(seed=0)
    print(f"--- {mode.name}")
    ended = False
    for t in range(30):
        nobs, r, term, trunc, info = envs.step(np.array([0]))          # always push left: the pole falls quickly
        if term[0] or trunc[0] or ended:
            print(f"step {t}: obs {np.round(obs[0], 2)} -> {np.round(nobs[0], 2)}  reward {r[0]}  "
                  f"terminated {term[0]}  info keys {sorted(k for k in info if not k.startswith('_'))}")
            if ended: break
            ended = True
        obs = nobs
```

```text
--- NEXT_STEP
step 10: obs [-0.17 -1.97  0.2   2.92] -> [-0.21 -2.17  0.26  3.27]  reward 1.0  terminated True  info keys []
step 11: obs [-0.21 -2.17  0.26  3.27] -> [0.03 0.04 0.01 0.02]  reward 0.0  terminated False  info keys []
--- SAME_STEP
step 10: obs [-0.17 -1.97  0.2   2.92] -> [0.03 0.04 0.01 0.02]  reward 1.0  terminated True  info keys ['final_info', 'final_obs']
step 11: obs [0.03 0.04 0.01 0.02] -> [ 0.03 -0.15  0.01  0.32]  reward 1.0  terminated False  info keys []
```

In next-step mode, the step after termination looks like an ordinary transition — from the fallen pole to an upright one, with no reward and no ending. A learner that stores it in a replay buffer or uses it in a return teaches the agent that falling leads straight back to the start. Mask it: keep the previous step’s `terminated or truncated` and drop the transition that follows. In same-step mode the reset happens immediately, the returned observation already belongs to the next episode, and the true final observation is in `info["final_obs"]`; you need it when an episode was truncated, to bootstrap from the right state. Both modes work if the learner is written for them. The bug is a learner written for one mode running in the other, which happens when code written for Gym 0.2x or Gymnasium 0.29 is moved to 1.x.

## Read the dashboard

Once the plumbing is right, the training curves tell you about the learning itself. For policy-gradient methods four diagnostics matter beyond the return (Chapter 10):

<figure class="plate"><div class="fig" data-fig="diagnostics"><noscript>Four small plots — policy entropy, approximate KL, clip fraction and explained variance — with a healthy (green) and an unhealthy (red) trace each.</noscript></div><figcaption><b>PPO diagnostics, healthy and not.</b> The shapes are schematic; the patterns are what to learn.</figcaption></figure>

| Symptom | Likely causes | What to try |
|---|---|---|
| Return flat from the start, even on an easy task | a plumbing bug: observation, action mapping, reward sign, done flags | the probes; render inputs; compare with a random agent |
| Q-values grow without bound | missing terminal mask, target network unused, deadly triad, learning rate too high | log mean and max Q against r<sub>max</sub>/(1 − γ) |
| Return rises, then collapses | steps too large, stale replay data, loss of plasticity, entropy collapse | approximate KL and clip fraction; lower the learning rate; clip gradients |
| Entropy near zero early | entropy coefficient too low, learning rate or reward scale too high | normalise rewards; add or raise the entropy bonus |
| Explained variance at or below zero | the critic is not learning | value loss and value scale; reward normalisation; probes 1–3 |
| Good training return, poor evaluation | different wrappers or normalisation at evaluation; stochastic versus deterministic actions | evaluate with the identical wrapper stack and frozen statistics |
| SAC temperature explodes or vanishes | wrong target entropy for the action dimension; missing tanh correction | log α and log π; check the squashing correction |

A useful bound sits in the first row of every value-based dashboard: no value can exceed r<sub>max</sub>/(1 − γ), where r<sub>max</sub> is the largest possible per-step reward. Q-values above it are not optimism, they are a bug or divergence.

## Wrappers and normalisation

<figure class="plate"><div class="fig" data-fig="wrapper"><noscript>A stack of wrappers around an Atari environment: raw environment, frame-skip, greyscale and resize, frame-stack, clip and normalise, then the agent.</noscript></div><figcaption><b>The wrapper stack is the data pipeline.</b> Every layer changes what the agent sees.</figcaption></figure>

Step 21 showed how to build a wrapper stack. The debugging rules are short. Render the final tensor the network receives — as images for pixels, as histograms for state vectors — at the start of every new project. Put episode statistics innermost so the logged return is the true one. Treat normalisation statistics as part of the model: save them with the checkpoint, freeze them for evaluation, and load them for deployment. And when comparing against published numbers, match the evaluation protocol too (sticky actions, frame budgets, deterministic or stochastic actions, number of evaluation episodes), because differences there can be larger than differences between algorithms.

## Seeds and statistics

<figure class="plate"><div class="fig" data-fig="seedcurves"><noscript>Learning curves of two algorithms over eight seeds each, with wide, overlapping spreads.</noscript></div><figcaption><b>Same code, different seeds.</b> One run of each could “show” either algorithm winning.</figcaption></figure>

RL results vary far more between random seeds than supervised results do, because each run’s policy chooses its own data and early differences compound. Henderson et al. (2018) showed that two groups of five runs of the *same* algorithm can produce curves that look significantly different. How many seeds does a comparison need? Here is a simulation: algorithm A truly is better (final score 0.80 against 0.75), and each run occasionally collapses, as real runs do. For each number of seeds we draw 4,000 pairs of experiments and count how often each summary ranks A first:

```python
import numpy as np

def final_scores(mu, n, rng, collapse):
    """Final scores of n runs: usually close to mu, but with probability `collapse` a run fails."""
    return np.where(rng.random(n) < collapse, rng.uniform(0.0, 0.3, n), rng.normal(mu, 0.08, n))

def iqm(x):
    x = np.sort(x); k = len(x) // 4
    return x[k:len(x) - k].mean()

rng = np.random.default_rng(0)
stats = {"mean": np.mean, "median": np.median, "IQM": iqm}
print(f"{'':6s}{'15% of runs collapse':^27s}   {'no collapses':^27s}")
print(f"{'seeds':6s}" + "".join(f"{k:>9s}" for k in stats) + "   " + "".join(f"{k:>9s}" for k in stats))
for n in [1, 3, 5, 10, 20]:
    row = f"{n:5d} "
    for collapse in [0.15, 0.0]:
        wins = {k: 0 for k in stats}
        for _ in range(4000):
            a, b = final_scores(0.80, n, rng, collapse), final_scores(0.75, n, rng, collapse)
            for k, f in stats.items():
                wins[k] += f(a) > f(b)
        row += "".join(f"{wins[k] / 4000:9.0%}" for k in stats) + "   "
    print(row)
```

```text
         15% of runs collapse              no collapses        
seeds      mean   median      IQM        mean   median      IQM
    1       62%      62%      62%         67%      67%      67%   
    3       63%      70%      63%         78%      73%      78%   
    5       62%      75%      72%         84%      80%      83%   
   10       65%      83%      77%         92%      88%      91%   
   20       71%      91%      90%         98%      95%      97%   
```

Three lessons. **Few seeds are close to a coin toss**: with one or three runs the better algorithm wins about two times in three, so a single-seed comparison means little. **The best summary depends on the failures**: without collapses the mean is the most efficient, and with collapses it is the worst, because one failed run drags it down; the median is the reverse. **The IQM** — the mean of the middle half of the runs — sits between them: it matches the mean when runs behave and recovers most of the median’s robustness when they collapse, from about five runs up. (With fewer than four runs there is nothing to trim, and it simply is the mean.) That balance is why Agarwal et al. (2021) recommend it, together with bootstrap confidence intervals, for reporting RL results.

<div class="eq" markdown="1">
<span class="eq-k">Interquartile mean</span>
IQM = mean of the runs ranked between the 25th and 75th percentiles
<span class="eq-w">Sort the runs, drop the bottom quarter and the top quarter, average the rest. It ignores a few collapsed or lucky runs, like the median, but still averages half the data, like the mean.</span>
</div>

The lab draws runs of the same two algorithms; change the number of runs and the summary, and see how often the intervals separate:

<div class="lab" data-lab="seeds" id="lab-seeds-ch22"></div>

For reporting, the recommendations of Agarwal et al. (2021), implemented in the `rliable` library, are a good standard:

- at least 5 runs per configuration, and 10 or more when the effect is small;
- the IQM with stratified bootstrap confidence intervals, rather than mean ± standard deviation over three runs;
- **performance profiles** (the fraction of runs above each score), which show the whole distribution instead of one number;
- the **probability of improvement**: how often a run of A beats a run of B;
- the same evaluation protocol and the same number of tuning trials for every method, including the baselines.

## Debugging RL for language models

LLM RL pipelines fail in their own ways. Chapter 18’s troubleshooting table covers the training symptoms; these checks find the pipeline bugs underneath them.

**The probe for an LLM is a tiny dataset.** Train on eight easy prompts the model sometimes solves. Reward should approach 1 within a few dozen steps. If it does not, the bug is in the pipeline — reward parsing, loss masks, the sign of the loss, weight syncing — not in the hyperparameters.

**Check step zero.** Before the first update the policy *is* the reference, so the KL must be exactly zero, the importance ratio exactly one and the clip fraction zero. A nonzero KL at step zero means the two models differ: a different chat template, dropout left on, a LoRA adapter initialised away from zero, or a different precision.

**Compare the sampler with the trainer.** The rollout engine (vLLM, SGLang) and the training code compute log-probabilities with different kernels, so small per-token differences are normal. Large ones point to a bug: weights not synced to the sampler after updates (the run is then silently off-policy, and reward stalls), a temperature applied when sampling but not when scoring, or tokenisation that differs between the two. Recent RL frameworks add a truncated importance-sampling correction for the normal part of the mismatch; the bugs need fixing.

**Print the loss mask beside the decoded tokens.** The loss should cover the completion and its end-of-sequence token, and nothing from the prompt or the padding. Truncated completions have no answer; decide deliberately whether they are masked or scored as wrong.

**Watch the fraction of groups with no signal.** A GRPO group whose answers all score the same has zero advantage everywhere and contributes nothing (Step 19). The fraction follows directly from each prompt’s pass rate *p*: p<sup>G</sup> + (1 − p)<sup>G</sup>.

```python
import numpy as np

pass_rates = [0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98]
print("per-prompt pass rate p:   " + "".join(f"{p:7.2f}" for p in pass_rates))
for G in [4, 8, 16]:
    print(f"P(no signal), G = {G:2d}:     " + "".join(f"{p ** G + (1 - p) ** G:7.0%}" for p in pass_rates))

rng = np.random.default_rng(0)
p = rng.beta(0.4, 0.4, 100_000)                  # a typical dataset: most prompts almost always or almost never solved
for name, keep in [("all prompts", np.ones_like(p, bool)), ("filtered to 10-90% pass rate", (p > 0.1) & (p < 0.9))]:
    q = p[keep]
    print(f"{name:30s} kept {keep.mean():4.0%}   groups with no signal at G = 8: {np.mean(q ** 8 + (1 - q) ** 8):4.0%}")
```

```text
per-prompt pass rate p:      0.02   0.10   0.30   0.50   0.70   0.90   0.98
P(no signal), G =  4:         92%    66%    25%    12%    25%    66%    92%
P(no signal), G =  8:         85%    43%     6%     1%     6%    43%    85%
P(no signal), G = 16:         72%    19%     0%     0%     0%    19%    72%
all prompts                    kept 100%   groups with no signal at G = 8:  45%
filtered to 10-90% pass rate   kept  52%   groups with no signal at G = 8:  13%
```

With eight answers per prompt, a prompt solved 10% of the time gives no signal in 43% of its groups. On a dataset where most prompts are nearly always or nearly never solved, almost half the batch is wasted. Filtering to prompts the current model solves between 10% and 90% of the time keeps about half the data and cuts the waste to 13%. When the logged zero-signal fraction rises during training, the model has outgrown its prompts: filter again, add harder ones, or resample as DAPO does.

**Read the completions.** Every hundred steps, read a dozen samples from the highest- and lowest-reward groups. Reward hacking, formatting drift, language switching and repetition show up there long before they show up in a metric.

## A debugging routine

1. **Reproduce a known result first.** Run a well-tested implementation (Stable-Baselines3, CleanRL, TRL) on a standard task and match its published curve. Then you know the environment and the evaluation are right.
2. **Probe your own agent** on the five probe environments, then on an easy standard task.
3. **Look at the inputs:** render the observation tensor; print actions, rewards and both episode flags for one episode; for LLMs, decode a batch with its loss mask.
4. **Change one thing at a time**, and keep everything else identical — seeds included — when you compare.
5. **Log the diagnostics**, not just the return: entropy, approximate KL, clip fraction, explained variance, value magnitudes; for LLMs also length, zero-signal fraction and KL to the reference.
6. **Scale up only after the small version works**, and keep the small version as a regression test.
7. **Report with many seeds**, the IQM and confidence intervals, and the full learning curves.

<div class="callout ml"><span class="ct">ML brain</span>These are ordinary ML debugging habits, made mandatory. Probe environments are unit tests with known outputs — the RL version of overfitting a single batch. The terminal/truncated bug is a label bug: the bootstrap target is the label, and the wrong flag corrupts a fraction of the labels in a systematic direction. The autoreset transition is a data-loader bug that splices two examples together. Sampler–trainer mismatch is train–serve skew, with the twist that here the serving path produces the training data. And seed variance is the small-dataset regime of evaluation: with five runs you are estimating a mean from five noisy, heavy-tailed samples, so use robust statistics and intervals as you would for a tiny test set.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“The curve goes up, so the code is correct.”</span><span class="fix">Agents learn something despite many bugs. Above, the agent with a dropped observation still passed probes 1 and 4; on a real task it would have learned a mediocre policy, not failed.</span></li><li><span class="myth">“done means the same as terminated.”</span><span class="fix">done = terminated or truncated. Only terminated zeroes the bootstrap; treating a time limit as terminal cut every value in the example from 100 to about 34.</span></li><li><span class="myth">“Three seeds are enough to compare two methods.”</span><span class="fix">In the simulation, three seeds picked the truly better algorithm only 63–78% of the time, depending on the summary and whether runs collapsed.</span></li><li><span class="myth">“The IQM is always the best summary.”</span><span class="fix">It is a robust compromise. Without failures the mean is slightly better; with failures the median is. The IQM tracks the mean in the first case and comes close to the median in the second once there are five or more runs. Report it with confidence intervals.</span></li><li><span class="myth">“A nonzero KL at the first step is normal.”</span><span class="fix">Before any update the policy equals the reference, so KL must be zero and the ratio one. Anything else means the two models or their inputs differ.</span></li></ul></div>

## Key Takeaways

- RL bugs degrade instead of crash. Debug bottom-up with probe environments whose right answers you know; each bug leaves its own pattern of failures.
- Bootstrap through truncation, not through termination; mask Gymnasium’s next-step autoreset transitions; recompute nothing after the update that should be fixed before it.
- Read the diagnostics: entropy, approximate KL, clip fraction, explained variance, and Q-values against r<sub>max</sub>/(1 − γ).
- Treat wrappers and normalisation as part of the model: render them, log true returns, freeze and save the statistics.
- Few seeds rank methods barely better than chance. Use 5–10+ runs, the IQM with bootstrap intervals, and full curves.
- For LLM RL: overfit a tiny prompt set, check step zero, compare sampler and trainer log-probabilities, print the loss mask, filter prompts by pass rate, and read the completions.

## Check Yourself

<details class="check"><summary>Your agent passes probes 1, 2 and 4 but fails 3. Where is the bug most likely?</summary><p>In the multi-step part of the critic: the discount, the bootstrap from the next state, or how the episode flag is applied between steps. The critic can fit constants and use its input (1, 2), and the actor works (4), but values do not propagate correctly across the two steps.</p></details>
<details class="check"><summary>A Pendulum episode is cut at 200 steps by its time limit. Which flag is set, and what should the TD target be at that step?</summary><p>truncated is true and terminated is false. The target is r + γV(s′) with s′ the true final observation: the task could have continued, so its future value is kept.</p></details>
<details class="check"><summary>Your PPO logs show the clip fraction is exactly 0 and the ratio exactly 1 in every epoch, not just the first. What is wrong?</summary><p>The “old” log-probabilities are being recomputed with the current network instead of stored from the rollout, so the ratio is always 1 and clipping never acts. Store them at sampling time.</p></details>
<details class="check"><summary>Why does the mean rank two methods well when runs never collapse, but badly when they sometimes do?</summary><p>With well-behaved noise the mean uses all the data and is the most efficient estimator. A collapsed run is an extreme outlier, and the mean moves a lot with each one, so which method “wins” depends on which happened to have more collapses.</p></details>
<details class="check"><summary>In a GRPO run with G = 8, the zero-signal fraction climbs from 30% to 70% over training. What does it mean, and what do you do?</summary><p>The model now solves most prompts every time (or a group of them never), so most groups carry no gradient. Re-filter the prompts by the current pass rate, add harder ones, or resample groups with no spread, as DAPO’s dynamic sampling does.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Debugging Reinforcement Learning Systems | Andy Jones, 2021 | [andyljones.com](https://andyljones.com/posts/rl-debugging.html) | Probe environments; debugging advice |
| Time Limits in Reinforcement Learning | Pardo, Tavakoli, Levdik & Kormushev, 2018 | [arXiv:1712.00378](https://arxiv.org/abs/1712.00378) | Partial-episode bootstrapping; time-aware observations |
| Deep Reinforcement Learning that Matters | Henderson et al., 2018 | [arXiv:1709.06560](https://arxiv.org/abs/1709.06560) | Seed variance and reproducibility |
| Deep RL at the Edge of the Statistical Precipice | Agarwal et al., 2021 | [arXiv:2108.13264](https://arxiv.org/abs/2108.13264) | IQM, bootstrap intervals, performance profiles, probability of improvement |
| rliable | Google Research, 2021 | [github.com/google-research/rliable](https://github.com/google-research/rliable) | Reliable evaluation library |
| Implementation Matters in Deep Policy Gradients | Engstrom et al., 2020 | [arXiv:2005.12729](https://arxiv.org/abs/2005.12729) | Code-level details change results |
| What Matters in On-Policy Reinforcement Learning? A Large-Scale Empirical Study | Andrychowicz et al., 2021 | [arXiv:2006.05990](https://arxiv.org/abs/2006.05990) | Which PPO choices matter |
| The 37 Implementation Details of PPO | Huang et al., 2022 | [iclr-blog-track.github.io](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | Normalisation, masking, log-probability handling |
| Gymnasium: vector environments and autoreset | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/api/vector/) | Next-step and same-step autoreset |
| Stable-Baselines3: Reinforcement Learning Tips and Tricks | Raffin et al., 2021 | [stable-baselines3.readthedocs.io](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html) | Practical debugging and normalisation advice |
| CleanRL | Huang et al., 2022 | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Single-file reference implementations |
| DAPO: An Open-Source LLM Reinforcement Learning System at Scale | Yu et al., 2025 | [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) | Dynamic sampling for zero-signal groups |
| TRL GRPOTrainer | Hugging Face, 2025 | [huggingface.co/docs/trl](https://huggingface.co/docs/trl/main/en/grpo_trainer) | Logged metrics for LLM RL |
