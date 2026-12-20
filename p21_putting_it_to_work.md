---
title: "Step 21 — Putting It to Work"
description: "Pathway step 21. The practical end of the pathway: environment wrappers and normalisation, choosing an algorithm, telling whether training works, comparing runs honestly across random seeds with the interquartile mean and bootstrap intervals — and the two recipes this guide promised: RL for a computer-vision application, and RL post-training of a small language model."
---

[← Back to Contents](./README.md)

# Putting It to Work

> **The one-sentence version:** Most RL failures are not algorithm failures but plumbing — the wrong observation, an unscaled reward, a bug in the done flag — and most RL “wins” are seed luck, so wrap and normalise your environment carefully, choose the simplest algorithm that fits your data, watch the diagnostics rather than the loss, and compare methods over many seeds with robust statistics.

{% include stepkit.html %}

## The environment is half the model

Your agent only knows what the environment tells it. In practice, the raw environment is almost never what the agent should see. An <dfn id="c-env-wrapper">environment wrapper</dfn> is a layer around an environment that changes its observations, actions or rewards while keeping the same <span class="term" data-t="gym-api">Gym API</span>, so the agent code never changes. Wrappers stack: the Atari preprocessing from Step 10 is a stack of them (frame skip, max-pooling, greyscale, resize, frame stack, reward clipping), and so is every serious robotics environment.

<figure class="plate"><div class="fig" data-fig="wrapper"><noscript>A stack of wrappers around an environment: frame skip, greyscale and resize, frame stacking, observation normalisation, reward normalisation, episode statistics.</noscript></div><figcaption><b>A wrapper stack.</b> Each layer changes one thing; the agent sees only the outermost one.</figcaption></figure>

One family of wrappers matters for almost every algorithm: <dfn id="c-normalization">normalisation</dfn>. Neural networks train best when inputs and targets are roughly zero-mean and unit-scale, and RL environments ignore that: one <span class="term" data-t="observation">observation</span> entry may be an angle in radians, another a velocity in hundreds; a <span class="term" data-t="reward">reward</span> may be −0.01 per step or +1,000 at the end. The standard fixes are observation normalisation (subtract a running mean, divide by a running standard deviation), reward scaling (divide rewards by a running estimate of the return’s standard deviation, so value targets stay in a sane range), and advantage normalisation within each batch (Steps 12–13). In LLM RL, the group z-score of GRPO plays the reward-normalisation role.

```python
import numpy as np
import gymnasium as gym
from gymnasium.wrappers import ClipAction, NormalizeObservation, NormalizeReward, RecordEpisodeStatistics

class ActionRepeat(gym.Wrapper):
    """Repeat each action k times and add up the rewards: Atari's frame skip in a few lines."""
    def __init__(self, env, k):
        super().__init__(env); self.k = k
    def step(self, action):
        total = 0.0
        for _ in range(self.k):
            obs, r, terminated, truncated, info = self.env.step(action)
            total += r
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info

env = gym.make("Pendulum-v1")                    # 200 steps per episode, torque in [-2, 2]
env = RecordEpisodeStatistics(env)               # innermost: records the TRUE return, before any scaling
env = ActionRepeat(env, k=2)
env = ClipAction(env)                            # keep actions inside the valid range
env = NormalizeObservation(env)                  # running mean / std of observations
env = NormalizeReward(env, gamma=0.99)           # scale rewards by the running std of the discounted return
print(env)

rng = np.random.default_rng(0)
obs, _ = env.reset(seed=0)
seen, scaled, returns = [], [], []
for t in range(2000):
    obs, r, terminated, truncated, info = env.step(rng.uniform(-6, 6, size=1))   # out of range on purpose
    seen.append(obs); scaled.append(r)
    if "episode" in info:
        returns.append(float(info["episode"]["r"]))
    if terminated or truncated:
        obs, _ = env.reset()
seen = np.array(seen[-500:])
print(f"observation mean {np.round(seen.mean(0), 2)}, std {np.round(seen.std(0), 2)}   (raw: cos, sin, angular velocity)")
print(f"scaled rewards over the last 500 steps lie in [{min(scaled[-500:]):.2f}, {max(scaled[-500:]):.2f}]")
print(f"{len(returns)} episodes; true returns of the first three: {np.round(returns[:3], 1)}")
```

```text
<NormalizeReward<NormalizeObservation<ClipAction<ActionRepeat<RecordEpisodeStatistics<TimeLimit<OrderEnforcing<PassiveEnvChecker<PendulumEnv<Pendulum-v1>>>>>>>>>>
observation mean [ 0.1   0.02 -0.52], std [1.12 0.92 0.97]   (raw: cos, sin, angular velocity)
scaled rewards over the last 500 steps lie in [-0.13, -0.00]
20 episodes; true returns of the first three: [-1183.7 -1700.4 -1173.7]
```

Two habits prevent most wrapper bugs. Put the episode-statistics recorder *inside* any reward scaling, so you log the return you actually care about. And always look at what the agent sees — render the final observation tensor — before training: a wrong resize, a swapped channel order or a frame stack in the wrong axis will not crash anything; the agent will simply learn badly.

## Choosing an algorithm

Start from your data, not from the algorithm list. This decision tree gathers the advice of the whole pathway:

<figure class="plate"><div class="fig" data-fig="atlas"><noscript>A decision tree: no reward but demonstrations → behaviour cloning or SFT; only preferences → DPO or RLHF; a reward but no interaction → offline RL (CQL, IQL); interaction with an LLM and checkable answers → GRPO, RLOO or PPO; discrete actions → DQN or PPO; continuous actions → SAC, TD3 or PPO.</noscript></div><figcaption><b>Choosing an algorithm.</b> Click a box. The leaves are defaults, not laws.</figcaption></figure>

## Is it working?

RL training curves are noisy and the loss is not a progress measure (Step 13). Watch instead:

- the **learning curve** of episode return (or task success, or held-out accuracy for an LLM) against environment steps;
- for policy-gradient methods: approximate KL, clip fraction, entropy, explained variance (Step 13); for LLM RL also response length, KL from the reference, and the fraction of zero-signal groups (Step 19);
- for value-based methods: the size of Q-values (exploding values signal the deadly triad) and the TD error.

And test on easy problems first. A good RL implementation solves CartPole in a minute; if yours doesn’t, the bug is in the code, not in your hard environment. CleanRL’s single-file implementations are good references to diff against.

## One seed is an anecdote

Run the same code with the same hyperparameters and a different random seed, and the result can change dramatically: different initial weights, different exploration, different environment randomness, and in RL these differences compound, because the policy chooses its own training data. This <dfn id="c-seed-variance">seed variance</dfn> is large enough that Henderson et al. (2018) showed two sets of five seeds *of the same algorithm* producing learning curves that looked like a significant difference. Reporting the best seed, or comparing one seed against one seed, is how much of the field’s irreproducibility happened.

<figure class="plate"><div class="fig" data-fig="seedcurves"><noscript>Learning curves of two algorithms over many seeds, with wide, overlapping spreads; with one seed of each, either could appear better.</noscript></div><figcaption><b>Seed variance.</b> Same code, different seeds. One seed of each could “show” either algorithm winning.</figcaption></figure>

Run at least five, preferably ten or more, seeds per configuration, and summarise them robustly. The mean is pulled around by a single collapsed run; the median ignores most of the data. The <dfn id="c-iqm">interquartile mean (IQM)</dfn> — discard the top and bottom 25% of runs and average the middle 50% — is robust to outliers yet uses half the runs, and Agarwal et al. (2021) recommend it together with bootstrap confidence intervals (the `rliable` library implements both). Here are ten seeds of REINFORCE at two learning rates:

```python
import numpy as np
import gymnasium as gym

def reinforce(lr, seed, episodes=200, gamma=0.99):              # REINFORCE with a baseline, as in Step 11
    env, rng = gym.make("CartPole-v1"), np.random.default_rng(seed)
    W, b, lengths = np.zeros((4, 2)), np.zeros(501), []
    for ep in range(episodes):
        s, _ = env.reset(seed=1000 * seed + ep); S, A, R = [], [], []
        while True:
            z = s @ W; p = np.exp(z - z.max()); p /= p.sum(); a = rng.choice(2, p=p)
            s2, r, terminated, truncated, _ = env.step(a); S.append(s); A.append(a); R.append(r); s = s2
            if terminated or truncated: break
        T, G, g = len(R), np.zeros(len(R)), 0.0
        for k in reversed(range(T)): g = R[k] + gamma * g; G[k] = g
        adv = G - b[:T]; b[:T] += 0.1 * (G - b[:T])
        S = np.array(S); Z = S @ W; P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        W += lr * S.T @ ((np.eye(2)[A] - P) * adv[:, None]) / T
        lengths.append(T)
    return np.mean(lengths[-50:])                               # final performance of this run

def iqm(x):
    x = np.sort(x); n = len(x); return x[n // 4: n - n // 4].mean()

def bootstrap_ci(x, stat, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [stat(rng.choice(x, size=len(x))) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5])

runs = {lr: np.array([reinforce(lr, seed) for seed in range(10)]) for lr in [0.05, 0.08]}
for lr, x in runs.items():
    lo, hi = bootstrap_ci(x, iqm)
    print(f"lr={lr}: 10 seeds {np.round(np.sort(x)).astype(int)}")
    print(f"         mean {x.mean():.0f}   median {np.median(x):.0f}   IQM {iqm(x):.0f}  (95% CI {lo:.0f}-{hi:.0f})")
print(f"best seed of lr=0.05: {runs[0.05].max():.0f}   worst seed of lr=0.08: {runs[0.08].min():.0f}")
```

```text
lr=0.05: 10 seeds [184 199 205 219 222 226 228 228 232 237]
         mean 218   median 224   IQM 221  (95% CI 207-229)
lr=0.08: 10 seeds [222 251 259 267 270 293 293 307 330 345]
         mean 284   median 281   IQM 282  (95% CI 259-310)
best seed of lr=0.05: 237   worst seed of lr=0.08: 222
```

With ten seeds the larger learning rate is clearly better; its IQM interval sits above the other’s. But the best seed of the worse setting beats the worst seed of the better one — run one seed of each and you could easily have concluded the opposite. The lab lets you change the number of runs and the summary statistic and watch how often the truth comes out:

<div class="lab" data-lab="seeds" id="lab-seeds"></div>

## Your two recipes

This guide promised two things you would be able to do. Here they are as checklists; the chapters hold the details.

**Recipe A · RL in a computer-vision application** (Chapters 19–20)

1. **Name the quadrant** (Step 20). Is the CNN an agent’s eyes, is the metric non-differentiable, is the decision a discrete design or compression choice, or is the model generative or multimodal?
2. **Start supervised.** Pre-train or fine-tune with a differentiable loss first; RL fine-tunes, it rarely trains from scratch.
3. **Define the reward** as the metric you actually care about, and a baseline that makes it relative: the greedy output’s score (SCST) or the group mean (GRPO-style).
4. **For agents:** a Gymnasium environment with wrappers (resize, frame stack, normalise), an IMPALA-style encoder, random-shift augmentation, the critic training the encoder; PPO when simulation is cheap and parallel, SAC or DrQ-v2 when it isn’t.
5. **For design or compression:** a per-decision softmax or DDPG controller with group-normalised rewards, a hard budget in the reward — and a random-search baseline.
6. **Evaluate** on held-out data with ≥ 5 seeds, IQM and intervals; inspect outputs for reward hacking.

**Recipe B · RL post-training of a small language model** (Chapters 17–18)

<figure class="plate"><div class="fig" data-fig="ptrecipe"><noscript>The post-training recipe for a small model: start from an instruct model; optional SFT for format; optional DPO for preferences; GRPO with programmatic rewards; evaluate on held-out problems.</noscript></div><figcaption><b>Post-training a small model.</b> Click each stage. Chapter 18 runs it end to end.</figcaption></figure>

1. **Pick a base** that sometimes succeeds: Qwen2.5-0.5B- or 1.5B-Instruct. Measure pass@1 and pass@k on a held-out set (e.g. the GSM8K test split) with fixed decoding first.
2. **SFT, if needed**, on a few hundred to a few thousand examples in your answer format.
3. **DPO, if you have preference pairs** for tone, style or safety.
4. **GRPO with verifiable rewards** (correctness plus a small format reward), LoRA, *G* = 8, temperature ≈ 1, β between 0 and 0.04, vLLM for rollouts. Filter out prompts that are always or never solved.
5. **Watch** reward, accuracy on held-out problems, response length, entropy, KL and the zero-signal fraction.
6. **Report** pass@1 and pass@k over several seeds, with the same answer extractor and decoding settings as the baseline.

<div class="callout ml"><span class="ct">ML brain</span>Everything in this step is ordinary ML hygiene in an unforgiving setting. Wrappers are your data pipeline — the place silent bugs live, so visualise the tensors. Normalisation is input standardisation and target scaling. Seeds matter far more than in supervised learning because the model generates its own training data, so small differences compound; treat a single RL run the way you would treat a single fold of cross-validation on a tiny dataset. Report IQM with bootstrap intervals the way you would report mean ± CI over folds.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>Before a race, you check your shoes are tied — most falls are untied laces, not slow legs. And if you want to know whether new shoes make you faster, you don’t race once: you race ten times in each pair and look at your usual time, not your luckiest one.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>Environment wrappers</b> change observations, actions or rewards without touching the agent; render what the agent sees.</li>
<li><b>Normalisation</b> of observations, rewards and advantages keeps networks in their comfort zone.</li>
<li>Choose algorithms by data: demonstrations → BC/SFT; preferences → DPO/RLHF; logs → offline RL; interaction → DQN, PPO, SAC, GRPO.</li>
<li><b>Seed variance</b> is large in RL: run many seeds; one-vs-one comparisons mislead.</li>
<li>Summarise with the <b>IQM</b> and bootstrap confidence intervals.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Before you claim a win, show me the <b data-t="env-wrapper">wrapper</b> stack and the <b data-t="normalization">normalisation</b> — half of last quarter’s ‘improvements’ were a reward-scaling bug. Then ten seeds, not three: the <b data-t="seed-variance">seed variance</b> on this task is bigger than your effect. Report the <b data-t="iqm">IQM</b> with bootstrap intervals and plot the full <b data-t="learning-curve">learning curves</b>.”</p><span class="oh-who">— a research manager, reviewing a paper draft</span></div>

## Key Takeaways

- Wrappers and normalisation are where silent RL bugs live; log true returns inside any reward scaling, and look at the agent’s actual inputs.
- Pick the simplest algorithm that matches your data and interaction budget.
- Judge training by returns and diagnostics, not the loss; test the code on an easy task first.
- Use five to ten or more seeds, report IQM with bootstrap confidence intervals, and never compare single runs.
- Recipe A: name the quadrant, start supervised, make the metric a relative reward. Recipe B: instruct model → optional SFT/DPO → GRPO with verifiable rewards and LoRA → honest pass@k evaluation.

## Check Yourself

<details class="check"><summary>Why should RecordEpisodeStatistics sit inside NormalizeReward rather than outside it?</summary><p>Inside, it sees the raw rewards and logs the true episode return. Outside, it would log the scaled rewards, which change as the running statistics change and are not comparable across runs.</p></details>
<details class="check"><summary>Ten seeds give final scores [5, 300, 310, 320, 325, 330, 335, 340, 350, 500]. Why is the IQM a better summary than the mean here?</summary><p>The collapsed run (5) and the lucky run (500) pull the mean around. The IQM averages the middle half (310–340 here, ≈ 327), robust to both extremes while still using several runs.</p></details>
<details class="check"><summary>Your new method beat the baseline on one seed each. What should you do before believing it?</summary><p>Run both on many seeds (≥ 5–10), compare IQMs with bootstrap confidence intervals, and check that the intervals separate.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>You have finished the pathway: every idea in the guide, each introduced once, in order. The 22 field-guide chapters go deeper into each topic with numbered, linkable paragraphs — start with Chapter 1, or jump straight to Chapter 18 (post-training a small LM) or Chapter 20 (RL for vision models). And if you ever need the whole story in two paragraphs, there is a version told to a child.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Deep Reinforcement Learning that Matters | Henderson et al., 2018 | [arXiv:1709.06560](https://arxiv.org/abs/1709.06560) | Seed variance and reproducibility |
| Deep RL at the Edge of the Statistical Precipice | Agarwal, Schwarzer, Castro, Courville & Bellemare, 2021 | [arXiv:2108.13264](https://arxiv.org/abs/2108.13264) | IQM, stratified bootstrap intervals, performance profiles |
| rliable | Google Research, 2021 | [github.com/google-research/rliable](https://github.com/google-research/rliable) | Reliable RL evaluation library |
| The 37 Implementation Details of PPO | Huang et al., 2022 | [iclr-blog-track.github.io](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | Observation and reward normalisation, wrapper order |
| Gymnasium wrappers | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/api/wrappers/) | `NormalizeObservation`, `NormalizeReward`, `ClipAction`, `RecordEpisodeStatistics` |
| CleanRL | Huang et al., 2022 | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Reference implementations to test against |
| Stable-Baselines3 | Raffin et al., 2021 | [github.com/DLR-RM/stable-baselines3](https://github.com/DLR-RM/stable-baselines3) | Reliable implementations and the `VecNormalize` wrapper |
| Algorithm atlas and debugging (this guide, Chapters 21–22) | divine-benevolence, 2026 | [21_algorithm_atlas](21_algorithm_atlas.md) | The same ideas at reference depth |
