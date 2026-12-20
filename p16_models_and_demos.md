---
title: "Step 16 — World Models, Demonstrations & Offline Data"
description: "Pathway step 16. Three ways to need less trial and error: learn a model of the world and plan or imagine with it (Dyna, MPC, Dreamer); copy an expert (behaviour cloning, its distribution-shift problem, DAgger, inverse RL); or learn from a fixed log of data with no new interaction (offline RL and conservative Q-learning)."
---

[← Back to Contents](./README.md)

# World Models, Demonstrations & Offline Data

> **The one-sentence version:** Pure trial and error is expensive, so agents also learn a model of how the world works and practise inside it, copy demonstrations from an expert (and must be taught how to recover from their own mistakes), or squeeze a policy out of a fixed dataset without ever acting — and each shortcut comes with its own way of fooling itself.

{% include stepkit.html %}

Every method since Step 7 has been <span class="term" data-t="model-free">model-free</span> and has learned online, from its own trial and error. That is the most general setting and the most expensive one. This step covers the three main alternatives, each of which trades a new assumption for less interaction.

<figure class="plate"><div class="fig" data-fig="fourways"><noscript>Four quadrants: online RL; DAgger (interactive imitation); offline RL (a fixed log of transitions); behaviour cloning and inverse RL (from demonstrations).</noscript></div><figcaption><b>Four ways to learn a policy.</b> Click each quadrant: what data each one needs and what can go wrong.</figcaption></figure>

## 1 · Learn a model, then plan or imagine

In Step 5, <span class="term" data-t="dynamic-programming">dynamic programming</span> solved problems instantly when the <span class="term" data-t="model">model</span> was given. Most real problems don’t come with one — but a model can be *learned*: a network trained by plain supervised learning to predict the next state and reward from the current state and action, using the transitions the agent has seen. Using a learned model for <span class="term" data-t="planning">planning</span> or for generating extra training data is <dfn id="c-model-based-rl">model-based RL</dfn>. Its appeal is sample efficiency: every real transition trains the model, and the model can then produce unlimited imagined experience.

There are three classic ways to use the model:

- **<dfn id="c-dyna">Dyna</dfn>** (Sutton, 1990) mixes real and imagined experience. After each real step, do a normal <span class="term" data-t="q-learning">Q-learning</span> update, update the model, then perform several extra Q-learning updates on transitions *sampled from the model*. Same algorithm, more updates per real step.
- **<dfn id="c-mpc">Model-predictive control (MPC)</dfn>** plans at every step. Use the model to evaluate many candidate action sequences over a short horizon, execute only the first action of the best one, observe the real result, and plan again. Replanning constantly corrects for model errors. It is a decades-old workhorse of industrial control, and learned-model versions (PETS, TD-MPC) are strong on continuous control.
- **A <dfn id="c-world-model">world model</dfn>** learns dynamics in a compact latent space and trains the policy entirely inside it. A <span class="term" data-t="cnn-encoder">CNN encoder</span> compresses each frame into a latent state; a recurrent dynamics model predicts the next latent state and reward; the actor-critic then learns from thousands of imagined rollouts without touching the real environment. That is the Dreamer family (Hafner et al.); DreamerV3 collected diamonds in Minecraft from scratch, with one set of hyperparameters across many domains. MuZero (DeepMind, 2020) learned a model that predicts only rewards, values and policies, and planned with tree search to master Go, chess, shogi and Atari.

<figure class="plate"><div class="fig" data-fig="worldmodel"><noscript>A world model: real observations go through an encoder to a latent state; a dynamics model predicts the next latent state and reward; a decoder reconstructs the image; the actor-critic learns in imagination.</noscript></div><figcaption><b>A world model.</b> Click each block. The policy practises in the model’s imagination.</figcaption></figure>

The risk is the familiar one: an optimiser will find and exploit the model’s mistakes. A policy trained in an imperfect model happily heads for states where the model wrongly predicts high reward. Short imagined horizons, ensembles of models, and replanning all limit the damage.

## 2 · Copy an expert

Often it is easier to *show* the task than to write a reward for it: a person teleoperates a robot arm, drives a car, or writes the ideal answer. Learning a policy from such demonstrations is <dfn id="c-imitation-learning">imitation learning</dfn>.

The simplest version is <dfn id="c-behavior-cloning">behaviour cloning (BC)</dfn>: treat the demonstrations as a labelled dataset of (state, expert action) pairs from expert <span class="term" data-t="trajectory">trajectories</span>, and train the <span class="term" data-t="policy">policy</span> by supervised learning — classification for discrete actions, regression (or a diffusion model) for continuous ones. ALVINN drove a van this way in 1989; today’s robot-manipulation policies such as ACT and Diffusion Policy are behaviour cloning with very expressive networks. And supervised fine-tuning of a language model is behaviour cloning on human-written answers.

BC has a structural flaw. The training data contain only states the expert visited. The moment the cloned policy makes a small error, it lands in a slightly unfamiliar state, where its errors are larger, which takes it somewhere more unfamiliar still. This is <dfn id="c-distribution-shift">distribution shift</dfn> — also called compounding error: the policy is trained on the expert’s state distribution but tested on its own. Ross and Bagnell showed that a per-step error rate ε can grow into a total error proportional to ε*T*² over a horizon of *T* steps, rather than ε*T*.

The fix, <dfn id="c-dagger">DAgger</dfn> (dataset aggregation; Ross, Gordon & Bagnell, 2011), is to let the learner drive and ask the expert what it *should* have done in the states the learner actually visits. Add those labels to the dataset, retrain, repeat. The data now cover the learner’s own mistakes and how to recover from them.

Here is the effect on a toy lane-keeping task. A car drifts in a crosswind; the expert steers back to the centre. The learner is a lookup table over lane positions: in a position it has never seen labelled, it does nothing, and the wind pushes it off the road.

```python
import numpy as np

BINS = np.linspace(-1, 1, 201)                                  # the learner: a table over 200 lane positions
WIND, NOISE = 0.03, 0.05
expert = lambda x: -WIND - 0.6 * np.tanh(3 * x)                 # cancel the wind, steer back to the centre

def drive(policy, rng, T=300):
    x, seen = rng.uniform(-0.05, 0.05), []
    for _ in range(T):
        seen.append(x)
        x = x + WIND + policy(x) + rng.normal(0, NOISE)
        if abs(x) > 1:
            return seen, True                                    # off the road
    return seen, False

def clone(states):                                               # supervised learning: average expert action per bin
    states = np.asarray(states); idx = np.digitize(states, BINS)
    table = {i: expert(states[idx == i]).mean() for i in set(idx)}
    return lambda x: table.get(int(np.digitize(x, BINS)), 0.0)  # never-seen position: no idea, do nothing

def crash_rate(policy, n=300):
    rng = np.random.default_rng(1)
    return np.mean([drive(policy, rng)[1] for _ in range(n)])

rng = np.random.default_rng(0)
demos = [s for _ in range(3) for s in drive(expert, rng)[0]]     # 3 expert demonstrations
print(f"expert                              crashes {crash_rate(expert):.0%}")
print(f"behaviour cloning, 3 demos          crashes {crash_rate(clone(demos)):.0%}   ({len(demos)} labelled states)")
many = [s for _ in range(30) for s in drive(expert, rng)[0]]     # ten times more expert data
print(f"behaviour cloning, 30 demos         crashes {crash_rate(clone(many)):.0%}   ({len(many)} labelled states)")

data, policy = list(demos), clone(demos)
for rnd in range(1, 4):                                          # DAgger: the LEARNER drives, the expert labels
    for _ in range(3):
        data += drive(policy, rng)[0]
    policy = clone(data)
    print(f"DAgger round {rnd}, 3 demos + learner   crashes {crash_rate(policy):.0%}   ({len(data)} labelled states)")
```

```text
expert                              crashes 0%
behaviour cloning, 3 demos          crashes 35%   (900 labelled states)
behaviour cloning, 30 demos         crashes 10%   (9000 labelled states)
DAgger round 1, 3 demos + learner   crashes 0%   (1690 labelled states)
DAgger round 2, 3 demos + learner   crashes 0%   (2590 labelled states)
DAgger round 3, 3 demos + learner   crashes 0%   (3490 labelled states)
```

More expert data helps behaviour cloning only slowly, because the expert rarely visits the states a drifting learner ends up in. DAgger labels exactly those states, so it fixes the problem with far less data.

A different approach asks *why* the expert acts as it does. <dfn id="c-inverse-rl">Inverse RL</dfn> infers a <span class="term" data-t="reward">reward</span> function under which the demonstrations look optimal, then runs RL on that reward — which can generalise to situations the demonstrations never covered. GAIL (Ho & Ermon, 2016) does this adversarially: a discriminator learns to tell expert behaviour from the policy’s, and the policy is rewarded for fooling it. The reward model in RLHF (Step 18) is a close cousin: a reward learned from human judgements rather than written by hand.

## 3 · Learn from a fixed log

Sometimes you can’t interact at all — hospital records, logs of a recommender system, a warehouse of old robot runs — but you have lots of (*s*, *a*, *r*, *s*′) data collected by some other policy. Learning a policy from such a fixed dataset, with no further interaction, is <dfn id="c-offline-rl">offline RL</dfn> (also called batch RL). It looks like <span class="term" data-t="off-policy">off-policy</span> learning from a <span class="term" data-t="replay-buffer">replay buffer</span> that never gets new data, and naïvely running DQN or SAC on it fails badly.

The reason is another form of distribution shift. The Q-learning target takes a max over actions, including actions the dataset never tried. The network’s Q-values for those actions are pure extrapolation, and the max picks out whichever is most over-estimated. Online, the agent would try that action and discover the error; offline, it never can, so the error compounds through bootstrapping.

The fix is pessimism: stay close to what the data support. <dfn id="c-conservative-q">Conservative Q-learning (CQL)</dfn> (Kumar et al., 2020) adds a penalty that pushes down Q-values of actions the policy favours but the data don’t contain, relative to actions the data do contain. Implicit Q-learning (IQL; Kostrikov et al., 2022) avoids querying unseen actions altogether, learning values only from actions in the dataset. The same instinct — don’t trust your estimate where you have no data — reappears in LLM training as the KL penalty that keeps the policy near its reference model (Step 17).

<div class="callout ml"><span class="ct">ML brain</span>You already know these ideas under other names. Behaviour cloning is supervised learning, and its distribution shift is the <i>exposure bias</i> of teacher-forced sequence models: trained on ground-truth prefixes, tested on their own. DAgger is to BC what scheduled sampling is to teacher forcing. A world model is a self-supervised video-prediction model used as a simulator. And offline RL’s over-estimation of unseen actions is the same failure as a classifier being confidently wrong far from its training distribution — CQL is a deliberate, built-in underconfidence away from the data.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>You can learn to ride a bike by falling off a lot. Or you can imagine riding in your head first. Or you can watch your big sister and copy her — but she never wobbles, so you never saw how to fix a wobble, and the first time you wobble you fall. It helps if she runs beside you and shouts “lean left!” when <i>you</i> wobble. That’s DAgger.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>Model-based RL</b> learns the dynamics and uses them: <b>Dyna</b> (extra updates from imagined transitions), <b>MPC</b> (plan, act once, replan), <b>world models</b> (learn in a latent imagination — Dreamer, MuZero).</li>
<li><b>Imitation learning</b> copies demonstrations; <b>behaviour cloning</b> is supervised learning on (state, expert action).</li>
<li>BC suffers <b>distribution shift</b>: small errors lead to unfamiliar states and compound. <b>DAgger</b> has the expert label the learner’s own states.</li>
<li><b>Inverse RL</b> infers the reward behind demonstrations (GAIL does it adversarially).</li>
<li><b>Offline RL</b> learns from a fixed log; <b>conservative Q-learning</b> (CQL, IQL) avoids trusting values of actions the data never tried.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“We started with <b data-t="behavior-cloning">behaviour cloning</b> on teleop data and hit <b data-t="distribution-shift">distribution shift</b> immediately, so we ran a few rounds of <b data-t="dagger">DAgger</b>. Now we have a year of logs, so <b data-t="offline-rl">offline RL</b> with <b data-t="conservative-q">CQL</b> is on the table — or <b data-t="inverse-rl">inverse RL</b>, if we can’t agree on a reward. The <b data-t="model-based-rl">model-based</b> people want a <b data-t="world-model">world model</b> and <b data-t="mpc">MPC</b> on top; I’d settle for <b data-t="dyna">Dyna</b>-style extra updates.”</p><span class="oh-who">— a manipulation team lead, planning the next quarter</span></div>

## Key Takeaways

- A learned model trades environment samples for compute; policies will exploit its errors unless horizons are short, models are ensembled, or plans are re-made every step.
- Behaviour cloning is supervised learning on expert data — simple, strong, and fragile once the policy drifts off the expert’s states.
- DAgger fixes compounding error by labelling the states the learner itself visits; more expert demonstrations fix it only slowly.
- Offline RL must avoid trusting Q-values for actions the data never tried; pessimism (CQL, IQL) is the standard remedy.
- SFT is behaviour cloning; exposure bias is distribution shift; the KL leash in LLM RL is offline RL’s pessimism in another form.

## Check Yourself

<details class="check"><summary>Why does MPC execute only the first action of its plan?</summary><p>The model is imperfect, so the plan is only approximately right. Executing one action, observing the real outcome and replanning corrects model errors before they accumulate.</p></details>
<details class="check"><summary>Why didn’t ten times more expert demonstrations fix behaviour cloning in the experiment?</summary><p>The expert stays near the centre, so even many demonstrations rarely include the off-centre positions a drifting learner reaches. The missing data are precisely the recovery states.</p></details>
<details class="check"><summary>What makes plain Q-learning fail in the offline setting?</summary><p>The max in its target evaluates actions the dataset never contains. Their Q-values are unchecked extrapolations; the max selects over-estimates, and without new interaction they are never corrected.</p></details>
<details class="check"><summary>Which idea in this step is supervised fine-tuning of an LLM an instance of?</summary><p>Behaviour cloning: the model is trained to reproduce expert (human-written) outputs given the input.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>That completes the robotics leg. Leg E turns to the other world: training language models. Step 17 shows how an LLM is trained from scratch and where RL enters — and why an LLM generating text is, exactly, a policy acting in an MDP.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Integrated Architectures for Learning, Planning, and Reacting (Dyna) | Sutton, 1990 | [doi:10.1016/B978-1-55860-141-3.50030-4](https://doi.org/10.1016/B978-1-55860-141-3.50030-4) | Dyna |
| Deep RL in a Handful of Trials using Probabilistic Dynamics Models (PETS) | Chua, Calandra, McAllister & Levine, 2018 | [arXiv:1805.12114](https://arxiv.org/abs/1805.12114) | MPC with learned model ensembles |
| Temporal Difference Learning for Model Predictive Control (TD-MPC) | Hansen, Wang & Su, 2022 | [arXiv:2203.04955](https://arxiv.org/abs/2203.04955) | Latent-model MPC |
| World Models | Ha & Schmidhuber, 2018 | [arXiv:1803.10122](https://arxiv.org/abs/1803.10122) | Learning in a world model’s “dream” |
| Mastering Diverse Domains through World Models (DreamerV3) | Hafner, Pasukonis, Ba & Lillicrap, 2023 | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) | Dreamer; Minecraft diamonds |
| Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero) | Schrittwieser et al., 2020 | [doi:10.1038/s41586-020-03051-4](https://doi.org/10.1038/s41586-020-03051-4) | Value-equivalent models with tree search |
| ALVINN: An Autonomous Land Vehicle in a Neural Network | Pomerleau, 1989 | [NeurIPS 1988](https://papers.nips.cc/paper/95-alvinn-an-autonomous-land-vehicle-in-a-neural-network) | Early behaviour cloning |
| Efficient Reductions for Imitation Learning | Ross & Bagnell, 2010 | [AISTATS 2010 (PMLR)](https://proceedings.mlr.press/v9/ross10a.html) | The quadratic compounding-error bound |
| A Reduction of Imitation Learning to No-Regret Online Learning (DAgger) | Ross, Gordon & Bagnell, 2011 | [arXiv:1011.0686](https://arxiv.org/abs/1011.0686) | DAgger |
| Algorithms for Inverse Reinforcement Learning | Ng & Russell, 2000 | [ICML 2000](https://ai.stanford.edu/~ang/papers/icml00-irl.pdf) | Inverse RL |
| Generative Adversarial Imitation Learning | Ho & Ermon, 2016 | [arXiv:1606.03476](https://arxiv.org/abs/1606.03476) | GAIL |
| Diffusion Policy | Chi et al., 2023 | [arXiv:2303.04137](https://arxiv.org/abs/2303.04137) | Modern behaviour cloning for manipulation |
| Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT) | Zhao, Kumar, Levine & Finn, 2023 | [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) | Action-chunking transformer, teleoperated demos |
| Offline Reinforcement Learning: Tutorial, Review, and Perspectives | Levine, Kumar, Tucker & Fu, 2020 | [arXiv:2005.01643](https://arxiv.org/abs/2005.01643) | Offline RL and its distribution-shift problem |
| Conservative Q-Learning for Offline RL | Kumar, Zhou, Tucker & Levine, 2020 | [arXiv:2006.04779](https://arxiv.org/abs/2006.04779) | CQL |
| Offline RL with Implicit Q-Learning | Kostrikov, Nair & Levine, 2022 | [arXiv:2110.06169](https://arxiv.org/abs/2110.06169) | IQL |
| Models, imitation and offline RL (this guide, Chapter 12) | divine-benevolence, 2026 | [12_models_imitation_offline](12_models_imitation_offline.md) | The same ideas at reference depth |
