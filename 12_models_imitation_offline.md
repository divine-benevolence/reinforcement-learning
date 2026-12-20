---
title: "Models, Imitation & Offline RL"
description: "Three ways to need less trial and error. Model-based RL — Dyna, MPC with CEM and MPPI, PETS ensembles, MBPO's short rollouts, World Models, Dreamer, MuZero and TD-MPC2 — and why model errors compound. Imitation learning — behaviour cloning, covariate shift and its quadratic cost, DAgger, inverse RL, GAIL, and modern action-chunking and diffusion policies. Offline RL — extrapolation error, pessimism, BCQ, TD3+BC, CQL, IQL, Decision Transformer, benchmarks and offline-to-online fine-tuning."
related:
  - { id: training-sft, why: "Behaviour cloning is supervised fine-tuning on demonstrations." }
  - { id: langmod-pretrain, why: "Next-token prediction is behaviour cloning of human text." }
---

[← Back to Contents](./README.md)

# Models, Imitation & Offline RL

> **The one-sentence version:** Pure trial and error is expensive, so agents borrow from three other sources — a learned model of the world to practise in, demonstrations from an expert to copy, and logs of past experience to learn from without acting — and each source brings its own failure mode: compounding model error, distribution shift, and overconfidence about actions the data never tried.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Pure <b data-t="behavior-cloning">behaviour cloning</b> fails from <b data-t="distribution-shift">distribution shift</b> — use <b data-t="dagger">DAgger</b> if the expert is available. If not, it’s <b data-t="offline-rl">offline RL</b>: <b data-t="conservative-q">CQL</b> or IQL, never naive Q-learning on logs. And for sample efficiency, a <b data-t="world-model">world model</b> with <b data-t="mpc">MPC</b> or Dreamer-style imagination beats <b data-t="model-free">model-free</b> by 10×, as long as rollouts stay short.”</p><span class="oh-who">— a robot-learning lead, planning the quarter</span></div>

## Four ways to get a policy

<figure class="plate"><div class="fig" data-fig="fourways"><noscript>Four routes to a policy: model-free RL (interact and learn from reward), model-based RL (learn a model, plan or imagine in it), imitation learning (copy demonstrations), offline RL (learn from a fixed log, no interaction).</noscript></div><figcaption><b>Four routes to a policy.</b> They differ in what they need: interaction, a model, an expert, or a dataset.</figcaption></figure>

| Route | Needs | Main risk |
|---|---|---|
| Model-free RL (Chapters 6–11) | Lots of interaction and a reward | Sample cost |
| Model-based RL | Interaction to fit a model, then planning or imagination | The policy exploits model errors |
| Imitation learning | Expert demonstrations, perhaps an expert to query | Distribution shift; capped at expert level |
| Offline RL | A fixed dataset of transitions with rewards | Overestimating actions the data didn’t cover |

## Model-based RL

A **model** predicts *ŝ*<sub>t+1</sub>, *r̂*<sub>t</sub> = *f*<sub>φ</sub>(*s*<sub>t</sub>, *a*<sub>t</sub>), fitted by supervised learning on observed transitions. It can be used in four ways:

1. **Planning at decision time (MPC).** At each step, search for an action sequence that maximises predicted return over a horizon *H*, execute only the first action, and replan. The **cross-entropy method** (CEM) samples action sequences from a Gaussian, keeps the top 10%, refits and repeats. **MPPI** weights all samples by exp(return/λ) instead of a hard cut. MPC corrects model errors every step because it replans from real states.
2. **Generating data (Dyna).** Mix model-generated transitions into a model-free learner’s replay buffer. **MBPO** (Janner et al. 2019) branches short rollouts (1–5 steps) from real states and trains SAC on them, matching SAC’s final performance with about a tenth of the interaction.
3. **Training in imagination.** **World Models** (Ha & Schmidhuber 2018) and **Dreamer** (Hafner et al. 2020–2025) learn a latent dynamics model — the recurrent state-space model (RSSM) — from pixels, then train an actor-critic entirely on imagined latent trajectories. DreamerV3 uses one set of hyperparameters across Atari, DMC, Minecraft (it was the first to collect diamonds from scratch) and more.
4. **Search with a learned model.** **MuZero** (Schrittwieser et al. 2020) learns a latent model trained only to predict reward, value and policy — not observations — and runs Monte Carlo tree search in it. It matched AlphaZero at Go, chess and shogi without being given the rules, and set a new state of the art on Atari. **TD-MPC2** (Hansen et al. 2024) combines a latent model, a learned value at the horizon and MPPI planning, and scales to multi-task control.

<figure class="plate"><div class="fig" data-fig="worldmodel"><noscript>A world model: an encoder turns observations into latent states; a dynamics model predicts the next latent and reward from latent and action; an actor-critic learns from imagined latent rollouts.</noscript></div><figcaption><b>Learning in imagination.</b> Encode, predict forward in latent space, and train the policy on dreams; real data only trains the model.</figcaption></figure>

### Why short rollouts: compounding error

A model with a tiny one-step error can be badly wrong many steps ahead, because each prediction is fed its own previous mistakes:

```python
import numpy as np

# Compounding model error. True dynamics: a damped pendulum-like linear system s' = A s.
# The learned model is fitted from 200 noisy transitions; its one-step error is tiny.
rng = np.random.default_rng(0)
th = 0.1
A = 0.995 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
S = rng.normal(size=(200, 2))
S2 = S @ A.T + 0.01 * rng.normal(size=(200, 2))
A_hat = np.linalg.lstsq(S, S2, rcond=None)[0].T         # least-squares model

s0 = rng.normal(size=(1000, 2))
true, model = s0.copy(), s0.copy()
print("model rollout error relative to state size:")
for h in range(1, 101):
    true, model = true @ A.T, model @ A_hat.T
    if h in (1, 5, 10, 25, 50, 100):
        err = np.linalg.norm(model - true, axis=1).mean() / np.linalg.norm(true, axis=1).mean()
        print(f"  {h:3d} steps ahead: {err:6.1%}")
```

```text
model rollout error relative to state size:
    1 steps ahead:   0.1%
    5 steps ahead:   0.5%
   10 steps ahead:   1.1%
   25 steps ahead:   2.5%
   50 steps ahead:   4.9%
  100 steps ahead:  10.0%
```

The relative error grows about a hundredfold over 100 steps, even for a linear system that the model class can represent exactly. For nonlinear or unstable dynamics, and for neural models leaving their training distribution, the growth is typically exponential. And an optimiser — a planner or an actor — will actively steer towards regions where the model is wrong in its favour. The standard defences:

- **Short horizons**: MBPO’s *k*-step branches; MPC’s replanning.
- **Ensembles**: PETS (Chua et al. 2018) trains several models. Their disagreement estimates *epistemic* uncertainty, and planning can penalise it or sample across members.
- **Value at the horizon**: plan for H steps, then add a learned V(*s*<sub>H</sub>), so the model never has to see far ahead (TD-MPC2, MuZero).
- **Value-equivalent models**: predict only what matters for decisions (reward, value), not pixels (MuZero).

## Imitation learning

**Behaviour cloning** (BC) treats demonstrations {(*s*, *a*<sub>expert</sub>)} as a supervised dataset and fits π<sub>θ</sub>(*a* ∣ *s*) by maximum likelihood. It needs no reward and no interaction, and it is the starting point of almost every real-robot and LLM system: SFT is behaviour cloning on human-written answers.

**Distribution shift.** BC is trained on the expert’s state distribution but tested on its own. A small mistake leads to a state the expert never visited, where the policy is untrained and makes larger mistakes, which lead further away. Ross & Bagnell (2010) showed that a per-step error rate ε can cost O(εT²) over a horizon T, versus O(εT) for supervised learning on i.i.d. data. Step 16’s lane-keeping experiment showed this: BC from three demonstrations left the lane 35% of the time.

Fixes:

- **DAgger** (Ross et al. 2011): run the learner, ask the expert to label the states it actually visits, aggregate, retrain. The training distribution converges to the learner’s own, restoring O(εT). It needs an expert that can be queried — a human teleoperator, a planner with privileged information, or a teacher policy (Chapter 13).
- **Noise injection (DART)**: perturb the expert during data collection so demonstrations include recoveries.
- **More diverse demonstrations** and better models: modern robot BC relies on scale and on expressive policy classes. **Action chunking** (ACT; Zhao et al. 2023) predicts the next ~50 actions at once, which reduces compounding. **Diffusion Policy** (Chi et al. 2023) models multimodal action distributions — two equally good ways to go around an obstacle — that a Gaussian would average into a crash.

**Inverse RL** infers the reward the expert is optimising, then runs RL on it. That allows improving beyond, or transferring, the expert’s behaviour. Maximum-entropy IRL (Ziebart et al. 2008) models the expert as Boltzmann-rational, π(τ) ∝ exp(R(τ)). **GAIL** (Ho & Ermon 2016) skips the explicit reward: a discriminator learns to tell expert from policy state-action pairs, and the policy is trained with RL to fool it — a GAN whose generator is an RL agent. Learning a reward model from human preferences (Chapter 15) is a close cousin of IRL.

## Offline RL

**Offline RL** learns a policy from a fixed dataset 𝒟 of transitions (*s*, *a*, *r*, *s*′) logged by some behaviour policy μ, with no further interaction. It promises RL without the risk and cost of exploration: driving logs, medical records, recommender logs, robot datasets. The data needn’t be expert, and the learned policy can beat μ by stitching together the good parts of different trajectories.

**Extrapolation error.** Off-policy algorithms like DQN and SAC fail badly offline (Fujimoto et al. 2019). Their targets query Q(*s*′, *a*′) at actions the policy *prefers*, which may be actions the data never contain. There Q is just the network’s extrapolation, and the max picks whichever extrapolation is highest. Online, a wrong optimistic value gets tested and corrected. Offline it never does, and it propagates through bootstrapping. The phenomenon in its simplest form — a one-step problem learned from a log:

```python
import numpy as np

# Offline RL in one step: a 10-armed bandit, learned only from a fixed log of 1,000 pulls.
# The behaviour policy mostly pulled arms 0-2; each other arm appears only ~14 times.
rng = np.random.default_rng(0)
true_q = np.array([0.5, 0.6, 0.4, 0.3, 0.7, 0.2, 0.1, 0.35, 0.25, 0.45])
behaviour = np.array([0.3, 0.3, 0.3] + [0.1 / 7] * 7)
methods = ["greedy on estimates", "pessimistic (LCB)", "behaviour cloning"]
value, rare = {m: [] for m in methods}, {m: [] for m in methods}
for run in range(2000):
    a = rng.choice(10, size=1000, p=behaviour)           # the logged dataset
    r = true_q[a] + rng.normal(0, 1, 1000)
    N = np.bincount(a, minlength=10)
    Q = np.bincount(a, weights=r, minlength=10) / np.maximum(N, 1)
    choice = {"greedy on estimates": Q.argmax(),
              "pessimistic (LCB)": (Q - 1.0 / np.sqrt(np.maximum(N, 1))).argmax(),   # penalise uncertainty
              "behaviour cloning": N.argmax()}                                       # copy the logger
    for m in methods:
        value[m].append(true_q[choice[m]]); rare[m].append(choice[m] >= 3)
print(f"best arm is worth {true_q.max()}, best well-covered arm {true_q[:3].max()}")
for m in methods:
    print(f"{m:20s} true value of the chosen arm {np.mean(value[m]):.3f}, picks a rarely-logged arm {np.mean(rare[m]):4.0%}")
```

```text
best arm is worth 0.7, best well-covered arm 0.6
greedy on estimates  true value of the chosen arm 0.565, picks a rarely-logged arm  84%
pessimistic (LCB)    true value of the chosen arm 0.592, picks a rarely-logged arm  46%
behaviour cloning    true value of the chosen arm 0.504, picks a rarely-logged arm   0%
```

Greedy selection on the estimates mostly picks rarely-logged arms, because with ~14 noisy samples one of them nearly always *looks* best. Sometimes it is right (arm 4 really is best), but on average it does worse than playing it safe. Behaviour cloning never takes a risk, so it is stuck at the logger’s average. **Pessimism** — subtract an uncertainty penalty before choosing — takes a rarely-logged arm only when the evidence is strong, and does best. Every offline RL algorithm is some way of being pessimistic about what the data don’t support:

| Approach | Method | Idea |
|---|---|---|
| Policy constraint | BCQ (Fujimoto et al. 2019) | Only consider actions a generative model of μ says are likely |
| | TD3+BC (Fujimoto & Gu 2021) | TD3 actor loss + a BC term: λQ(*s*, π(*s*)) − (π(*s*) − *a*)². Minimalist and strong |
| Value pessimism | CQL (Kumar et al. 2020) | Add α(𝔼<sub>a∼π</sub>[Q(*s*, *a*)] − 𝔼<sub>a∼𝒟</sub>[Q(*s*, *a*)]) to the critic loss: push down values of policy actions, push up values of data actions |
| In-sample learning | IQL (Kostrikov et al. 2022) | Never query unseen actions: fit V by expectile regression on dataset Q-values (an upper expectile approximates a max over in-distribution actions), then extract the policy by advantage-weighted regression, π ∝ μ · exp(βA) |
| Sequence modelling | Decision Transformer (Chen et al. 2021) | Train a transformer on (return-to-go, state, action) sequences; at test time condition on a high return. Supervised, simple; can’t stitch as well as TD methods |

Benchmarks are D4RL (Fu et al. 2020) and its maintained successor Minari. In practice, offline pretraining is often followed by **offline-to-online fine-tuning**. Overly pessimistic values cause an initial performance drop when interaction starts, which methods like Cal-QL calibrate away.

**The LLM connection.** RLHF learns its reward model offline from logged preferences, then optimises online. DPO (Chapter 16) is an offline method on a fixed preference dataset, and it shows the offline failure modes: it can move probability to responses that appear in neither the chosen nor the rejected set. Online and iterative DPO exist for the same reason offline-to-online RL does.

<div class="callout ml"><span class="ct">ML brain</span>You have met distribution shift in sequence models as <b>exposure bias</b>: a decoder trained with teacher forcing only sees ground-truth prefixes, then at inference must continue from its own, possibly wrong, prefixes. DAgger is the principled version of scheduled sampling. Offline RL is counterfactual learning from logged data — the same problem as off-policy evaluation for recommenders, where an inverse-propensity estimate explodes on items the logging policy rarely showed. And a world model is a learned simulator: a conditional video-prediction or next-latent model, trained exactly like any self-supervised predictor.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“A model that is accurate for one step is accurate for planning.”</span><span class="fix">Errors compound. A 0.1% error per step became a 10.0% error after 100 steps in this chapter’s example. That is why model-based methods plan over short horizons and re-plan often (MPC).</span></li><li><span class="myth">“With enough demonstrations, behaviour cloning is enough.”</span><span class="fix">Small mistakes take the clone to states the expert never visited, where it has no data and makes bigger mistakes: distribution shift. DAgger fixes this by asking the expert what to do in the states the <i>learner</i> reaches.</span></li><li><span class="myth">“Offline RL is just off-policy RL on a fixed buffer.”</span><span class="fix">An off-policy learner overestimates actions it has never seen, and offline nothing can correct them. In the offline bandit, greedy picked rare, over-rated arms 84% of the time; a pessimistic lower-confidence bound cut that to 46% and scored better (0.592 against 0.565).</span></li><li><span class="myth">“Imitation learning and RL are opposites.”</span><span class="fix">They are usually combined. Pre-training and SFT are behaviour cloning, and RL starts from that policy — in language models and in robots alike.</span></li></ul></div>

## Key Takeaways

- Learned models enable planning (MPC with CEM/MPPI), synthetic data (Dyna, MBPO), imagination training (Dreamer) and search (MuZero); they bring large gains in sample efficiency.
- Model errors compound over the rollout horizon and are actively exploited by optimisers; use short rollouts, ensembles, a learned value at the horizon, or value-equivalent models.
- Behaviour cloning is supervised learning on demonstrations; distribution shift makes its errors grow as O(εT²). DAgger, noise injection, action chunking and diffusion policies are the fixes.
- Inverse RL and GAIL recover rewards or reward-like signals from demonstrations.
- Offline RL learns from fixed logs; naive off-policy methods overestimate unseen actions (extrapolation error). Constrain the policy (BCQ, TD3+BC), penalise values (CQL), stay in-sample (IQL) or model sequences (Decision Transformer).
- RLHF reward modelling and DPO are offline learning from preference logs, with the same pitfalls.

## Check Yourself

<details class="check"><summary>Why does MPC tolerate model errors better than training a policy entirely inside the model?</summary><p>MPC replans from the real state at every step and only executes the first action, so errors are corrected after one step. A policy trained in imagination can exploit model errors over long rollouts and is never corrected until deployment.</p></details>
<details class="check"><summary>Why does behaviour cloning's error grow quadratically in the horizon?</summary><p>Each mistake moves the agent off the expert's state distribution, where the policy is less accurate, so further mistakes become more likely. Up to T steps of compounding, each costing up to T steps of reward, gives O(εT²).</p></details>
<details class="check"><summary>What does CQL's extra loss term do?</summary><p>It lowers Q-values on actions the current policy would choose and raises them on actions in the dataset. The learned Q becomes a lower bound for out-of-distribution actions, so the policy prefers actions supported by data.</p></details>
<details class="check"><summary>How does IQL avoid querying out-of-distribution actions at all?</summary><p>It fits V(s) by expectile regression on Q(s, a) for dataset actions only, and uses V(s′) in the TD target instead of maxₐ′ Q(s′, a′). The policy is then extracted by weighted regression onto dataset actions.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Integrated Architectures for Learning, Planning, and Reacting (Dyna) | Sutton, 1990 | [doi:10.1016/B978-1-55860-141-3.50030-4](https://doi.org/10.1016/B978-1-55860-141-3.50030-4) | Dyna |
| Deep RL in a Handful of Trials using Probabilistic Dynamics Models (PETS) | Chua et al., 2018 | [arXiv:1805.12114](https://arxiv.org/abs/1805.12114) | Ensembles, CEM planning |
| When to Trust Your Model: Model-Based Policy Optimization (MBPO) | Janner et al., 2019 | [arXiv:1906.08253](https://arxiv.org/abs/1906.08253) | Short branched rollouts |
| Information Theoretic MPC (MPPI) | Williams et al., 2017 | [doi:10.1109/ICRA.2017.7989202](https://doi.org/10.1109/ICRA.2017.7989202) | MPPI |
| World Models | Ha & Schmidhuber, 2018 | [arXiv:1803.10122](https://arxiv.org/abs/1803.10122) | Training in a learned latent model |
| Mastering Diverse Domains through World Models (DreamerV3) | Hafner et al., 2023/2025 | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) | Dreamer, RSSM, Minecraft diamonds |
| Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero) | Schrittwieser et al., 2020 | [arXiv:1911.08265](https://arxiv.org/abs/1911.08265) | Value-equivalent models with MCTS |
| TD-MPC2: Scalable, Robust World Models for Continuous Control | Hansen, Su & Wang, 2024 | [arXiv:2310.16828](https://arxiv.org/abs/2310.16828) | Latent MPC with learned values |
| Efficient Reductions for Imitation Learning | Ross & Bagnell, 2010 | [proceedings.mlr.press/v9/ross10a](https://proceedings.mlr.press/v9/ross10a.html) | O(εT²) compounding error |
| A Reduction of Imitation Learning to No-Regret Online Learning (DAgger) | Ross, Gordon & Bagnell, 2011 | [arXiv:1011.0686](https://arxiv.org/abs/1011.0686) | DAgger |
| DART: Noise Injection for Robust Imitation Learning | Laskey et al., 2017 | [arXiv:1703.09327](https://arxiv.org/abs/1703.09327) | Noise injection |
| Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT) | Zhao et al., 2023 | [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) | Action chunking |
| Diffusion Policy | Chi et al., 2023 | [arXiv:2303.04137](https://arxiv.org/abs/2303.04137) | Multimodal action distributions |
| Maximum Entropy Inverse Reinforcement Learning | Ziebart et al., 2008 | [AAAI 2008](https://cdn.aaai.org/AAAI/2008/AAAI08-227.pdf) | Max-ent IRL |
| Generative Adversarial Imitation Learning | Ho & Ermon, 2016 | [arXiv:1606.03476](https://arxiv.org/abs/1606.03476) | GAIL |
| Offline RL: Tutorial, Review, and Perspectives on Open Problems | Levine et al., 2020 | [arXiv:2005.01643](https://arxiv.org/abs/2005.01643) | Offline RL overview |
| Off-Policy Deep RL without Exploration (BCQ) | Fujimoto, Meger & Precup, 2019 | [arXiv:1812.02900](https://arxiv.org/abs/1812.02900) | Extrapolation error; BCQ |
| A Minimalist Approach to Offline RL (TD3+BC) | Fujimoto & Gu, 2021 | [arXiv:2106.06860](https://arxiv.org/abs/2106.06860) | TD3+BC |
| Conservative Q-Learning for Offline RL | Kumar et al., 2020 | [arXiv:2006.04779](https://arxiv.org/abs/2006.04779) | CQL |
| Offline RL with Implicit Q-Learning | Kostrikov, Nair & Levine, 2022 | [arXiv:2110.06169](https://arxiv.org/abs/2110.06169) | IQL |
| Decision Transformer | Chen et al., 2021 | [arXiv:2106.01345](https://arxiv.org/abs/2106.01345) | RL as sequence modelling |
| D4RL: Datasets for Deep Data-Driven RL | Fu et al., 2020 | [arXiv:2004.07219](https://arxiv.org/abs/2004.07219) | Offline benchmarks |
| Minari | Farama Foundation, 2024 | [minari.farama.org](https://minari.farama.org/) | Maintained offline datasets |
| Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning | Nakamoto et al., 2023 | [arXiv:2303.05479](https://arxiv.org/abs/2303.05479) | Offline-to-online |
