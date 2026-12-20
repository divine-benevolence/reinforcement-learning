---
title: "Step 15 — Sim-to-Real: Robots in the Real World"
description: "Pathway step 15. Real robots are slow, fragile and expensive to explore with, so policies are trained in simulation and transferred. The reality gap, GPU-parallel simulation, domain randomisation, privileged teacher–student learning, curricula, and safe exploration — the recipe behind learned legged locomotion and dexterous hands."
---

[← Back to Contents](./README.md)

# Sim-to-Real: Robots in the Real World

> **The one-sentence version:** Train in a simulator where thousands of robots can fall over safely in parallel, randomise the simulator’s physics so the real world looks like just one more variation, let a “teacher” that can see everything train a “student” that only has real sensors, and the policy can work on hardware the first time it is switched on.

{% include stepkit.html %}

## Why not just train on the robot?

Step 10 noted DQN’s appetite: tens of millions of frames per game. Even sample-efficient <span class="term" data-t="sac">SAC</span> needs hours of interaction for a simple gait. On a real robot every sample takes real time, batteries run down, people have to reset the robot after each fall, and an exploring policy will try violent motions that break gears. Poor <span class="term" data-t="sample-efficiency">sample efficiency</span> is a compute bill in simulation; on hardware it is a schedule and a repair bill.

So the dominant approach is to train in a simulator such as <span class="term" data-t="mujoco">MuJoCo</span> and then transfer: <dfn id="c-sim-to-real">sim-to-real</dfn>. The catch is the *reality gap*. No simulator is exact: friction is approximate, motors have unmodelled dynamics and delays, masses differ from the CAD model, sensors are noisy, cameras see real lighting rather than rendered lighting. A policy that is optimal for the simulator can exploit its mistakes and fail on hardware.

## Thousands of robots on one GPU

The first enabler is speed. <dfn id="c-gpu-sim">GPU-parallel simulation</dfn> — NVIDIA’s Isaac Gym and Isaac Lab, MuJoCo’s MJX, Google’s Brax — steps thousands of robot instances at once on one GPU, with observations and rewards staying on the GPU next to the policy network. It is a <span class="term" data-t="vectorized-env">vectorised environment</span> taken to the extreme. In 2022, Rudin and colleagues trained a quadruped to walk on rough terrain in about twenty minutes of wall-clock time on a single GPU, with 4,096 robots in parallel — years of experience compressed into minutes. With that much cheap data, simple on-policy <span class="term" data-t="ppo">PPO</span> is the usual algorithm.

<figure class="plate"><div class="fig" data-fig="sim2real"><noscript>The sim-to-real pipeline: massively parallel simulation, domain randomisation, training with PPO, and zero-shot deployment on a real robot.</noscript></div><figcaption><b>The sim-to-real recipe.</b> Click each block. Most learned legged locomotion today follows this pipeline.</figcaption></figure>

## Randomise the world

If you can’t make the simulator match reality exactly, make it *vary*. <dfn id="c-domain-randomization">Domain randomisation</dfn> samples new physics parameters every episode — masses, friction, motor strength, latency, sensor noise, terrain, and for camera-based policies textures, lighting and camera pose. The policy is optimised for its average performance across that whole family of simulators. If the real robot’s parameters fall inside the family, the real world is just another sample, and the policy has already learned to cope with it. The price is some caution: a policy that must work everywhere is a little worse than a specialist anywhere.

The experiment below makes that concrete with a two-number controller standing in for a policy. A simple position controller pushes a block to a target. One version is tuned on a single, nominal simulator — no motor delay. The other is tuned on sixty randomly drawn simulators with different friction, motor strength and delay. Then both are tested on three “real robots” that the tuning never saw:

```python
import numpy as np

def episode(kp, kd, friction, strength, delay, T=80):
    """A block pushed towards x = 1 by a PD controller. Returns the mean distance from the target."""
    x = v = 0.0; cost = 0.0; queue = [0.0] * delay
    for t in range(T):
        queue.append(np.clip(kp * (1 - x) - kd * v, -1, 1))   # the controller's command
        a = queue.pop(0)                                       # the motor applies the command from `delay` steps ago
        v = (1 - friction) * v + 0.1 * strength * a
        x = x + v
        cost += abs(1 - x)
    return cost / T

gains = [(kp, kd) for kp in np.linspace(0.1, 6, 60) for kd in np.linspace(0, 12, 25)]
rng = np.random.default_rng(0)
nominal = (0.1, 1.0, 0)                                        # friction, motor strength, delay
randomised = [(rng.uniform(0.02, 0.3), rng.uniform(0.5, 2.0), int(rng.integers(0, 4))) for _ in range(60)]

tuned_nominal = min(gains, key=lambda g: episode(*g, *nominal))
tuned_random = min(gains, key=lambda g: np.mean([episode(*g, *sim) for sim in randomised]))

real_robots = [(0.05, 1.6, 2), (0.2, 0.7, 3), (0.1, 1.0, 1)]  # parameters the tuning never saw
for name, g in [("tuned on one simulator      ", tuned_nominal), ("tuned on randomised physics ", tuned_random)]:
    real = "  ".join(f"{episode(*g, *robot):.3f}" for robot in real_robots)
    print(f"{name}: gains {np.round(g, 1)}  error in the nominal sim {episode(*g, *nominal):.3f} | on real robots {real}")
```

```text
tuned on one simulator      : gains [5.8 8.5]  error in the nominal sim 0.028 | on real robots 1.861  0.529  0.231
tuned on randomised physics : gains [0.3 1.5]  error in the nominal sim 0.099 | on real robots 0.091  0.169  0.100
```

The specialist is the best controller in its own simulator and the worst on every real robot: its aggressive gains rely on there being no motor delay, and with delay they make the block oscillate. The randomised controller gives up some performance in the nominal simulator and is robust everywhere. The lab lets you move the box of randomised parameters and the real robot around:

<div class="lab" data-lab="domainrand" id="lab-domainrand"></div>

In a real MuJoCo environment, randomisation is a few lines at every reset:

```python
# no-run: randomising MuJoCo physics at each reset (illustrative)
env = gym.make("HalfCheetah-v5")
model = env.unwrapped.model                                    # the live MuJoCo model
nominal_friction, nominal_mass = model.geom_friction.copy(), model.body_mass.copy()

def reset_randomised(rng):
    model.geom_friction[:] = nominal_friction * rng.uniform(0.5, 1.5)
    model.body_mass[:] = nominal_mass * rng.uniform(0.8, 1.2, size=nominal_mass.shape)
    return env.reset()
```

Famous examples: Tobin et al. (2017) trained a CNN object detector only on simulated images with random textures and lighting, and it located real objects to within a few centimetres; OpenAI’s robot hand solved a Rubik’s cube in 2019 with *automatic* domain randomisation, which widens each parameter’s range whenever the policy masters the current one.

## A teacher that can see everything

In a simulator, the agent could know things a real robot never can: the exact height of the terrain under each foot, the friction coefficient, the contact forces. A policy given that information learns much faster — but it cannot run on the real robot, whose <span class="term" data-t="observation">observations</span> are only joint encoders, an inertial sensor, perhaps a camera.

<dfn id="c-privileged-learning">Privileged learning</dfn> splits the problem in two. A **teacher** policy is trained with RL using the privileged simulator state. Then a **student** policy, which sees only realistic sensor inputs plus a short history of them, is trained by supervised learning to reproduce the teacher’s actions. RL happens where it is easy; the deployable policy is learned by imitation.

<figure class="plate"><div class="fig" data-fig="teacher"><noscript>Teacher–student training: a teacher policy uses privileged simulator information and is trained with RL; a student policy uses only proprioception and history and is trained to copy the teacher.</noscript></div><figcaption><b>Teacher–student (privileged) learning.</b> Click a block. The student learns to infer what the teacher could see.</figcaption></figure>

The student, forced to act like a teacher who knew the terrain, learns to *infer* the terrain from how its own legs have been moving — implicit system identification. This is how Lee et al. (2020) got ANYmal walking over rough terrain outdoors, and the idea behind RMA (rapid motor adaptation; Kumar et al., 2021).

## Easy first, hard later

A robot asked to climb stairs from the start will almost never succeed by chance, so it gets almost no learning signal — a <span class="term" data-t="sparse-reward">sparse-reward</span> problem. A <dfn id="c-curriculum">curriculum</dfn> orders the tasks from easy to hard: flat ground first, then gentle slopes, then stairs, with each robot promoted to harder terrain once it succeeds and demoted if it fails. Automatic domain randomisation is a curriculum over randomisation width. The same idea appears in training models: ordering data from easy to hard, or filtering RL prompts to those the model sometimes, but not always, gets right (Step 19).

## Exploring without breaking things

Finally, some exploration must happen in the real world: fine-tuning, or tasks no simulator models well. <dfn id="c-safe-exploration">Safe exploration</dfn> is the set of techniques for learning without catastrophic actions while you do: hard limits on joint torques and velocities, a safety layer or “shield” that overrides dangerous actions, constrained RL (maximise reward subject to an expected-cost budget, as in constrained MDPs and CPO), recovery policies that take over near the edge, and — most of all — doing the risky part of learning in simulation first. The same concern, in a different form, drives the KL leash on language models in Step 17: don’t let exploration take the policy somewhere unrecoverable.

<div class="callout ml"><span class="ct">ML brain</span>Domain randomisation is data augmentation for physics: you train under a distribution of conditions wide enough that the test condition — reality — falls inside its support, exactly the reasoning behind colour jitter and random crops for domain shift. Automatic domain randomisation is RandAugment with an adaptive magnitude. Teacher–student learning is knowledge distillation from a model with privileged inputs (Vapnik’s “learning using privileged information”), the same structure as distilling a multi-view or depth-aware teacher into an RGB-only student for deployment.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>Before a pilot flies a real plane, they practise in a flight simulator, where crashing doesn’t hurt anyone. A clever trick: make the simulator a bit different every time — windy, icy, heavy, light — so when the real plane feels a little different from the simulator, the pilot has already practised something like it.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>Sim-to-real</b>: train in simulation, deploy on hardware; the challenge is the reality gap.</li>
<li><b>GPU-parallel simulation</b> runs thousands of robots at once; with that much data, PPO is the usual choice.</li>
<li><b>Domain randomisation</b> trains across a family of simulators so reality is just another sample — robust, slightly less aggressive.</li>
<li><b>Privileged learning</b>: an RL teacher with perfect simulator state, a supervised student with real sensors.</li>
<li>A <b>curriculum</b> orders tasks from easy to hard; <b>safe exploration</b> keeps real-world learning from breaking things.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Our <b data-t="sim-to-real">sim-to-real</b> pipeline is the standard one: 4,096 quadrupeds in a <b data-t="gpu-sim">GPU sim</b>, PPO, heavy <b data-t="domain-randomization">domain randomisation</b> on friction, mass and latency, and a terrain <b data-t="curriculum">curriculum</b>. The deployable policy is the student from <b data-t="privileged-learning">privileged learning</b>. On hardware, we only fine-tune behind a torque limit — <b data-t="safe-exploration">safe exploration</b> is not optional when the robot costs as much as a car.”</p><span class="oh-who">— a legged-robotics lead, at a lab tour</span></div>

## Key Takeaways

- Real-world samples are slow, costly and dangerous; simulation is cheap but wrong in ways a policy can exploit.
- GPU simulators make on-policy RL practical at the scale of thousands of parallel robots.
- Randomising physics (and visuals) trades a little peak performance for robustness to whatever reality turns out to be.
- Teacher–student learning puts RL where information is perfect and imitation where the robot must run.
- Curricula make sparse problems learnable; safe exploration bounds what learning on hardware can do.

## Check Yourself

<details class="check"><summary>In the experiment, why does the controller tuned on the nominal simulator fail on the real robots?</summary><p>Its high gains are optimal only when commands take effect immediately. With motor delay they overshoot and oscillate. It exploited a property of its one simulator that reality doesn’t share.</p></details>
<details class="check"><summary>What does a domain-randomised policy give up?</summary><p>Peak performance on any single setting. It must be safe across the whole randomised family, so it acts more conservatively than a specialist would.</p></details>
<details class="check"><summary>Why train the student by supervised learning rather than by RL?</summary><p>The teacher already knows the right action in every state, so the student gets a dense, exact label at every step — far easier than discovering good actions through reward with noisy, partial observations.</p></details>
<details class="check"><summary>Give one way a curriculum helps with sparse rewards.</summary><p>It starts with tasks where success happens by chance often enough to produce a learning signal, then raises difficulty as the policy improves, so the signal never disappears.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>Every method so far learns by trial and error from reward alone. Step 16 asks what else can help: a learned model of the world to plan or imagine with, demonstrations from an expert, or a fixed log of past data.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World | Tobin et al., 2017 | [arXiv:1703.06907](https://arxiv.org/abs/1703.06907) | Visual domain randomisation |
| Sim-to-Real Transfer of Robotic Control with Dynamics Randomization | Peng, Andrychowicz, Zaremba & Abbeel, 2018 | [arXiv:1710.06537](https://arxiv.org/abs/1710.06537) | Dynamics randomisation |
| Solving Rubik’s Cube with a Robot Hand | OpenAI et al., 2019 | [arXiv:1910.07113](https://arxiv.org/abs/1910.07113) | Automatic domain randomisation |
| Isaac Gym: High Performance GPU-Based Physics Simulation for Robot Learning | Makoviychuk et al., 2021 | [arXiv:2108.10470](https://arxiv.org/abs/2108.10470) | GPU-parallel simulation |
| Brax | Freeman et al., 2021 | [arXiv:2106.13281](https://arxiv.org/abs/2106.13281) | Differentiable, accelerator-based simulation |
| Learning to Walk in Minutes Using Massively Parallel Deep RL | Rudin, Hoeller, Reist & Hutter, 2022 | [arXiv:2109.11978](https://arxiv.org/abs/2109.11978) | 4,096 robots on one GPU, terrain curriculum |
| Learning Quadrupedal Locomotion over Challenging Terrain | Lee et al., 2020 | [arXiv:2010.11251](https://arxiv.org/abs/2010.11251) | Teacher–student privileged learning |
| RMA: Rapid Motor Adaptation for Legged Robots | Kumar, Fu, Pathak & Malik, 2021 | [arXiv:2107.04034](https://arxiv.org/abs/2107.04034) | Adaptation from proprioceptive history |
| Learning by Cheating | Chen, Zhou, Koltun & Krähenbühl, 2019 | [arXiv:1912.12294](https://arxiv.org/abs/1912.12294) | Privileged agent distilled to a sensorimotor agent |
| Curriculum Learning | Bengio, Louradour, Collobert & Weston, 2009 | [doi:10.1145/1553374.1553380](https://doi.org/10.1145/1553374.1553380) | Curricula |
| Constrained Policy Optimization | Achiam, Held, Tamar & Abbeel, 2017 | [arXiv:1705.10528](https://arxiv.org/abs/1705.10528) | Constrained RL for safe exploration |
| A Comprehensive Survey on Safe Reinforcement Learning | García & Fernández, 2015 | [JMLR 16](https://jmlr.org/papers/v16/garcia15a.html) | Safe exploration methods |
| Robot learning (this guide, Chapter 13) | divine-benevolence, 2026 | [13_robot_learning](13_robot_learning.md) | The same ideas at reference depth |
