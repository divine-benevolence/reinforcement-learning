---
title: "Robot Learning & Sim-to-Real"
description: "How RL produces controllers for physical robots. The robot RL stack — observations, PD-target actions and control rates; locomotion reward design term by term; massively parallel GPU simulation; the reality gap and its sources; domain randomisation and its parameter ranges, actuator networks and system identification; teacher–student distillation, asymmetric actor-critic and rapid motor adaptation; terrain curricula; safety through action limits and constrained RL with Lagrange multipliers; manipulation, humanoids and motion priors; and real-world RL."
related:
  - { id: model-optimization, why: "Deploying small policies on embedded robot computers." }
  - { id: quantization, why: "Quantising control policies for on-board inference." }
---

[← Back to Contents](./README.md)

# Robot Learning & Sim-to-Real

> **The one-sentence version:** Modern robot controllers are trained with PPO on thousands of simulated robots in parallel, under randomised physics so that the real robot looks like just another variation, often first as a privileged teacher that sees everything and then distilled into a student that sees only what the real sensors provide.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“4,096 robots on one <b data-t="gpu-sim">GPU</b>, PPO, a terrain <b data-t="curriculum">curriculum</b>, and heavy <b data-t="domain-randomization">domain randomisation</b> on friction, mass, motor strength and latency. Train a <b data-t="privileged-learning">privileged teacher</b> with height maps, distil to a proprioceptive student, and the <b data-t="sim-to-real">sim-to-real</b> gap mostly disappears. Torque limits and a Lagrangian cost keep <b data-t="safe-exploration">exploration safe</b>.”</p><span class="oh-who">— a locomotion engineer, describing a training pipeline</span></div>

## Why simulation

A real robot generates experience in real time, wears out, falls, and needs a human to reset it. An on-policy method like PPO needs hundreds of millions of steps for a locomotion policy — years of robot time. Simulation runs thousands of robots faster than real time, resets instantly, and lets you randomise anything. The price is the **reality gap**: the simulator is wrong in ways the policy can exploit. Most of robot RL is about training in simulation so that the policy doesn’t notice when it moves to reality.

<figure class="plate"><div class="fig" data-fig="sim2real"><noscript>The sim-to-real pipeline: thousands of simulated robots with randomised physics train one policy with PPO; the policy is distilled and deployed zero-shot on the real robot.</noscript></div><figcaption><b>Sim-to-real.</b> Randomise the simulator so widely that reality is just one more sample.</figcaption></figure>

## The robot RL stack

**Observations** for a legged robot are typically **proprioceptive**: base angular velocity, the projected gravity vector (which way is down, from the IMU), joint positions and velocities, the previous action, and the command (desired forward, sideways and turning velocity). **Exteroception** — a height map around the robot from depth cameras or LiDAR — is added for rough terrain. Observations are scaled to roughly unit range and given noise during training.

**Actions** are rarely torques. The policy outputs **target joint positions**, offsets from a nominal pose scaled by about 0.25 rad. A PD controller running at a much higher rate turns them into torques:

<div class="eq" markdown="1">
<span class="eq-k">The PD controller</span>
τ = K<sub>p</sub>(*q*<sup>target</sup> − *q*) − K<sub>d</sub> *q̇*
<span class="eq-w">Torque is a spring pulling the joint towards the policy’s target angle (stiffness K<sub>p</sub>) plus a damper resisting its velocity (K<sub>d</sub>).</span>
</div>

The policy runs at 50 Hz; the PD loop at 200 Hz – 1 kHz. Position targets give the policy a stable, compliant default (output zero and the robot holds its pose), make exploration safer, and hide the fast actuator dynamics the simulator models least accurately.

**Simulation.** GPU simulators step thousands of environments in parallel on one GPU: Isaac Gym and its successor Isaac Lab (NVIDIA), MuJoCo’s JAX version MJX with MuJoCo Playground, Genesis, and Brax. Rudin et al. (2022) trained a quadruped to walk on rough terrain in about 20 minutes with PPO, 4,096 environments and 24-step rollouts. That is the template most locomotion work still follows.

## Reward design for locomotion

A locomotion reward is a weighted sum of a few task terms and many regularisers. The task terms say *what* to do: track the commanded velocity. The regularisers say *how*: smoothly, efficiently, without bouncing. Here is one in the style of the widely used legged_gym code:

```python
import numpy as np

# A legged-locomotion reward in the style of legged_gym (Rudin et al. 2022), computed per robot per step.
# Weights are multiplied by the control period dt so the episode return doesn't depend on the step rate.
dt = 0.02                                                    # policy runs at 50 Hz
W = dict(track_lin_vel=1.0, track_ang_vel=0.5, lin_vel_z=-2.0, ang_vel_xy=-0.05, torques=-1e-5,
         dof_acc=-2.5e-7, action_rate=-0.01, feet_air_time=1.0, collision=-1.0)

def reward(s, sigma=0.25):
    terms = {
        "track_lin_vel": np.exp(-np.sum((s["cmd_vxy"] - s["base_vxy"]) ** 2) / sigma),   # follow the command
        "track_ang_vel": np.exp(-(s["cmd_wz"] - s["base_wz"]) ** 2 / sigma),
        "lin_vel_z":     s["base_vz"] ** 2,                                  # no bouncing
        "ang_vel_xy":    np.sum(s["base_wxy"] ** 2),                         # no rolling or pitching
        "torques":       np.sum(s["torque"] ** 2),                           # energy
        "dof_acc":       np.sum(s["joint_acc"] ** 2),                        # smooth joints
        "action_rate":   np.sum((s["action"] - s["last_action"]) ** 2),      # smooth commands
        "feet_air_time": np.sum((s["air_time"] - 0.5) * s["first_contact"]), # take real steps
        "collision":     float(s["thigh_contacts"]),                         # don't kneel
    }
    return {k: W[k] * v * dt + 0.0 for k, v in terms.items()}

rng = np.random.default_rng(0)
state = dict(cmd_vxy=np.array([1.0, 0.0]), base_vxy=np.array([0.9, 0.05]), cmd_wz=0.0, base_wz=0.1,
             base_vz=0.05, base_wxy=np.array([0.2, 0.1]), torque=rng.normal(0, 10, 12),
             joint_acc=rng.normal(0, 200, 12), action=rng.normal(0, 0.5, 12), last_action=rng.normal(0, 0.5, 12),
             air_time=np.array([0.0, 0.6, 0.0, 0.0]), first_contact=np.array([0, 1, 0, 0]), thigh_contacts=0)
r = reward(state)
for k, v in sorted(r.items(), key=lambda kv: -abs(kv[1])):
    print(f"  {k:14s} {v:+.5f}")
print(f"  {'total':14s} {sum(r.values()):+.5f}   (x 50 steps/s = {50 * sum(r.values()):+.2f} per second of walking)")
```

```text
  track_lin_vel  +0.01902
  track_ang_vel  +0.00961
  dof_acc        -0.00233
  feet_air_time  +0.00200
  action_rate    -0.00123
  torques        -0.00012
  lin_vel_z      -0.00010
  ang_vel_xy     -0.00005
  collision      +0.00000
  total          +0.02681   (x 50 steps/s = +1.34 per second of walking)
```

Three design habits are visible. Tracking terms use exp(−error²/σ), which is bounded and gives a gradient everywhere, instead of a raw negative error that can dominate. Weights span seven orders of magnitude, because the raw terms do too (joint accelerations are in the hundreds of rad/s², so their squares are huge). Every term is scaled by *dt*. In practice you print a breakdown like this one for a typical state and adjust weights until the task terms dominate but the regularisers aren’t negligible. **Feet air time** is the classic “shaping” term: without it, policies learn to shuffle with tiny, fast steps that don’t transfer to hardware.

## Crossing the reality gap

The gap has identifiable sources: actuator dynamics (motor bandwidth, gear backlash, torque–speed limits), **latency** between sensing and acting, friction and restitution, mass and inertia errors, sensor noise and bias, and terrain the simulator never generated. The tools:

**Domain randomisation** (Tobin et al. 2017; Peng et al. 2018) trains across a distribution of simulators so the policy must work in all of them. Typical ranges for a quadruped:

| Parameter | Typical range | Why |
|---|---|---|
| Ground friction | 0.25 – 1.75 | Floors, grass, ice |
| Added base mass | −1 to +3 kg | Payloads, battery, modelling error |
| Motor strength | 80 – 120% of nominal | Motor variation, battery voltage |
| PD gains | ±20% | Actuator model error |
| Latency | 0 – 20 ms | Communication and computation delays |
| External pushes | Random velocity impulses every few seconds | Robustness |
| Observation noise | Per-channel Gaussian | IMU and encoder noise |
| Terrain | Slopes, stairs, rough ground, curriculum-scheduled | Generalisation |

Randomise too little and reality falls outside the training distribution. Randomise too much and the policy becomes conservative or fails to learn. Step 15’s experiment showed both halves: gains tuned for the nominal simulator fell apart on robots with different latency, and gains tuned across a randomised range held up everywhere. **Automatic domain randomisation** (ADR; OpenAI et al. 2019) widens each range automatically whenever the policy masters the current one — the method behind the Rubik’s-cube-solving robot hand.

<div class="lab" data-lab="domainrand" id="lab-domainrand"></div>

**System identification and actuator networks.** Instead of (or as well as) randomising, make the simulator more accurate. Hwangbo et al. (2019) trained an **actuator network** on real motor data — position error and velocity history in, torque out — and used it inside the simulator. That closed most of ANYmal’s actuator gap.

**Teacher–student distillation.** A policy that can only see proprioception has to *infer* the terrain and its own dynamics from history — a hard RL problem. So train in two stages (Lee et al. 2020):

1. A **teacher** is trained with RL on privileged information available only in simulation: true friction, terrain heights, contact states, body velocity.
2. A **student** that sees only real sensor history (a window of past observations, processed by a temporal CNN, GRU or transformer) is trained by supervised learning to imitate the teacher’s actions — with DAgger (Chapter 12), on the student’s own state distribution.

<figure class="plate"><div class="fig" data-fig="teacher"><noscript>Teacher–student training: a teacher with privileged simulator state is trained by RL; a student with only sensor history learns to imitate it with DAgger; the student is deployed.</noscript></div><figcaption><b>Teacher and student.</b> RL solves the easy, fully observed problem; supervised learning transfers the skill to the robot’s real senses.</figcaption></figure>

Related designs: the **asymmetric actor-critic** gives only the *critic* privileged state — the critic is discarded at deployment, so it may as well cheat. **Rapid motor adaptation** (RMA; Kumar et al. 2021) trains an adaptation module that estimates a latent encoding of the environment parameters from recent history, online, in a fraction of a second.

**Curricula.** Hard terrain from the start gives no learning signal. A **terrain curriculum** promotes each robot to harder terrain when it walks far enough, and demotes it when it fails. Command curricula widen the range of commanded speeds the same way. Curricula and ADR are the same idea: keep the task at the edge of competence.

## Safety

Exploration on hardware must not break the robot or its surroundings. Layers of protection:

- **Action-space design**: PD targets, joint and torque limits, action smoothing (low-pass filters, rate penalties).
- **Termination**: end episodes on unsafe states (body contact, extreme tilt) — in simulation this costs nothing.
- **Constrained RL**: formalise safety as a *constrained MDP* — maximise reward subject to expected cumulative cost ≤ *d*. The Lagrangian method alternates an RL step on *r* − λ*c* with a dual step that raises λ while the constraint is violated and lowers it when it is satisfied:

```python
import numpy as np

# Constrained RL with a Lagrange multiplier. Three actions: the better-paying ones are riskier.
#   maximise E[reward] + entropy bonus   subject to   E[cost] <= 0.6
reward, cost, limit, tau = np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.5, 1.5]), 0.6, 0.2
lam = 0.0
for it in range(1, 301):
    z = (reward - lam * cost) / tau                         # inner loop: the best entropy-regularised
    p = np.exp(z - z.max()); p /= p.sum()                   # policy for the current penalty lambda
    lam = max(0.0, lam + 0.5 * (p @ cost - limit))          # outer loop: raise lambda while violated
    if it in (1, 5, 20, 50, 300):
        print(f"iter {it:3d}: lambda {lam:.3f}  P(actions) {np.round(p, 3)}  "
              f"E[reward] {p @ reward:.3f}  E[cost] {p @ cost:.3f}")
```

```text
iter   1: lambda 0.447  P(actions) [0.    0.007 0.993]  E[reward] 2.993  E[cost] 1.493
iter   5: lambda 1.261  P(actions) [0.098 0.68  0.222]  E[reward] 2.124  E[cost] 0.673
iter  20: lambda 1.297  P(actions) [0.123 0.715 0.162]  E[reward] 2.038  E[cost] 0.600
iter  50: lambda 1.297  P(actions) [0.123 0.715 0.162]  E[reward] 2.038  E[cost] 0.600
iter 300: lambda 1.297  P(actions) [0.123 0.715 0.162]  E[reward] 2.038  E[cost] 0.600
```

Unconstrained, the policy goes almost entirely for the risky, high-paying action. The multiplier climbs until the expected cost sits exactly at the limit of 0.6, and then stays put. That is the best (entropy-regularised) policy among those that respect the constraint — and no penalty weight had to be tuned by hand. In deep RL the inner loop is a PPO update rather than an exact solution, so λ tends to oscillate. PID Lagrangian methods (Stooke et al. 2020) damp the oscillation, and Safety-Gymnasium provides benchmarks. Shielding (projecting unsafe actions onto safe ones with a known model) and control barrier functions give hard guarantees where a model is available.

## Manipulation, humanoids and the real world

- **Dexterous manipulation** was the first showcase of large-scale sim-to-real: OpenAI’s Dactyl (2018–2019) reoriented objects and solved a Rubik’s cube with a five-fingered hand using PPO, a recurrent policy, and ADR. DeXtreme (2023) reproduced it with GPU simulation on cheaper hardware.
- **Natural motion**: rather than hand-tuning regularisers, reward similarity to motion-capture clips (**DeepMimic**, Peng et al. 2018), or learn a style reward with a discriminator (**adversarial motion priors**, AMP, Peng et al. 2021) — GAIL (Chapter 12) applied to motion style.
- **Humanoids**: since 2023–2024, humanoid locomotion and whole-body control have followed the quadruped recipe: PPO in Isaac Lab or MuJoCo Playground, randomisation, teacher–student, often with motion-imitation rewards.
- **Real-world RL**: for contact-rich manipulation that simulators model poorly, RL can run on the real robot if it is sample-efficient enough. SERL and HIL-SERL (2024) combine SAC-style off-policy learning, a few demonstrations in the replay buffer (RLPD), a learned success classifier as the reward, and human interventions, reaching near-perfect success on assembly tasks in 1–2 hours of real training.
- **RL on top of imitation**: large behaviour-cloned and vision-language-action policies (Chapter 20) are increasingly fine-tuned with RL — residual policies, or PPO/GRPO on the action tokens — to push success rates from “usually” to “nearly always”.

<div class="callout ml"><span class="ct">ML brain</span>Domain randomisation is data augmentation for dynamics: instead of random crops and colour jitter on images, you jitter friction, mass and latency, so the policy learns invariance to them. Teacher–student is knowledge distillation where the teacher has extra input features rather than extra parameters, and DAgger plays the role of distilling on the student's own outputs (as on-policy distillation does for LLMs). And deploying the policy is an edge-inference problem: a 3-layer MLP at 50 Hz on an embedded CPU or Jetson, where quantisation and latency budgets matter.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“Sim-to-real fails because the simulator is inaccurate, so build a perfect simulator.”</span><span class="fix">No simulator is perfect. Domain randomisation trains across a range of physics, so the real robot is just one more sample from the range the policy already handles.</span></li><li><span class="myth">“The policy commands motor torques directly.”</span><span class="fix">Locomotion policies usually output joint-position targets at 50 Hz or so. A PD controller turns them into torques at a much higher rate, which makes learning easier and safer.</span></li><li><span class="myth">“The privileged teacher runs on the robot.”</span><span class="fix">The teacher sees simulator-only information such as friction and terrain heights, so it cannot run on hardware. A student that sees only real sensors learns to imitate it, and only the student is deployed.</span></li><li><span class="myth">“Safety is just a penalty in the reward.”</span><span class="fix">A penalty weight has to be re-tuned for every task. Constrained RL sets a cost budget and learns the weight (a Lagrange multiplier) instead: in this chapter it settled at λ ≈ 1.30, which held the expected cost exactly at the limit of 0.6.</span></li></ul></div>

## Key Takeaways

- Robot policies are trained in massively parallel GPU simulation with PPO; real-robot RL is reserved for tasks simulators model poorly.
- Observations are mostly proprioceptive (plus height maps for terrain); actions are PD joint-position targets at about 50 Hz.
- Locomotion rewards combine bounded tracking terms with many small regularisers; weights must balance terms with very different raw scales, and print-outs of the breakdown guide tuning.
- Domain randomisation (friction, mass, motor strength, latency, pushes, noise, terrain) makes reality one more sample; actuator networks and system identification shrink the gap directly.
- Teacher–student distillation, asymmetric critics and RMA let RL use privileged simulator information without needing it at deployment; curricula keep training at the edge of competence.
- Constrained RL with a Lagrange multiplier turns safety limits into an automatically weighted penalty.

## Check Yourself

<details class="check"><summary>Why do locomotion policies output joint-position targets instead of torques?</summary><p>A PD controller around the targets gives a stable default (zero output holds the pose), handles fast actuator dynamics the simulator models poorly, makes random exploration safer, and lets the policy run at a low rate (50 Hz) while the PD loop runs fast.</p></details>
<details class="check"><summary>What can go wrong if domain-randomisation ranges are too wide?</summary><p>The policy must work across implausible physics, so it becomes overly conservative or fails to learn at all; the task may become impossible in parts of the range. Curricula and ADR widen ranges gradually instead.</p></details>
<details class="check"><summary>Why does the student in teacher–student training use DAgger rather than plain behaviour cloning?</summary><p>The student's imperfect actions take it to states the teacher's trajectories never visited. Querying the teacher on the student's own trajectories trains it where it actually goes, avoiding compounding distribution shift.</p></details>
<details class="check"><summary>In the Lagrangian method, what happens to λ when the constraint is comfortably satisfied?</summary><p>The dual step lowers it (down to zero), so the policy is free to pursue reward until the constraint becomes active again.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Learning to Walk in Minutes Using Massively Parallel Deep RL | Rudin et al., 2022 | [arXiv:2109.11978](https://arxiv.org/abs/2109.11978) | legged_gym; reward terms; terrain curriculum; 4,096 environments |
| legged_gym | Rudin et al. (ETH RSL), 2021 | [github.com/leggedrobotics/legged_gym](https://github.com/leggedrobotics/legged_gym) | Reward weights and scales |
| Isaac Gym: High Performance GPU-Based Physics Simulation for Robot Learning | Makoviychuk et al., 2021 | [arXiv:2108.10470](https://arxiv.org/abs/2108.10470) | GPU simulation |
| Isaac Lab | NVIDIA, 2024 | [github.com/isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab) | Current GPU robot-learning framework |
| MuJoCo Playground | Zakka et al., 2025 | [arXiv:2502.08844](https://arxiv.org/abs/2502.08844) | MJX-based GPU simulation and sim-to-real |
| Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World | Tobin et al., 2017 | [arXiv:1703.06907](https://arxiv.org/abs/1703.06907) | Domain randomisation |
| Sim-to-Real Transfer of Robotic Control with Dynamics Randomization | Peng et al., 2018 | [arXiv:1710.06537](https://arxiv.org/abs/1710.06537) | Dynamics randomisation |
| Solving Rubik's Cube with a Robot Hand | OpenAI et al., 2019 | [arXiv:1910.07113](https://arxiv.org/abs/1910.07113) | Automatic domain randomisation |
| Learning Agile and Dynamic Motor Skills for Legged Robots | Hwangbo et al., 2019 | [arXiv:1901.08652](https://arxiv.org/abs/1901.08652) | Actuator networks |
| Learning Quadrupedal Locomotion over Challenging Terrain | Lee et al., 2020 | [arXiv:2010.11251](https://arxiv.org/abs/2010.11251) | Teacher–student with privileged information |
| Asymmetric Actor Critic for Image-Based Robot Learning | Pinto et al., 2018 | [arXiv:1710.06542](https://arxiv.org/abs/1710.06542) | Asymmetric actor-critic |
| RMA: Rapid Motor Adaptation for Legged Robots | Kumar et al., 2021 | [arXiv:2107.04034](https://arxiv.org/abs/2107.04034) | Online adaptation module |
| Constrained Policy Optimization | Achiam et al., 2017 | [arXiv:1705.10528](https://arxiv.org/abs/1705.10528) | Constrained MDPs in deep RL |
| Responsive Safety in RL by PID Lagrangian Methods | Stooke, Achiam & Abbeel, 2020 | [arXiv:2007.03964](https://arxiv.org/abs/2007.03964) | Damping Lagrange-multiplier oscillation |
| Safety-Gymnasium | Ji et al., 2023 | [arXiv:2310.12567](https://arxiv.org/abs/2310.12567) | Safe RL benchmarks |
| DeepMimic | Peng et al., 2018 | [arXiv:1804.02717](https://arxiv.org/abs/1804.02717) | Motion-imitation rewards |
| AMP: Adversarial Motion Priors | Peng et al., 2021 | [arXiv:2104.02180](https://arxiv.org/abs/2104.02180) | Learned style rewards |
| DeXtreme: Transfer of Agile In-hand Manipulation from Simulation to Reality | Handa et al., 2023 | [arXiv:2210.13702](https://arxiv.org/abs/2210.13702) | GPU-sim dexterous manipulation |
| SERL: A Software Suite for Sample-Efficient Robotic RL | Luo et al., 2024 | [arXiv:2401.16013](https://arxiv.org/abs/2401.16013) | Real-world RL |
| Precise and Dexterous Robotic Manipulation via Human-in-the-Loop RL (HIL-SERL) | Luo et al., 2024 | [arXiv:2410.21845](https://arxiv.org/abs/2410.21845) | Human interventions in real-world RL |
| Efficient Online RL with Offline Data (RLPD) | Ball et al., 2023 | [arXiv:2302.02948](https://arxiv.org/abs/2302.02948) | Demonstrations in the replay buffer |
