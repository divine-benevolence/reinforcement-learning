---
title: "Step 20 — RL & Computer Vision: CNNs That Act, and RL That Trains CNNs"
description: "Pathway step 20. Four ways RL meets vision. RL that sees: pixel augmentation (DrQ, RAD), the IMPALA encoder, pretrained encoders. RL that trains vision models on non-differentiable task rewards: SCST, hard attention, active vision. RL that designs and compresses networks: NAS, AutoAugment, AMC and HAQ. RL that aligns generative and multimodal models: diffusion RL, VLM RL, and vision-language-action models."
---

[← Back to Contents](./README.md)

# RL & Computer Vision

> **The one-sentence version:** CNNs meet reinforcement learning in four ways — as the eyes of an agent (where random-shift augmentation and a ResNet encoder are the proven tricks), as models trained directly on a metric you can’t backpropagate through, as networks whose architecture, augmentation or compression is chosen by an RL agent, and as generative and multimodal models aligned with the same policy-gradient methods used for LLMs.

{% include stepkit.html %}

*Leg F brings everything back to your own work. This step uses ideas from both worlds — the robotics leg and the training leg — so its terms carry both green and purple tags.*

<figure class="plate"><div class="fig" data-fig="visionrl"><noscript>Four quadrants: RL that sees (CNN encoders in agents); RL that trains a vision model (task rewards, SCST); RL that designs or compresses (NAS, AutoAugment, AMC, HAQ); RL that aligns generative vision (diffusion RL, VLM RL).</noscript></div><figcaption><b>Four ways RL meets vision.</b> Click each quadrant. The first belongs to the robots-and-agents world; the other three to training models.</figcaption></figure>

## 1 · RL that sees: CNNs inside agents

You already know the starting point: <span class="term" data-t="dqn">DQN</span>’s <span class="term" data-t="cnn-encoder">CNN encoder</span>. Pixel-based RL has a reputation for being far less <span class="term" data-t="sample-efficiency">sample-efficient</span> than learning from low-dimensional states such as joint angles. Around 2020 that gap mostly closed, and the main reason was embarrassingly familiar.

**Augmentation.** <dfn id="c-pixel-augmentation">Pixel augmentation</dfn> for RL means applying image augmentations to observations during training. The decisive one is the *random shift*: pad the 84 × 84 frame by 4 pixels and crop back to 84 × 84 at a random offset. DrQ (Kostrikov et al., 2020) and RAD (Laskin et al., 2020) showed that this single change let a plain model-free agent (SAC from pixels) match or beat far more complex methods on the DeepMind Control benchmarks. Colour jitter and cutout help less; aggressive augmentations that change what the task looks like can hurt. DrQ also averages the TD target over several augmented copies, which reduces its variance.

<figure class="plate"><div class="fig" data-fig="augment"><noscript>Random shift augmentation: an 84 × 84 frame is padded by 4 pixels and cropped back at a random offset; several augmented copies of the same frame are shown.</noscript></div><figcaption><b>Random shift.</b> A tiny translation, applied independently to every sample in the batch.</figcaption></figure>

```python
import numpy as np

def random_shift(obs, pad=4, rng=None):
    """DrQ/RAD augmentation: replicate-pad each image by `pad` pixels, then crop back at a random offset."""
    rng = rng or np.random.default_rng()
    n, c, h, w = obs.shape
    padded = np.pad(obs, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="edge")
    offsets = rng.integers(0, 2 * pad + 1, size=(n, 2))                # an independent shift for every sample
    out = np.stack([padded[i, :, dy:dy + h, dx:dx + w] for i, (dy, dx) in enumerate(offsets)])
    return out, offsets

frames = np.zeros((4, 3, 84, 84), dtype=np.uint8)                       # a batch of 4 RGB observations
frames[:, :, 40:44, 40:44] = 255                                        # a 4x4 "ball" at row 40, column 40
aug, offsets = random_shift(frames, rng=np.random.default_rng(0))
for i in range(4):
    rows, cols = np.nonzero(aug[i, 0])
    print(f"sample {i}: shape {aug[i].shape}, crop offset {tuple(int(o) for o in offsets[i])}, ball now at ({rows.min()}, {cols.min()})")
```

```text
sample 0: shape (3, 84, 84), crop offset (7, 5), ball now at (37, 39)
sample 1: shape (3, 84, 84), crop offset (4, 2), ball now at (40, 42)
sample 2: shape (3, 84, 84), crop offset (2, 0), ball now at (42, 44)
sample 3: shape (3, 84, 84), crop offset (0, 0), ball now at (44, 44)
```

Why does such a small change matter so much? With few samples, a CNN critic can memorise exact pixel positions and overfit its value estimates — and in RL those overfit values become the targets for the next update (Step 9’s moving target). Shifting the input forces the encoder to learn features that are stable under small translations, exactly the inductive bias you add with random crops for a classifier.

**A better encoder.** The Nature CNN is small and shallow. The <dfn id="c-impala-encoder">IMPALA encoder</dfn> (Espeholt et al., 2018) is a small ResNet: three stacks, each a 3 × 3 convolution, a 3 × 3 max-pool with stride 2, and two residual blocks, with 16, 32 and 32 channels, followed by a 256-unit dense layer. On Procgen — procedurally generated games where test levels are never seen in training — it generalises far better than the Nature CNN. Depth and residual connections matter in RL just as in classification; very large encoders, though, have proved hard to train with RL’s noisy, non-stationary targets.

<figure class="plate"><div class="fig" data-fig="impala"><noscript>The IMPALA encoder: input frames go through three stacks of convolution, max-pooling and two residual blocks (16, 32, 32 channels), then a 256-unit fully connected layer, then policy and value heads.</noscript></div><figcaption><b>The IMPALA encoder.</b> Click a block. A small ResNet, still the default pixel encoder in many RL papers.</figcaption></figure>

**Practical details that matter.** Train the encoder with the critic’s loss and stop the actor’s gradient from flowing into it (DrQ and SAC-AE do this); normalise pixels to [0, 1]; be cautious with batch normalisation, whose statistics shift as the policy’s data distribution shifts; and use the frame stacking from Step 10 when motion matters.

**Pretrained encoders.** Why learn vision from reward alone? A <dfn id="c-pretrained-encoder">pretrained encoder</dfn> is a vision backbone trained beforehand — with ImageNet labels, self-supervised objectives such as MAE, or on egocentric video with language (R3M, VC-1) — and then frozen or fine-tuned inside the agent. It is most clearly useful for <span class="term" data-t="imitation-learning">imitation learning</span> from few demonstrations, the dominant way robot manipulation policies are trained. For RL the evidence is mixed: a strong from-scratch baseline with augmentation often matches frozen generic features (Hansen et al., 2022), because the features an agent needs — precise positions, contact, its own body — are not what classification pre-training emphasises.

## 2 · RL that trains vision models: task rewards

The second quadrant is the one most like your day job. You train a vision model, but the number you really care about is not differentiable: CIDEr for captions, mAP or IoU thresholds for detection, a human rating, a downstream robot’s success rate. Cross-entropy is a surrogate for it. Treat the model as a policy and the metric as a <dfn id="c-task-reward">task reward</dfn>, and <span class="term" data-t="reinforce">REINFORCE</span> optimises the metric directly — no differentiability needed, as Step 11 showed. Pinto et al. (2023, “Tuning computer vision models with task rewards”) applied this recipe — pre-train with maximum likelihood, then fine-tune with REINFORCE on the task metric — to object detection, panoptic segmentation, colourisation and captioning, with consistent gains.

The classic instance is <dfn id="c-scst">self-critical sequence training (SCST)</dfn> (Rennie et al., 2017) for image captioning. The captioner samples a caption and is rewarded with its CIDEr score. The <span class="term" data-t="baseline">baseline</span> is the CIDEr score of the model’s own *greedy* caption — what it would say at test time. Only samples that beat the model’s current best guess are reinforced. No critic, no learned baseline, and it became the standard final stage for captioning models.

<figure class="plate"><div class="fig" data-fig="scst"><noscript>SCST: an image goes to the captioner; a sampled caption and the greedy caption are both scored with CIDEr; the advantage is the sampled caption's score minus the greedy caption's score.</noscript></div><figcaption><b>Self-critical sequence training.</b> Click a block. Swap “caption” for “answer” and “CIDEr” for “is it correct?”: GRPO’s idea, six years earlier.</figcaption></figure>

RL also trains models that decide *where to look*. With <dfn id="c-hard-attention">hard attention</dfn>, the model looks at one small glimpse of a large image at a time and chooses where to look next — a discrete, non-differentiable choice, trained with REINFORCE (the recurrent attention model of Mnih et al., 2014; hard attention in “Show, Attend and Tell”). It cuts computation on large images, because most pixels are never processed. Push the idea out into the world and you get <dfn id="c-active-vision">active vision</dfn>: an agent that controls its viewpoint — moving a camera, zooming, choosing the next view of an object — or iteratively transforms a bounding box until it fits the object, as in Caicedo and Lazebnik’s 2015 <span class="term" data-t="dqn">DQN</span> for active object localisation.

## 3 · RL that designs and compresses networks

The third quadrant uses RL as a search algorithm over design decisions. A *controller* policy emits a sequence of discrete choices; the resulting network is built and evaluated; its score is the reward.

<dfn id="c-nas">Neural architecture search (NAS)</dfn> began this way. Zoph and Le (2017) used an RNN controller trained with REINFORCE to emit CNN layer by layer — filter sizes, strides, channel counts, skip connections — with validation accuracy as the reward, using hundreds of GPUs for weeks. Later work made it practical: NASNet searched for a reusable cell; ENAS shared weights across candidates, cutting cost by about a thousand times; MnasNet put measured phone latency into the reward, and its search space produced the EfficientNet-B0 baseline. Differentiable and evolutionary methods have since largely replaced RL controllers for NAS, but the framing persists.

<dfn id="c-autoaugment">AutoAugment</dfn> (Cubuk et al., 2019) applied the same controller idea to data augmentation: it searched over policies made of image operations (rotate, shear, colour, …) with probabilities and magnitudes, rewarded by validation accuracy, trained with PPO. The learned policies improved CIFAR-10 and ImageNet. The epilogue is instructive: RandAugment (2020) found that sampling operations uniformly with just two global hyperparameters works about as well. RL search is powerful; check it against simple random search.

Closest to your own work is <dfn id="c-rl-compression">RL-driven compression</dfn>. A network’s layers differ widely in how much compression they tolerate, and the per-layer choices interact through a global budget — a sequential decision problem with a non-differentiable reward (accuracy after compression, under a latency, size or energy constraint). AMC (He et al., 2018) used a <span class="term" data-t="ddpg">DDPG</span> agent that walks through the network layer by layer and outputs a pruning ratio for each, with <span class="term" data-t="function-approximation">function approximation</span> letting it generalise across layer descriptors. HAQ (Wang et al., 2019) did the same for mixed-precision quantisation, choosing each layer’s weight and activation bit-width, with latency and energy measured on the actual hardware in the reward loop. Both found policies that beat hand-tuned uniform settings.

Here is a toy version you can run: seven layers of a ResNet-like CNN with made-up sizes and sensitivities, a budget of 4 bits per weight on average, and a softmax policy per layer trained with REINFORCE and group-normalised rewards — the GRPO trick from Step 19 applied to a network instead of a language model. Because the space is small (6⁷ configurations), the true optimum can be found by brute force for comparison:

```python
import itertools
import numpy as np

layers = {"conv1": (1.7, 2.2), "block1": (74, 0.9), "block2": (230, 0.6), "block3": (920, 0.45),
          "block4": (3700, 0.35), "block5": (4700, 0.5), "pool+fc": (513, 1.8)}   # (thousand params, sensitivity)
size = np.array([v[0] for v in layers.values()]); sens = np.array([v[1] for v in layers.values()])
CHOICES, BUDGET = np.array([2, 3, 4, 5, 6, 8]), 4.0                              # bit-widths; average-bits budget

def evaluate(bits):                                              # a made-up accuracy model: 2 bits hurts most
    acc = 76.1 - (sens * 6 * 2.0 ** (-1.5 * (bits - 2))).sum(-1)
    avg_bits = (size * bits).sum(-1) / size.sum()
    return acc, avg_bits, acc - 20 * np.maximum(0, avg_bits - BUDGET)          # reward: penalise going over budget

rng = np.random.default_rng(0)
theta = np.zeros((len(layers), len(CHOICES)))                    # one softmax policy per layer
for it in range(250):
    p = np.exp(theta) / np.exp(theta).sum(1, keepdims=True)
    acts = np.array([[rng.choice(len(CHOICES), p=p[l]) for l in range(len(layers))] for _ in range(8)])
    _, _, reward = evaluate(CHOICES[acts])                       # score a group of 8 configurations
    adv = (reward - reward.mean()) / (reward.std() + 1e-6)       # group-normalised advantages
    for a, A in zip(acts, adv):
        theta += 0.5 * A * (np.eye(len(CHOICES))[a] - p) / 8     # REINFORCE on each layer's choice

all_configs = np.array(list(itertools.product(CHOICES, repeat=len(layers))))
acc, avg, _ = evaluate(all_configs); ok = avg <= BUDGET
for name, bits in [("uniform 4-bit      ", np.full(len(layers), 4)),
                   ("RL policy (greedy) ", CHOICES[theta.argmax(1)]),
                   ("exhaustive optimum ", all_configs[ok][acc[ok].argmax()])]:
    a, v, _ = evaluate(bits)
    print(f"{name} bits {bits}  average {v:.2f} bits  accuracy {a:.2f}%")
```

```text
uniform 4-bit       bits [4 4 4 4 4 4 4]  average 4.00 bits  accuracy 71.00%
RL policy (greedy)  bits [8 8 8 5 4 3 8]  average 3.95 bits  accuracy 74.59%
exhaustive optimum  bits [8 8 6 6 3 4 6]  average 3.99 bits  accuracy 74.68%
```

The agent gains 3.6 points over uniform 4-bit at the same budget and lands within 0.1 points of the exhaustive optimum. It learns what a quantisation engineer learns by hand: keep the small, sensitive first and last layers at 8 bits — they cost almost nothing — and pay for it with low precision in the large, tolerant middle blocks. The lab runs the same search live:

<figure class="plate"><div class="fig" data-fig="haq"><noscript>Per-layer bit-widths chosen by the RL agent for a toy ResNet-like model: high precision for the first and last layers, low precision for the large middle blocks.</noscript></div><figcaption><b>A toy HAQ.</b> The policy’s per-layer choices; the same toy model as the code above.</figcaption></figure>

<div class="lab" data-lab="bitsearch" id="lab-bitsearch"></div>

In practice, use RL for compression when the decisions are many, interacting and discrete, and the reward must be *measured* (on-device latency) rather than computed from a formula; otherwise sensitivity analysis or differentiable methods are cheaper.

## 4 · RL that aligns generative and multimodal vision

The fourth quadrant is where the LLM methods of Leg E come back to vision.

<dfn id="c-diffusion-rl">Diffusion RL</dfn> treats the denoising process of a diffusion model as a multi-step decision process: each denoising step is an action from a Gaussian policy, and the finished image receives a reward — an aesthetic score, a <span class="term" data-t="reward-model">reward model</span> of human preference, a compressibility measure, or a vision-language model’s judgement of prompt alignment. DDPO (Black et al., 2023) optimises it with <span class="term" data-t="ppo">PPO</span>-style policy gradients; Diffusion-DPO (Wallace et al., 2023) adapts DPO to image preference pairs; Flow-GRPO (2025) applies GRPO to flow-matching models. Reward hacking appears here too — images that please the scorer and not people.

<dfn id="c-vlm-rl">VLM RL</dfn> applies <span class="term" data-t="grpo">GRPO</span> with verifiable rewards to vision-language models. The trick is to find visual tasks whose answers can be checked: an IoU threshold for a predicted bounding box (grounding, detection), exact-match answers for counting or visual maths, a format check for structured outputs. Visual-RFT and VLM-R1 (2025) showed that a few thousand such examples with RL can beat SFT on the same data for grounding and detection, generalising better out of domain. For a CNN or ViT practitioner this is the most direct bridge: your detection metric becomes a <span class="term" data-t="task-reward">task reward</span>, and the training loop is the GRPO loop from Step 19.

Finally, a <dfn id="c-vla">vision-language-action model (VLA)</dfn> turns a vision-language model into a robot policy: camera images and an instruction in, robot actions out — either as discrete action tokens appended to the vocabulary (RT-2, OpenVLA) or through a separate continuous action head (π0). VLAs are trained mainly by <span class="term" data-t="behavior-cloning">behaviour cloning</span> on large collections of teleoperated demonstrations; <span class="term" data-t="llm-policy">the LLM-as-a-policy</span> view makes RL fine-tuning of them natural, and it is an active research area. The two worlds of this guide meet here: a language-model policy acting in the physical world.

<div class="callout ml"><span class="ct">ML brain</span>A decision guide for your work. If the objective is differentiable, optimise it directly — RL is a high-variance last resort. Use RL when (a) the metric is non-differentiable (CIDEr, mAP, IoU thresholds, a rating, measured latency): REINFORCE with a self-critical or group baseline; (b) the decision is discrete, sequential and interacting (per-layer pruning or bit-widths, architecture choices): a controller policy, but benchmark against random search; (c) the model generates (diffusion, VLM): the Leg E toolkit, with a KL leash and an eye on reward hacking; (d) the CNN is an agent’s eyes: random-shift augmentation, an IMPALA-style ResNet, critic-only gradients into the encoder. In every case, start from a supervised or pretrained model — RL fine-tunes; it rarely trains from scratch.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>Computers that see can learn in new ways. A robot can learn by looking at the world — and it learns better if you jiggle its pictures a little, so it doesn’t memorise exactly where every pixel is. A picture-describing computer can practise and get a gold star when its description is good. A computer can even play a game of “how small can I make this other computer without making it stupid?” and get points for keeping it clever and tiny.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>RL that sees</b>: <b>pixel augmentation</b> (random shift; DrQ, RAD) is the biggest single win; the <b>IMPALA encoder</b> generalises better than the Nature CNN; <b>pretrained encoders</b> help imitation more clearly than RL.</li>
<li><b>RL that trains</b>: a non-differentiable metric becomes a <b>task reward</b>; <b>SCST</b> uses the greedy output’s score as baseline; <b>hard attention</b> and <b>active vision</b> learn where to look.</li>
<li><b>RL that designs</b>: <b>NAS</b> and <b>AutoAugment</b> controllers; <b>RL compression</b> (AMC pruning, HAQ bit-widths) with hardware-measured rewards.</li>
<li><b>RL that aligns</b>: <b>diffusion RL</b> (DDPO, Diffusion-DPO), <b>VLM RL</b> (GRPO with IoU-style verifiable rewards), and <b>VLAs</b> that act in the world.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“For the manipulation agent we use an <b data-t="impala-encoder">IMPALA encoder</b> with <b data-t="pixel-augmentation">pixel augmentation</b> — a frozen <b data-t="pretrained-encoder">pretrained encoder</b> didn’t help. On the model side, mAP is our <b data-t="task-reward">task reward</b>: <b data-t="scst">SCST</b>-style, greedy baseline. The edge team wants <b data-t="rl-compression">RL compression</b> à la HAQ, though the <b data-t="nas">NAS</b> and <b data-t="autoaugment">AutoAugment</b> history says check random search first. And the VLM group is doing <b data-t="vlm-rl">VLM RL</b> with IoU rewards — which is basically <b data-t="hard-attention">hard attention</b>, <b data-t="active-vision">active vision</b>, <b data-t="diffusion-rl">diffusion RL</b> and <b data-t="vla">VLAs</b> all wearing the same policy-gradient hat.”</p><span class="oh-who">— a computer-vision lead, summarising a planning offsite</span></div>

## Key Takeaways

- For pixel-based agents, random-shift augmentation and a small ResNet (IMPALA) encoder are the proven defaults; train the encoder through the critic.
- When the vision metric is non-differentiable, REINFORCE with a self-critical (greedy) or group baseline optimises it directly; start from a supervised model.
- RL controllers can search architectures, augmentation policies and per-layer compression settings; always compare with random search and cheaper differentiable methods.
- Diffusion models, VLMs and VLAs are post-trained with the same policy-gradient, DPO and GRPO machinery as LLMs, with the same reward-hacking caveats.

## Check Yourself

<details class="check"><summary>Why does random-shift augmentation help an RL agent learning from pixels so much?</summary><p>With limited data, a CNN critic overfits to exact pixel positions, and its overfit value estimates become the targets for later updates. Small random translations force translation-stable features and regularise the critic.</p></details>
<details class="check"><summary>In SCST, what is the baseline, and why is it a good one?</summary><p>The reward (e.g. CIDEr) of the model’s own greedy caption. It reflects how well the model currently does on that image at test time, so only sampled captions that beat it are reinforced; it needs no learned critic.</p></details>
<details class="check"><summary>Why is per-layer quantisation a natural RL problem rather than a supervised one?</summary><p>The decisions are discrete, they interact through a global budget, and the reward (accuracy after quantisation, measured latency) is not differentiable with respect to the choices.</p></details>
<details class="check"><summary>What lesson does RandAugment teach about AutoAugment?</summary><p>That an expensive RL search can sometimes be matched by a much simpler random search over a well-designed space — always benchmark against it.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>You have now met every idea in the guide. The last step is practical: how to set up an environment correctly, how to know whether training is working, how to compare runs honestly — and the two recipes this guide promised you.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Image Augmentation Is All You Need: Regularizing Deep RL from Pixels (DrQ) | Kostrikov, Yarats & Fergus, 2020 | [arXiv:2004.13649](https://arxiv.org/abs/2004.13649) | Random shift, augmented TD targets |
| Reinforcement Learning with Augmented Data (RAD) | Laskin et al., 2020 | [arXiv:2004.14990](https://arxiv.org/abs/2004.14990) | Augmentations for RL from pixels |
| Mastering Visual Continuous Control: Improved Data-Augmented RL (DrQ-v2) | Yarats, Fergus, Lazaric & Pinto, 2021 | [arXiv:2107.09645](https://arxiv.org/abs/2107.09645) | Data-augmented DDPG from pixels |
| IMPALA: Scalable Distributed Deep-RL | Espeholt et al., 2018 | [arXiv:1802.01561](https://arxiv.org/abs/1802.01561) | The IMPALA ResNet encoder |
| Leveraging Procedural Generation to Benchmark RL (Procgen) | Cobbe, Hesse, Hilton & Schulman, 2020 | [arXiv:1912.01588](https://arxiv.org/abs/1912.01588) | IMPALA encoder vs Nature CNN generalisation |
| Improving Sample Efficiency in Model-Free RL from Images (SAC-AE) | Yarats et al., 2021 | [arXiv:1910.01741](https://arxiv.org/abs/1910.01741) | Encoder trained through the critic |
| R3M: A Universal Visual Representation for Robot Manipulation | Nair et al., 2022 | [arXiv:2203.12601](https://arxiv.org/abs/2203.12601) | Pretrained encoders for robots |
| On Pre-Training for Visuo-Motor Control: Revisiting a Learning-from-Scratch Baseline | Hansen et al., 2022 | [arXiv:2212.05749](https://arxiv.org/abs/2212.05749) | Mixed evidence for frozen pretrained encoders |
| Self-critical Sequence Training for Image Captioning | Rennie et al., 2017 | [arXiv:1612.00563](https://arxiv.org/abs/1612.00563) | SCST |
| Tuning Computer Vision Models with Task Rewards | Pinto et al. / Google, 2023 | [arXiv:2302.08242](https://arxiv.org/abs/2302.08242) | REINFORCE on task metrics for detection, segmentation, captioning |
| Recurrent Models of Visual Attention | Mnih, Heess, Graves & Kavukcuoglu, 2014 | [arXiv:1406.6247](https://arxiv.org/abs/1406.6247) | Hard attention with REINFORCE |
| Show, Attend and Tell | Xu et al., 2015 | [arXiv:1502.03044](https://arxiv.org/abs/1502.03044) | Hard attention for captioning |
| Active Object Localization with Deep Reinforcement Learning | Caicedo & Lazebnik, 2015 | [arXiv:1511.06015](https://arxiv.org/abs/1511.06015) | A DQN that moves a bounding box |
| Neural Architecture Search with Reinforcement Learning | Zoph & Le, 2017 | [arXiv:1611.01578](https://arxiv.org/abs/1611.01578) | RL-controller NAS |
| Efficient Neural Architecture Search via Parameter Sharing (ENAS) | Pham et al., 2018 | [arXiv:1802.03268](https://arxiv.org/abs/1802.03268) | Weight sharing |
| MnasNet: Platform-Aware NAS for Mobile | Tan et al., 2019 | [arXiv:1807.11626](https://arxiv.org/abs/1807.11626) | Latency in the reward |
| EfficientNet | Tan & Le, 2019 | [arXiv:1905.11946](https://arxiv.org/abs/1905.11946) | The B0 baseline from NAS |
| AutoAugment: Learning Augmentation Policies from Data | Cubuk et al., 2019 | [arXiv:1805.09501](https://arxiv.org/abs/1805.09501) | RL-searched augmentation |
| RandAugment | Cubuk, Zoph, Shlens & Le, 2020 | [arXiv:1909.13719](https://arxiv.org/abs/1909.13719) | Random search matches it |
| AMC: AutoML for Model Compression and Acceleration on Mobile Devices | He et al., 2018 | [arXiv:1802.03494](https://arxiv.org/abs/1802.03494) | DDPG for per-layer pruning |
| HAQ: Hardware-Aware Automated Quantization with Mixed Precision | Wang, Liu, Lin, Lin & Han, 2019 | [arXiv:1811.08886](https://arxiv.org/abs/1811.08886) | DDPG for per-layer bit-widths, hardware in the loop |
| Training Diffusion Models with Reinforcement Learning (DDPO) | Black, Janner, Du, Kostrikov & Levine, 2023 | [arXiv:2305.13301](https://arxiv.org/abs/2305.13301) | Denoising as an MDP |
| Diffusion Model Alignment Using Direct Preference Optimization | Wallace et al., 2023 | [arXiv:2311.12908](https://arxiv.org/abs/2311.12908) | Diffusion-DPO |
| Flow-GRPO: Training Flow Matching Models via Online RL | Liu et al., 2025 | [arXiv:2505.05470](https://arxiv.org/abs/2505.05470) | GRPO for flow-matching image models |
| Visual-RFT: Visual Reinforcement Fine-Tuning | Liu et al., 2025 | [arXiv:2503.01785](https://arxiv.org/abs/2503.01785) | Verifiable IoU rewards for VLMs |
| VLM-R1: A Stable and Generalizable R1-style Large Vision-Language Model | Shen et al., 2025 | [arXiv:2504.07615](https://arxiv.org/abs/2504.07615) | GRPO for grounding and detection |
| RT-2: Vision-Language-Action Models | Brohan et al. / Google DeepMind, 2023 | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) | Actions as tokens |
| OpenVLA: An Open-Source Vision-Language-Action Model | Kim et al., 2024 | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) | An open VLA trained by behaviour cloning |
| π0: A Vision-Language-Action Flow Model for General Robot Control | Black et al. / Physical Intelligence, 2024 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) | A VLA with a continuous action expert |
| RL from pixels and RL for vision models (this guide, Chapters 19–20) | divine-benevolence, 2026 | [19_rl_from_pixels](19_rl_from_pixels.md) | The same ideas at reference depth |
