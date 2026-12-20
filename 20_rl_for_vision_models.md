---
title: "RL for Vision Models"
description: "RL as a tool for training, designing, compressing and aligning vision models — the techniques with a track record. Why a model trained on a surrogate loss can miss the metric, shown on ambiguous boxes; task-reward fine-tuning and self-critical sequence training; hard attention, active vision and models that zoom; NAS, AutoAugment, AMC and HAQ, and an honest comparison with random search and a greedy heuristic; diffusion RL (DDPO, Diffusion-DPO, Flow-GRPO) and its reward hacking; GRPO for vision-language models with IoU rewards and their traps; vision-language-action models; and a decision guide."
related:
  - { id: object-detection, why: "Detection models and their metrics." }
  - { id: od-iou, why: "IoU in detail — the reward in grounding RL." }
  - { id: od-metrics, why: "mAP and why it is not differentiable." }
  - { id: quant-mixed, why: "Mixed-precision quantisation, the problem HAQ solves." }
  - { id: training-cnn, why: "Training CNNs with ordinary losses first." }
---

[← Back to Contents](./README.md)

# RL for Vision Models

> **The one-sentence version:** When the number you care about — mAP at an IoU threshold, CIDEr, a measured latency, a human rating — cannot be differentiated, pre-train with an ordinary loss and then treat the model as a policy and the metric as a reward; when the decisions are discrete and interacting, use a policy as a search algorithm; and in both cases compare honestly against simpler alternatives, because RL is the high-variance tool of last resort.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“The detector is trained with L1 and GIoU, but we ship on mAP at 0.75. Fine-tune with the metric as a <b data-t="task-reward">task reward</b> — REINFORCE with an <b data-t="scst">SCST</b>-style greedy baseline. For the mobile build, an <b data-t="rl-compression">RL compression</b> search over per-layer bit-widths with latency measured on the phone — but run random search with the same budget first. And the grounding VLM? That’s <b data-t="vlm-rl">VLM RL</b>: GRPO with IoU as the reward.”</p><span class="oh-who">— a perception lead, planning a quarter</span></div>

<figure class="plate"><div class="fig" data-fig="visionrl"><noscript>Four quadrants: RL that sees (CNN encoders in agents); RL that trains a vision model (task rewards, SCST); RL that designs or compresses (NAS, AutoAugment, AMC, HAQ); RL that aligns generative vision (diffusion RL, VLM RL).</noscript></div><figcaption><b>Four ways RL meets vision.</b> Chapter 19 covered the first quadrant; this chapter covers the other three.</figcaption></figure>

## When the loss and the metric disagree

Every vision model is trained on a surrogate: cross-entropy instead of accuracy, L1 and GIoU instead of mAP, token-level likelihood instead of CIDEr. Usually the surrogate and the metric agree closely enough. They part ways in a specific, common situation: when the **targets are ambiguous**. A surrogate like squared error is minimised by the *average* of the plausible answers, and the average of two plausible answers can be implausible.

A one-dimensional detection problem shows it. An object is annotated inconsistently: half the time with a narrow box (width 2), half the time with a wide one that includes its shadow (width 6). The model predicts one width. What does squared error choose, and what does optimising the metric — hits at IoU ≥ 0.7 — choose?

```python
import numpy as np

# One image class, two plausible ground-truth boxes (say, an object that is sometimes annotated with its shadow):
# boxes start at x = 0 and have width 2 or 6, each half the time. The model predicts one width w.
GT = np.array([2.0, 6.0])
iou = lambda w, g: np.minimum(w, g) / np.maximum(w, g)          # 1-D boxes that share their left edge
def report(name, w):
    print(f"{name:34s} width {w:5.2f}   mean IoU {iou(w, GT).mean():.3f}   hits at IoU >= 0.7: {np.mean(iou(w, GT) >= 0.7):.0%}")

report("L2 regression (the surrogate)", GT.mean())               # the MSE-optimal prediction is the mean box

rng = np.random.default_rng(0)
mu, sigma, lr = np.log(GT.mean()), 0.3, 0.05                     # Gaussian policy over log-width, started at the L2 answer
for step in range(2000):
    z = mu + sigma * rng.standard_normal(16)                     # 16 sampled boxes per image
    g = rng.choice(GT, 16)                                       # each scored against an annotation
    r = (iou(np.exp(z), g) >= 0.7).astype(float)                 # the metric itself: a hit or a miss
    b = (iou(np.exp(mu), g) >= 0.7).astype(float)                # self-critical baseline: the greedy box's score
    mu += lr * np.mean((r - b) * (z - mu) / sigma ** 2)          # REINFORCE on the Gaussian mean
    if step in (0, 99, 499, 1999):
        report(f"REINFORCE on hits, step {step + 1}", np.exp(mu))
```

```text
L2 regression (the surrogate)      width  4.00   mean IoU 0.583   hits at IoU >= 0.7: 0%
REINFORCE on hits, step 1          width  3.85   mean IoU 0.581   hits at IoU >= 0.7: 0%
REINFORCE on hits, step 100        width  6.20   mean IoU 0.645   hits at IoU >= 0.7: 50%
REINFORCE on hits, step 500        width  5.90   mean IoU 0.661   hits at IoU >= 0.7: 50%
REINFORCE on hits, step 2000       width  6.26   mean IoU 0.639   hits at IoU >= 0.7: 50%
```

The squared-error answer, width 4, matches neither annotation well enough to count: zero hits. Started from that answer, REINFORCE on the metric itself commits to one of the two plausible boxes within a hundred steps and scores a hit half the time — the best any single prediction can do here. Its mean IoU rises too, from 0.583 to about 0.65. The reward is flat for any width from 4.2 to 8.6, so the policy wanders inside that range; that is the metric’s indifference, not a bug.

<figure class="plate"><div class="fig" data-fig="ambigbox"><noscript>Two annotated boxes of width 2 and 6, and a predicted box: the L2 answer of width 4 misses both at IoU 0.7; the wide or narrow mode hits one of them.</noscript></div><figcaption><b>The mean of two right answers is a wrong answer.</b> Switch between the predictions and read the IoUs.</figcaption></figure>

Real detectors face this constantly: occlusion, crowds, unclear object extents, inconsistent annotators. Pinto et al. (2023) made it a general recipe — **pre-train with maximum likelihood, then fine-tune with REINFORCE on the task metric** — and showed consistent gains on object detection, panoptic segmentation, colourisation and captioning. Their detector was a Pix2Seq-style model that emits boxes as token sequences, so sampling a set of detections is sampling a sequence, and the reward can be any detection metric: recall at an IoU threshold, a penalty for duplicates, or mAP itself.

## Task rewards and the self-critical baseline

The update in the code above is the general tool, and it has a name for sequence models. **Self-critical sequence training** (Rennie et al. 2017) samples an output, decodes a greedy output, scores both with the metric, and uses the greedy score as the baseline:

<div class="eq" markdown="1">
<span class="eq-k">The SCST gradient</span>
∇<sub>θ</sub>L = −( *r*(*w*<sup>s</sup>) − *r*(*ŵ*) ) ∇<sub>θ</sub> log *p*<sub>θ</sub>(*w*<sup>s</sup> ∣ *I*)
<span class="eq-w">Sample an output w<sup>s</sup> for image I and decode the greedy output ŵ. If the sample scores better than what the model would say at test time, make it more likely; if it scores worse, less likely. No critic is needed — the model’s own greedy output is the baseline.</span>
</div>

<figure class="plate"><div class="fig" data-fig="scst"><noscript>SCST: an image goes to the captioner; a sampled caption and the greedy caption are both scored with CIDEr; the advantage is the sampled caption's score minus the greedy caption's score.</noscript></div><figcaption><b>Self-critical sequence training.</b> Click a block. Swap “caption” for “answer” and “CIDEr” for “is it correct?”: GRPO’s idea, six years earlier.</figcaption></figure>

The greedy baseline is clever for a reason beyond variance: it directly targets the decoding you will use in deployment. Only samples that beat the deployed behaviour get reinforced. With several samples per image, the mean of the other samples’ scores works as well (the RLOO baseline of Chapter 17), and is what most modern implementations use.

Here is the update for any Hugging Face image-to-text model — a captioner, or a detector that writes boxes as text:

```python
# no-run: SCST / task-reward fine-tuning for an image-to-text model (needs torch and transformers)
import torch

def scst_step(model, processor, images, references, reward_fn, optimizer, n_samples=4, max_new_tokens=40):
    inputs = processor(images=images, return_tensors="pt").to(model.device)
    with torch.no_grad():
        greedy = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        sampled = model.generate(**inputs, do_sample=True, top_k=0, num_return_sequences=n_samples,
                                 max_new_tokens=max_new_tokens)
    g_text = processor.batch_decode(greedy, skip_special_tokens=True)
    s_text = processor.batch_decode(sampled, skip_special_tokens=True)
    refs = [r for r in references for _ in range(n_samples)]
    r_s = torch.tensor(reward_fn(s_text, refs), device=model.device)                   # e.g. CIDEr, or recall@IoU
    r_g = torch.tensor(reward_fn(g_text, references), device=model.device).repeat_interleave(n_samples)
    adv = r_s - r_g                                                                     # self-critical advantage

    # log-probability of each sampled sequence under the current model (teacher-forced pass over the samples)
    labels = sampled.clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    pix = inputs["pixel_values"].repeat_interleave(n_samples, 0)
    logits = model(pixel_values=pix, labels=labels).logits
    logp = torch.log_softmax(logits.float(), -1).gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    seq_logp = (logp * (labels != -100)).sum(-1)

    loss = -(adv * seq_logp).mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    return r_s.mean().item(), r_g.mean().item()
```

Details depend on the architecture: encoder–decoder captioners return decoder token ids from `generate`, decoder-only VLMs return the prompt as well, and some models prepend a start token that must be dropped from the labels. Check that `seq_logp` matches the sampling log-probabilities on a batch before training. Three practical rules carry over from the language chapters. Start from a well-trained maximum-likelihood model. Use a small learning rate — RL fine-tuning on top of a converged model is a nudge, not a retraining. And watch for the metric being gamed: CIDEr rewards certain n-grams, and SCST-trained captioners became known for repetitive, formulaic phrasing that scored well. A KL term to the maximum-likelihood model, or mixing in a little of the original loss, keeps outputs natural.

## Where to look: hard attention and active vision

A second family uses RL for decisions *inside* perception. **Hard attention** processes a large image as a sequence of small glimpses, and a policy chooses where to look next (the recurrent attention model of Mnih et al. 2014). The choice of location is discrete and non-differentiable, so it is trained with REINFORCE, with classification accuracy as the reward at the end of the sequence. Most pixels are never processed, which is the point on gigapixel pathology slides or satellite imagery. **Active vision** moves the decision into the world: a camera that pans and zooms, a robot that chooses its next viewpoint, or a box that is iteratively moved and resized until it fits an object (Caicedo & Lazebnik 2015 trained this with DQN).

The idea has returned in a new form. Vision-language models now “think with images”: during their chain of thought they can call a crop or zoom tool on regions of the input and look again at higher resolution. OpenAI’s o3 does this, and open work such as DeepEyes (Zheng et al. 2025) trains it with RL, rewarding final-answer correctness so that the model learns *when* zooming helps. That is hard attention, rediscovered at the scale of reasoning models.

## RL as a search algorithm: architectures, augmentations, compression

Here, the policy does not *become* the model; it *designs* it. A controller emits a sequence of discrete choices, the resulting network is built and evaluated, and the score is the reward.

| Problem | Decisions the policy makes | Reward | Landmark | Today’s usual alternative |
|---|---|---|---|---|
| Architecture search | Layer types, kernel sizes, channels, skips | Validation accuracy, or accuracy with a latency penalty | NAS (Zoph & Le 2017), NASNet, ENAS, MnasNet | Weight-sharing supernets (Once-for-All), DARTS, evolution |
| Data augmentation | Operations, probabilities, magnitudes | Validation accuracy of a child model | AutoAugment (Cubuk et al. 2019) | RandAugment, TrivialAugment: random sampling with one or two knobs |
| Channel pruning | A pruning ratio per layer | Accuracy under a FLOPs or latency budget | AMC (He et al. 2018) | Sensitivity analysis, learned masks, NAS-style search |
| Mixed precision | Weight and activation bits per layer | Accuracy under a latency/energy budget **measured on hardware** | HAQ (Wang et al. 2019) | Hessian-based allocation (HAWQ), differentiable bit search |

AMC and HAQ deserve a closer look, because they are the closest to model-optimisation work. Both walk through the network one layer at a time. The state describes the current layer (index, channels, kernel size, FLOPs, how much has been removed so far); the action is a continuous number — a pruning ratio, or a value mapped to a bit-width — chosen by a **DDPG** agent (Chapter 11); and the episode ends with a fine-tuned or calibrated network whose accuracy is the reward. Budgets are enforced by limiting the action space: once earlier layers have used up their share, later layers are forced to compress more. HAQ’s distinctive contribution is putting the **hardware in the loop**: latency and energy come from the target accelerator, not from a proxy like bit-operations, and different accelerators get different policies — the optimal bit allocation for a cloud accelerator was not optimal for an edge device.

How much does the RL part matter? Step 20 ran a toy HAQ in which REINFORCE found a near-optimal bit allocation. Here is the comparison that should accompany every such result: the same evaluation budget spent on random search, and a simple greedy heuristic that starts every layer at 2 bits and repeatedly upgrades whichever layer buys the most accuracy per extra bit:

```python
import itertools
import numpy as np

layers = {"conv1": (1.7, 2.2), "block1": (74, 0.9), "block2": (230, 0.6), "block3": (920, 0.45),
          "block4": (3700, 0.35), "block5": (4700, 0.5), "pool+fc": (513, 1.8)}   # Step 20's toy: (k params, sensitivity)
size = np.array([v[0] for v in layers.values()]); sens = np.array([v[1] for v in layers.values()])
CHOICES, BUDGET = np.array([2, 3, 4, 5, 6, 8]), 4.0

def evaluate(bits):
    acc = 76.1 - (sens * 6 * 2.0 ** (-1.5 * (bits - 2))).sum(-1)
    avg_bits = (size * bits).sum(-1) / size.sum()
    return acc, avg_bits

def best_feasible(configs):
    acc, avg = evaluate(configs); ok = avg <= BUDGET
    return acc[ok].max() if ok.any() else np.nan

def rl_search(evals, seed):                                   # Step 20's REINFORCE with group-normalised rewards
    rng = np.random.default_rng(seed); theta = np.zeros((len(size), len(CHOICES))); seen = []
    for _ in range(evals // 8):
        p = np.exp(theta) / np.exp(theta).sum(1, keepdims=True)
        acts = np.array([[rng.choice(len(CHOICES), p=p[l]) for l in range(len(size))] for _ in range(8)])
        acc, avg = evaluate(CHOICES[acts]); reward = acc - 20 * np.maximum(0, avg - BUDGET)
        adv = (reward - reward.mean()) / (reward.std() + 1e-6)
        for a, A in zip(acts, adv):
            theta += 0.5 * A * (np.eye(len(CHOICES))[a] - p) / 8
        seen.append(CHOICES[acts])
    return best_feasible(np.concatenate(seen))

def random_search(evals, seed):
    rng = np.random.default_rng(seed)
    return best_feasible(CHOICES[rng.integers(0, len(CHOICES), (evals, len(size)))])

def greedy_sensitivity():                                     # start at 2 bits; repeatedly buy the best accuracy per bit
    bits, n_eval = np.full(len(size), 2), 1
    while True:
        best, gain = None, 0
        for l in range(len(size)):
            i = np.searchsorted(CHOICES, bits[l])
            if i + 1 == len(CHOICES): continue
            trial = bits.copy(); trial[l] = CHOICES[i + 1]
            n_eval += 1
            if evaluate(trial)[1] > BUDGET: continue
            g = (evaluate(trial)[0] - evaluate(bits)[0]) / (size[l] * (trial[l] - bits[l]))
            if g > gain: best, gain = trial, g
        if best is None: return evaluate(bits)[0], bits, n_eval
        bits = best

optimum = best_feasible(np.array(list(itertools.product(CHOICES, repeat=len(size)))))
print(f"exhaustive optimum over all {len(CHOICES) ** len(size):,} configurations: {optimum:.2f}%")
g_acc, g_bits, g_n = greedy_sensitivity()
print(f"greedy sensitivity heuristic ({g_n} evaluations): {g_acc:.2f}%  bits {g_bits}")
print(f"{'evaluations':>11s}   {'RL (mean of 10 seeds)':>22s}   {'random search (mean of 10 seeds)':>32s}")
for n in [200, 800, 2000]:
    rl = np.mean([rl_search(n, s) for s in range(10)]); rs = np.mean([random_search(n, s) for s in range(10)])
    print(f"{n:11d}   {rl:21.2f}%   {rs:31.2f}%")
```

```text
exhaustive optimum over all 279,936 configurations: 74.68%
greedy sensitivity heuristic (154 evaluations): 74.65%  bits [8 8 8 5 3 4 6]
evaluations    RL (mean of 10 seeds)   random search (mean of 10 seeds)
        200                   73.79%                             73.54%
        800                   74.58%                             74.02%
       2000                   74.64%                             74.24%
```

Two lessons, both general. RL does beat random search, and the gap grows with the budget (74.64% against 74.24% at 2,000 evaluations), because it concentrates its samples where the reward is high. But the **greedy heuristic matches RL’s best**, reaching 74.65% with only 154 evaluations — less than a tenth of RL’s budget. That is no accident: in this toy, each layer’s accuracy cost is independent of the others, and for a separable objective with a budget, greedy marginal allocation is close to optimal. RL’s advantage appears when that structure breaks — when layers interact (quantisation error compounds through the network), when the reward must be *measured* rather than computed (latency on a real chip is not a sum of per-layer costs), and when there are too many coupled decisions to enumerate. So before running an RL search: write down the greedy and random baselines, run them with the same budget, and report all three.

AutoAugment’s history teaches the same thing. Its learned augmentation policies improved CIFAR-10 and ImageNet, but RandAugment (Cubuk et al. 2020) then matched them by sampling operations uniformly, with just two global hyperparameters tuned by grid search. The search space was doing most of the work, not the search algorithm.

<figure class="plate"><div class="fig" data-fig="haq"><noscript>Per-layer bit-widths chosen by the RL agent for a toy ResNet-like model: high precision for the first and last layers, low precision for the large middle blocks.</noscript></div><figcaption><b>A toy HAQ.</b> The policy’s per-layer choices on the same toy model; the lab runs the search live.</figcaption></figure>

<div class="lab" data-lab="bitsearch" id="lab-bitsearch-ch20"></div>

## Diffusion models as policies

A diffusion model generates an image by running a denoising chain x<sub>T</sub> → x<sub>T−1</sub> → … → x<sub>0</sub>. With a stochastic sampler (DDPM, or DDIM with η > 0), each step draws x<sub>t−1</sub> from a Gaussian whose mean the network predicts. That is a Gaussian policy (Chapter 11) in a T-step MDP whose state is (x<sub>t</sub>, *t*, prompt) and whose only reward arrives at the end. DDPO (Black et al. 2023) and DPOK (Fan et al. 2023) took that view literally:

<div class="eq" markdown="1">
<span class="eq-k">The DDPO policy gradient</span>
∇<sub>θ</sub>J = 𝔼[ ( *r*(x<sub>0</sub>, *c*) − *b*(*c*) ) Σ<sub>t=1</sub><sup>T</sup> ∇<sub>θ</sub> log *p*<sub>θ</sub>(x<sub>t−1</sub> ∣ x<sub>t</sub>, *c*) ]
<span class="eq-w">Generate an image for prompt c, score it, and push up the log-likelihood of every denoising step that produced it, in proportion to how much the score beat the prompt’s baseline. Each step’s log-likelihood is a Gaussian density, so it is cheap to compute.</span>
</div>

DDPO uses per-prompt reward normalisation and PPO-style clipping over the denoising steps. Rewards in the papers include an aesthetic predictor trained on human ratings, JPEG compressibility (a toy reward that is easy to check), and prompt–image alignment judged by a vision-language model. The rest of the language-model toolkit followed: **Diffusion-DPO** (Wallace et al. 2023) adapts DPO to pairs of preferred and rejected images; **Flow-GRPO** (Liu et al. 2025) brings GRPO to flow-matching models such as Stable Diffusion 3, by turning their deterministic sampling ODE into an equivalent SDE so that each step has a likelihood.

Two warnings from this literature. First, if the reward *is* differentiable — an aesthetic predictor is a neural network — you can backpropagate through the sampling chain directly (DRaFT, ReFL). That is often more sample-efficient than RL, and RL is the fallback for rewards you cannot differentiate. Second, **reward hacking is fast and visual**. Aesthetic optimisation drifts towards over-saturated, stylised images; compressibility optimisation produces flat colours; a VLM judge can be fooled by text written into the image. The remedies are the ones from Chapter 15: a KL leash to the pretrained model, early stopping on a held-out human evaluation, and several rewards at once.

## Vision-language models with verifiable rewards

For a vision engineer the most direct bridge to the language chapters is **GRPO on a vision-language model** with a visual task whose answer can be checked. Grounding is the clearest case: the model is asked to output the box of “the red cup on the left”, and the reward is the IoU between its box and the annotated one. Visual-RFT (Liu et al. 2025) and VLM-R1 (Shen et al. 2025) showed that a few thousand such examples trained with GRPO beat SFT on the same data for grounding and open-vocabulary detection, and generalised better out of domain — the same “RL generalises, SFT memorises” pattern seen with text.

As always, the reward function is the specification, and boxes have their own traps:

```python
import json
import re

BOX = re.compile(r"<answer>\s*(\[[^\]]*\])\s*</answer>", re.S)

def parse_box(text):
    """[x1, y1, x2, y2] in pixels from '<answer>[...]</answer>', or None if missing or malformed."""
    m = BOX.search(text)
    if not m:
        return None
    try:
        b = [float(v) for v in json.loads(m.group(1))]
    except (ValueError, TypeError):
        return None
    if len(b) != 4 or b[2] <= b[0] or b[3] <= b[1]:
        return None
    return b

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

def iou_reward(text, gt, threshold=None):
    b = parse_box(text)
    if b is None:
        return 0.0
    v = iou(b, gt)
    return float(v >= threshold) if threshold else v       # continuous IoU, or a hit at a threshold

gt = [100, 50, 300, 250]                                   # ground-truth box in pixels
cases = {
    "exact":                    "<answer>[100, 50, 300, 250]</answer>",
    "slightly off":             "<answer>[110, 60, 310, 240]</answer>",
    "half overlap":             "<answer>[200, 50, 400, 250]</answer>",
    "whole image":              "<answer>[0, 0, 640, 480]</answer>",
    "normalised 0-1000 coords": "<answer>[156, 104, 469, 521]</answer>",
    "corners swapped":          "<answer>[300, 250, 100, 50]</answer>",
    "malformed":                "<answer>[100, 50, 300]</answer>",
    "no answer tag":            "The box is [100, 50, 300, 250].",
}
print(f"{'case':26s} {'IoU reward':>10s} {'hit @0.5':>9s}")
for name, text in cases.items():
    print(f"{name:26s} {iou_reward(text, gt):10.3f} {iou_reward(text, gt, 0.5):9.1f}")
```

```text
case                       IoU reward  hit @0.5
exact                           1.000       1.0
slightly off                    0.818       1.0
half overlap                    0.333       0.0
whole image                     0.130       0.0
normalised 0-1000 coords        0.141       0.0
corners swapped                 0.000       0.0
malformed                       0.000       0.0
no answer tag                   0.000       0.0
```

Look at two rows. **Whole image** earns 0.130 under the continuous IoU reward: a model that is unsure can collect partial credit by drawing a huge box, and early in training that lazy strategy can be reinforced. A threshold (or IoU with a penalty for area) removes the incentive; a common compromise is continuous IoU above a threshold and zero below it. **Normalised 0–1000 coordinates** is the same correct box written in a different convention — and it scores 0.141, which looks like a poor prediction rather than a bug. Coordinate conventions differ between model families (Qwen2-VL used coordinates normalised to 0–1000; Qwen2.5-VL uses absolute pixels in the resized image), and getting the convention wrong silently caps your reward. Check it on the base model’s outputs before training.

The training loop is the one from Chapter 18 with images added to the dataset. Recent TRL versions accept vision-language models in `GRPOTrainer`; the exact dataset format depends on the version:

```python
# no-run: GRPO for grounding with a vision-language model (needs a GPU and a TRL version with VLM support)
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

SYSTEM = "Locate the object. Think inside <think></think>, then give [x1, y1, x2, y2] in pixels inside <answer></answer>."
def to_example(ex):                       # a grounding dataset with columns: image, phrase, bbox (pixels)
    return {"prompt": [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ex["phrase"]}]}],
            "image": ex["image"], "gt": ex["bbox"]}
train = load_dataset("your/grounding-dataset", split="train").map(to_example)   # e.g. RefCOCO-style data

def box_reward(completions, gt, **kwargs):
    return [iou_reward(c[0]["content"], g, threshold=0.5) for c, g in zip(completions, gt)]

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    reward_funcs=[box_reward],
    args=GRPOConfig(output_dir="vlm-grpo-grounding", num_generations=8, max_completion_length=256,
                    temperature=1.0, beta=0.0, loss_type="dr_grpo", learning_rate=1e-6,
                    per_device_train_batch_size=8, gradient_accumulation_steps=4, bf16=True,
                    gradient_checkpointing=True, logging_steps=5, log_completions=True),
    train_dataset=train,
)
trainer.train()
```

For a CNN-based detector rather than a VLM, the same idea applies through the task-reward recipe above: sample detections, score them with the metric, and use a self-critical baseline.

## Vision-language-action models

A **VLA** turns a vision-language model into a robot policy: camera images and an instruction in, actions out. RT-2 (Brohan et al. 2023) and OpenVLA (Kim et al. 2024) discretise each action dimension into bins and emit them as tokens. π0 (Black et al. 2024) attaches a separate flow-matching “action expert” that outputs continuous action chunks. OpenVLA’s vision side is instructive for a CNN engineer: it fuses features from two pretrained backbones, SigLIP (semantic, language-aligned) and DINOv2 (spatial, self-supervised), precisely because control needs both *what* and *where* (Chapter 19).

VLAs are trained mostly by **behaviour cloning** on large collections of teleoperated demonstrations, such as Open X-Embodiment, and they inherit imitation’s limits: they cannot exceed their demonstrations, and errors compound once the robot drifts off the demonstrated states (Chapter 12). That is the opening for RL. Because a VLA is an LLM-style policy over tokens, the post-training toolkit of Chapters 14–18 applies almost unchanged: PPO- or GRPO-style fine-tuning in simulation with task success as a verifiable reward (for example VLA-RL, Lu et al. 2025), and learned reward models or human interventions for the real world. The two worlds of this guide — robots and training models — meet in one object.

## A decision guide

| Your situation | Use | First try instead |
|---|---|---|
| Metric is differentiable (or has a good differentiable surrogate) | Ordinary training | — |
| Metric is non-differentiable and targets are ambiguous (mAP@0.75, CIDEr, recall@IoU) | Task-reward fine-tuning with a self-critical or group baseline, after MLE pre-training | Better surrogates (GIoU, set losses), test-time ensembling |
| Discrete, interacting design choices with a measured reward (bit-widths with on-device latency, pruning ratios) | A controller policy (REINFORCE, PPO, DDPG) | Greedy sensitivity allocation; random search with the same budget; evolutionary search |
| Generative model, reward from a scorer or people | DDPO / Flow-GRPO, or Diffusion-DPO with preference pairs | Direct reward backpropagation if the reward is differentiable |
| VLM on a checkable visual task (grounding, counting, visual maths) | GRPO with verifiable rewards (Chapter 18’s recipe plus images) | SFT on the same data, as the baseline to beat |
| A model must choose where to look or how to move a camera | Hard attention / active vision with REINFORCE or PPO | Process the whole image at lower resolution |
| The CNN is an agent’s eyes | Chapter 19 | — |

<div class="callout ml"><span class="ct">ML brain</span>Think of RL here as a gradient estimator for objectives your autodiff cannot reach. REINFORCE gives an unbiased gradient of any expected metric, at the price of variance that grows with the number of decisions per sample — which is why every successful recipe pre-trains with a dense, differentiable loss first and uses RL only for the last mile. The same view explains the search results: a controller policy is a learned proposal distribution for black-box optimisation, competing with random search, evolution and Bayesian optimisation. It wins when samples are expensive and structure is learnable, and loses to a greedy heuristic when the objective is close to separable — something a model-optimisation engineer can often see in advance from per-layer sensitivity curves.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“If the model minimises its loss, it maximises the metric.”</span><span class="fix">Not when targets are ambiguous. In the box example the squared-error optimum (width 4) scored zero hits at IoU 0.7, while optimising the metric reached 50% — the best any single box can do.</span></li><li><span class="myth">“RL search is the state of the art for NAS and quantisation.”</span><span class="fix">It made the early breakthroughs, but weight-sharing, differentiable and evolutionary methods replaced it for NAS, and Hessian-based allocation competes for bit-widths. In the toy above a greedy heuristic matched RL’s best result with less than a tenth of the evaluations.</span></li><li><span class="myth">“Continuous IoU is the natural grounding reward.”</span><span class="fix">It pays partial credit for lazy answers: a whole-image box earned 0.130 above. Thresholded or penalised IoU removes the incentive.</span></li><li><span class="myth">“Diffusion RL is needed whenever you have a reward model.”</span><span class="fix">If the reward model is differentiable, backpropagating through the sampler (DRaFT, ReFL) is often more efficient. RL is for rewards you cannot differentiate, such as a VLM’s judgement or human ratings.</span></li><li><span class="myth">“VLAs are trained with RL.”</span><span class="fix">Mostly with behaviour cloning on demonstrations. RL fine-tuning on top is an active research area, applying the LLM post-training toolkit to robot policies.</span></li></ul></div>

## Key Takeaways

- Surrogate losses average ambiguous targets; metrics reward committing to one. When they disagree, fine-tune on the metric with REINFORCE and a self-critical or group baseline — after maximum-likelihood pre-training.
- SCST’s greedy baseline reinforces only samples that beat the deployed behaviour; it is GRPO’s idea in captioning, six years earlier. Watch for metric gaming.
- Hard attention and active vision use RL for where to look; VLMs that zoom during reasoning revive the idea.
- RL as a search algorithm (NAS, AutoAugment, AMC, HAQ) works best for interacting decisions with measured rewards. Always report greedy and random-search baselines at the same budget.
- Diffusion models are Gaussian policies over denoising steps (DDPO, Flow-GRPO); Diffusion-DPO uses preference pairs. Prefer direct backpropagation when the reward is differentiable, and expect fast visual reward hacking.
- GRPO on VLMs with IoU rewards beats SFT on grounding; design the reward against lazy boxes and coordinate-convention bugs.
- VLAs are trained mostly by imitation; RL fine-tuning brings the LLM post-training toolkit to robot policies.

## Check Yourself

<details class="check"><summary>Why does squared-error regression of box widths fail the IoU ≥ 0.7 metric when annotations are inconsistent?</summary><p>Squared error is minimised by the mean of the plausible targets. With widths 2 and 6, the mean (4) has IoU 0.5 and 0.67 with them — below 0.7 for both — so it never counts as a hit, while committing to either annotation hits half the time.</p></details>
<details class="check"><summary>What does SCST’s greedy baseline achieve beyond reducing variance?</summary><p>It ties the update to the decoding used at test time: a sample is reinforced only if it beats what the model would output greedily, so training directly improves deployed behaviour.</p></details>
<details class="check"><summary>In the bit-width toy, why does a greedy heuristic match RL with far fewer evaluations, and when would that stop being true?</summary><p>The toy’s accuracy cost is a sum of independent per-layer terms, so allocating bits by marginal gain per cost is nearly optimal. With interacting layers, rewards measured on hardware (non-additive latency) or many coupled discrete choices, greedy allocation can go badly wrong, and a learned search earns its cost.</p></details>
<details class="check"><summary>A grounding model trained with continuous IoU reward starts predicting very large boxes. Why, and what do you change?</summary><p>A large box overlaps the target somewhat almost always, so it earns steady partial credit, which is reinforced when the model is uncertain. Use a thresholded IoU, zero reward below a threshold, or a penalty on box area.</p></details>
<details class="check"><summary>How does DDPO compute the log-probability it needs for the policy gradient?</summary><p>With a stochastic sampler, each denoising step draws x<sub>t−1</sub> from a Gaussian with a predicted mean and known variance, so log p(x<sub>t−1</sub> ∣ x<sub>t</sub>, c) is a Gaussian log-density. The trajectory’s log-probability is the sum over steps.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Tuning Computer Vision Models with Task Rewards | Pinto et al., 2023 | [arXiv:2302.08242](https://arxiv.org/abs/2302.08242) | MLE pre-training then REINFORCE on the metric for detection, segmentation, captioning |
| Self-critical Sequence Training for Image Captioning | Rennie et al., 2017 | [arXiv:1612.00563](https://arxiv.org/abs/1612.00563) | The greedy baseline |
| Pix2seq: A Language Modeling Framework for Object Detection | Chen et al., 2022 | [arXiv:2109.10852](https://arxiv.org/abs/2109.10852) | Detection as token sequences |
| Recurrent Models of Visual Attention | Mnih et al., 2014 | [arXiv:1406.6247](https://arxiv.org/abs/1406.6247) | Hard attention trained with REINFORCE |
| Active Object Localization with Deep Reinforcement Learning | Caicedo & Lazebnik, 2015 | [arXiv:1511.06015](https://arxiv.org/abs/1511.06015) | Box transformations as actions |
| DeepEyes: Incentivizing “Thinking with Images” via Reinforcement Learning | Zheng et al., 2025 | [arXiv:2505.14362](https://arxiv.org/abs/2505.14362) | RL-trained zooming in VLM reasoning |
| Neural Architecture Search with Reinforcement Learning | Zoph & Le, 2017 | [arXiv:1611.01578](https://arxiv.org/abs/1611.01578) | The controller formulation |
| Learning Transferable Architectures for Scalable Image Recognition (NASNet) | Zoph et al., 2018 | [arXiv:1707.07012](https://arxiv.org/abs/1707.07012) | Cell search |
| Efficient Neural Architecture Search via Parameter Sharing (ENAS) | Pham et al., 2018 | [arXiv:1802.03268](https://arxiv.org/abs/1802.03268) | Weight sharing |
| MnasNet: Platform-Aware Neural Architecture Search for Mobile | Tan et al., 2019 | [arXiv:1807.11626](https://arxiv.org/abs/1807.11626) | Measured latency in the reward |
| DARTS: Differentiable Architecture Search | Liu, Simonyan & Yang, 2019 | [arXiv:1806.09055](https://arxiv.org/abs/1806.09055) | The differentiable alternative |
| Once-for-All: Train One Network and Specialize it for Efficient Deployment | Cai et al., 2020 | [arXiv:1908.09791](https://arxiv.org/abs/1908.09791) | Supernet-based search |
| AutoAugment: Learning Augmentation Policies from Data | Cubuk et al., 2019 | [arXiv:1805.09501](https://arxiv.org/abs/1805.09501) | RL-searched augmentation |
| RandAugment: Practical automated data augmentation with a reduced search space | Cubuk et al., 2020 | [arXiv:1909.13719](https://arxiv.org/abs/1909.13719) | Random sampling matches the search |
| AMC: AutoML for Model Compression and Acceleration on Mobile Devices | He et al., 2018 | [arXiv:1802.03494](https://arxiv.org/abs/1802.03494) | DDPG for per-layer pruning |
| HAQ: Hardware-Aware Automated Quantization with Mixed Precision | Wang et al., 2019 | [arXiv:1811.08886](https://arxiv.org/abs/1811.08886) | DDPG for bit-widths with hardware feedback |
| HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision | Dong et al., 2019 | [arXiv:1905.03696](https://arxiv.org/abs/1905.03696) | Sensitivity-based allocation |
| Training Diffusion Models with Reinforcement Learning (DDPO) | Black et al., 2023 | [arXiv:2305.13301](https://arxiv.org/abs/2305.13301) | Denoising as an MDP; rewards; reward hacking |
| DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models | Fan et al., 2023 | [arXiv:2305.16381](https://arxiv.org/abs/2305.16381) | Policy gradients with KL regularisation |
| Diffusion Model Alignment Using Direct Preference Optimization | Wallace et al., 2023 | [arXiv:2311.12908](https://arxiv.org/abs/2311.12908) | Diffusion-DPO |
| Flow-GRPO: Training Flow Matching Models via Online RL | Liu et al., 2025 | [arXiv:2505.05470](https://arxiv.org/abs/2505.05470) | GRPO for flow-matching models |
| Directly Fine-Tuning Diffusion Models on Differentiable Rewards (DRaFT) | Clark et al., 2023 | [arXiv:2309.17400](https://arxiv.org/abs/2309.17400) | Backpropagation through the sampler |
| ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation | Xu et al., 2023 | [arXiv:2304.05977](https://arxiv.org/abs/2304.05977) | Reward model; ReFL |
| Visual-RFT: Visual Reinforcement Fine-Tuning | Liu et al., 2025 | [arXiv:2503.01785](https://arxiv.org/abs/2503.01785) | GRPO with IoU rewards for detection and grounding |
| VLM-R1: A Stable and Generalizable R1-style Large Vision-Language Model | Shen et al., 2025 | [arXiv:2504.07615](https://arxiv.org/abs/2504.07615) | RL versus SFT for grounding |
| Qwen2.5-VL Technical Report | Qwen Team, 2025 | [arXiv:2502.13923](https://arxiv.org/abs/2502.13923) | Absolute-coordinate grounding |
| RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control | Brohan et al., 2023 | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) | Actions as tokens |
| OpenVLA: An Open-Source Vision-Language-Action Model | Kim et al., 2024 | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) | SigLIP + DINOv2 fusion; Open X-Embodiment training |
| π0: A Vision-Language-Action Flow Model for General Robot Control | Black et al., 2024 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) | Flow-matching action expert |
| VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning | Lu et al., 2025 | [arXiv:2505.18719](https://arxiv.org/abs/2505.18719) | RL fine-tuning of a VLA |
