---
title: "RL from Pixels: CNNs Inside Agents"
description: "How agents learn from images, for someone who already knows CNNs. Why pixels are hard for RL; the observation pipeline (frame skip, max-pooling, grey-scale, stacking, sticky actions) and why each step exists; encoders compared by shape, parameters and compute; random-shift augmentation as a regulariser for the critic, with a worked experiment; DrQ, DrQ-v2, CURL, SPR and BBF; plasticity loss and resets; pretrained and frozen backbones, late fusion and the BatchNorm trap; world models from pixels; and drop-in PyTorch code for pixel agents."
related:
  - { id: training-cnn, why: "CNN training from the supervised side." }
  - { id: model-optimization, why: "Making the encoder cheap to run on a robot." }
---

[← Back to Contents](./README.md)

# RL from Pixels: CNNs Inside Agents

> **The one-sentence version:** A pixel agent is an RL algorithm with a CNN in front of it, and almost everything that makes it work is a vision trick you already know — augmentation, residual blocks, normalisation, pretraining — applied with one difference: the labels are the network’s own moving estimates, so overfitting is far more dangerous than in classification.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Our pixel agent was ten times less <b data-t="sample-efficiency">sample-efficient</b> than the state-based one. Then we swapped the Nature <b data-t="cnn-encoder">CNN encoder</b> for the <b data-t="impala-encoder">IMPALA encoder</b>, added random-shift <b data-t="pixel-augmentation">pixel augmentation</b> to every batch from the <b data-t="replay-buffer">replay buffer</b>, and kept <b data-t="frame-stacking">frame stacking</b> so the critic can see velocity. The gap mostly closed. A frozen <b data-t="pretrained-encoder">pretrained encoder</b> didn’t help — ImageNet features don’t know where the ball is to the pixel.”</p><span class="oh-who">— a robotics researcher, at a lab meeting</span></div>

## Why pixels are hard

Give SAC the joint angles and velocities of a simulated cheetah and it learns to run within a few hundred thousand steps. Give it 84 × 84 camera images of the same cheetah and, without the tricks in this chapter, it learns far more slowly and plateaus far lower. Three things make the pixel version harder.

1. **The representation must be learned from a weak signal.** In supervised learning, every image comes with a label that carries several bits of information. In RL, the encoder learns only from TD errors or policy gradients — noisy, scalar and often zero. A CNN with a million parameters is being fitted to a few hundred thousand noisy numbers.
2. **The targets move.** The critic regresses towards r + γV(s′), and V is the network itself (Chapter 7). If the encoder overfits — memorises exact pixel positions — its errors are copied into the next round of targets and compound.
3. **One frame is not a state.** An image shows where things are, not where they are going. Without velocity, the problem is a POMDP (Chapter 2).

The field measures progress with fixed interaction budgets, and it helps to know them. Nature DQN used **200 million frames** per Atari game — about 38 days of play at 60 frames per second. The **Atari 100k** benchmark allows 100,000 agent steps, which is 400,000 frames, or about two hours of play: roughly what a human tester got. The **DeepMind Control** suite from pixels is usually run for 100,000 to 1 million environment steps. **Procgen** trains for 25 million steps on 200 procedurally generated levels and tests on levels it has never seen, so it measures generalisation rather than memorisation.

## The observation pipeline

Before the CNN sees anything, a stack of wrappers turns the raw emulator screen into an observation. Each step exists for a reason, and getting one wrong is a classic silent bug.

| Step | Atari setting | Why |
|---|---|---|
| Frame skip | Repeat each action for 4 frames | Four times fewer decisions, so each one matters more; matches human reaction time |
| Max-pool | Element-wise max over the last 2 of the 4 frames | Atari sprites flicker — some are drawn only on alternate frames |
| Grey-scale, resize | 210 × 160 RGB → 84 × 84 grey | 28,000 → 7,000 inputs; colour rarely matters in Atari |
| Frame stack | Last 4 processed frames as channels | Velocity and direction become visible (see below) |
| No-op starts | Up to 30 no-op actions at reset | Different start states, so a memorised action sequence cannot win |
| Sticky actions | Repeat the previous action with probability 0.25 | Makes the emulator stochastic; the protocol of Machado et al. (2018) |
| Reward clipping | sign(r) ∈ {−1, 0, +1} | One learning rate works across games with scores from 1 to 10,000 |
| Episode end | Game over, not life loss | Ending on life loss leaks game knowledge into the agent |

For the DeepMind Control suite the conventions differ: 84 × 84 RGB, a stack of 3 frames, and an action repeat of 2 (each action applied for two simulator steps). Chapter 7’s `make_env` builds the Atari stack with Gymnasium’s `AtariPreprocessing` and `FrameStackObservation` wrappers.

How much does frame stacking matter? Take a small ball moving with a random constant velocity, and ask how well a linear read-out of the raw pixels can recover that velocity from 1, 2 or 4 stacked frames:

```python
import numpy as np

rng = np.random.default_rng(1)
H = W = 32

def frames(n, k):
    """n episodes of a 2x2 ball moving with a random constant velocity; return the last k frames and the velocity."""
    pos = rng.uniform(8, 24, (n, 2)); vel = rng.uniform(-2, 2, (n, 2))
    out = np.zeros((n, k, H, W))
    for j in range(k):
        p = np.round(pos + vel * (j - k + 1)).astype(int)                     # positions at t-k+1, ..., t
        for i in range(n):
            out[i, j, p[i, 0]:p[i, 0] + 2, p[i, 1]:p[i, 1] + 2] = 1.0
    return out.reshape(n, -1), vel

def r2(k, n_train=2000, n_test=1000):
    Xtr, vtr = frames(n_train, k); Xte, vte = frames(n_test, k)
    A = np.c_[Xtr, np.ones(n_train)]; B = np.c_[Xte, np.ones(n_test)]
    w = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ vtr)       # linear read-out of the velocity
    return 1 - ((B @ w - vte) ** 2).sum() / ((vte - vte.mean(0)) ** 2).sum()

for k in [1, 2, 4]:
    print(f"{k} stacked frame{'s' if k > 1 else ' '}: velocity recovered with R^2 = {r2(k):.3f}")
```

```text
1 stacked frame : velocity recovered with R^2 = -0.186
2 stacked frames: velocity recovered with R^2 = 0.730
4 stacked frames: velocity recovered with R^2 = 0.872
```

From one frame the velocity is simply not there: the read-out does worse than predicting the average (a negative R²). Two frames make it recoverable, because the difference between them is the displacement. Four frames do better still, because positions are rounded to whole pixels and a longer baseline averages out the rounding. This is why DQN stacks four frames. When stacking is not enough — a ball that disappears behind a wall, a key collected long ago — the agent needs memory: a recurrent layer after the encoder, or a transformer over a longer history.

## Encoders

<figure class="plate"><div class="fig" data-fig="naturecnn"><noscript>The Nature DQN network: four stacked 84 × 84 frames, three convolutional layers, a 512-unit dense layer, one Q-value output per action.</noscript></div><figcaption><b>The Nature CNN</b> (Mnih et al. 2015). Three convolutions and a dense layer — still the default for Atari baselines.</figcaption></figure>

Three encoders cover most of the literature: the **Nature CNN** of DQN; the **IMPALA encoder**, a small ResNet (Espeholt et al. 2018); and, increasingly, standard vision backbones such as ResNet-18, used from scratch or pretrained. Here is what each costs on an 84 × 84 input:

```python
# Shapes, parameters and multiply-accumulates (MACs) per observation for common pixel encoders on an 84 x 84 input.
def conv(state, c_out, k, s=1, p=0):
    c, h, w, params, macs = state
    h2, w2 = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
    return (c_out, h2, w2, params + c * c_out * k * k + c_out, macs + c * c_out * k * k * h2 * w2)

def pool(state, k=3, s=2, p=1):
    c, h, w, params, macs = state
    return (c, (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1, params, macs)

def fc(state, n_out):
    c, h, w, params, macs = state
    return (n_out, 1, 1, params + c * h * w * n_out + n_out, macs + c * h * w * n_out)

def nature(c_in):
    x = (c_in, 84, 84, 0, 0)
    x = conv(x, 32, 8, 4); x = conv(x, 64, 4, 2); x = conv(x, 64, 3, 1)
    return x, fc(x, 512)

def impala(c_in, widths=(16, 32, 32)):
    x = (c_in, 84, 84, 0, 0)
    for ch in widths:
        x = pool(conv(x, ch, 3, 1, 1))
        for _ in range(2):                        # two residual blocks, each two 3x3 convolutions
            x = conv(conv(x, ch, 3, 1, 1), ch, 3, 1, 1)
    return x, fc(x, 256)

def resnet18(c_in):
    x = pool(conv((c_in, 84, 84, 0, 0), 64, 7, 2, 3))
    for i, ch in enumerate([64, 128, 256, 512]):
        for b in range(2):
            s = 2 if (b == 0 and i > 0) else 1
            c_before = x[0]
            y = conv(conv(x, ch, 3, s, 1), ch, 3, 1, 1)
            if s == 2 or c_before != ch:          # 1x1 projection on the shortcut
                y = y[:3] + (y[3] + c_before * ch + ch, y[4] + c_before * ch * y[1] * y[2])
            x = y
    return x, fc(x, 512)

print(f"{'encoder':32s} {'feature map':>12s} {'conv params':>12s} {'total params':>13s} {'MACs / obs':>11s}")
for name, (feat, out) in [("Nature CNN, 4 grey frames", nature(4)),
                          ("IMPALA, 4 grey frames", impala(4)),
                          ("IMPALA x4 wide, 4 grey frames", impala(4, (64, 128, 128))),
                          ("ResNet-18 trunk, 3 RGB channels", resnet18(3))]:
    print(f"{name:32s} {f'{feat[0]}x{feat[1]}x{feat[2]}':>12s} {feat[3] / 1e6:10.2f} M {out[3] / 1e6:11.2f} M {out[4] / 1e6:9.1f} M")
```

```text
encoder                           feature map  conv params  total params  MACs / obs
Nature CNN, 4 grey frames              64x7x7       0.08 M        1.68 M       9.3 M
IMPALA, 4 grey frames                32x11x11       0.10 M        1.09 M      54.2 M
IMPALA x4 wide, 4 grey frames       128x11x11       1.55 M        5.52 M     806.9 M
ResNet-18 trunk, 3 RGB channels       512x3x3      11.17 M       13.53 M     298.4 M
```

Three things are worth noticing, especially if you are used to ImageNet-scale models. First, RL encoders are **tiny**: the convolutional part of the Nature CNN has 80,000 parameters, and most of its 1.7 million sit in the dense layer after it. Second, the IMPALA encoder has *fewer* parameters than the Nature CNN but about six times the compute, because its convolutions run at full and half resolution before pooling. That deeper, residual processing at high resolution is the usual explanation for why it generalises much better on Procgen. Third, compute is rarely the bottleneck. A ResNet-18 trunk at 84 × 84 costs about 0.3 GMACs per frame, a fraction of a millisecond on a GPU. What limits RL is the number of *environment interactions*, so the useful question is not “how many FLOPs?” but “how much does each sample teach the network?”.

<figure class="plate"><div class="fig" data-fig="impala"><noscript>The IMPALA encoder: input frames go through three stacks of convolution, max-pooling and two residual blocks (16, 32, 32 channels), then a 256-unit fully connected layer, then policy and value heads.</noscript></div><figcaption><b>The IMPALA encoder.</b> Click a block. A small ResNet, still the default pixel encoder in many RL papers.</figcaption></figure>

Bigger encoders do help — when the algorithm can make use of them. Widening the IMPALA encoder four times was a key ingredient of BBF, which reached human-level efficiency on Atari 100k (Schwarzer et al. 2023), and Procgen scores rise with encoder width. But scaling a pixel agent is harder than scaling a classifier: larger networks overfit the moving targets faster and lose plasticity sooner (see below), so width only pays off together with augmentation, self-supervised losses and resets.

Here are the two standard encoders in PyTorch. Both take uint8 frames and scale them inside the network, so the replay buffer can store bytes:

```python
# no-run: pixel encoders (needs torch)
import torch
import torch.nn as nn
import torch.nn.functional as F

class NatureCNN(nn.Module):
    def __init__(self, c_in=4, out=512):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c_in, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(64 * 7 * 7, out), nn.ReLU())
    def forward(self, x):                                   # x: uint8, (batch, c_in, 84, 84)
        return self.net(x.float() / 255.0)

class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(ch, ch, 3, padding=1), nn.Conv2d(ch, ch, 3, padding=1)
    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))

class ImpalaCNN(nn.Module):
    def __init__(self, c_in=4, widths=(16, 32, 32), out=256):
        super().__init__()
        layers = []
        for ch in widths:
            layers += [nn.Conv2d(c_in, ch, 3, padding=1), nn.MaxPool2d(3, 2, padding=1),
                       ResidualBlock(ch), ResidualBlock(ch)]
            c_in = ch
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(widths[-1] * 11 * 11, out)
    def forward(self, x):                                   # x: uint8, (batch, c_in, 84, 84)
        h = F.relu(self.trunk(x.float() / 255.0))
        return F.relu(self.head(torch.flatten(h, 1)))
```

A few details matter more than they look. There is no batch normalisation: its running statistics drift as the policy’s data distribution changes, and the train/eval switch changes the network’s output between acting and learning. Use LayerNorm after the dense layer if you need normalisation. Initialise the policy head with small weights (orthogonal with gain 0.01, as in Chapter 10), so the initial policy is close to uniform. And in actor-critic methods with a replay buffer (SAC, DrQ), let only the **critic’s** loss train the encoder, and detach the encoder output before the actor: the critic’s regression signal is much richer than the actor’s.

## Augmentation: the decisive trick

<figure class="plate"><div class="fig" data-fig="augment"><noscript>Random shift augmentation: an 84 × 84 frame is padded by 4 pixels and cropped back at a random offset; several augmented copies of the same frame are shown.</noscript></div><figcaption><b>Random shift.</b> A tiny translation, applied independently to every sample in the batch.</figcaption></figure>

In 2020, two papers showed that the biggest single gain for pixel RL was something every vision engineer already does. RAD (Laskin et al.) and DrQ (Kostrikov et al.) applied a **random shift** — pad the 84 × 84 frame by 4 pixels, crop back at a random offset — to every observation sampled from the replay buffer. A plain SAC agent then matched or beat elaborate representation-learning methods on the DeepMind Control suite. DrQ added one refinement: average the TD target over several augmented copies of the next observation.

<div class="eq" markdown="1">
<span class="eq-k">The DrQ target</span>
*y* = *r* + γ · (1/*K*) Σ<sub>k</sub> [ min<sub>j</sub> Q̄<sub>j</sub>(aug<sub>k</sub>(*s*′), *a*′<sub>k</sub>) − α log π(*a*′<sub>k</sub> ∣ aug<sub>k</sub>(*s*′)) ],  *a*′<sub>k</sub> ∼ π(· ∣ aug<sub>k</sub>(*s*′))
<span class="eq-w">The usual SAC target (Chapter 11), averaged over K randomly shifted copies of the next frame. The critic is then trained on M shifted copies of the current frame. Averaging makes the target smoother and less noisy; the paper used K = M = 2.</span>
</div>

Why does a 4-pixel shift matter so much? Because of the moving targets. With few samples, a CNN critic can fit its training targets exactly by memorising pixel positions — and in RL, those memorised values become the next round of targets. Augmentation says: *a state shifted by a few pixels has the same value.* That is a smoothness prior on the value function. It costs a little bias (a 4-pixel shift of the agent really does change its value slightly) and buys a large reduction in variance.

You can see the trade in a small experiment. The “critic” is a linear model on raw pixels, fitted by ridge regression. Each state is an 84 × 84 image of a 4 × 4 agent at a random position, its true value is how far right the agent is, and the training targets carry noise, as TD targets do. Compare fitting the raw states with fitting K randomly shifted copies of each, all keeping the original target:

```python
import numpy as np

rng = np.random.default_rng(0)
H = W = 84

def render(rows, cols):
    img = np.zeros((len(rows), H, W))
    for i, (r, c) in enumerate(zip(rows, cols)):
        img[i, r:r + 4, c:c + 4] = 1.0
    return img

def value(cols):                                   # the true value of a state: how far right the agent is
    return cols / (W - 4)

def shift(imgs, pad=4):                            # DrQ / RAD random shift
    p = np.pad(imgs, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    dy, dx = rng.integers(0, 2 * pad + 1, size=(2, len(imgs)))
    return np.stack([p[i, y:y + H, x:x + W] for i, (y, x) in enumerate(zip(dy, dx))])

def ridge(Xtr, ytr, Xte, lam=1e-2):                # a linear critic on raw pixels (solved in its dual form)
    A, B = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
    m = ytr.mean()
    alpha = np.linalg.solve(A @ A.T + lam * np.eye(len(A)), ytr - m)
    return m + A @ A.T @ alpha, m + B @ A.T @ alpha

r_te, c_te = rng.integers(0, H - 3, 2000), rng.integers(0, W - 3, 2000)
X_test, y_test = render(r_te, c_te), value(c_te)
print(f"{'states':>6s}  {'augmentation':26s} {'train MSE':>9s} {'test MSE':>9s}")
for N in [64, 256]:
    r, c = rng.integers(0, H - 3, N), rng.integers(0, W - 3, N)
    X, y = render(r, c), value(c) + 0.1 * rng.standard_normal(N)            # noisy TD-style targets
    for K in [0, 4, 16]:
        Xa, ya = (X, y) if K == 0 else (np.concatenate([shift(X) for _ in range(K)]), np.tile(y, K))
        fit, pred = ridge(Xa, ya, X_test)
        label = "none" if K == 0 else f"{K} random shifts per state"
        print(f"{N:6d}  {label:26s} {np.mean((fit - ya) ** 2):9.4f} {np.mean((pred - y_test) ** 2):9.4f}")
print(f"        {'(predict the mean value)':26s} {'':9s} {np.mean((y_test.mean() - y_test) ** 2):9.4f}")
```

```text
states  augmentation               train MSE  test MSE
    64  none                          0.0000    0.0751
    64  4 random shifts per state     0.0052    0.0573
    64  16 random shifts per state    0.0042    0.0449
   256  none                          0.0005    0.0416
   256  4 random shifts per state     0.0018    0.0194
   256  16 random shifts per state    0.0038    0.0175
        (predict the mean value)                0.0896
```

Without augmentation the critic fits its 64 noisy targets perfectly (training error 0.0000, noise included) and generalises barely better than predicting the average everywhere: 0.0751 against 0.0896. With 16 shifted copies per state it can no longer fit the noise, and its test error falls to 0.0449. With 256 states, augmentation cuts the test error from 0.0416 to 0.0175. The same thing happens inside a CNN critic, with one addition: in RL these predictions become the next targets, so the memorised version keeps feeding its own errors back in.

Practical rules that hold up across papers:

- **Random shift is the workhorse.** Random crops of a larger render work similarly. Colour jitter, rotations and cutout help less, and augmentations that change task-relevant information hurt: do not flip images horizontally when left and right are different actions.
- **Augment the current and next observations independently**, and use the same augmentation for actor and critic inputs within a sample.
- **DrQ-v2** (Yarats et al. 2021) is the strong, simple baseline for continuous control from pixels: DDPG instead of SAC, 3-step returns, exploration noise decaying from 1.0 to 0.1, random shift implemented with `grid_sample`, and a replay buffer of a million transitions. It was the first model-free method to solve humanoid locomotion from pixels in the DeepMind Control suite.
- **For generalisation to new visual conditions** — backgrounds, lighting, distractors — stronger augmentations help the encoder, but applying them to the TD target destabilises learning. SVEA (Hansen et al. 2021) feeds strongly augmented observations only to the critic’s prediction, and computes targets from unaugmented ones.

Here is a vectorised random shift, as in DrQ-v2, and where augmentation goes in a critic update:

```python
# no-run: random shift on the GPU, and a DrQ-style critic update (needs torch)
def random_shift(x, pad=4):
    """Replicate-pad, then crop an h x w window at an independent random integer offset per image (DrQ-v2)."""
    n, c, h, w = x.shape                                    # assumes h == w
    x = F.pad(x.float(), (pad, pad, pad, pad), mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    grid1d = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device)[:h]
    grid1d = grid1d.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    base = torch.cat([grid1d, grid1d.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
    offset = torch.randint(0, 2 * pad + 1, (n, 1, 1, 2), device=x.device).float() * 2.0 / (h + 2 * pad)
    return F.grid_sample(x, base + offset, padding_mode="zeros", align_corners=False)

def critic_loss(batch, encoder, critic, critic_target, actor, alpha, gamma=0.99, K=2, M=2):
    obs, act, rew, next_obs, done = batch                   # obs: uint8 (B, C, 84, 84)
    with torch.no_grad():
        targets = []
        for _ in range(K):                                  # average the target over K shifted next frames
            z2 = encoder(random_shift(next_obs))
            a2, logp2 = actor(z2)
            q2 = torch.min(*critic_target(z2, a2)) - alpha * logp2
            targets.append(rew + gamma * (1 - done) * q2)
        y = torch.stack(targets).mean(0)
    loss = 0.0
    for _ in range(M):                                      # and fit it from M shifted current frames
        q1, q2 = critic(encoder(random_shift(obs)), act)
        loss = loss + F.mse_loss(q1, y) + F.mse_loss(q2, y)
    return loss / M                                         # the encoder is trained by this loss only
```

## Learning the representation on purpose

Augmentation regularises the encoder; **auxiliary losses** give it more to learn from than the reward. The main families:

- **Contrastive** — CURL (Laskin, Srinivas & Abbeel 2020): two augmentations of the same observation should map to nearby embeddings, and different observations to distant ones (an InfoNCE loss with a momentum encoder, as in MoCo). RAD later showed that augmentation alone matched most of CURL’s gains on the DeepMind Control suite, so the contrastive loss mattered less than it first seemed.
- **Self-predictive** — SPR (Schwarzer et al. 2021): from the current embedding and the next few actions, predict the embeddings of the next few observations, as computed by a slowly updated target encoder (the BYOL recipe). The encoder learns features that capture the dynamics, which is what an agent needs.
- **Reconstruction** — decoders that rebuild the image (SAC-AE, world models). Pixel reconstruction spends capacity on irrelevant detail such as backgrounds and textures; in model-free agents it has largely given way to latent prediction.

**BBF** (“Bigger, Better, Faster”; Schwarzer et al. 2023) put these together and reached human-level performance on Atari 100k with a model-free agent: SPR, a four-times wider IMPALA encoder, periodic resets, and schedules that raise γ and shorten the n-step return over training.

**Plasticity and resets.** A network trained on a stream of changing targets slowly loses its ability to learn new ones — its features saturate, many ReLUs stop firing, and gradients shrink. Nikishin et al. (2022) called the early-data version the *primacy bias*: an agent that over-fits its first experiences never fully recovers. The remedy is crude and effective: every so often, re-initialise the last layers (or shrink all weights towards a fresh initialisation) while keeping the replay buffer. Resets are what make high **replay ratios** — many gradient updates per environment step — pay off, and high replay ratios are how sample-efficient agents squeeze more out of each interaction.

## Pretrained encoders

Why learn vision from reward at all, when ImageNet, self-supervised and video-language models already exist? Freeze a pretrained backbone, train a small policy on its features, and the RL problem shrinks to a few hundred dimensions. The evidence is mixed, and the pattern behind it is useful:

- **For imitation learning** from a modest number of demonstrations, pretrained encoders clearly help. R3M (Nair et al. 2022), MVP (Xiao et al. 2022) and VC-1 (Majumdar et al. 2023) were trained on egocentric video or large image collections specifically for robot manipulation, and modern vision-language-action models build on web-scale backbones such as SigLIP and DINOv2 (Chapter 20).
- **For RL from reward**, a well-tuned from-scratch encoder with augmentation often matches frozen generic features (Hansen et al. 2022). ImageNet features are built to be invariant to exactly the things control needs: small shifts in position, scale and orientation. The precise location of a gripper or a ball is detail a classifier learns to discard.
- **The middle ground** works best in practice: start from pretrained weights, fine-tune with a small learning rate, and keep augmentation.

Two implementation traps catch nearly everyone who plugs a pretrained CNN into an agent. First, **frame stacks**: a pretrained network expects 3 RGB channels, not 12. Encode each frame separately and concatenate the features (late fusion) rather than changing the first convolution. Second, **BatchNorm**: calling `agent.train()` before each update silently switches a frozen backbone’s BatchNorm layers back to training mode, so their running statistics drift towards your game’s frames and the features change under the policy. Keep the backbone in eval mode explicitly:

```python
# no-run: a frozen ImageNet ResNet-18 as a pixel encoder, with late fusion over stacked frames (needs torch, torchvision)
import contextlib
import torchvision

class PretrainedFrames(nn.Module):
    def __init__(self, n_frames=3, out=256, freeze=True):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        self.trunk = nn.Sequential(*list(r.children())[:-1])            # up to global pooling: 512 features
        self.freeze, self.n = freeze, n_frames
        if freeze:
            self.trunk.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.head = nn.Sequential(nn.Linear(512 * n_frames, out), nn.LayerNorm(out), nn.Tanh())

    def train(self, mode=True):                             # agent.train() must not wake up frozen BatchNorm
        super().train(mode)
        if self.freeze:
            self.trunk.eval()
        return self

    def forward(self, x):                                   # x: uint8, (batch, 3 * n_frames, H, W)
        b = x.shape[0]
        f = (x.float().div(255).view(b * self.n, 3, *x.shape[-2:]) - self.mean) / self.std
        with torch.no_grad() if self.freeze else contextlib.nullcontext():
            z = self.trunk(f).flatten(1)                    # each frame encoded separately: late fusion
        return self.head(z.view(b, -1))
```

## World models from pixels

The most sample-efficient pixel agents learn a model. DreamerV3 (Hafner et al. 2023) encodes each image into a compact latent state, learns to predict the next latent state and reward from the current one and the action, and trains its actor and critic entirely on imagined rollouts in that latent space (Chapter 12). With one set of hyperparameters it learns Atari, DeepMind Control, Minecraft and others, and it was the first agent to collect diamonds in Minecraft from scratch. EfficientZero (Ye et al. 2021) combines a learned latent model with Monte Carlo tree search in the style of MuZero, and was the first to reach super-human median performance on Atari 100k. Both train their encoder mainly through prediction rather than through reward — the same lesson as SPR.

## A pixel PPO agent, ready to run

To train an Atari agent with PPO, combine Chapter 7’s `make_env` (the observation pipeline above) with Chapter 10’s PPO loop, and replace its `Agent` with this one. The encoder is shared between actor and critic: on-policy PPO has no replay buffer, so it uses no augmentation by default.

```python
# no-run: drop-in pixel Agent for Chapter 10's PPO script, with environments from Chapter 7's make_env
envs = gym.vector.SyncVectorEnv([lambda i=i: make_env("ALE/Breakout-v5", seed=i) for i in range(N)],
                                autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
obs_shape, n_act = envs.single_observation_space.shape, envs.single_action_space.n      # (4, 84, 84), actions

class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ImpalaCNN(c_in=obs_shape[0])
        self.actor = layer(256, n_act, 0.01)                # small initial logits: a near-uniform policy
        self.critic = layer(256, 1, 1.0)
    def value(self, x):
        return self.critic(self.encoder(x)).squeeze(-1)
    def act(self, x, a=None):
        h = self.encoder(x)
        dist = torch.distributions.Categorical(logits=self.actor(h))
        a = dist.sample() if a is None else a
        return a, dist.log_prob(a), dist.entropy(), self.critic(h).squeeze(-1)

# In the rollout buffer, store observations as uint8: obs_b = torch.zeros((T, N) + obs_shape, dtype=torch.uint8)
# Typical Atari settings: N = 8 envs, T = 128, lr = 2.5e-4 (annealed), 4 epochs, 4 minibatches, clip 0.1, ent_coef 0.01
```

<div class="callout ml"><span class="ct">ML brain</span>Map it onto what you know. The encoder is a CNN trained by a regression loss whose labels are its own predictions one step later — so think “self-distillation with a teacher that is also the student”, and expect what that implies: augmentation and a slowly moving target network (an EMA teacher, as in BYOL or DINO) are stabilisers, not optional extras. Pretrained backbones transfer worse than in classification because control needs equivariance (where exactly is it?) rather than invariance (what is it?). And for deployment on a robot, the encoder is the part you quantise and prune: a policy at 50 Hz with a ResNet-18 trunk leaves plenty of room on an embedded GPU, but the latency budget includes the camera pipeline too.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“Pixel RL is slow because CNNs are expensive.”</span><span class="fix">A ResNet-18 trunk costs about 0.3 GMACs per 84 × 84 frame and the Nature CNN 9 MMACs. The bottleneck is environment interactions and how much each one teaches the network, not FLOPs.</span></li><li><span class="myth">“Augmentation in RL is the same as in classification.”</span><span class="fix">The mechanics are the same, but here it protects a regression on <i>self-generated, moving</i> targets. In the experiment above, the unaugmented critic fitted its noisy targets perfectly and generalised barely better than a constant; 16 shifts per state cut its test error from 0.0751 to 0.0449.</span></li><li><span class="myth">“A better pretrained backbone gives a better agent.”</span><span class="fix">For RL from reward, frozen ImageNet features are often no better than a small encoder trained from scratch with augmentation, because classifiers learn to ignore exactly the positional detail control needs. Pretraining helps most for imitation from few demonstrations.</span></li><li><span class="myth">“One frame is enough if the CNN is deep.”</span><span class="fix">Velocity is not in a single frame at all: the linear read-out above scored a negative R² from one frame, 0.73 from two and 0.87 from four. No depth recovers information that is not in the input.</span></li><li><span class="myth">“A frozen backbone stays frozen.”</span><span class="fix"><code>requires_grad_(False)</code> stops the gradients but not the BatchNorm running statistics. A call to <code>agent.train()</code> switches them back on unless the backbone is kept in eval mode.</span></li></ul></div>

## Key Takeaways

- Pixel RL is hard because the encoder learns from a weak, scalar, self-generated signal, the targets move, and a single frame hides velocity.
- The observation pipeline (frame skip, max-pool, grey-scale, stack, no-op starts, sticky actions, reward clipping) is part of the algorithm. Get it exactly right.
- RL encoders are small. The IMPALA ResNet beats the Nature CNN on generalisation; wider encoders help only with augmentation, auxiliary losses and resets.
- Random-shift augmentation is the single most effective trick: a smoothness prior that stops the critic from memorising pixel positions and feeding the errors back into its targets.
- Self-predictive losses (SPR) and periodic resets push sample efficiency further; BBF reached human-level Atari 100k this way.
- Pretrained encoders help imitation more than RL; fine-tune rather than freeze, use late fusion for frame stacks, and keep BatchNorm in eval mode.
- World models (DreamerV3, EfficientZero) are the most sample-efficient pixel agents.

## Check Yourself

<details class="check"><summary>Why does Atari preprocessing take an element-wise max over the last two frames?</summary><p>Some Atari games draw certain sprites only on alternate frames to save hardware. A single frame can miss them entirely; the max of two consecutive frames contains every sprite.</p></details>
<details class="check"><summary>The IMPALA encoder has fewer parameters than the Nature CNN but about six times the MACs. Where does the compute go?</summary><p>Into 3 × 3 convolutions at full and half resolution before pooling (84 × 84 and 42 × 42 feature maps). The Nature CNN downsamples by 4 in its first layer. The IMPALA encoder’s small dense layer (32 × 11 × 11 inputs) is why it has fewer parameters.</p></details>
<details class="check"><summary>In what sense is random-shift augmentation a bias–variance trade-off for the critic?</summary><p>It assumes a state shifted by a few pixels has the same value, which is slightly wrong (bias), and in exchange it stops the critic from fitting noise at exact pixel positions (much lower variance). In RL the variance matters doubly, because the critic’s errors become the next targets.</p></details>
<details class="check"><summary>You plug a frozen ImageNet ResNet into your agent and performance degrades slowly over training even though no gradient reaches the backbone. What is the likely bug?</summary><p>BatchNorm running statistics are updating because the module is in train mode (for example after agent.train()), so the features drift towards the game’s image statistics. Keep the backbone in eval mode explicitly.</p></details>
<details class="check"><summary>Why does SVEA apply strong augmentation only to the critic’s prediction and not to its target?</summary><p>Strong augmentations make the target noisy and biased, and noisy targets destabilise TD learning. Computing targets from clean observations keeps them stable, while the prediction branch still learns to be invariant to the augmentation.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Human-level control through deep reinforcement learning | Mnih et al., 2015 | [Nature](https://www.nature.com/articles/nature14236) | The Nature CNN and Atari preprocessing |
| Revisiting the Arcade Learning Environment | Machado et al., 2018 | [arXiv:1709.06009](https://arxiv.org/abs/1709.06009) | Sticky actions; evaluation protocol |
| IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures | Espeholt et al., 2018 | [arXiv:1802.01561](https://arxiv.org/abs/1802.01561) | The IMPALA encoder |
| Leveraging Procedural Generation to Benchmark Reinforcement Learning (Procgen) | Cobbe et al., 2020 | [arXiv:1912.01588](https://arxiv.org/abs/1912.01588) | Generalisation benchmark; encoder comparisons |
| Model-Based Reinforcement Learning for Atari (SimPLe; Atari 100k) | Kaiser et al., 2019 | [arXiv:1903.00374](https://arxiv.org/abs/1903.00374) | The Atari 100k benchmark |
| DeepMind Control Suite | Tassa et al., 2018 | [arXiv:1801.00690](https://arxiv.org/abs/1801.00690) | Continuous control from pixels |
| Reinforcement Learning with Augmented Data (RAD) | Laskin et al., 2020 | [arXiv:2004.14990](https://arxiv.org/abs/2004.14990) | Augmentation alone matches representation learning |
| Image Augmentation Is All You Need (DrQ) | Kostrikov, Yarats & Fergus, 2020 | [arXiv:2004.13649](https://arxiv.org/abs/2004.13649) | Random shift; averaged targets |
| Mastering Visual Continuous Control: Improved Data-Augmented RL (DrQ-v2) | Yarats et al., 2021 | [arXiv:2107.09645](https://arxiv.org/abs/2107.09645) | DrQ-v2 recipe; vectorised random shift |
| CURL: Contrastive Unsupervised Representations for Reinforcement Learning | Laskin, Srinivas & Abbeel, 2020 | [arXiv:2004.04136](https://arxiv.org/abs/2004.04136) | Contrastive auxiliary loss |
| Data-Efficient Reinforcement Learning with Self-Predictive Representations (SPR) | Schwarzer et al., 2021 | [arXiv:2007.05929](https://arxiv.org/abs/2007.05929) | Latent prediction loss |
| Bigger, Better, Faster: Human-level Atari with human-level efficiency (BBF) | Schwarzer et al., 2023 | [arXiv:2305.19452](https://arxiv.org/abs/2305.19452) | Wider encoders, resets, schedules |
| The Primacy Bias in Deep Reinforcement Learning | Nikishin et al., 2022 | [arXiv:2205.07802](https://arxiv.org/abs/2205.07802) | Plasticity loss and resets |
| Stabilizing Deep Q-Learning with ConvNets and Vision Transformers under Data Augmentation (SVEA) | Hansen, Su & Wang, 2021 | [arXiv:2107.00644](https://arxiv.org/abs/2107.00644) | Strong augmentation without unstable targets |
| On Pre-Training for Visuo-Motor Control: Revisiting a Learning-from-Scratch Baseline | Hansen et al., 2022 | [arXiv:2212.05749](https://arxiv.org/abs/2212.05749) | From-scratch encoders versus frozen pretrained ones |
| R3M: A Universal Visual Representation for Robot Manipulation | Nair et al., 2022 | [arXiv:2203.12601](https://arxiv.org/abs/2203.12601) | Video-language pretraining for control |
| Masked Visual Pre-training for Motor Control (MVP) | Xiao et al., 2022 | [arXiv:2203.06173](https://arxiv.org/abs/2203.06173) | MAE pretraining for control |
| Where are we in the search for an Artificial Visual Cortex for Embodied Intelligence? (VC-1) | Majumdar et al., 2023 | [arXiv:2303.18240](https://arxiv.org/abs/2303.18240) | Pretrained visual representations for embodied AI |
| Mastering Diverse Domains through World Models (DreamerV3) | Hafner et al., 2023 | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) | World models from pixels |
| Mastering Atari Games with Limited Data (EfficientZero) | Ye et al., 2021 | [arXiv:2111.00210](https://arxiv.org/abs/2111.00210) | Latent model + search on Atari 100k |
| CleanRL | Huang et al., 2022 | [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Single-file PPO/DQN Atari implementations and settings |
| DrQ-v2 code | Yarats et al., 2021 | [github.com/facebookresearch/drqv2](https://github.com/facebookresearch/drqv2) | The vectorised random-shift implementation |
