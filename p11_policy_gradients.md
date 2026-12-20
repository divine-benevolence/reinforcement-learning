---
title: "Step 11 — Policy Gradients & REINFORCE"
description: "Pathway step 11. Instead of learning values and acting greedily, parameterise the policy and climb the gradient of expected return. Value-based versus policy-based methods, softmax (categorical) policies, the log-derivative trick, rollouts, REINFORCE, baselines and the entropy bonus — the family every LLM RL algorithm belongs to."
---

[← Back to Contents](./README.md)

# Policy Gradients & REINFORCE

> **The one-sentence version:** Make the policy itself a network that outputs action probabilities, try things with it, and nudge up the log-probability of each action in proportion to how much better than expected things turned out — that is REINFORCE, and every algorithm used to post-train language models today is a refinement of it.

{% include stepkit.html %}

## Two roads to a good policy

Everything so far has been <dfn id="c-value-based">value-based</dfn>: learn Q, then act by taking the argmax. <span class="term" data-t="dqn">DQN</span> is the pinnacle of that road. It has three limits:

- **Continuous actions.** A robot joint torque is a real number. “Take the max over actions” becomes an optimisation problem at every step.
- **Huge action spaces.** A language model chooses among ~150,000 tokens at every step. One Q-value per token, learned from scratch, is hopeless.
- **Stochastic policies.** An argmax policy is deterministic. In rock–paper–scissors, or whenever the agent can’t see everything, the best policy is random.

The other road learns the policy directly. Give a network parameters θ, have it output π(*a* ∣ *s*; θ), and adjust θ by gradient ascent on the expected return J(θ) = 𝔼[*G*]. That is a <dfn id="c-policy-gradient">policy gradient</dfn> method, and the family of methods that learn the policy directly, with or without a value function to help, is called <dfn id="c-policy-based">policy-based</dfn>.

For discrete actions, the policy network ends in a softmax: logits in, a probability for each action out, then sample. That is a <dfn id="c-categorical-policy">categorical policy</dfn> — a <span class="term" data-t="stochastic-policy">stochastic policy</span> over a finite set. You have built hundreds: it is the head of every classifier. And it is exactly what an LLM is at every step: a categorical distribution over the next token.

## The trick that makes it possible

We want ∇<sub>θ</sub> 𝔼<sub>τ∼π<sub>θ</sub></sub>[*G*(τ)]. The difficulty: θ changes *which trajectories happen*, and the environment that turns actions into states and rewards is not differentiable — it is a physics engine, an Atari emulator, a human rater, a unit test.

The way through is the <dfn id="c-log-derivative-trick">log-derivative trick</dfn> (also called the score-function or likelihood-ratio estimator). For any distribution *p*<sub>θ</sub>:

<div class="eq" markdown="1">
<span class="eq-k">The log-derivative trick</span>
∇<sub>θ</sub> 𝔼<sub>x∼p<sub>θ</sub></sub>[ f(x) ] = Σₓ f(x) ∇<sub>θ</sub>p<sub>θ</sub>(x) = Σₓ f(x) p<sub>θ</sub>(x) ∇<sub>θ</sub> log p<sub>θ</sub>(x) = 𝔼<sub>x∼p<sub>θ</sub></sub>[ f(x) ∇<sub>θ</sub> log p<sub>θ</sub>(x) ]
</div>

using ∇p = p ∇log p. The gradient of an expectation becomes an expectation of something we can compute — so we can estimate it by sampling. *f* never needs to be differentiated: it can be a black box.

Apply it to trajectories. The log-probability of a trajectory is Σₜ log π(*a*ₜ ∣ *s*ₜ; θ) plus the log-probabilities of the environment’s transitions — and those don’t depend on θ, so their gradient is zero. The model of the environment drops out entirely:

<div class="eq" markdown="1">
<span class="eq-k">The policy gradient (REINFORCE)</span>
∇<sub>θ</sub> J(θ) = 𝔼[ Σₜ *G*ₜ ∇<sub>θ</sub> log π(*a*ₜ ∣ *s*ₜ; θ) ]
<span class="eq-w">Raise the log-probability of each action taken, in proportion to the return that followed it.</span>
</div>

where *G*ₜ is the <span class="term" data-t="return">return</span> from time *t* onwards. (An action cannot affect rewards that came before it, so only the reward-to-go multiplies it.)

## REINFORCE

To estimate that expectation, run the current policy in the environment and record what happens: a <dfn id="c-rollout">rollout</dfn>. Collect a batch of rollouts, compute each step’s return-to-go, and step θ along the average of *G*ₜ ∇ log π(*a*ₜ ∣ *s*ₜ). That is <dfn id="c-reinforce">REINFORCE</dfn> (Williams, 1992). It is <span class="term" data-t="on-policy">on-policy</span> and <span class="term" data-t="monte-carlo">Monte Carlo</span>: it needs fresh rollouts from the current policy, and complete returns.

Read the update as English: **make actions that were followed by high return more likely, and actions followed by low return less likely, in proportion to the return.** The ∇ log π part is the direction that raises the probability of the action taken; *G*ₜ says how hard to push.

<figure class="plate"><div class="fig" data-fig="pg"><noscript>Three actions with probabilities 30%, 40%, 30% before; their returns 2, 9, 5; the baseline is their mean, 5.3; after the update, "stay" (above the baseline) gains probability and "left" (below) loses it.</noscript></div><figcaption><b>One policy-gradient step.</b> Each action’s log-probability moves in proportion to how much better than the baseline its return was.</figcaption></figure>

## Baselines: subtract what you expected

Raw REINFORCE has a flaw. If every return is positive — CartPole gives +1 per step — every action taken gets pushed up, good and bad alike; only the *amounts* differ. The gradient is still correct on average, but its variance is enormous, so learning is slow and noisy.

The fix is to subtract a <dfn id="c-baseline">baseline</dfn> *b*(*s*) from the return: use (*G*ₜ − *b*(*s*ₜ)) instead of *G*ₜ. Since 𝔼<sub>a∼π</sub>[∇ log π(*a* ∣ *s*)] = 0 (probabilities sum to one, so their gradients sum to zero), subtracting anything that doesn’t depend on the action leaves the expected gradient unchanged — and can shrink the variance dramatically. The natural choice is *b*(*s*) = <span class="term" data-t="state-value">V(*s*)</span>, which makes *G*ₜ − V(*s*ₜ) an estimate of the <span class="term" data-t="advantage">advantage</span>: “better or worse than usual from here?”

<div class="lab" data-lab="reinforce" id="lab-reinforce"></div>

Here is REINFORCE from scratch on CartPole, with a linear softmax policy over the four state numbers. The baseline is a running average of the return-to-go at each time step — crude, but it does not depend on the action, so it is allowed.

```python
import numpy as np
import gymnasium as gym

def reinforce(use_baseline, seed, episodes=300, lr=0.05, gamma=0.99):
    env, rng = gym.make("CartPole-v1"), np.random.default_rng(seed)
    W = np.zeros((4, 2))                                   # logits = state @ W  (a categorical policy)
    b = np.zeros(501)                                      # baseline: running mean of G_t at each time t
    lengths = []
    for ep in range(episodes):
        s, _ = env.reset(seed=1000 * seed + ep)
        S, A, R = [], [], []
        while True:                                        # one rollout with the current policy
            z = s @ W; p = np.exp(z - z.max()); p /= p.sum()
            a = rng.choice(2, p=p)
            s2, r, terminated, truncated, _ = env.step(a)
            S.append(s); A.append(a); R.append(r); s = s2
            if terminated or truncated:
                break
        T, G, g = len(R), np.zeros(len(R)), 0.0
        for t in reversed(range(T)):                       # returns-to-go
            g = R[t] + gamma * g; G[t] = g
        adv = G - b[:T] if use_baseline else G
        b[:T] += 0.1 * (G - b[:T])
        S = np.array(S); Z = S @ W
        P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        grad_logp = np.eye(2)[A] - P                       # d log softmax / d logits, for the actions taken
        W += lr * S.T @ (grad_logp * adv[:, None]) / T     # ascend  sum_t adv_t * grad log pi(a_t | s_t)
        lengths.append(T)
    return np.mean(lengths[-50:])

for use_baseline in [False, True]:
    scores = [reinforce(use_baseline, seed) for seed in range(3)]
    print(f"baseline={str(use_baseline):5s}: average episode length over the last 50 episodes, "
          f"3 seeds: {np.round(scores).astype(int)}  (500 is the maximum)")
```

```text
baseline=False: average episode length over the last 50 episodes, 3 seeds: [155 156 165]  (500 is the maximum)
baseline=True : average episode length over the last 50 episodes, 3 seeds: [332 317 257]  (500 is the maximum)
```

Same algorithm, same learning rate, same seeds: subtracting even this crude baseline roughly doubles the score after 300 episodes.

## Keep it curious: the entropy bonus

A softmax policy trained by gradient ascent tends to become confident fast — often too fast, locking onto a mediocre action before it has explored others, the policy-gradient version of the greedy agent from Step 6. The common remedy is an <dfn id="c-entropy-bonus">entropy bonus</dfn>: add β · H(π(· ∣ *s*)) to the objective, where H is the entropy of the action distribution. It rewards the policy for keeping some randomness, a soft and adaptive form of <span class="term" data-t="exploration">exploration</span>. Typical β values are around 0.01. (Step 19 meets the opposite problem in LLM training — entropy collapsing to zero — and the same knob.)

In a deep learning framework, the whole method is a weighted log-likelihood loss:

```python
# no-run: the REINFORCE loss in PyTorch (illustrative)
dist = torch.distributions.Categorical(logits=policy(states))   # pi(. | s_t) for each step of the rollouts
logp = dist.log_prob(actions)                                   # log pi(a_t | s_t)
adv = (returns_to_go - baseline).detach()                       # a constant weight per step: no gradient
loss = -(logp * adv).mean() - 0.01 * dist.entropy().mean()      # minus sign: optimisers minimise
opt.zero_grad(); loss.backward(); opt.step()
```

<div class="callout ml"><span class="ct">ML brain</span>Look at that loss: it is cross-entropy on the model’s own samples, each weighted by its advantage. Set every weight to +1 and use expert data instead of your own samples, and it <i>is</i> supervised fine-tuning. So SFT says “make these outputs more likely”; REINFORCE says “make your own outputs more or less likely, depending on how well they scored.” The baseline is a control variate, the same variance-reduction tool used in gradient estimators for VAEs and discrete latent variables. Every LLM RL method you will meet — PPO, RLOO, GRPO — is this loss with a better advantage estimate and some guard rails.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>You’re learning to throw a ball into a bucket. After each throw, if it went in better than usual, you think “do more of whatever I just did”; if it was worse than usual, “do less of that.” You don’t need anyone to tell you the perfect throw. You just keep a little randomness so you keep trying new things.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>Value-based</b> methods learn Q and take the argmax; <b>policy-based</b> methods learn π(a ∣ s; θ) directly with a <b>policy gradient</b>.</li>
<li>A <b>categorical policy</b> is a softmax over discrete actions — the shape of an LLM’s next-token distribution.</li>
<li>The <b>log-derivative trick</b> turns ∇𝔼[G] into 𝔼[G ∇ log π]; the environment never needs to be differentiable.</li>
<li><b>REINFORCE</b> estimates it from <b>rollouts</b> of the current policy: Σₜ Gₜ ∇ log π(aₜ ∣ sₜ).</li>
<li>A <b>baseline</b> b(s), ideally V(s), cuts variance without bias; an <b>entropy bonus</b> keeps the policy exploring.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Forget <b data-t="value-based">value-based</b> methods for a vocabulary of 150k tokens — you want a <b data-t="policy-based">policy-based</b> method. The LM head is already a <b data-t="categorical-policy">categorical policy</b>. Sample <b data-t="rollout">rollouts</b>, score them, and the <b data-t="log-derivative-trick">log-derivative trick</b> gives you a <b data-t="policy-gradient">policy gradient</b> without differentiating the grader. Plain <b data-t="reinforce">REINFORCE</b> works if you subtract a decent <b data-t="baseline">baseline</b>; add a small <b data-t="entropy-bonus">entropy bonus</b> if it collapses.”</p><span class="oh-who">— a researcher, sketching LLM RL on a whiteboard</span></div>

## Key Takeaways

- Policy gradients optimise the policy directly; they handle continuous actions, huge action spaces and stochastic policies, where argmax-over-Q struggles.
- ∇J = 𝔼[Σₜ Gₜ ∇ log π(aₜ ∣ sₜ)]: the environment’s dynamics drop out, so rewards can come from anything — a simulator, a human, a unit test.
- REINFORCE is on-policy Monte Carlo policy gradient: roll out, compute returns-to-go, step.
- Subtracting a baseline that doesn’t depend on the action keeps the gradient unbiased and slashes its variance; G − V(s) estimates the advantage.
- In code it is a weighted cross-entropy on your own samples; an entropy bonus discourages premature collapse.

## Check Yourself

<details class="check"><summary>Why doesn’t the policy gradient need a model of the environment’s transitions?</summary><p>The log-probability of a trajectory is a sum of policy terms and transition terms. Only the policy terms depend on θ, so the transition terms vanish from the gradient. We only need to sample trajectories, not differentiate through the environment.</p></details>
<details class="check"><summary>Every CartPole return is positive. Without a baseline, what happens to the probability of a bad action that was taken?</summary><p>It is still pushed up (by less than a good action). Only the relative sizes of the pushes favour good actions, so learning is noisy and slow. Subtracting a baseline makes below-average actions get pushed down.</p></details>
<details class="check"><summary>Why may the baseline depend on the state but not on the action?</summary><p>Because 𝔼<sub>a∼π</sub>[∇ log π(a ∣ s)] = 0, so b(s) · ∇ log π(a ∣ s) has zero expectation and adds no bias. A baseline that depends on the action would not cancel this way.</p></details>
<details class="check"><summary>What is the difference between the REINFORCE loss and supervised fine-tuning’s loss?</summary><p>SFT maximises log-probability of given (expert) outputs, all with weight one. REINFORCE maximises log-probability of the model’s own sampled outputs, each weighted by its (baseline-subtracted) return — negative weights push probability down.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>REINFORCE waits for the end of every episode and uses a crude baseline. Step 12 learns the baseline with a second network — a critic — and uses it to estimate advantages that are both less noisy and available before the episode ends.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Simple Statistical Gradient-Following Algorithms for Connectionist RL | Williams, 1992 | [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696) | REINFORCE and baselines |
| Policy Gradient Methods for RL with Function Approximation | Sutton, McAllester, Singh & Mansour, 2000 | [NeurIPS 1999](https://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation) | The policy gradient theorem |
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 13: policy gradient methods, REINFORCE with baseline |
| Spinning Up in Deep RL: Intro to Policy Optimization | Achiam / OpenAI, 2018 | [spinningup.openai.com](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) | The derivation via the log-derivative trick; reward-to-go |
| Asynchronous Methods for Deep RL (A3C) | Mnih et al., 2016 | [arXiv:1602.01783](https://arxiv.org/abs/1602.01783) | The entropy bonus in deep policy gradients |
| Gymnasium CartPole | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/environments/classic_control/cart_pole/) | The environment used in the code |
| Policy gradients (this guide, Chapter 8) | divine-benevolence, 2026 | [Chapter 8](08_policy_gradients.md) | The same ideas at reference depth |
