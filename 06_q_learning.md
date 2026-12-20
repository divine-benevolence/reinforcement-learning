---
title: "SARSA, Q-Learning & Off-Policy Learning"
description: "Tabular TD control in depth. SARSA, Expected SARSA and Q-learning as three targets for the same update; convergence conditions (GLIE, Robbins–Monro); cliff walking and why on-policy and off-policy learners choose different paths; maximization bias and double Q-learning; off-policy evaluation with ordinary and weighted importance sampling and their variance; and the bridge to deep Q-learning."
related:
  - { id: training-loss, why: "The Q-learning update is a squared-error step towards a bootstrapped target." }
---

[← Back to Contents](./README.md)

# SARSA, Q-Learning & Off-Policy Learning

> **The one-sentence version:** SARSA, Expected SARSA and Q-learning all nudge Q(s, a) towards “reward plus discounted value of what comes next”, and they differ only in what “what comes next” means — the action you actually take, the average under your policy, or the best action — which decides whether you learn about the policy you follow or the policy you wish you followed.

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“<b data-t="sarsa">SARSA</b> is <b data-t="on-policy">on-policy</b>, so on the cliff it learns the safe path; <b data-t="q-learning">Q-learning</b> is <b data-t="off-policy">off-policy</b> and learns the edge path, then falls off during ε-greedy training. And with noisy rewards the max gives you <b data-t="maximization-bias">maximization bias</b> — use double Q. If you go off-policy with returns, you need <b data-t="importance-sampling">importance sampling</b>, preferably weighted.”</p><span class="oh-who">— a postdoc, at the whiteboard</span></div>

## One update, three targets

All three algorithms maintain a **Q-table** and apply

<div class="eq" markdown="1">
<span class="eq-k">One update, three targets</span>
Q(*S*, *A*) ← Q(*S*, *A*) + α [ target − Q(*S*, *A*) ]
<span class="eq-w">Move the table entry a step α towards a target. SARSA, Expected SARSA and Q-learning differ only in what that target is.</span>
</div>

after each transition (*S*, *A*, *R*, *S*′). They differ only in the target:

| Algorithm | Target | Learns about |
|---|---|---|
| SARSA | *R* + γ Q(*S*′, *A*′), where *A*′ is the next action actually taken | the policy being followed (on-policy) |
| Expected SARSA | *R* + γ Σₐ π(*a* \| *S*′) Q(*S*′, *a*) | any policy π; on-policy if π is the behaviour policy |
| Q-learning | *R* + γ maxₐ Q(*S*′, *a*) | the greedy policy (off-policy) |

SARSA is named after the quintuple (*S*, *A*, *R*, *S*′, *A*′) it consumes. Expected SARSA removes the variance due to sampling *A*′ and is generally at least as good as SARSA; with π greedy it *is* Q-learning. Q-learning’s target is a sample of the Bellman **optimality** backup, so it learns Q\* no matter how the data were collected — as long as every state-action pair keeps being tried.

<figure class="plate"><div class="fig" data-fig="qtable"><noscript>A six-square corridor and its Q-table, filling in backwards from the goal as episodes accumulate.</noscript></div><figcaption><b>A Q-table filling in.</b> Value spreads back from the goal one step per episode in tabular one-step methods.</figcaption></figure>

## Convergence

Tabular Q-learning converges to Q\* with probability 1 (Watkins & Dayan 1992) if every pair is visited infinitely often and the step sizes satisfy the Robbins–Monro conditions Σα = ∞, Σα² < ∞. SARSA converges to Q\* if, in addition, the policy is **GLIE** — *greedy in the limit with infinite exploration* — for example ε-greedy with ε<sub>t</sub> = 1/*t*. In practice, constant α and ε are used. The guarantees then become “converges to a neighbourhood” — fine for tables, but they fall away entirely once a neural network replaces the table (Chapter 7).

## Cliff walking: the price of being off-policy

On the cliff-walking grid, stepping into the cliff costs −100 and sends you back to the start; every other step costs −1. The optimal path runs right along the cliff edge.

<figure class="plate"><div class="fig" data-fig="cliff"><noscript>Cliff walking: a 4×12 grid with the cliff along the bottom; the optimal path hugs the cliff edge while the safe path detours through the top row.</noscript></div><figcaption><b>Cliff walking</b> (Sutton &amp; Barto, Example 6.6). Q-learning learns the optimal edge path; SARSA learns a safer route.</figcaption></figure>

- **Q-learning** learns the values of the greedy policy, so it finds the edge path. But it *acts* ε-greedily, and a random step on the edge falls off the cliff. Its online return during training is worse.
- **SARSA** learns the values of the ε-greedy policy it actually runs. Those values account for occasional random steps, so states next to the cliff look bad and it learns a path one or two rows up. It earns more during training; if ε → 0, it converges to the optimal path too.

<div class="lab" data-lab="cliff" id="lab-cliff"></div>

Which is “right” depends on deployment. If the policy will keep exploring (or the robot’s actuators are noisy), SARSA’s caution is what you want. If exploration stops at deployment, Q-learning’s answer is better. This is the first appearance of a theme that runs through robotics RL: a policy that is optimal under ideal execution can be dangerous under real execution.

## Maximization bias and double Q-learning

The max in Q-learning’s target is taken over *noisy estimates*. Even if every estimate is unbiased, 𝔼[maxₐ Q̂(*a*)] ≥ maxₐ 𝔼[Q̂(*a*)]: the max picks whichever estimate happens to be too high. In Sutton and Barto’s Example 6.7, going “left” leads to a state B with ten actions, each paying N(−0.1, 1). Left is worse than “right” (reward 0), but the max over ten noisy estimates in B looks positive for a long time.

**Double Q-learning** keeps two tables. One chooses the action and the other evaluates it, so a value that is too high by chance is no longer automatically used to judge itself:

<div class="eq" markdown="1">
<span class="eq-k">The Double Q-learning update</span>
Q₁(*S*, *A*) ← Q₁(*S*, *A*) + α [ *R* + γ Q₂(*S*′, argmaxₐ Q₁(*S*′, *a*)) − Q₁(*S*, *A*) ]
<span class="eq-w">Table 1 chooses the best next action; table 2 says how good that action is. A value that is too high by chance in table 1 is no longer used to grade itself.</span>
</div>

and symmetrically with the roles swapped, choosing which table to update by coin flip.

```python
import numpy as np

# Sutton & Barto Example 6.7. From A: "right" ends with reward 0; "left" goes to B (reward 0).
# From B, each of 10 actions ends the episode with reward ~ N(-0.1, 1). So "left" is worse.
def run(double, episodes=300, runs=1000, eps=0.1, alpha=0.1, seed=0):
    rng = np.random.default_rng(seed)
    left = np.zeros(episodes)
    for _ in range(runs):
        QA = [np.zeros(2), np.zeros(2)]                 # two estimates for state A (left, right)
        QB = [np.zeros(10), np.zeros(10)]               # two estimates for state B
        for ep in range(episodes):
            qa = QA[0] + QA[1] if double else QA[0]
            a = rng.integers(2) if rng.random() < eps else rng.choice(np.flatnonzero(qa == qa.max()))
            left[ep] += (a == 0) / runs
            if a == 1:                                  # right: terminate
                i = rng.integers(2) if double else 0
                QA[i][1] += alpha * (0 - QA[i][1])
                continue
            i = rng.integers(2) if double else 0        # which table to update
            j = 1 - i if double else 0                  # which table evaluates
            target = QB[j][QB[i].argmax()]              # Q-learning: j = i, so max of the same table
            QA[i][0] += alpha * (0 + target - QA[i][0])
            qb = QB[0] + QB[1] if double else QB[0]
            b = rng.integers(10) if rng.random() < eps else rng.choice(np.flatnonzero(qb == qb.max()))
            r = rng.normal(-0.1, 1)
            k = rng.integers(2) if double else 0
            QB[k][b] += alpha * (r - QB[k][b])
    return left

for name, d in [("Q-learning", False), ("Double Q-learning", True)]:
    l = run(d)
    print(f"{name:18s} chooses the bad 'left' action: episode 10 {l[9]:.0%}, episode 300 {l[-1]:.0%}")
print("an optimal ε-greedy agent would choose left 5% of the time")
```

```text
Q-learning         chooses the bad 'left' action: episode 10 87%, episode 300 12%
Double Q-learning  chooses the bad 'left' action: episode 10 48%, episode 300 8%
an optimal ε-greedy agent would choose left 5% of the time
```

Early in training, Q-learning is drawn to the bad action most of the time, because the max over ten noisy values in B looks like a prize. Double Q-learning is attracted much less, and gets closer to the optimal 5% by the end. **Double DQN** (Chapter 7) applies the same fix with the online network choosing and the target network evaluating. TD3 (Chapter 11) applies it to continuous control by taking the minimum of two critics.

## Off-policy learning and importance sampling

Q-learning is off-policy without any correction because its one-step target doesn’t depend on which action the behaviour policy takes next. Methods that use **multi-step returns** do: a return collected under behaviour policy *b* has the wrong distribution for evaluating target policy π. **Importance sampling** reweights each return by how much more (or less) likely the trajectory is under π:

<div class="eq" markdown="1">
<span class="eq-k">The importance-sampling ratio</span>
ρ<sub>t:T−1</sub> = ∏<sub>k=t</sub><sup>T−1</sup> π(*A*<sub>k</sub> ∣ *S*<sub>k</sub>) / *b*(*A*<sub>k</sub> ∣ *S*<sub>k</sub>)
<span class="eq-w">How much more (or less) likely the target policy was to take this exact sequence of actions than the behaviour policy that actually took them. The environment’s probabilities cancel, so no model is needed.</span>
</div>

The transition probabilities cancel, so no model is needed. Two estimators:

- **Ordinary IS**: V(*s*) = Σ ρ G / *n*. Unbiased, but its variance can be enormous — even infinite.
- **Weighted IS**: V(*s*) = Σ ρ G / Σ ρ. Biased (the bias vanishes as data grow), but far lower variance. Preferred in practice.

Sutton and Barto’s Example 5.5 shows the infinite-variance case. One state: “right” ends with reward 0; “left” loops back with probability 0.9 or ends with +1 with probability 0.1. The target policy always goes left, so its value is exactly 1. The behaviour policy is 50/50.

```python
import numpy as np

# Sutton & Barto Example 5.5. One state; "right" ends the episode (reward 0);
# "left" loops back with prob 0.9 or ends with reward +1 with prob 0.1.
# Target policy: always left, so its true value is 1. Behaviour policy: 50/50.
def episode(rng):
    rho, G = 1.0, 0.0
    while True:
        if rng.random() < 0.5:                          # behaviour picks right
            return 0.0, 0.0                             # target never picks right: ratio 0
        rho *= 1.0 / 0.5                                # pi(left) / b(left)
        if rng.random() < 0.1:
            return rho, 1.0

rng = np.random.default_rng(0)
for run in range(3):
    num = den = 0.0
    out = []
    for n in range(1, 100_001):
        rho, G = episode(rng)
        num += rho * G; den += rho
        if n in (100, 10_000, 100_000):
            out.append((num / n, num / den if den else 0.0))
    print(f"run {run}: ordinary IS " + "  ".join(f"{o:6.2f}" for o, _ in out)
          + "   | weighted IS " + "  ".join(f"{w:4.2f}" for _, w in out))
```

```text
run 0: ordinary IS   0.90    0.74    0.91   | weighted IS 1.00  1.00  1.00
run 1: ordinary IS   0.18    0.81    0.74   | weighted IS 1.00  1.00  1.00
run 2: ordinary IS   0.44    0.83    0.76   | weighted IS 1.00  1.00  1.00
```

Each row shows the estimate after 100, 10,000 and 100,000 episodes. Ordinary IS is unbiased in theory, but after 100,000 episodes its three runs still read 0.91, 0.74 and 0.76. Rare long episodes carry ratios of 2<sup>length</sup> and dominate the sum. Weighted IS is exactly right from the start here, because every episode the target policy could have produced has return 1.

The same ratio is at the heart of modern policy optimisation. PPO’s probability ratio π<sub>θ</sub>(*a* ∣ *s*) / π<sub>old</sub>(*a* ∣ *s*) is a one-step importance weight. Clipping it (Chapter 10) is a blunt but effective way to stop it from blowing up, as ordinary IS does here. V-trace (Chapter 9), Retrace and tree-backup are multi-step off-policy methods that truncate or avoid the products.

## From tables to networks

Tabular methods need one entry per state-action pair, and they cannot generalise: what is learned in one state says nothing about a similar one. Replace the table with a parametrised function Q<sub>θ</sub>(*s*, *a*) and the Q-learning update becomes a gradient step on (target − Q<sub>θ</sub>)². This is DQN (Chapter 7), and it brings its own instabilities.

<div class="callout ml"><span class="ct">ML brain</span>Maximization bias is the winner’s curse, and the same effect as picking the checkpoint with the best validation score and then reporting that score: the max over noisy estimates is biased upwards. Double Q-learning is the RL equivalent of reporting on a held-out test set — select with one estimate, evaluate with another. Importance sampling with weights clipped to a range is the off-policy-evaluation cousin of the clipping you already know from gradient clipping.</div>

<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“SARSA and Q-learning learn the same thing.”</span><span class="fix">SARSA learns the value of the policy it actually follows, exploration included. Q-learning learns the value of the greedy policy, whatever it follows. On the cliff, SARSA learns the safe path and Q-learning the edge path — and Q-learning falls off more often while it is still exploring.</span></li><li><span class="myth">“Off-policy means you can learn from any data.”</span><span class="fix">The data must still cover the actions the target policy would take. Correcting for the mismatch with importance sampling costs variance: after 100,000 episodes, three ordinary-IS runs still read 0.91, 0.74 and 0.76.</span></li><li><span class="myth">“The max in the target is harmless.”</span><span class="fix">The maximum of noisy estimates is biased upward. In the maximization-bias example, Q-learning chose the bad branch 87% of the time early in training. Double Q-learning separates picking an action from scoring it, and cuts that to 48%.</span></li><li><span class="myth">“Q-learning is off-policy, so it does not need to explore.”</span><span class="fix">It learns about the greedy policy, but only from the transitions it sees. If the behaviour never tries an action, the table entry for it never changes.</span></li></ul></div>

## Key Takeaways

- SARSA, Expected SARSA and Q-learning share one update and differ in the target: sampled next action, expected next action, or best next action.
- Q-learning learns Q\* from any sufficiently exploratory data (off-policy); SARSA learns the value of the policy it follows (on-policy).
- On the cliff, that difference means Q-learning learns the optimal but risky path and SARSA a safer one — which matters whenever exploration or noise persists at deployment.
- Max over noisy estimates is biased upwards; double Q-learning decouples selection from evaluation.
- Off-policy multi-step learning needs importance sampling; weighted IS trades a little bias for far less variance, and ratio clipping in PPO serves the same purpose.

## Check Yourself

<details class="check"><summary>Expected SARSA with a greedy target policy is which algorithm?</summary><p>Q-learning: the expectation under a greedy policy is the max.</p></details>
<details class="check"><summary>Why does Q-learning get a lower return than SARSA during training on the cliff, even though it learns a better policy?</summary><p>It acts ε-greedily along the cliff edge, so its random actions sometimes step off the cliff (−100). SARSA's values include the effect of those random actions, so it stays further away.</p></details>
<details class="check"><summary>Why is no importance-sampling correction needed for one-step Q-learning?</summary><p>The target R + γ maxₐ Q(S′, a) depends only on the observed transition (S, A, R, S′), whose distribution given (S, A) doesn't depend on the policy. The behaviour policy only decides which (S, A) pairs get updated.</p></details>
<details class="check"><summary>What does PPO's probability ratio have in common with importance sampling?</summary><p>It is a one-step importance weight, π_θ(a∣s) / π<sub>old</sub>(a∣s), that corrects for data collected under the old policy. Clipping it limits the variance and the size of the policy change.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 5–6: SARSA, Q-learning, Expected SARSA, cliff walking (6.6), maximization bias (6.7), importance sampling (5.5) |
| Learning from Delayed Rewards (PhD thesis) | Watkins, 1989 | [cs.rhul.ac.uk](https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf) | Q-learning |
| Q-learning | Watkins & Dayan, 1992 | [doi:10.1007/BF00992698](https://doi.org/10.1007/BF00992698) | Convergence proof |
| On-line Q-learning using connectionist systems | Rummery & Niranjan, 1994 | [CUED/F-INFENG/TR 166](https://www.researchgate.net/publication/2500611_On-Line_Q-Learning_Using_Connectionist_Systems) | SARSA |
| Convergence results for single-step on-policy RL algorithms | Singh et al., 2000 | [doi:10.1023/A:1007678930559](https://doi.org/10.1023/A:1007678930559) | GLIE and SARSA convergence |
| A theoretical and empirical analysis of Expected Sarsa | van Seijen et al., 2009 | [doi:10.1109/ADPRL.2009.4927542](https://doi.org/10.1109/ADPRL.2009.4927542) | Expected SARSA |
| Double Q-learning | van Hasselt, 2010 | [papers.nips.cc](https://papers.nips.cc/paper/3964-double-q-learning) | Double Q-learning |
| Eligibility Traces for Off-Policy Policy Evaluation | Precup, Sutton & Singh, 2000 | [scholarworks.umass.edu](https://scholarworks.umass.edu/cs_faculty_pubs/80/) | Importance sampling; tree backup |
| Safe and Efficient Off-Policy Reinforcement Learning (Retrace) | Munos et al., 2016 | [arXiv:1606.02647](https://arxiv.org/abs/1606.02647) | Truncated importance weights |
