---
title: "Reinforcement Learning, Told to a Child"
description: "The whole of reinforcement learning in two paragraphs a child can follow, then the same story in seven steps, the two kinds of learners it trains — robots and computer brains that talk and see — and, for the grown-up reading aloud, which real idea and pathway step each sentence stands for."
---

[← Back to Contents](./README.md)

# Reinforcement Learning, Told to a Child

> **The one-sentence version:** A computer learns the way you learned to ride a bike — nobody tells it exactly what to do; it tries, it is told “better” or “worse”, and little by little it does more of what worked.

<div class="kidpage" markdown="1">

## The short story

Imagine a puppy learning tricks. You cannot explain to a puppy what “sit” means, but every time it happens to sit, it gets a treat, and soon it sits whenever you ask. Reinforcement learning teaches computers the same way. The computer is the puppy: it tries something, and it gets a little score — a treat for good, nothing or a small “oops” for bad. At first it is clumsy and tries silly things, but it remembers which tries earned treats, and it slowly learns to do the good things more often. The clever part is learning that some treats come much later: a chess move that looks boring now can be the reason you win at the end, so the computer learns to look ahead and guess which moves lead to good things later on.

People use this trick for two big jobs. The first is teaching machines that move: robot dogs learning to walk without falling, robot hands learning to pick up toys, and game characters learning to win. They practise millions of times in a pretend world inside the computer, where falling over does not hurt, and then they try it for real. The second job is teaching computer brains that talk and see: a chatbot writes several answers, a checker says which ones are right or which one people liked best, and the chatbot learns to give more answers like the good ones; a computer that looks at pictures learns to draw boxes around things exactly the way we score it. Either way the recipe is the same: try, get a score, do more of what scored well — but not too much change at once, and keep trying new things now and then, or you might never find out there was something even better.

## The same story in seven steps

<ol class="kid-steps">
<li><b>There is a learner and a world.</b> The learner can be a robot, a game character or a computer brain. The world is everything else.</li>
<li><b>The learner looks around and does something.</b> It turns left, moves an arm, or writes a word.</li>
<li><b>The world answers with a score.</b> A treat, nothing, or an “oops” — and a new place to be.</li>
<li><b>It wants the biggest total score, not just the next treat.</b> A treat now is nice; a bigger treat later can be better. So it learns to guess how good each place is.</li>
<li><b>It keeps a little notebook of guesses</b> — “this spot is good”, “that move was bad” — and fixes a guess every time it is surprised.</li>
<li><b>It has to be brave sometimes.</b> If it always did the thing that looked best so far, it would never discover anything better. So now and then it tries something new.</li>
<li><b>It changes a little at a time.</b> Changing everything after one lucky treat is a mistake, so it takes small steps — and it practises many, many times.</li>
</ol>

## Watch it happen

The orange dot below knows nothing at first. It gets a treat (+1) at the star and an “oops” (−1) in the pit. Press play and watch the squares turn green as it learns which places lead to the star. Click a square to put a wall or a pit in its way, and watch it learn again.

<div class="fig" data-fig="hero"><noscript>A small grid world where a learning agent finds its way to a star. It needs JavaScript.</noscript></div>

## For the grown-up reading this aloud

Every sentence above stands for a real idea in the guide. If a question comes up, here is where to find the grown-up version.

| In the story | The real name | Where it is explained |
|---|---|---|
| the learner and the world | agent and environment | [Step 1](p01_the_loop.md) |
| a treat or an “oops” | reward | [Step 1](p01_the_loop.md) |
| the place it is in | state | [Step 2](p02_states_and_episodes.md) |
| the biggest total score; a treat now versus later | return and discounting | [Step 3](p03_return.md) |
| guessing how good each place is | value function | [Step 4](p04_policies_and_values.md) |
| learning to look ahead | the Bellman equation | [Step 5](p05_bellman.md) |
| being brave and trying new things | exploration | [Step 6](p06_exploration.md) |
| fixing a guess when surprised | temporal-difference learning | [Step 7](p07_mc_and_td.md) |
| doing more of what scored well | policy gradient | [Step 11](p11_policy_gradients.md) |
| changing a little at a time | PPO’s small, clipped steps | [Step 13](p13_ppo.md) |
| practising in a pretend world, then for real | simulation and sim-to-real | [Step 15](p15_sim_to_real.md) |
| a chatbot learning which answers people liked | RLHF and DPO | [Step 18](p18_preferences.md) |
| a checker saying which answers are right | verifiable rewards and GRPO | [Step 19](p19_grpo_reasoning.md) |
| drawing boxes the way we score it | task rewards for vision models | [Step 20](p20_rl_and_vision.md) |

</div>

<div class="bridge"><span class="bk">Where this goes next</span>Ready for the grown-up version? The <a href="big_picture.html">Big Picture</a> tells the same story as a picture you scroll through, and the <a href="pathway.html">Pathway</a> builds every idea in the table above, one step at a time.</div>
