---
title: "Step 1 — The Loop: Learning by Trial and Error"
description: "Pathway step 1. Reinforcement learning in one picture: an agent acts in an environment, receives a reward, and learns to act so that rewards add up. Agent, environment, action, reward, and why a reward (evaluative feedback) is so different from a label (instructive feedback)."
---

[← Back to Contents](./README.md)

# The Loop: Learning by Trial and Error

> **The one-sentence version:** Reinforcement learning is what happens when a learner is never shown the right answer — it acts, gets a score for what it did, and gradually changes its behaviour so the scores add up to as much as possible.

{% include stepkit.html %}

You train networks for a living, so start from what you know. A CNN classifier sees an image, predicts "dog", and the dataset says "cat". The loss compares the two and the gradient points straight at the fix. Every example comes with the right answer.

Now imagine a different kind of problem. A robot dog must learn to walk. Nobody can write down the correct motor torque for every joint at every millisecond — there is no dataset of right answers. What you *can* do is watch it and say "that was better" when it moves forward without falling. This step is about learning from that kind of signal.

## Two characters

Every reinforcement-learning problem has exactly two characters.

The <dfn id="c-agent">agent</dfn> is the learner and decision-maker. It is the thing you are training: the controller of a robot, the player of a game, or — later on this pathway — a language model writing an answer.

The <dfn id="c-environment">environment</dfn> is everything the agent interacts with but does not directly control. For the robot dog it is its own body, the floor and gravity. For a game it is the game. For a language model it will be the prompt and whatever grades the answer. A useful rule: anything the agent cannot change at will belongs to the environment — even the robot's own motors, because physics decides what they actually do.

## Act, then get a score

The two characters talk in a loop, one round at a time.

1. The agent chooses an <dfn id="c-action">action</dfn>: a move it makes. Push the joystick left. Apply 0.3 newton-metres to the left knee. Write the word "therefore".
2. The environment responds. The world changes as a consequence of the action, and the environment hands back a <dfn id="c-reward">reward</dfn>: a single number that scores what just happened. +1 for a brick broken. −1 for falling over. 0 for nothing in particular.
3. The agent looks at the new situation and chooses its next action. Repeat.

<figure class="plate"><div class="fig" data-fig="loop"><noscript>The agent sends an action to the environment; the environment sends back the new situation and a reward; the loop repeats.</noscript></div><figcaption><b>The agent–environment loop.</b> One trip round the loop is one round of interaction. Click any part of the loop.</figcaption></figure>

That loop is the whole setting. <dfn id="c-rl">Reinforcement learning</dfn> (**RL**) is the study of agents that learn, from repeated trips round it, to choose actions that make the total reward over time as large as possible. "Reinforcement" is an old word from animal psychology: behaviour followed by a reward is reinforced — made more likely next time.

Two words in that definition carry most of the weight.

- **Learn.** The agent is not told how the environment works. It discovers what is good by trying things.
- **Total reward over time.** Not the next reward — the sum of all of them. A chess move that loses a pawn now can win the game later. Steps 3 and 4 turn this into precise mathematics.

```python
import random

# A tiny environment: a corridor of 5 squares. The agent starts in square 0;
# reaching square 4 ends the round with a reward of +1. Every other move scores 0.
def env_step(position, action):          # action: -1 (left) or +1 (right)
    position = min(4, max(0, position + action))
    reward = 1 if position == 4 else 0
    return position, reward, position == 4

random.seed(0)
position, total, moves = 0, 0, 0
while True:
    action = random.choice([-1, +1])     # this agent has learned nothing yet: it guesses
    position, reward, done = env_step(position, action)
    total += reward
    moves += 1
    if done:
        break
print(f"random agent reached the goal after {moves} moves, total reward {total}")
```

```text
random agent reached the goal after 6 moves, total reward 1
```

A random agent eventually stumbles onto the reward. Everything on this pathway is about doing better than random — and the only information available for that is the reward itself.

## A score is not an answer

Here is the difference that makes RL hard, and worth a section of its own.

A label is **instructive**: it tells you what you should have done, whatever you actually did. A reward is **evaluative**: it tells you how good the thing you did was — and nothing about the things you didn't do. If the robot dog tilts left and gets a reward of 0.4, is that good? Would tilting right have earned 0.9? The reward cannot say. The only way to find out is to try tilting right some other time.

This contrast between <dfn id="c-evaluative-feedback">evaluative and instructive feedback</dfn> has three consequences you will meet again and again:

- **You must try things to learn about them.** An agent that always does what currently looks best may never discover something better. (Step 6 is entirely about this.)
- **Your behaviour chooses your data.** A classifier's dataset is fixed. An agent's experience depends on its own actions, so as it learns, the data it trains on changes. Nothing is independent and identically distributed any more.
- **The score may arrive late.** The reward for a good move may come many steps after it. (Step 3.)

<figure class="plate"><div class="fig" data-fig="feedback"><noscript>Supervised learning: an image and its label. Unsupervised learning: points with no feedback. Reinforcement learning: an action and a score.</noscript></div><figcaption><b>Three kinds of feedback.</b> Supervised learning gets the right answer, unsupervised learning gets none, and reinforcement learning gets a grade for what it did.</figcaption></figure>

<div class="callout ml"><span class="ct">ML brain</span>Think of the reward as a loss you can evaluate but cannot differentiate through. You get one scalar for the whole forward pass — and the "forward pass" includes a world you don't have gradients for: physics, a game engine, a human reader. RL is the toolbox for optimising a model against such a signal. That is exactly why it is used to post-train language models: "is this answer helpful?" or "is this proof correct?" are scores, not labels.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>Teaching a puppy to sit, you can’t explain what “sit” means. You wait, and when it happens to sit, you give a treat. The puppy tries lots of things, notices which ones bring treats, and does those more. The puppy is the agent, the treat is the reward, and the trying is the learning.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>An <b>agent</b> (the learner) interacts with an <b>environment</b> (everything else) in a loop.</li>
<li>Each round, the agent takes an <b>action</b> and receives a <b>reward</b>: one number scoring what happened.</li>
<li><b>Reinforcement learning</b> is learning, from that loop, to choose actions that maximise the total reward over time.</li>
<li>Rewards are <b>evaluative</b> (a grade), not <b>instructive</b> (an answer): the agent must try things, its behaviour picks its data, and credit can arrive late.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“Calling it <b data-t="rl">RL</b> doesn’t make it magic. You’ve got an <b data-t="agent">agent</b>, an <b data-t="environment">environment</b>, a set of <b data-t="action">actions</b>, and a <b data-t="reward">reward</b> that’s <b data-t="evaluative-feedback">evaluative, not instructive</b> — so it has to explore to find out what works.”</p><span class="oh-who">— a robotics PhD student, unimpressed by a pitch</span></div>

## Key Takeaways

- Every RL problem has an agent and an environment that interact in a loop: action out, new situation and reward back.
- The reward is a single number; the agent's goal is the largest possible total reward over time, not the largest next reward.
- A reward evaluates what the agent did; a label instructs what it should have done. That one difference forces exploration, makes the data depend on the agent, and allows credit to arrive late.
- Robots, game players and language models all fit the same loop — which is why one theory covers all of them.

## Check Yourself

<details class="check"><summary>A thermostat learns when to switch the heating on. What are the agent, environment, action and reward?</summary><p>Agent: the thermostat's controller. Environment: the house, the weather and the people in it. Action: heating on or off. Reward: for example, minus the discomfort of the occupants minus the energy cost.</p></details>
<details class="check"><summary>Is the robot's own motor part of the agent or the environment?</summary><p>The environment. The agent decides the command it sends; what the motor actually does (friction, delay, wear) is outside the agent's direct control.</p></details>
<details class="check"><summary>Why can't you just train the robot dog with supervised learning?</summary><p>Because nobody can provide the correct action for every situation — there is no labelled dataset. You can only score outcomes, which is evaluative feedback.</p></details>
<details class="check"><summary>Name one way RL training data differs from a supervised dataset.</summary><p>It is generated by the agent's own actions, so it changes as the agent learns, and consecutive examples are strongly correlated. A supervised dataset is fixed and (ideally) independent.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>“The new situation” has been vague. Step 2 gives it a name — the state — and describes how rounds of interaction string together into episodes, and the mathematical object that captures all of it: the Markov decision process.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 1 and 3.1: agent, environment, reward; evaluative versus instructive feedback (Ch. 2 intro) |
| Spinning Up in Deep RL: Key Concepts | OpenAI (Achiam), 2018 | [spinningup.openai.com](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) | Plain-language definitions of the loop |
| What RL is, and isn’t (this guide, Chapter 1) | divine-benevolence, 2026 | [01_what_rl_is](01_what_rl_is.md) | The same ideas at reference depth |
