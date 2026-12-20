---
title: "Step 2 — States, Steps & Episodes"
description: "Pathway step 2. What the agent knows about its situation (state and observation), how one action moves the world (a transition), how rounds string into episodes and trajectories, the Markov property, and the object all of RL is built on: the Markov decision process. Plus the Gymnasium reset/step API that every RL codebase uses."
---

[← Back to Contents](./README.md)

# States, Steps & Episodes

> **The one-sentence version:** At each moment the agent is in some situation — a state — and each action moves it to a new state with a reward; strung together from start to finish, these form an episode, and writing down the states, actions, rewards and transition probabilities gives a Markov decision process, the mathematical home of all RL.

{% include stepkit.html %}

In Step 1 the <span class="term" data-t="environment">environment</span> answered each <span class="term" data-t="action">action</span> with "the new situation and a <span class="term" data-t="reward">reward</span>". This step names the situation, slices time into steps, and builds the precise object the rest of the pathway reasons about.

## The state and what the agent sees

A <dfn id="c-state">state</dfn>, written *s*, is a description of the situation the environment is in. For a gridworld it is the square the agent stands on. For CartPole — the classic task of balancing a pole on a moving cart — it is four numbers: cart position, cart velocity, pole angle and pole angular velocity. For a chess game it is the position of every piece and whose turn it is.

What the agent actually receives is an <dfn id="c-observation">observation</dfn>, written *o*: the part of the state its sensors report. Often the two are the same (the gridworld square, the chessboard). Often they are not. A robot camera image shows the room from one angle, not the friction of the floor. An Atari screenshot shows where the ball is, not which way it is moving. Keep the distinction in mind; it matters in a moment.

## One step at a time

Interaction happens in discrete rounds. Each round is a <dfn id="c-time-step">time step</dfn>, numbered *t* = 0, 1, 2, … At step *t* the agent sees state *S*ₜ, picks action *A*ₜ, and the environment returns reward *R*ₜ₊₁ and next state *S*ₜ₊₁. (The reward carries the index *t*+1 because it is a consequence of acting at *t*; it arrives together with the next state.)

One such move — from *s*, taking *a*, landing in *s*′ — is a <dfn id="c-transition">transition</dfn>. Transitions are often random. Push a cart and a gust of wind may add a little extra; step on ice and you may slide sideways. So the environment is described not by "where you end up" but by **probabilities** of where you end up: p(*s*′, *r* ∣ *s*, *a*), the probability of landing in *s*′ with reward *r* after taking *a* in *s*.

## Episodes and trajectories

Many tasks have a natural end: the game is won or lost, the robot falls, the ★ is reached. A state that ends the interaction is a <dfn id="c-terminal-state">terminal state</dfn>. One run from a start state to a terminal state is an <dfn id="c-episode">episode</dfn>, and the next episode starts fresh. (Some tasks never end — a thermostat runs forever. Those are *continuing* tasks; in practice we usually cut them into fixed-length chunks.)

Write down everything that happened in an episode, in order, and you have a <dfn id="c-trajectory">trajectory</dfn>, written τ (tau):

<div class="eq" markdown="1">
<span class="eq-k">A trajectory</span>
τ = (*S*₀, *A*₀, *R*₁, *S*₁, *A*₁, *R*₂, *S*₂, …, *S*<sub>T</sub>)
</div>

<figure class="plate"><div class="fig" data-fig="traj"><noscript>A row of tiles: state, action, reward, state, action, reward, ending in a terminal state.</noscript></div><figcaption><b>A trajectory, unrolled in time.</b> Every RL algorithm consumes data in this shape — whole trajectories, or pieces of them. Click a tile.</figcaption></figure>

## The Markov property

Here is the assumption that makes all of this tractable. A state has the <dfn id="c-markov-property">Markov property</dfn> if the future depends only on the current state and action — not on how you got there. Once you know *S*ₜ, the earlier history adds nothing for predicting *S*ₜ₊₁ and *R*ₜ₊₁.

Chess positions are Markov: the best move depends on where the pieces are, not on the order they were moved in. A single Atari frame is *not* Markov: it shows the ball, but not its velocity. The standard fix, which you will meet in Step 10, is to stack the last four frames so the motion is visible. Making the state Markov is often a design decision — you choose what goes into it.

## The Markov decision process

Put the pieces together. A <dfn id="c-mdp">Markov decision process</dfn> (**MDP**) is:

| Ingredient | Symbol | Gridworld example |
|---|---|---|
| a set of states | 𝒮 | the 35 squares |
| a set of actions | 𝒜 | up, right, down, left |
| transition probabilities | p(*s*′, *r* \| *s*, *a*) | move where you aim; with a slippery floor, slide sideways 20% of the time |
| rewards | inside p | +1 on reaching the ★, −1 in the pit, 0 otherwise |
| (a discount factor) | γ | Step 3 |

The word **Markov** says the states have the Markov property; **decision** says an agent chooses actions; **process** says it unfolds over time. Every algorithm on this pathway is a way of acting well in an MDP whose transition probabilities the agent usually does not know.

<figure class="plate"><div class="fig" data-fig="mdp"><noscript>The recycling robot: two states, high and low battery; actions search, wait and recharge, each with probabilities and rewards.</noscript></div><figcaption><b>A complete MDP in one picture</b> (Sutton &amp; Barto’s recycling robot). Two states, three actions, and for each action the probabilities of where you land and what you earn. Click an action.</figcaption></figure>

What if the agent cannot see the whole state — the camera that cannot see friction, the frame that cannot see velocity? Then the problem is a <dfn id="c-pomdp">partially observable MDP</dfn> (**POMDP**): there is a true Markov state underneath, but the agent only gets observations of it. Real robots and Atari games are POMDPs. In practice we give the agent some memory of recent observations — stacked frames, a recurrent network, or for a language model the entire text so far — and treat that as the state.

## The interface every RL codebase uses

The Python library **Gymnasium** (the maintained successor of OpenAI Gym) turned the loop into two function calls, and nearly every RL library speaks this <dfn id="c-gym-api">Gymnasium API</dfn>:

- `obs, info = env.reset(seed=...)` starts an episode and returns the first observation.
- `obs, reward, terminated, truncated, info = env.step(action)` performs one time step.

`terminated` means a terminal state was reached (the pole fell). `truncated` means the episode was cut off by a time limit (CartPole stops at 500 steps) — the state was not terminal, which matters for learning later. Here is a full episode of CartPole with an agent that pushes left or right at random:

```python
import gymnasium as gym

env = gym.make("CartPole-v1")
obs, info = env.reset(seed=0)
env.action_space.seed(0)                     # make the random actions repeatable too
print("first observation:", obs.round(3))   # cart position, cart velocity, pole angle, pole angular velocity
print("actions:", env.action_space, "| observations:", env.observation_space.shape)

total, steps = 0.0, 0
while True:
    action = env.action_space.sample()      # random: 0 = push left, 1 = push right
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward                         # CartPole pays +1 for every step the pole stays up
    steps += 1
    if terminated or truncated:
        break
print(f"episode over after {steps} steps: terminated={terminated}, truncated={truncated}, total reward={total}")
```

```text
first observation: [ 0.014 -0.023 -0.046 -0.048]
actions: Discrete(2) | observations: (4,)
episode over after 18 steps: terminated=True, truncated=False, total reward=18.0
```

The random agent keeps the pole up for a handful of steps. A trained one keeps it up for all 500.

<div class="callout ml"><span class="ct">ML brain</span>A trajectory is RL’s training example, but with a twist you already know from sequence models: the examples are sequences, consecutive items are strongly correlated, and the model’s own outputs (actions) decide the next inputs (states) — like autoregressive generation, where the token you sample becomes part of the next input. Gymnasium’s <code>reset</code>/<code>step</code> is the RL equivalent of a <code>DataLoader</code>, except that the data does not exist until your model acts.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>A board game has a <i>board position</i> (the state), a <i>move</i> (the action), and turns (time steps). One whole game, from setting up the pieces to someone winning, is an episode. If you can look at the board and know everything you need to choose your next move — without remembering earlier turns — the game is “Markov”.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li>The <b>state</b> describes the situation; the agent receives an <b>observation</b>, which may show only part of it.</li>
<li>Each <b>time step</b> is one <b>transition</b>: state, action → reward, next state — usually random, described by probabilities.</li>
<li>An <b>episode</b> runs from a start to a <b>terminal state</b>; its record is a <b>trajectory</b>.</li>
<li>A state is <b>Markov</b> if the future depends only on it, not on the history.</li>
<li>States, actions, transition probabilities and rewards form an <b>MDP</b>; if the agent sees only observations, a <b>POMDP</b>.</li>
<li>Code talks to environments through the <b>Gymnasium API</b>: <code>reset</code> and <code>step</code>.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“One frame isn’t a <b data-t="state">state</b>, it’s an <b data-t="observation">observation</b> — no velocity, so it breaks the <b data-t="markov-property">Markov property</b> and you’re really in a <b data-t="pomdp">POMDP</b>. Also your <b data-t="episode">episodes</b> end on a time limit: that’s <code>truncated</code>, not a <b data-t="terminal-state">terminal state</b>. Read the <b data-t="gym-api">Gymnasium API</b> docs again.”</p><span class="oh-who">— a reviewer, on an Atari agent that would not learn</span></div>

## Key Takeaways

- The state describes the situation; the observation is what the agent actually gets. When they differ, the problem is partially observable.
- A time step is one transition (s, a → r, s′); transitions are described by probabilities p(s′, r ∣ s, a).
- An episode runs from a start state to a terminal state; the full record is a trajectory τ.
- The Markov property says the current state is all you need; designing the state to be Markov (e.g. stacking frames) is often part of the job.
- An MDP = states + actions + transition probabilities + rewards (+ a discount). All of RL is about acting well in one.
- Gymnasium's `reset()` and `step()` — with separate `terminated` and `truncated` flags — are the universal interface.

## Check Yourself

<details class="check"><summary>Why is a single Atari frame not a Markov state?</summary><p>It shows positions but not velocities: two identical frames can come from a ball moving left or right, so the frame alone does not determine what happens next.</p></details>
<details class="check"><summary>What is the difference between <code>terminated</code> and <code>truncated</code>?</summary><p><code>terminated</code>: the episode reached a true terminal state (the pole fell, the goal was reached). <code>truncated</code>: it was cut off for an outside reason such as a time limit; the state itself was not terminal, so its future value is not zero.</p></details>
<details class="check"><summary>Is a language model writing an answer an MDP or a POMDP?</summary><p>If the state is the whole text so far (prompt plus generated tokens), it is fully observed and Markov: the next token's consequences depend only on that text. Step 17 builds exactly this MDP.</p></details>
<details class="check"><summary>List the ingredients of an MDP.</summary><p>A set of states, a set of actions, transition probabilities p(s′, r ∣ s, a) (which include the rewards), and a discount factor γ.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>We keep saying the agent wants “the total reward over time”. Step 3 makes that precise — the return — and explains why future rewards are discounted, and why working out which action earned a late reward is the central difficulty of RL.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Reinforcement Learning: An Introduction, 2nd ed. | Sutton & Barto, 2018 | [incompleteideas.net/book](http://incompleteideas.net/book/the-book-2nd.html) | Ch. 3: the MDP, the Markov property, episodes; Example 3.3 (recycling robot) |
| Gymnasium documentation | Farama Foundation, 2024 | [gymnasium.farama.org](https://gymnasium.farama.org/) | The reset/step API, terminated vs truncated, CartPole-v1 |
| Gymnasium: A Standard Interface for RL Environments | Towers et al., 2024 | [arXiv:2407.17032](https://arxiv.org/abs/2407.17032) | Design of the API |
| Planning and acting in partially observable stochastic domains | Kaelbling, Littman & Cassandra, 1998 | [doi:10.1016/S0004-3702(98)00023-X](https://doi.org/10.1016/S0004-3702(98)00023-X) | POMDPs |
| MDPs and values (this guide, Chapter 2) | divine-benevolence, 2026 | [Chapter 2](02_mdps_and_values.md) | The same ideas at reference depth |
