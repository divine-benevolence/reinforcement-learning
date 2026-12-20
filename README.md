---
title: "Home"
description: "Reinforcement learning from zero, for people who already train models. A scroll-through Big Picture and a twenty-one-step pathway introduce every idea in order; a twenty-two-chapter field guide goes deep: MDPs and Bellman, bandits, TD and Q-learning, DQN with CNNs, policy gradients, actor-critic and PPO; continuous control, robots and sim-to-real; how LLMs are trained, RLHF, DPO and GRPO, and a hands-on recipe for post-training a small model; RL from pixels and RL that trains and compresses vision models. Live labs, runnable experiments and a phrasebook. Edition of December 2026."
website: https://divine-benevolence.github.io/reinforcement-learning/
---

# Reinforcement Learning — A Field Guide for ML Scientists

<div class="home-hero">
<div class="hh-left">
<div class="hh-kicker">A field guide · <b>edition of December 2026</b></div>
<h1 class="hh-title">Reinforcement<br>Lea<span class="hl">r</span>ning</h1>
<p class="hh-dek">You train models with labels and gradients. Reinforcement learning trains them with <i>rewards</i>: an agent tries something, the world says how well it went, and the agent does more of what worked. The same idea teaches a robot dog to walk, a language model to check its own maths, and a detector to optimise the metric you actually ship on. This guide builds it from nothing, one idea at a time — a picture of the whole field you can scroll through, a twenty-one-step pathway where nothing is used before it is explained, and a twenty-two-chapter field guide with runnable experiments for depth.</p>
<div class="hh-cta">
<a class="primary" href="big_picture.html">Start with the Big Picture →</a>
<a href="pathway.html">See the pathway map</a>
<a href="01_what_rl_is.html">Field guide</a>
<a href="told_to_a_child.html">Told to a child</a>
</div>
<div class="hh-stats">
<div class="hh-stat"><b>{{ site.data.pathway.steps | size | minus: 1 }}</b><span>pathway steps</span></div>
<div class="hh-stat"><b>22</b><span>chapters</span></div>
<div class="hh-stat"><b>{{ site.data.phrasebook.terms | size }}</b><span>phrasebook terms</span></div>
<div class="hh-stat"><b>{{ site.data.labs | size }}</b><span>live labs</span></div>
</div>
</div>
<div class="fig" data-fig="hero"><noscript>A live gridworld in which a Q-learning agent learns to reach a goal. Enable JavaScript to watch it learn.</noscript></div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="start-here">Start here: see it whole, then learn it in order</h2><p>new to RL, or never quite got it? these come before everything else</p></div>
<div class="ways">
<a class="way" href="big_picture.html"><span class="wk">1 · See</span><b>The Big Picture</b>Scroll once through the whole field: one loop of acting, scoring and improving; then the same loop running a robot, a game agent, a language model being post-trained and a vision model being tuned. A picture that builds as you scroll.<span class="wgo">Scroll through it →</span></a>
<a class="way" href="pathway.html"><span class="wk">2 · Learn</span><b>The Pathway</b>Twenty-one steps from “an agent tries something” to post-training a language model and training vision models with rewards. Each idea is introduced once, highlighted where it is defined, and only after everything it depends on. An interactive map shows how all {{ site.data.phrasebook.terms | size }} ideas connect.<span class="wgo">Step 1 · The loop →</span></a>
<a class="way" href="01_what_rl_is.html"><span class="wk">3 · Go deep</span><b>The field guide</b>Twenty-two reference chapters with equations read out in words, experiments whose printed output comes from running the code, common confusions corrected, and live labs. Each opens with the pathway steps it builds on.<span class="wgo">Chapter 1 — What RL is →</span></a>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="two-worlds">Two worlds, one core</h2><p>RL does two different jobs — and shares almost all of its mathematics between them</p></div>
<div class="worlds">
<div class="w-act"><h4>Robots and agents <span class="wtag w-act">act</span></h4><ul><li>The agent is a controller: a robot arm, a walking quadruped, a game character, a camera that chooses where to look.</li><li>Experience comes from a simulator or the real world; continuous actions; sim-to-real.</li><li>Read: <a href="07_dqn.html">DQN</a> · <a href="11_continuous_control.html">SAC &amp; TD3</a> · <a href="13_robot_learning.html">robots &amp; sim-to-real</a> · <a href="19_rl_from_pixels.html">CNNs inside agents</a></li></ul></div>
<div class="w-train"><h4>Training models <span class="wtag w-train">train</span></h4><ul><li>The agent is the model being trained: an LLM, a vision-language model, a detector, an image generator.</li><li>Actions are tokens or boxes; one reward per answer; a KL leash to a reference model.</li><li>Read: <a href="14_llm_training.html">how LLMs are trained</a> · <a href="15_rlhf.html">RLHF</a> · <a href="16_dpo.html">DPO</a> · <a href="17_grpo_reasoning.html">GRPO</a> · <a href="20_rl_for_vision_models.html">vision models</a></li></ul></div>
<div class="w-core wshared"><h4>The shared core <span class="wtag w-core">core</span></h4><ul><li>States, actions, rewards and returns; policies and value functions; the Bellman equation; exploration; temporal-difference learning; policy gradients, actor-critic and PPO. Learn these once (<a href="p01_the_loop.html">Steps 1–13</a>, <a href="01_what_rl_is.html">Chapters 1–10</a>) and both worlds open up.</li></ul></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="what-you-can-do">What you will be able to do</h2><p>the two jobs this guide was written for — each a checklist backed by a chapter</p></div>
<div class="recipe w-act"><div class="rc-h"><span>Recipe A</span><b>Apply RL to a computer-vision problem</b></div><ol>
<li><b>Name the situation</b>: is the CNN an agent’s eyes, is your metric non-differentiable, is the decision a design or compression choice, or is the model generative or multimodal? (<a href="p20_rl_and_vision.html">Step 20</a>)</li>
<li><b>For agents</b>: a wrapped environment (resize, frame stack, normalise), an IMPALA-style encoder, random-shift augmentation, PPO when simulation is cheap or SAC/DrQ-v2 when it is not. (<a href="19_rl_from_pixels.html">Chapter 19</a>)</li>
<li><b>For metrics you cannot differentiate</b>: pre-train with a normal loss, then fine-tune with REINFORCE on the metric and a self-critical or group baseline. (<a href="20_rl_for_vision_models.html">Chapter 20</a>)</li>
<li><b>For bit-widths, pruning or architecture</b>: a controller policy with the measured budget in the reward — and greedy and random-search baselines at the same cost. (<a href="20_rl_for_vision_models.html">Chapter 20</a>)</li>
<li><b>Evaluate honestly</b>: many seeds, the IQM with confidence intervals, and a look at what the reward is really paying for. (<a href="22_debugging_rl.html">Chapter 22</a>)</li>
</ol></div>
<div class="recipe w-train"><div class="rc-h"><span>Recipe B</span><b>Post-train a small language model with RL</b></div><ol>
<li><b>Measure first</b>: a fixed answer extractor, a held-out set, pass@1 and pass@k for the base model. (<a href="18_post_train_small_lm.html">Chapter 18</a>)</li>
<li><b>SFT for format</b> if the model cannot follow it yet; <b>DPO</b> if you have preference pairs. (<a href="16_dpo.html">Chapter 16</a>)</li>
<li><b>GRPO with verifiable rewards</b>: correctness plus a small format reward, LoRA, eight answers per prompt, vLLM for sampling, prompts filtered by pass rate. (<a href="17_grpo_reasoning.html">Chapter 17</a>, <a href="18_post_train_small_lm.html">Chapter 18</a>)</li>
<li><b>Watch</b> reward, held-out accuracy, length, entropy, KL and the zero-signal fraction — and read the completions. (<a href="22_debugging_rl.html">Chapter 22</a>)</li>
<li><b>Report</b> pass@1 and pass@k with the same extractor and decoding as the baseline. (<a href="17_grpo_reasoning.html">Chapter 17</a>)</li>
</ol></div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-words-you-hear">The words you hear</h2><p>at a robotics stand-up or an LLM post-training review — and the chapter that decodes each one</p></div>
<div class="wordmap">
<a class="c1" href="02_mdps_and_values.html">MDP <span>02</span></a>
<a class="c1" href="02_mdps_and_values.html">discount γ <span>02</span></a>
<a class="c1" href="03_dynamic_programming.html">Bellman backup <span>03</span></a>
<a class="c1" href="04_bandits_and_exploration.html">explore vs exploit <span>04</span></a>
<a class="c1" href="05_mc_and_td.html">bootstrapping <span>05</span></a>
<a class="c1" href="05_mc_and_td.html">TD error <span>05</span></a>
<a class="c1" href="06_q_learning.html">off-policy <span>06</span></a>
<a class="c3" href="07_dqn.html">replay buffer <span>07</span></a>
<a class="c3" href="07_dqn.html">target network <span>07</span></a>
<a class="c1" href="08_policy_gradients.html">REINFORCE <span>08</span></a>
<a class="c1" href="09_actor_critic.html">advantage, GAE <span>09</span></a>
<a class="c1" href="10_ppo.html">PPO clipping <span>10</span></a>
<a class="c1" href="10_ppo.html">approx KL, clip fraction <span>10</span></a>
<a class="c3" href="11_continuous_control.html">SAC, TD3 <span>11</span></a>
<a class="c3" href="12_models_imitation_offline.html">world model <span>12</span></a>
<a class="c3" href="12_models_imitation_offline.html">behaviour cloning, DAgger <span>12</span></a>
<a class="c3" href="12_models_imitation_offline.html">offline RL, CQL <span>12</span></a>
<a class="c3" href="13_robot_learning.html">sim-to-real <span>13</span></a>
<a class="c3" href="13_robot_learning.html">domain randomisation <span>13</span></a>
<a class="c6" href="14_llm_training.html">SFT → preference → RL <span>14</span></a>
<a class="c6" href="14_llm_training.html">KL to the reference <span>14</span></a>
<a class="c6" href="15_rlhf.html">reward model <span>15</span></a>
<a class="c6" href="15_rlhf.html">reward hacking <span>15</span></a>
<a class="c6" href="16_dpo.html">DPO, β <span>16</span></a>
<a class="c6" href="17_grpo_reasoning.html">GRPO, RLOO <span>17</span></a>
<a class="c6" href="17_grpo_reasoning.html">RLVR <span>17</span></a>
<a class="c6" href="17_grpo_reasoning.html">pass@k <span>17</span></a>
<a class="c6" href="18_post_train_small_lm.html">LoRA + vLLM rollouts <span>18</span></a>
<a class="c3" href="19_rl_from_pixels.html">frame stacking <span>19</span></a>
<a class="c3" href="19_rl_from_pixels.html">random-shift augmentation <span>19</span></a>
<a class="c6" href="20_rl_for_vision_models.html">SCST, task rewards <span>20</span></a>
<a class="c6" href="20_rl_for_vision_models.html">HAQ, AMC <span>20</span></a>
<a class="c6" href="20_rl_for_vision_models.html">DDPO, Flow-GRPO <span>20</span></a>
<a class="c6" href="20_rl_for_vision_models.html">VLA <span>20</span></a>
<a class="c1" href="21_algorithm_atlas.html">on-policy vs off-policy <span>21</span></a>
<a class="c1" href="22_debugging_rl.html">terminated vs truncated <span>22</span></a>
<a class="c1" href="22_debugging_rl.html">IQM, seeds <span>22</span></a>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="more-ways-in">Three more ways in</h2><p>decode a meeting, learn with your hands, or hear the whole story in two paragraphs</p></div>
<div class="ways">
<a class="way" href="phrasebook.html"><span class="wk">Decode</span><b>The Phrasebook</b>{{ site.data.phrasebook.terms | size }} terms as they sound in a meeting, what they mean, the nearest idea from ordinary ML, and the pathway step where each is first explained. Filter by world; or tap any dotted word anywhere in the guide.<span class="wgo">Open the phrasebook →</span></a>
<a class="way" href="labs.html"><span class="wk">Play</span><b>The Bench</b>{{ site.data.labs | size }} live labs: discount rewards, sweep value iteration, race three bandit strategies, watch Q-learning, clip a PPO ratio, normalise a GRPO group, search bit-widths for a CNN, and count how many seeds you need.<span class="wgo">Open the bench →</span></a>
<a class="way" href="told_to_a_child.html"><span class="wk">Simplify</span><b>Told to a child</b>The whole of reinforcement learning in two paragraphs and seven steps a child can follow — useful when you need to explain it to someone else, or to check that you really understand it yourself.<span class="wgo">Read the short version →</span></a>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-course">The whole course</h2><p>the pathway first, then the field guide · four lights per page fill in as you read · reset from the contents or the appearance menu</p></div>
<div class="curr">
{%- assign open = false -%}
{%- for item in site.navigation -%}
{%- if item.url == "" -%}
{%- if open %}</ol></div>{% endif -%}{%- assign open = true %}
<div class="cpart"><div class="cpart-h"><b>{{ item.title | split: " · " | first }}</b><span>{{ item.title | split: " · " | last }}</span></div><ol>
{%- elsif item.url != "/" -%}
{%- assign inum = item.n | plus: 0 -%}{%- assign tracked = false -%}{%- if inum > 0 or item.step != nil -%}{%- assign tracked = true -%}{%- endif -%}
<li><a href="{{ item.url | relative_url }}" data-path="{{ item.url }}"><span class="rf-addr">{% if inum > 0 %}Ch{{ item.n }}{% else %}{{ item.n }}{% endif %}</span><span class="ct-t">{{ item.title }}</span>{% if tracked %}<span class="rf-meter" aria-hidden="true"><i></i><i></i><i></i><i></i></span>{% endif %}</a></li>
{%- endif -%}
{%- endfor %}
</ol></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="twelve-things">Twelve things an RL practitioner assumes you know</h2><p>the whole guide, compressed — each card links to the step that explains it and the chapter that goes deep</p></div>
<div class="cards">
<div class="card c1"><span class="k">the loop</span><h4>The reward is the only teacher</h4><p>Nobody says which action was right — only how well things went, often much later. Working out which actions deserve the credit is the core problem. <a href="p01_the_loop.html">Step 1</a> · <a href="01_what_rl_is.html">Ch 1</a></p></div>
<div class="card c1"><span class="k">values</span><h4>A value looks one step ahead</h4><p>The value of where you are is the reward you get now plus the discounted value of where you land. Every value method, from dynamic programming to DQN, regresses towards that target. <a href="p05_bellman.html">Step 5</a> · <a href="02_mdps_and_values.html">Ch 2</a></p></div>
<div class="card c1"><span class="k">exploration</span><h4>Always picking the best-looking option stops you learning</h4><p>An agent that never tries the alternatives never finds out they are better. ε-greedy, UCB and Thompson sampling are three ways to keep looking. <a href="p06_exploration.html">Step 6</a> · <a href="04_bandits_and_exploration.html">Ch 4</a></p></div>
<div class="card c1"><span class="k">learning</span><h4>Bootstrapping trades variance for bias</h4><p>Monte Carlo waits for the real return; TD learns from one step and its own next estimate — faster and steadier, but only as good as that estimate. <a href="p07_mc_and_td.html">Step 7</a> · <a href="05_mc_and_td.html">Ch 5</a></p></div>
<div class="card c3"><span class="k">deep RL</span><h4>Networks make values unstable</h4><p>Function approximation, bootstrapping and off-policy data together can diverge. DQN’s replay buffer and frozen target network are the fixes that made Atari from pixels work. <a href="p10_dqn.html">Step 10</a> · <a href="07_dqn.html">Ch 7</a></p></div>
<div class="card c1"><span class="k">policy gradient</span><h4>Make good actions more likely</h4><p>Push up the log-probability of each action in proportion to its advantage. A baseline does not change the direction on average but cuts the noise enormously. <a href="p11_policy_gradients.html">Step 11</a> · <a href="08_policy_gradients.html">Ch 8</a></p></div>
<div class="card c1"><span class="k">stability</span><h4>Small steps keep training alive</h4><p>One large update can wreck a policy that took hours to learn. PPO clips the probability ratio so that each batch moves the policy only a little. <a href="p13_ppo.html">Step 13</a> · <a href="10_ppo.html">Ch 10</a></p></div>
<div class="card c3"><span class="k">robots</span><h4>Simulation is cheap; reality is not</h4><p>Thousands of simulated robots on one GPU learn to walk in about twenty minutes; randomising the physics makes the policy survive the real world. <a href="p15_sim_to_real.html">Step 15</a> · <a href="13_robot_learning.html">Ch 13</a></p></div>
<div class="card c6"><span class="k">LLMs</span><h4>A language model is a policy on a leash</h4><p>Each token is an action and the answer earns one reward. A KL penalty keeps the model near its reference, and the optimum has a closed form: π* ∝ π<sub>ref</sub> · exp(r/β). <a href="p17_llms_as_policies.html">Step 17</a> · <a href="14_llm_training.html">Ch 14</a></p></div>
<div class="card c6"><span class="k">reasoning</span><h4>The group is the baseline</h4><p>GRPO samples several answers per prompt and scores each against the group’s mean — no critic needed. Groups that are all right or all wrong teach nothing. <a href="p19_grpo_reasoning.html">Step 19</a> · <a href="17_grpo_reasoning.html">Ch 17</a></p></div>
<div class="card c6"><span class="k">vision</span><h4>Optimise the metric you ship on</h4><p>A squared-error loss averages ambiguous boxes into a box that matches neither; REINFORCE on the IoU metric commits to one. Pre-train with the loss, fine-tune with the reward. <a href="p20_rl_and_vision.html">Step 20</a> · <a href="20_rl_for_vision_models.html">Ch 20</a></p></div>
<div class="card c1"><span class="k">practice</span><h4>One seed is an anecdote</h4><p>RL runs vary so much between seeds that, in our simulation, three runs of each picked the truly better method only 63–78% of the time. Use many seeds, the IQM and confidence intervals. <a href="p21_putting_it_to_work.html">Step 21</a> · <a href="22_debugging_rl.html">Ch 22</a></p></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="companions">Companion guides</h2><p>the same style, the neighbouring topics</p></div>
<div class="rel-grid">
{%- assign comp = "training,langmod,model-optimization,quantization,object-detection,pytorch,machine-learning,hardware" | split: "," -%}
{%- for id in comp -%}{%- assign g = site.data.related[id] %}
<a class="rel-card" href="{{ g.url }}" rel="noopener"><span class="rel-k">companion guide</span><span class="rel-n">{{ g.name }}</span><span class="rel-d">{{ g.about }}</span><span class="rel-u">{{ g.url | remove: "https://" }} ↗</span></a>
{%- endfor %}
</div>
</div>
