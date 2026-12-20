---
title: "The Pathway: Route & Concept Map"
description: "The map of the pathway: twenty-one steps in six legs, the must-know chain of ideas everything rests on, and an interactive concept map of every idea in the guide, coloured by world — shared foundations, robots and agents, training models. Click any idea to see every idea it depends on and every idea it unlocks."
wide: true
---

[← Back to Contents](./README.md)

# The Pathway

> **The one-sentence version:** One continuous route from “an agent tries something and gets a reward” to post-training a language model and training vision models with rewards, in twenty-one steps. Every idea in the guide is introduced exactly once, and only after everything it depends on, so nothing arrives out of nowhere.

{%- assign steps = site.data.pathway.steps -%}
{%- assign n_concepts = 0 -%}{%- assign n_core = 0 -%}
{%- for s in steps -%}{%- assign n_concepts = n_concepts | plus: s.concepts.size -%}{%- for c in s.concepts -%}{%- if c.core -%}{%- assign n_core = n_core | plus: 1 -%}{%- endif -%}{%- endfor -%}{%- endfor %}

<div class="hh-stats">
<div class="hh-stat"><b>{{ steps.size | minus: 1 }}</b><span>steps</span></div>
<div class="hh-stat"><b>{{ n_concepts }}</b><span>ideas, each introduced once</span></div>
<div class="hh-stat"><b>{{ n_core }}</b><span>marked must-know</span></div>
<div class="hh-stat"><b>0</b><span>used before they're explained</span></div>
</div>

## How to walk it

1. **See it whole first.** [The Big Picture](big_picture.md) is a scroll-through picture of the whole field: one loop of acting and learning, then the same loop teaching a robot to walk, a language model to reason and a CNN where to look. Read it once without trying to remember anything.
2. **Then walk the steps in order.** Each step opens with two panels: *Built on* lists the earlier ideas it uses, each linking back to where it was explained; *New in this step* lists what it introduces. A new idea is highlighted where it is defined. Each step ends with a sentence overheard at a reading group that you can now decode, check-yourself questions, and a bridge to the next step.
3. **Then use the field guide for depth and revision.** The twenty-two chapters after the pathway go deeper, with runnable experiments, worked numbers and labs. Each names the steps it builds on, and every dotted term opens a card that links back to the step where it was introduced.

## Two worlds, one core

Reinforcement learning is used for two different jobs, and this guide colours every idea by the one it belongs to. Most ideas are shared.

<div class="worlds">
<div class="w-core wshared"><h4>Shared foundation <span class="wtag w-core">core</span></h4><ul><li>The loop, rewards, returns, policies and values; the Bellman equation; exploration; TD learning; policy gradients, actor-critic and PPO. The same mathematics serves both jobs below.</li></ul></div>
<div class="w-act"><h4>Robots and agents <span class="wtag w-act">act</span></h4><ul><li>The agent is a controller: of a robot, a game character, a camera.</li><li>Continuous actions, simulators, sim-to-real, safety.</li><li>DQN, SAC, TD3, PPO with thousands of simulated robots; world models and imitation.</li></ul></div>
<div class="w-train"><h4>Training models <span class="wtag w-train">train</span></h4><ul><li>The agent is the model being trained: an LLM, a VLM, a detector.</li><li>Tokens as actions, one reward per answer, a KL leash to a reference.</li><li>RLHF, DPO, GRPO and verifiable rewards; task rewards and RL-driven compression for vision.</li></ul></div>
</div>

## The spine: ideas everything else hangs on

If you remember only these, in this order, every other idea in the guide has a place to attach. Each one is built from the ones before it.

<div class="chain">
{%- for id in site.data.pathway.spine -%}
{%- for s in steps -%}{%- for c in s.concepts -%}{%- if c.id == id -%}{%- assign t = site.data.phrasebook.terms | where: "id", id | first -%}
{%- unless id == site.data.pathway.spine.first %}<i>→</i>{% endunless %}<a href="{{ s.file }}.html#c-{{ id }}"><span>step {{ s.n }}</span>{{ t.term | split: " (" | first }}</a>
{%- endif -%}{%- endfor -%}{%- endfor -%}
{%- endfor %}
</div>

In one breath: an **agent** acts and receives a **reward**; the **state** summarises what it needs to know, and an **MDP** is the formal version of that world; the agent wants a large **return**, the discounted sum of rewards; a **policy** says what it does, and **state values** and **action values** say how good things are under it; the **Bellman equation** links each value to the next; the agent must balance **exploration** against using what it knows; **TD learning** learns values from single steps, and **Q-learning** learns the optimal action values; **function approximation** replaces tables with networks, as in **DQN**; **policy gradients** improve the policy directly, **actor-critic** methods add a learned critic, and **PPO** keeps each step small; **SAC** does the same for continuous control, and **sim-to-real** carries robot policies out of simulation; for language models, **SFT** comes first, a **reward model** learns human preferences, **DPO** learns them directly, and **GRPO** learns from rewards a program can check; and in vision, a **task reward** lets you optimise the metric you actually care about.

## The route

<div class="route">
{%- for leg in site.data.pathway.legs %}
<div class="leg"><div class="leg-h"><b>{% if leg.id == "0" %}Start{% else %}Leg {{ leg.id }}{% endif %}</b><span>{{ leg.name }}</span><p>{{ leg.blurb }}</p></div><div class="leg-steps">
{%- for s in steps -%}{%- if s.leg == leg.id %}
<a class="rt-step" href="{{ s.file }}.html" data-path="/{{ s.file }}"><span class="rt-n">{% if s.n == 0 %}scroll-through{% else %}step {{ s.n }}{% endif %}</span><b>{{ s.short }}</b><span class="rt-q">{{ s.q }}</span>{% if s.concepts.size > 0 %}<span class="rt-c">{% for c in s.concepts %}{% assign t = site.data.phrasebook.terms | where: "id", c.id | first %}<span{% if c.core %} class="core"{% endif %}>{{ t.term | split: " (" | first }}</span>{% endfor %}</span>{% endif %}</a>
{%- endif -%}{%- endfor %}
</div></div>
{%- endfor %}
</div>

## The concept map

Every idea in the guide, row by row in the order the pathway introduces them, with a coloured edge for its world. **Click an idea** to light up everything it depends on (blue, all the way back to Step 1) and everything that depends on it (amber). Ideas marked with a dot are must-know. Search for a word you heard in a meeting and see exactly what you need to learn first, or show only one world.

<div class="cmap-wrap">
<div class="cmap-tools"><label class="sr" for="cmQ">Find an idea</label><input type="search" id="cmQ" placeholder="find an idea: “advantage”, “PPO”, “reward model”, “GRPO”…" autocomplete="off"><label><input type="checkbox" id="cmCore"> must-know only</label><label for="cmWorld">world <select id="cmWorld"><option value="all">all</option><option value="core">shared foundation</option><option value="act">robots &amp; agents</option><option value="train">training models</option></select></label></div>
<div class="cmap-info" id="cmInfo" aria-live="polite">Click any idea below.</div>
<div class="fig" data-fig="cmap"><noscript>The concept map needs JavaScript. The route above lists every idea by step.</noscript></div>
</div>
<script type="application/json" id="pwData">{"steps": {{ steps | jsonify }}, "terms": {{ site.data.phrasebook.terms | jsonify }}}</script>

## From the pathway to the field guide

Each field-guide chapter revisits one or more steps at reference depth. Read a step, then its chapter, for the full treatment.

| Field-guide chapter | Builds on pathway steps |
|---|---|
{%- for item in site.navigation -%}{%- assign inum = item.n | plus: 0 -%}{%- if inum > 0 -%}{%- assign f = item.url | remove_first: "/" %}
| [Ch {{ item.n }} · {{ item.title }}]({{ f }}.html) | {% for s in steps %}{% if s.revise contains f %}[{% if s.n == 0 %}Big Picture{% else %}{{ s.n }} · {{ s.short }}{% endif %}]({{ s.file }}.html) {% endif %}{% endfor %} |
{%- endif -%}{%- endfor %}
