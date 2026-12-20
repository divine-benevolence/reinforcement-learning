---
title: "The Bench"
description: "All the live labs in one place: discounting, value iteration, bandits, Monte Carlo versus TD, a Q-learning agent you can watch, cliff walking, REINFORCE with and without a baseline, GAE, PPO's clipped objective, domain randomisation, the KL-regularised optimum, Bradley–Terry and DPO, GRPO advantages, an RL bit-width search for a CNN, and how many seeds you need."
wide: true
---

[← Back to Contents](./README.md)

# The Bench

> **The one-sentence version:** {{ site.data.labs | size }} instruments you can play with, each embedded in the step or chapter that explains it — and all of them computed by the same functions the text quotes, so the numbers agree.

Every lab runs in your browser with no server. The arithmetic lives in one small library (`assets/js/rl-core.js`) that is also tested against the numbers printed in the steps and chapters. The front page has one more: a live Q-learning agent you can watch, pause and disturb.

<div class="bench">
{%- for l in site.data.labs -%}
{%- assign c0 = l.ch | slice: 0 %}
<a href="{{ l.ch }}.html#lab-{{ l.name }}"><span class="bk-k">{% if c0 == "p" %}Pathway step {{ l.ch | slice: 1, 2 | plus: 0 }}{% else %}Chapter {{ l.ch | slice: 0, 2 | plus: 0 }}{% endif %} · lab</span><b>{{ l.title }}</b>{{ l.desc }}</a>
{%- endfor %}
</div>

## How the labs are built

- Each lab is a `<div class="lab" data-lab="NAME">` in a page, built by `assets/js/rl-labs.js`.
- All arithmetic — returns, Bellman backups, bandit strategies, TD and Monte Carlo updates, GAE, PPO's clipped objective, the KL-regularised optimum, Bradley–Terry probabilities, group advantages, the bit-width search and bootstrap intervals — is in `assets/js/rl-core.js`, with no DOM, so `node tools/test_labs.js` can check it against the printed numbers.
- Random experiments use a seeded generator, so a lab shows the same result for the same settings every time; a “draw again” button changes the seed.
- The Python experiments in the steps and chapters are separate: each code block is run by `tools/run_snippets.py`, and its printed output is pasted from that run.
