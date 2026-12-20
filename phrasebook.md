---
title: "The Phrasebook"
description: "Every term you hear when people talk about reinforcement learning — at a robotics stand-up or an LLM post-training review — as it sounds in the meeting, what it means, and the nearest idea from ordinary machine learning, with links to the pathway step that first explains it and the chapter that covers it in depth. Searchable, and filterable by topic and by world."
wide: true
---

[← Back to Contents](./README.md)

# The Phrasebook

> **The one-sentence version:** {{ site.data.phrasebook.terms | size }} terms from reinforcement-learning conversations, each with an example of how it is said, a plain definition, and its nearest equivalent in the machine learning you already know.

Tap any dotted word in a step or chapter and its entry opens in place; this page is the whole collection. Each entry links to the pathway step where the term is first explained, from scratch, and to the chapter that covers it in depth. Search matches the term, the definition and the example sentence. The coloured tag says which world a term belongs to: the shared foundation, robots and agents, or training models.

<div class="pb-tools">
<label class="sr" for="pbQ">Search the phrasebook</label>
<input type="search" id="pbQ" placeholder="search: “advantage”, “replay”, “KL”, “GRPO”…" autocomplete="off">
<span class="pb-count" id="pbCount"></span>
</div>
<div class="pb-worlds" role="toolbar" aria-label="Filter by world"><button type="button" class="on" data-w="all">Both worlds</button><button type="button" class="w-core" data-w="core">Shared foundation</button><button type="button" class="w-act" data-w="act">Robots &amp; agents</button><button type="button" class="w-train" data-w="train">Training models</button></div>
{%- assign cats = site.data.phrasebook.terms | map: "cat" | uniq | sort %}
<div class="pb-cats" role="toolbar" aria-label="Filter by topic"><button type="button" class="on" data-cat="all">All topics</button>{% for c in cats %}<button type="button" data-cat="{{ c }}">{{ c }}</button>{% endfor %}</div>

<div class="pb-list" id="pbList">
{%- capture stepmap -%}|{%- for s in site.data.pathway.steps -%}{%- for c in s.concepts -%}{{ c.id }}:{{ s.n }}:{{ s.file }}|{%- endfor -%}{%- endfor -%}{%- endcapture -%}
{%- assign terms = site.data.phrasebook.terms | sort_natural: "term" -%}
{%- for t in terms -%}
{%- assign k = forloop.index0 | modulo: 6 | plus: 1 %}
<article class="pb-e c{{ k }}" id="{{ t.id }}" data-cat="{{ t.cat }}" data-w="{{ t.w }}"><header><h3>{{ t.term }}</h3><span class="pb-c">{{ t.cat }}</span><span class="wtag w-{{ t.w }}">{% if t.w == "act" %}robots &amp; agents{% elsif t.w == "train" %}training models{% else %}shared{% endif %}</span></header><p class="pb-said">“{{ t.said }}”</p><p class="pb-m">{{ t.means }}</p>{% if t.ml %}<p class="pb-ml"><b>ML brain</b>{{ t.ml }}</p>{% endif %}{%- assign key = "|" | append: t.id | append: ":" -%}{%- assign rest = stepmap | split: key | last | split: "|" | first | split: ":" -%}{%- assign c0 = t.ch | slice: 0 -%}<p class="pb-links"><a class="pb-go" href="{{ rest[1] }}.html#c-{{ t.id }}">First met: pathway step {{ rest[0] }} →</a>{% if c0 != "p" %}<a class="pb-go" href="{{ t.ch }}.html">Chapter {{ t.ch | slice: 0, 2 | plus: 0 }} →</a>{% endif %}</p></article>
{%- endfor %}
</div>
