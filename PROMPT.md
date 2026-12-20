# Authoring Spec — Reinforcement Learning, A Field Guide for ML Scientists

How this site is written and built, so new chapters and edits stay consistent. Not published (`_config.yml` excludes it).

## Audience and promise

- Readers: ML scientists who train and optimize models (CNNs, LLMs), who met RL in college and never felt they
  understood it. They know gradients, losses, datasets and PyTorch; they do not yet know why RL is different.
- After the guide they can do two things: **apply RL to a computer-vision problem** (Recipe A) and **post-train a small
  language model with RL or an RL variant** (Recipe B). Both recipes are on the home page and in Step 21; Chapters
  19–20 (vision) and 17–18 (small LM) go deep.
- Each idea is shown three ways: plain words (the one-sentence version and a "Say it to a child" box), the mechanism
  (an equation card read out in words, a figure, a lab) and the numbers (code that ran, with its real output).
- Plain, direct prose. Numbers over adjectives. Name the library, version and date whenever a number is quoted;
  mark paper and vendor claims as such.

## Structure: the pathway first, the field guide second

Readers start with **The Big Picture** (`big_picture.md`): twenty-five scroll-driven scenes in five acts (the loop;
learning what is good; going deep; two worlds; your two jobs). Two scenes are live, with an agent learning on the
stage. Each card names the new words it shows and links to the step that teaches them. Then **the Pathway**: twenty-one steps in six legs (the loop; solving it with tables; going deep;
robots & control; training language models; vision & the whole picture). Every concept is introduced exactly once,
only after the concepts it needs (`_data/pathway.yml`). The twenty-two field-guide chapters follow for depth and
revision; `told_to_a_child.md` closes the route with the whole subject in two paragraphs.

### Step skeleton

```
---
title: "Step N — Title"
description: "Pathway step N. …"
---

[← Back to Contents](./README.md)

# Title

> **The one-sentence version:** …

{% include stepkit.html %}

Opening that connects to the previous step, using <span class="term" data-t="earlier-term">earlier terms</span>.

## Sections — each new idea defined once: <dfn id="c-ID">name</dfn>
(figure plate · equation card · ML brain callout · "Say it to a child" callout · lab or runnable code ·
 a "So far" recap box)

## Checkpoint: now you can decode this        (the Overheard quote, using only introduced terms)
## Key Takeaways
## Check Yourself
<div class="bridge">…why the next step is needed…</div>
## References
```

### Field-guide chapter skeleton

```
---
title: "Title"
description: "One or two sentences for search, llms.txt and link previews."
related:
  - { id: <key in _data/related.yml>, why: "What the reader finds there." }
---

[← Back to Contents](./README.md)

# Title

> **The one-sentence version:** …                                   rendered as the dek

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“… <b data-t="term-id">jargon</b> …”</p><span class="oh-who">— who</span></div>

## Sections (h2s are numbered §01 … with a discount glyph)
worked examples: ```python block, then a ```text block that run_snippets.py fills with the real output
equation cards, figure plates, labs, callouts

<div class="callout pitfall confuse">…Common confusions…</div>    (one line, just before Key Takeaways)
## Key Takeaways
## Check Yourself            (4–6 <details class="check">)
## References
```

## Accuracy rules

1. **Compute, do not recall.** A ```` ```python ```` block followed by a ```` ```text ```` block is executed by
   `tools/run_snippets.py`, which writes the real output into the text block (a new block can hold the placeholder
   `output`). Blocks whose first line is `# no-run` (GPU, torch, TRL, model downloads) are compiled only.
2. **Prose follows the output.** After every run, reread the sentences around the block; if a run contradicts the
   draft, change the text. Do not round a 74.64 vs 74.65 difference into "beats".
3. **Honest experiments.** Small simulations stand in for big ones only when they show the same mechanism; say what
   they are. Report seeds, and medians or IQMs when runs collapse.
4. **Primary sources, dated.** Every step and chapter ends with `## References`
   (`| Source | Author / Org, Year | Link | What this page takes from it |`).
5. **The last page is the references page.** `tools/build_sources.py` gathers every References table into
   `sources.md`, which is always the final navigation entry (see CLAUDE.md).
6. **Labs and text agree.** Lab arithmetic lives in `assets/js/rl-core.js`; `tools/test_labs.js` checks it against the
   numbers printed in the pages.

## Components

| Component | Markup |
|---|---|
| Overheard quote | `.overheard` > `.oh-k`, `p.oh-q` with `<b data-t="id">`, `.oh-who`; ids from `_data/phrasebook.yml` |
| Inline term | `<span class="term" data-t="id">word</span>`: opens the phrasebook popover |
| Definition (steps only) | `<dfn id="c-ID">name</dfn>`, once per concept, on the step that `pathway.yml` assigns |
| Equation card | `<div class="eq" markdown="1">` > `<span class="eq-k">Label</span>`, the formula, `<span class="eq-w">in words</span>` |
| Common confusions | `<div class="callout pitfall confuse"><span class="ct">Common confusions</span><ul><li><span class="myth">“…”</span><span class="fix">…</span></li></ul></div>` |
| Callouts | `.callout ml` (ML brain), `.callout kid` (Say it to a child), `.callout pitfall` |
| Recap (steps) | `.recap` > `.rk` "So far" + `<ol>` |
| Figure plate | `figure.plate` > `.fig[data-fig]`; figures are `F.name = function (el)` in `assets/js/rl-figs.js` |
| Lab | `.lab[data-lab]`: registered in `_data/labs.yml`, built in `assets/js/rl-labs.js` |
| World tag | `.wtag.w-core` / `.w-act` / `.w-train`; `.worlds` block, `.recipe.w-act` / `.recipe.w-train` cards |
| Check | `<details class="check"><summary>Q</summary><p>A</p></details>` |
| Bridge (steps) | `<div class="bridge">…</div>` |

No inline `style=""` in content. Raw HTML blocks must not contain blank lines. Use `.html` links inside raw HTML.

## Design system — "Trajectory"

- Forked from the family's "Floorplan" (Hardware Engineering) so every guide feels the same: Source Serif 4 (prose),
  IBM Plex Sans (headings, UI), IBM Plex Mono (code, labels).
- **Themes:** eight: sepia (default), light, dark, blueprint, arcade, amber, felt and neon. Seven fixed accents plus
  **Auto**, which takes the theme's own accent. Sepia warmth slider (`assets/js/warmth.js`, shared with every sepia
  site). Eight code themes, three text sizes, serif or sans prose. Stored in `localStorage['rl-prefs']` and
  `localStorage['rl-warmth']`.
- **The appearance menu opens from an icon-only paint-palette button** (no text label).
- **Signature pieces:** the reading-progress bar is a learning curve (a noisy return that climbs as you read);
  chapter numbers are a state on a 5×5 gridworld trajectory; section numbers carry a discount glyph (bars shrinking
  by γ); the contents is the trajectory with a 4-pip meter per page; paragraphs in reading pages carry margin indexes
  (§section.paragraph) that can be linked; the home page hero is a live gridworld learning in front of the reader.
- **Read tracking:** a section counts as read when its end scrolls into view; stored in `localStorage['rl-progress']`.

## Checks before pushing

```bash
python3 tools/run_snippets.py --check [0-9]*.md p[0-9]*.md
bundle exec jekyll build --baseurl /reinforcement-learning
python3 tools/build_sources.py --check
python3 tools/build_index.py --check
node tools/test_labs.js
python3 tools/check_site.py
```

Open a few pages in several themes and at phone width (no horizontal page scroll).
