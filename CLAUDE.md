# CLAUDE.md — Reinforcement Learning field guide

Instructions for any assistant (or person) editing this repository. Read PROMPT.md for the full authoring spec.

## Standing rules from the owner

1. **The last page is always the references page.** `sources.md` ("Sources & Further Reading") must stay the
   **final entry** in `_config.yml` → `navigation`, and must list every GitHub repository, open-source tool,
   book, paper and article used to write the site. Whenever a change relies on a new source, add it to that
   page's `## References` table, then run `python3 tools/build_sources.py`, which rewrites the generated part of
   `sources.md`. Commit both together. Tools used to build or check the site (not cited by any chapter) go in the
   hand-written "Software that produced this guide" grid at the top of `sources.md`.
   `tools/check_site.py` fails if `sources` is not the last navigation entry or if `sources.md` is stale.
2. **The appearance/theme selector is a paint-palette icon, icon only**: no text label beside it, and never "Aa".
   It lives in `_layouts/default.html` (`#prefsOpen`, class `palette-ic`).
3. **Learning first.** The reader is an ML scientist who found RL hard. Every page teaches: a plain one-sentence
   version, worked examples whose numbers come from code that actually ran, equation cards read out in words,
   a "Common confusions" box, and a child-level explanation. Every chapter has an "Overheard" quote with tappable
   jargon, at least one figure plate, an "ML brain" callout, and a live lab where it helps.
4. **Nothing appears out of nowhere.** The site opens with a learning path that precedes the reference chapters:
   **The Big Picture** (`big_picture.md`, scroll-driven, the first page to read), **the Pathway map** (`pathway.md`)
   and **twenty-one pathway steps** (`p01_…md` … `p21_…md`) that introduce every concept exactly once, in
   prerequisite order. `_data/pathway.yml` is the source of truth: each step lists the concepts it introduces and
   what each one `needs`. Every phrasebook term must be introduced on some step. In a step, define each new concept
   with `<dfn id="c-ID">…</dfn>` and use a tappable term (`data-t`) only once it has been introduced (on an earlier
   step, or earlier on the same page). A step's Overheard quote comes at the end as a "Checkpoint" and uses only
   terms already introduced. `tools/check_site.py` enforces all of this. The field-guide chapters stay
   reference/revision material; each shows a "learn it first" banner built from the steps whose `revise` list names
   it. When adding a new term: add it to `_data/phrasebook.yml` (with its world tag `w`: `core`, `act` or `train`),
   add it to the step where it first belongs in `_data/pathway.yml` (with its `needs`), and define it there with a
   `<dfn>`.
5. **Two worlds, one core.** Terms and recipes are tagged by world: the shared foundation (`core`), robots & agents
   (`act`), and training models (`train`). Keep the tag when adding terms; the phrasebook and concept map filter on it.
6. **Compute, do not recall.** Numbers in the prose come from the code blocks under them (`tools/run_snippets.py`
   writes the real output). If a run disagrees with the text, change the text. Hyperparameter defaults are read from
   the library source of a named version, not from memory.

## Build and check

```bash
export LC_ALL=C.UTF-8
bundle exec jekyll build --baseurl /reinforcement-learning
python3 tools/run_snippets.py [0-9]*.md p[0-9]*.md   # runs Python blocks and fills the ```text block after each
python3 tools/build_sources.py                    # regenerates the index in sources.md from every References table
python3 tools/build_index.py                      # regenerates assets/data/search.json and llms.txt from _site
node tools/test_labs.js                           # lab arithmetic agrees with the chapters
python3 tools/check_site.py                       # structure, links, figure/lab/term ids, pathway order, sources
```

The snippets need Python 3.13, NumPy and Gymnasium 1.x (no GPU, no torch). Blocks that need a GPU, torch, TRL or a
model download start with `# no-run`; they are compiled but not executed.

## Layout of the repository

- Start here: `big_picture.md` (scroll-driven stage, scenes in `assets/js/rl-scrolly.js`), `pathway.md` (route,
  spine and the concept map, filterable by world) and `told_to_a_child.md` (the whole subject in two paragraphs).
- Pathway steps `p01_…md` to `p21_…md`, driven by `_data/pathway.yml`; each includes `{% include stepkit.html %}`
  after the dek (built-on / new-here panels); the layout adds the step trace header and `_includes/stepend.html`.
- Field-guide chapters `01_…md` to `22_…md` (the layout adds `_includes/prereq.html`); instruments `phrasebook.md`,
  `labs.md`, `sources.md`; home is `README.md`.
- `_data/phrasebook.yml`: every jargon term (drives the Phrasebook page and the `data-t` popovers, which link to the
  step that first explains the term). `_data/labs.yml`: the Bench. `_data/related.yml`: companion-guide links.
- `assets/js/rl-core.js`: pure functions (tested by `tools/test_labs.js`); `rl-labs.js`: labs; `rl-figs.js`: figure
  plates; `rl-ui.js`: chrome (prefs, contents, search, popovers, progress, paragraph indexes); `warmth.js`: the
  Sepia warmth slider (the same file is used by every sepia site, so change it everywhere at once);
  `assets/css/rl.css`: the "Trajectory" design system.

## Markdown pitfalls (kramdown)

- No bare `|` in prose (it starts a table): write `∣` for "given" (π(a∣s)) and `&#124;` for absolute values.
- Escape stars that follow a letter in Markdown lines: `V\*`, `Q\*`, `π\*`.
- Inside raw HTML, write `<` as `&lt;` when it is followed by a letter (`t &lt; T`). Raw HTML blocks must not contain
  blank lines.
- No LaTeX: the site does not load MathJax (its `$` delimiters garbled prose like "$18"). Write formulas in Unicode
  with `<sub>`/`<sup>` inside equation cards.

## Footer bar and search tags

- `assets/js/footbar.js` adds Star, Bookmark, Share, Cite and the visitor count after the feedback link. The file is the same
  in every guide: change it everywhere at once.
- `_includes/seo.html` writes the canonical address, preview card and citation tags. The preview picture is
  `assets/social.png` (1200 × 630, a screenshot of the home page): retake it after a redesign.
