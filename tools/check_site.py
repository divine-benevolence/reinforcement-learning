#!/usr/bin/env python3
"""Structural checks for the Reinforcement Learning site. Run after a Jekyll build.

- `sources` is the LAST navigation entry (owner's standing rule; see CLAUDE.md), and its generated tables are
  up to date with every References table (tools/build_sources.py), so every cited source is listed there
- every chapter and pathway step has Key Takeaways, Check Yourself and References sections and an Overheard quote
- the Pathway (_data/pathway.yml) introduces every phrasebook term exactly once, each only after the
  terms it needs; each step file defines exactly its own concepts with <dfn id="c-ID">, and uses a
  tappable term (data-t) only once it has been introduced — on an earlier step, or earlier on the same page
- every data-fig, data-lab and data-t id used in content exists
- no inline style="" in content files
- no bare "|" in prose (kramdown would turn the line into a table row)
- every internal link in the built site resolves to a file
"""
import glob
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
errors = []


def err(msg):
    errors.append(msg)


cfg = yaml.safe_load(open(os.path.join(ROOT, "_config.yml")))
nav = [i for i in cfg["navigation"] if i["url"]]
if nav[-1]["url"] != "/sources":
    err(f"the last navigation entry must be /sources (Sources & Further Reading), found {nav[-1]['url']}")

sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_sources  # noqa: E402
_src_text = open(os.path.join(ROOT, "sources.md"), encoding="utf-8").read()
if build_sources.BEGIN not in _src_text or build_sources.render()[0] not in _src_text:
    err("sources.md is out of date with the References tables: run python3 tools/build_sources.py")

_pb = yaml.safe_load(open(os.path.join(ROOT, "_data", "phrasebook.yml")))
terms = {t["id"] for t in _pb["terms"]}
for t in _pb["terms"]:
    if t.get("w") not in _pb["worlds"]:
        err(f"phrasebook term '{t['id']}' needs a world tag w: one of {sorted(_pb['worlds'])}")
    if not os.path.exists(os.path.join(ROOT, t["ch"] + ".md")):
        err(f"phrasebook term '{t['id']}' points at missing chapter {t['ch']}")
labs_yml = {l["name"] for l in yaml.safe_load(open(os.path.join(ROOT, "_data", "labs.yml")))}
figs_js = open(os.path.join(ROOT, "assets", "js", "rl-figs.js")).read()
labs_js = open(os.path.join(ROOT, "assets", "js", "rl-labs.js")).read()
figs = set(re.findall(r"^\s*F\.(\w+) = function", figs_js, re.M))
labs = set(re.findall(r"^\s*LABS\.(\w+) = function", labs_js, re.M))
for name in labs_yml - labs:
    err(f"_data/labs.yml lists lab '{name}' that rl-labs.js does not define")

content = (sorted(glob.glob(os.path.join(ROOT, "[0-9]*.md"))) + sorted(glob.glob(os.path.join(ROOT, "p[0-9]*.md")))
           + [os.path.join(ROOT, f) for f in ("README.md", "big_picture.md", "pathway.md", "told_to_a_child.md", "phrasebook.md", "labs.md", "sources.md")])
for path in content:
    fn = os.path.basename(path)
    if not os.path.exists(path):
        err(f"{fn}: missing")
        continue
    src = open(path, encoding="utf-8").read()
    src = re.sub(r"`[^`\n]*`", "", src)                 # ignore markup quoted in inline code
    if 'style="' in src:
        err(f"{fn}: inline style attribute in content")
    for f in re.findall(r'data-fig="([^"]+)"', src):
        if f not in figs:
            err(f"{fn}: unknown figure '{f}'")
    for l in re.findall(r'data-lab="([^"]+)"', src):
        if l not in labs:
            err(f"{fn}: unknown lab '{l}'")
    for t in re.findall(r'data-t="([^"]+)"', src):
        if t not in terms:
            err(f"{fn}: unknown phrasebook term '{t}'")
    if re.match(r"p?\d\d_", fn):
        for h in ("## Key Takeaways", "## Check Yourself", "## References"):
            if h not in src:
                err(f"{fn}: missing '{h}'")
        if 'class="overheard"' not in src:
            err(f"{fn}: missing the Overheard quote")
        if 'class="plate' not in src:
            err(f"{fn}: needs at least one figure plate")
        if 'callout ml' not in src:
            err(f"{fn}: needs an 'ML brain' callout")
        # kramdown turns ANY prose line containing a bare "|" into a table row, so math like
        # pi(a | s) must use "∣" (U+2223) for the conditional bar and "&#124;" for absolute values
        fence = False
        for ln, line in enumerate(open(path, encoding="utf-8").read().split("\n"), 1):
            if line.startswith("```"):
                fence = not fence
                continue
            if fence or ln == 1 or line.lstrip().startswith("|") or line.startswith(("title:", "description:", "  - {")):
                continue
            bare = re.sub(r"`[^`]*`", "", line).replace("\\|", "")
            if "|" in bare and "{%" not in bare and "{{" not in bare:
                err(f"{fn}:{ln}: bare '|' in prose becomes a broken table; write ∣ (conditional) or &#124;")
        # raw HTML blocks must not contain blank lines (kramdown would end the block)
        for m in re.finditer(r"^<(div|figure|aside)[^>]*>(?:(?!^</\1>).)*?^\s*$", src, re.M | re.S):
            block = m.group(0)
            if "\n\n" in block and not block.rstrip().endswith(">"):
                err(f"{fn}: blank line inside a raw HTML block near: {block[:60]!r}")
                break


# ------------------------------------------------------------------ the Pathway
pw = yaml.safe_load(open(os.path.join(ROOT, "_data", "pathway.yml")))
pb_terms = yaml.safe_load(open(os.path.join(ROOT, "_data", "phrasebook.yml")))["terms"]
step_of, intro_order = {}, []
nav_steps = {i["url"].strip("/"): i.get("step") for i in nav if "step" in i}
for st in pw["steps"]:
    f = st["file"]
    if not os.path.exists(os.path.join(ROOT, f + ".md")):
        err(f"pathway step {st['n']}: {f}.md does not exist")
    if nav_steps.get(f) != st["n"]:
        err(f"pathway step {st['n']}: _config.yml navigation needs /{f} with step: {st['n']}")
    for ch in st.get("revise", []):
        if not os.path.exists(os.path.join(ROOT, ch + ".md")):
            err(f"pathway step {st['n']}: revise lists missing chapter {ch}")
    for c in st["concepts"]:
        cid = c["id"]
        if cid in step_of:
            err(f"concept '{cid}' is introduced twice (steps {step_of[cid]} and {st['n']})")
        if cid not in terms:
            err(f"step {st['n']}: concept '{cid}' has no phrasebook entry")
        for nd in c.get("needs", []):
            if nd not in step_of:
                err(f"step {st['n']}: '{cid}' needs '{nd}', which has not been introduced yet")
        step_of[cid] = st["n"]
        intro_order.append(cid)
for t in sorted(terms - set(step_of)):
    err(f"phrasebook term '{t}' is never introduced on the pathway")
revised = {ch for st in pw["steps"] for ch in st.get("revise", [])}
for path in sorted(glob.glob(os.path.join(ROOT, "[0-9]*.md"))):
    ch = os.path.basename(path)[:-3]
    if ch not in revised:
        err(f"{ch}: no pathway step lists it under `revise`, so its 'learn it first' banner would be empty")
for st in pw["steps"]:
    path = os.path.join(ROOT, st["file"] + ".md")
    if not os.path.exists(path):
        continue
    src = re.sub(r"`[^`\n]*`", "", open(path, encoding="utf-8").read())
    mine = [c["id"] for c in st["concepts"]]
    dfns = [(m.start(), m.group(1)) for m in re.finditer(r'<dfn id="c-([^"]+)"', src)]
    found = [d for _, d in dfns]
    for cid in mine:
        if found.count(cid) != 1:
            err(f"{st['file']}.md: concept '{cid}' must be defined exactly once with <dfn id=\"c-{cid}\"> (found {found.count(cid)})")
    for d in found:
        if d not in mine:
            err(f"{st['file']}.md: defines '{d}', but pathway.yml introduces it on step {step_of.get(d, '?')}")
    where = {d: pos for pos, d in dfns}
    for m in re.finditer(r'data-t="([^"]+)"', src):
        t = m.group(1)
        n = step_of.get(t)
        if n is None:
            continue
        if n > st["n"]:
            err(f"{st['file']}.md: uses term '{t}' before it is introduced (step {n})")
        elif n == st["n"] and (t not in where or m.start() < where[t]):
            err(f"{st['file']}.md: uses term '{t}' before its definition on this page")
    if st["n"] > 0:
        if 'class="plate' not in src:
            err(f"{st['file']}.md: needs at least one figure plate")
        if 'callout ml' not in src:
            err(f"{st['file']}.md: needs an 'ML brain' callout")
        if 'callout kid' not in src:
            err(f"{st['file']}.md: needs a 'Say it to a child' callout")
        if "{% include stepkit.html %}" not in src:
            err(f"{st['file']}.md: missing {{% include stepkit.html %}} after the dek")

site = os.path.join(ROOT, "_site")
if os.path.isdir(site):
    base = cfg["baseurl"]
    for page in glob.glob(os.path.join(site, "*.html")):
        doc = open(page, encoding="utf-8").read()
        for href in re.findall(r'href="([^"#?]+)(?:#[^"]*)?"', doc):
            if href.startswith(("http", "mailto:", "data:")) or not href:
                continue
            p = href[len(base):] if href.startswith(base) else href
            if p.startswith("/"):
                target = os.path.join(site, p.lstrip("/"))
            else:
                target = os.path.join(os.path.dirname(page), p)
            if p.endswith("/") or p == "":
                target = os.path.join(target, "index.html")
            if not (os.path.exists(target) or os.path.exists(target + ".html")):   # Pages serves /x as /x.html
                err(f"{os.path.basename(page)}: broken link {href}")
else:
    err("_site not found: build the site first")

if errors:
    print("\n".join(errors), file=sys.stderr)
    print(f"{len(errors)} problem(s)", file=sys.stderr)
    sys.exit(1)
print(f"site checks passed: {len(nav)} pages, {len(terms)} terms, {len(figs)} figures, {len(labs)} labs; "
      f"pathway: {len(pw['steps'])} steps introduce {len(step_of)} concepts in prerequisite order; sources is the last page")
