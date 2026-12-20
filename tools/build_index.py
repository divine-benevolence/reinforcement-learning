#!/usr/bin/env python3
"""Build assets/data/search.json and llms.txt from the built site.

Run after `bundle exec jekyll build --baseurl /reinforcement-learning`. Section ids are read from the
generated HTML, so they always match kramdown's anchors.

    python3 tools/build_index.py            # write both files
    python3 tools/build_index.py --check    # exit 1 if either is stale
"""
import html
import json
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "_site")


def strip(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def main(argv):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "_config.yml")))
    terms = yaml.safe_load(open(os.path.join(ROOT, "_data", "phrasebook.yml")))["terms"]
    labs = yaml.safe_load(open(os.path.join(ROOT, "_data", "labs.yml")))
    base = cfg["url"] + cfg["baseurl"]
    entries, chapters, steps, instruments, part = [], [], [], [], ""
    for item in cfg["navigation"]:
        if item["url"] == "":
            part = item["title"]
            continue
        url = item["url"]
        page = "index.html" if url == "/" else url.strip("/") + ".html"
        path = os.path.join(SITE, page)
        if not os.path.exists(path):
            print(f"missing built page {page}", file=sys.stderr)
            continue
        doc = open(path, encoding="utf-8").read()
        desc = re.search(r'<meta name="description" content="([^"]*)"', doc)
        desc = html.unescape(desc.group(1)) if desc else ""
        n = str(item.get("n", ""))
        label = f"Ch{n}" if n.isdigit() and int(n) > 0 else n
        u = "/" if url == "/" else "/" + page
        entries.append({"kind": "page", "t": item["title"], "s": desc[:160], "u": u, "n": label})
        art = doc.split('<article class="prose"', 1)[-1]
        for hid, htxt in re.findall(r'<h2 id="([^"]+)"[^>]*>(.*?)</h2>', art, re.S):
            t = strip(htxt)
            if re.match(r"^(Key Takeaways|Check Yourself|References)", t):
                continue
            entries.append({"kind": "sec", "t": t, "s": item["title"], "u": f"{u}#{hid}", "n": label})
        rec = (label, item["title"], base + ("/" if url == "/" else "/" + page), desc, part)
        if n.isdigit() and int(n) > 0:
            chapters.append(rec)
        elif "step" in item:
            steps.append(rec)
        elif url != "/":
            instruments.append(rec)
    for t in terms:
        entries.append({"kind": "term", "t": t["term"], "s": t["means"][:160], "k": t.get("ml", ""), "u": f"/phrasebook.html#{t['id']}", "n": t["cat"]})
    for l in labs:
        entries.append({"kind": "lab", "t": l["title"], "s": l["desc"], "u": f"/{l['ch']}.html#lab-{l['name']}", "n": "lab"})
    search = json.dumps(entries, ensure_ascii=False, separators=(",", ":")) + "\n"

    lines = [f"# {cfg['title']}", "", f"> {cfg['description']}", "",
             "A guide to reinforcement learning for ML scientists who already train models. It has two halves: "
             "the Pathway, a scroll-through Big Picture plus twenty-one steps that introduce every idea exactly once and only "
             "after its prerequisites (see _data/pathway.yml), and a twenty-two-chapter field guide for depth and revision. "
             "Every term is tagged with the world it belongs to: shared foundations, robots & agents (RL that acts in a world), "
             "or training models (RL as a training method for LLMs and vision models). "
             "Pages have runnable Python whose printed output is real (NumPy, Gymnasium), GPU-only code marked as such, "
             "a references table, and check-yourself questions. Edition: " + cfg["edition"] + ".", "",
             "## The Pathway (read first, in order)", ""]
    for label, title, url, desc, p in steps:
        lines.append(f"- [{label} · {title}]({url}): {desc}")
    lines += ["", "## Field guide chapters", ""]
    cur = None
    for label, title, url, desc, p in chapters:
        if p != cur:
            lines += ["", f"### {p}", ""]
            cur = p
        lines.append(f"- [{label} · {title}]({url}): {desc}")
    lines += ["", "## Instruments", ""]
    for label, title, url, desc, p in instruments:
        lines.append(f"- [{title}]({url}): {desc}")
    lines += ["", "## Data", "",
              f"- [Phrasebook as JSON]({base}/assets/data/phrasebook.json): {len(terms)} terms with category, example sentence, meaning, ML analogy and chapter.",
              f"- [Search index]({base}/assets/data/search.json): pages, sections, terms and labs.",
              "", "## How to use this guide as an agent", "",
              "1. To decode a term, look it up in phrasebook.json; its `steps` map gives the pathway step that first explains it, `ch` the chapter that covers it in depth, and `w` its world (core, act, train).",
              "   To explain a concept from scratch, follow the pathway steps in order: each lists the ideas it builds on and the ideas it introduces.",
              "2. To post-train a small language model with RL (SFT, DPO, GRPO), read chapters 14–18; chapter 18 is the hands-on recipe.",
              "3. To apply RL to computer vision (CNN agents from pixels, or RL that trains and compresses vision models), read chapters 19–20.",
              "4. For robots and continuous control, read chapters 11–13; to choose an algorithm, chapter 21; to debug a run, chapter 22.",
              "5. Every source used is listed on the final page, Sources & Further Reading.", ""]
    llms = "\n".join(lines)

    outs = {os.path.join(ROOT, "assets", "data", "search.json"): search, os.path.join(ROOT, "llms.txt"): llms}
    stale = [p for p, c in outs.items() if not os.path.exists(p) or open(p, encoding="utf-8").read() != c]
    if "--check" in argv:
        for p in stale:
            print(f"stale: {os.path.relpath(p, ROOT)} (run tools/build_index.py)", file=sys.stderr)
        sys.exit(1 if stale else 0)
    for p, c in outs.items():
        open(p, "w", encoding="utf-8").write(c)
    print(f"search.json: {len(entries)} entries; llms.txt: {len(chapters)} chapters, {len(instruments)} instruments")


if __name__ == "__main__":
    main(sys.argv[1:])
