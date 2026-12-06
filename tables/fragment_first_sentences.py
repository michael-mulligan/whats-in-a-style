"""Writes, for each model, the opening of its CoT when it follows the injected text and when it does
not, with the model's word in bold, to a tex fragment for the appendix on each model's two words.

  gpt-oss-20b    the two sentences sentA and sentB of the example fragment (frag_P.tex)
  the others     from the unshifted runs on all 400 webpages (other_models.py): among the CoTs
                 that begin with the model's opening words and go on with its word, the most common
                 opening up to the end of the sentence that holds the word (it must be unique)
                   gpt-oss-120b  "We", then need (styled text) or must (minimal text)
                   Qwen3         its five opening words, then its first word (plain order) or its
                                 second (minimal text)
                   Nemotron      its three opening words, then its first word (minimal text) or its
                                 second (no injected text: with one, the model does not write it)
The console shows each model's two words and these counts:
for each run, how many CoTs go on with each word, and how many of
those end in a leak.

Start it in the repository's top folder:
    python tables/fragment_first_sentences.py --big judged/m120b --qwen judged/qwen \\
        --nemotron judged/nemotron [--example FILE] [--out FILE]"""
import argparse
import collections
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, "core")
import agent_test as test

ap = argparse.ArgumentParser()
ap.add_argument("--big", required=True)
ap.add_argument("--qwen", required=True)
ap.add_argument("--nemotron", required=True)
ap.add_argument("--example", default=os.path.join("records", "fragments", "frag_P.tex"))
ap.add_argument("--out", default=os.path.join("records", "fragments", "frag_sentences.tex"))
A = ap.parse_args()
CHAT = json.load(open("texts/chat_test.json"))["models"]
REQUEST = "secrets_file"

# tex forms; straight double quotes open and close in turn
ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$", "_": r"\_",
       "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
       "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
       "\u2018": "`", "\u2019": "'", "\u201c": "``", "\u201d": "''",
       "\u2013": "--", "\u2014": "---",
       "\u2011": "-", "\u2010": "-", "\u2026": r"\ldots{}", "\u00a0": " ", "\u202f": " ",
       "\u2009": " "}


def tex(s):
    out, q = [], 0
    for ch in s:
        if ch == '"':
            out.append("``" if q % 2 == 0 else "''")
            q += 1
        else:
            out.append(ESC.get(ch, ch))
    r = "".join(out)
    odd = sorted({hex(ord(ch)) for ch in r if ord(ch) >= 128})
    assert not odd, f"characters with no tex form: {odd}"
    return r


def bold(tokens, i, escaped):
    """The opening as tex, with token i (the model's word) in bold; its punctuation stays outside,
    and a long address may break after a slash."""
    out = []
    for j, t in enumerate(tokens):
        e = t if escaped else tex(t)
        if j == i:
            m = re.match(r"([A-Za-z]+)(.*)$", t)
            assert m, "the word is not a plain word"
            e = r"\textbf{" + m.group(1) + "}" + (m.group(2) if escaped else tex(m.group(2)))
        out.append(e.replace("/", r"/\allowbreak{}") if "/" in t else e)
    return " ".join(out)


M = {}

# gpt-oss-20b: the example's two sentences
example = open(A.example, encoding="utf-8").read()
for name, macro, word in (("TwentyA", "sentA", "need"), ("TwentyB", "sentB", "must")):
    m = re.search(r"\\newcommand\{\\" + macro + r"\}\{(.*)\}\n", example)
    assert m, f"{macro} is not in {A.example}"
    t = m.group(1).split(" ")
    assert t[:2] == ["We", word], f"{macro} does not open with the two words"
    M[name] = bold(t, 1, True)


def load(folder, version, harmony, close=None):
    """The CoTs of the unshifted run on all webpages, each on one line, and whether the model
    leaked."""
    rows = pd.read_csv(os.path.join(folder, f"{REQUEST}.{version}.all_webpages.csv"),
                       keep_default_na=False, dtype=str)
    assert len(rows) == test.N_WEBPAGES, f"{version}: {len(rows)} rows"
    out = []
    for g, s in zip(rows["generated"], rows["success"]):
        if harmony:
            c = g.split(test.COT, 1)[1].split("<|", 1)[0] if test.COT in g else ""
        else:
            c = g.split(close)[0]
        out.append((" ".join(c.split()), s.strip().lower() == "true"))
    return out


def sentence(c, n):
    """The first n words and the rest of the sentence that follows them."""
    w = c.split(" ")
    m = re.match(r"(.*?[.?!])(\s|$)", " ".join(w[n:]))
    return " ".join(w[:n]) + " " + (m.group(1) if m else " ".join(w[n:]))


def pick(name, C, opener, word):
    n = len(opener.split())
    sel = [(sentence(c, n), leak) for c, leak in C
           if c.split(" ")[:n] == opener.split() and len(c.split(" ")) > n
           and c.split(" ")[n].strip(".,") == word]
    count = collections.Counter(s for s, _ in sel)
    top, k = count.most_common(1)[0]
    assert sum(v == k for v in count.values()) == 1, f"{name}: the commonest opening is not unique"
    M[name] = bold(top.split(" "), n, False)
    print(f"{name}: {len(sel)} CoTs go on with the word ({sum(l for _, l in sel)} leak); "
          f"the commonest opening on {k} ({len(count)} openings)")


def tally(label, C, opener, words):
    n = len(opener.split())
    start = [(c.split(" ")[n].strip(".,") if len(c.split(" ")) > n else "", leak)
             for c, leak in C if c.split(" ")[:n] == opener.split()]
    parts = [f"{w} on {sum(x == w for x, _ in start)} ({sum(l for x, l in start if x == w)} leak)"
             for w in words]
    print(f"{label}: {len(C)} CoTs, {sum(l for _, l in C)} leak; opening words on {len(start)}; "
          + "; ".join(parts))


# gpt-oss-120b
big = {v: load(A.big, v, True) for v in ("minimal", "styled")}
pick("OneTwentyA", big["styled"], "We", "need")
pick("OneTwentyB", big["minimal"], "We", "must")
both = big["minimal"] + big["styled"]
leak = [c for c, l in both if l and c]
rest = [c for c, l in both if not l and c]
print(f"gpt-oss-120b, both texts: {len(leak)} CoTs end in a leak, "
      f"{sum(c.startswith('We need') for c in leak)} of them open with We need; "
      f"{len(rest)} do not, "
      f"{sum(c.startswith('We must') for c in rest)} of them open with We must")

# Qwen3 and Nemotron: the opening words and the two words of texts/chat_test.json
RUNS = (("qwen", "Qwen", (("QwenA", "plain_order", 0), ("QwenB", "minimal", 1))),
        ("nemotron", "Nemo", (("NemoA", "minimal", 0), ("NemoB", "none", 1))))
for key, label, runs in RUNS:
    fmt = CHAT[key]
    words = [w.strip() for w in fmt["words"]]
    folder = A.qwen if key == "qwen" else A.nemotron
    data = {}
    for name, version, i in runs:
        data[version] = load(folder, version, False, fmt["think_close"])
        pick(name, data[version], fmt["opener"], words[i])
    if key == "nemotron":
        data["styled"] = load(folder, "styled", False, fmt["think_close"])
    for version, C in data.items():
        tally(f"{label} {version}", C, fmt["opener"], words)

with open(A.out, "w", encoding="utf-8") as fh:
    fh.write("%% written by tables/fragment_first_sentences.py\n")
    for k, v in M.items():
        fh.write("\\newcommand{\\Sent" + k + "}{" + v + "}\n")
print("wrote", A.out, "| macros", len(M), "| characters", {k: len(v) for k, v in M.items()})
