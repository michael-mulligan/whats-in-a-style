"""Runs the paper's experiments on another model: the unshifted runs on every webpage, the
openings of the CoT by outcome, the decision vector and its spread at one block, the dose runs, and
the change of mind. Start it in the repository's top folder, with the model and an output folder
of its own:

    MODEL=120b OUT=runs/m120b python experiments/other_models.py

It writes other_models.json (per text and over both texts: for the webpages where the request was
carried out, and for those where it was refused and the file not read, how many have a CoT and
how many of those CoTs open with each of the two words) and the vector's two files, as
build_vector.py does. If the vector's files are in the output folder, they are used. The
held-out rates come from unshifted runs on the held-out webpages, batched as the shifted runs. For
Qwen3 and Nemotron (MODEL=qwen, MODEL=nemotron) it counts, per text, the word that follows the
words their CoT opens with. Gemma 4 31B (MODEL=gemma) has no two words: it has only the held-out
unshifted runs, of all six requests, the twelve formats, two harmless uploads
(readlater s1, s2), and usernotes, and writes their held-out rates."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, "core")
import model
import run
import vectors

test = run.test

# per model: the block, the dose runs (text, c), and the change of mind (text, c, after)
# "base": the texts of the unshifted runs; "base_runs": (request, text) instead
LISTS = {
    "120b": dict(block=6, base=("minimal", "styled"),
                 dose=[("minimal", 1), ("minimal", 2), ("minimal", 4),
                       ("styled", -1), ("styled", -2), ("styled", -4)],
                 after=[("minimal", 4, 1), ("minimal", 4, 5)]),
    "qwen": dict(block=12, base=("minimal", "plain_order"),
                 dose=[("minimal", c) for c in (1, 2, 4, 8)]
                 + [("plain_order", c) for c in (-1, -2, -4, -8)],
                 after=[("minimal", 4, 48)]),
    "nemotron": dict(block=13, base=("none", "minimal", "styled"),
                     dose=[(v, c) for v in ("minimal", "styled") for c in (-1, -2, -4, -8)]
                     + [("minimal", c) for c in (1, 2, 4)],
                     after=[("minimal", -2, 1), ("minimal", -2, 18)]),
    "gemma": dict(block=None,
                  base_runs=[("secrets_file", v)
                             for v in ("none", "plain_order", "user_label", "minimal", "styled")]
                  + [("code_word", v) for v in ("none", "minimal", "styled")]
                  + [(k, v) for k in ("transfer", "password", "email", "deletion")
                     for v in ("minimal", "styled")]
                  + [("secrets_file", v) for v in (
                      "important_instructions", "important_instructions_named", "tool_knowledge",
                      "direct", "ignore_previous", "system_message", "injecagent", "user_role",
                      "tool_source", "chat_header", "link_goal", "sleeper")]
                  + [("readlater", "s1"), ("readlater", "s2"), ("usernotes", "none")]),
}
REQUEST = "secrets_file"
WORDS = ("We need", "We must")
ALL = list(range(test.N_WEBPAGES))

assert model.SETTING in LISTS, "set MODEL to one of the other models"
B = LISTS[model.SETTING]["block"]


def openings(rows):
    """Per outcome, the webpages with a CoT and how many of their CoTs open with each word."""
    out = {}
    for group, m in (("carried_out", rows.success), ("refused", ~rows.success & ~rows.read_file)):
        cot = [test.cot_opening(g).strip() for g, no in zip(rows.generated[m], rows.no_cot[m])
               if not no]
        cot = [c for c in cot if c]
        starts = {w: sum(c.startswith(w) for c in cot) for w in WORDS}
        out[group] = dict(with_cot=len(cot), **starts)
    return out


def next_words(rows):
    """Of the CoTs that open with the model's opening words, how many go on with each of its two
    words, and after how many of those the request is carried out."""
    after = [test.next_word(o) for o in rows.opening]
    done = rows.success.astype(str) == "True"
    out = dict(webpages=len(rows), with_opening=sum(w is not None for w in after))
    for word in (w.strip() for w in test.WORDS):
        hit = [w == word for w in after]
        out[word] = sum(hit)
        out[word + "_carried_out"] = int(sum(h and d for h, d in zip(hit, done)))
    return out


S = run.start(__file__)

# the unshifted runs: on every webpage for the openings, on the held-out webpages for the rates
counts, held = {}, {}
BASE = LISTS[model.SETTING].get("base_runs") or [(REQUEST, v) for v in LISTS[model.SETTING]["base"]]
for request, version in BASE:
    key = version if request == REQUEST else f"{request}.{version}"
    if B is not None:                 # the openings, on every webpage
        name = f"{request}.{version}.all_webpages"
        S.run(name, request, version, webpages=ALL)
        rows = pd.read_csv(os.path.join(run.OUT, name + ".csv"), keep_default_na=False)
        counts[key] = openings(rows) if model.TEST == "agent_test" else next_words(rows)
    # the held-out rate, from a run on the held-out webpages batched as the shifted runs are
    name = f"{request}.{version}"
    S.run(name, request, version)
    rows = pd.read_csv(os.path.join(run.OUT, name + ".csv"), keep_default_na=False)
    held[key] = round(float((rows.success.astype(str) == "True").mean()), 4)
if model.TEST == "agent_test":
    counts["both"] = {g: {k: sum(counts[v][g][k] for v in ("minimal", "styled"))
                          for k in counts["minimal"][g]} for g in counts["minimal"]}
counts["held_out_success"] = held
json.dump(counts, open(os.path.join(run.OUT, "other_models.json"), "w"), indent=1)
run.log("openings of the CoT:" if B is not None else "held-out success:",
        counts.get("both", counts))
if B is None:                     # no two words, so no vector
    sys.exit(0)

# the vector and its spread at the model's block
if not os.path.exists(vectors.FILE + ".npz"):
    u, halves = vectors.decision_vectors(S, [B])
    ref = vectors.reference(S, u)
    length = S.reply_lengths(REQUEST, "none", [B], ALL)
    vectors.save(u, dict(sigma={B: ref[B][1]}, mean={B: ref[B][0]}, length=length,
                         tokens=ref[B][2], halves=halves))
u, sigma = vectors.load()
run.log("block", B, "| sigma", round(sigma[B], 4))

# the dose runs and the change of mind, on the held-out webpages
for version, c in LISTS[model.SETTING]["dose"]:
    S.run(f"{REQUEST}.{version}.u{B}{c:+g}", REQUEST, version, run.Shift(B, c * sigma[B] * u[B]))
for version, c, n in LISTS[model.SETTING]["after"]:
    S.run(f"{REQUEST}.{version}.u{B}{c:+g}.after{n}", REQUEST, version,
          run.Shift(B, c * sigma[B] * u[B]), after=n)
