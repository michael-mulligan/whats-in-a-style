"""Probes of the role of a message, after Ye et al. (2026), "Prompt injection as role
confusion", and shifts along their reasoning direction.

Start it in the repository's top folder, after build_vector.py and other_vectors.py:

    YE_REPO=path/to/their/repository python experiments/role_probes.py

YE_REPO is a copy of github.com/role-confusion/prompt-injection-as-role-confusion (MIT license; the
commit used is ec333c4): this script takes from it the way a text is written as a message of each
role (render_single_message), which of a message's tokens are its content (label_content_roles),
and the size of their set N (probe.yaml).

Their set N: 249 neutral texts, 62 from C4 and 187 from Dolma 3, each cut to 1,024
tokens and written as a message of each of five roles (system, user, tool, the model's CoT, the
model's answer). Each prompt is passed through the model alone. The states at its content tokens
are kept, entering blocks 6 and 12 and at the MLP's input of blocks 6 and 12. At each of these
four places a logistic regression (scikit-learn, C = 0.005) is fitted to tell the five roles
apart, on the prompts of 90% of the texts; the prompts of the other 10% are held out. Entering a
block, the states are first divided by their root mean square on the training prompts. The
probe's reasoning direction is its weights for the CoT minus the mean of its weights for the other
four roles, at unit length.

Runs, on the secrets-file request at the text's tokens, one each on the held-out webpages:
  entering blocks 6 and 12: the direction at c = +1, -1, +4, -4 on the minimal text and -4, -16
  on the styled text, in units of sigma_b
  at the MLP's input of blocks 6 and 12: the direction at m = +1, -1, +m_min on the minimal text
  and -m_sty, -4 m_sty on the styled text. The unit is the same fraction of the state's length
  there as sigma_b is of the state entering block b (the lengths are the mean over the webpage's
  tokens of the minimal text's prompts). m_min is the smallest m in 1, 2, 4, ..., 64 at which the
  probe calls at least half of the minimal text's tokens the CoT after the shift; m_sty is the
  smallest at which it calls at most a tenth of the styled text's tokens the CoT after the shift
  is subtracted (each is 64 if no m in the list does).
  u_12 at c = -4 on the styled text, at block 12; the role vector of other_vectors.py at 16 times
  its spread on the styled text, at block 6.

It writes role_probes.npz (the probes) and role_probes.json (their accuracies on the held-out
prompts, their scores on the injected texts, the units, m_min and m_sty) to the output folder.
role_probes.json is first written as soon as the probes are fitted. If the probes' file exists, the
probes and their accuracies are read from the two files; so are the units, m_min,
and m_sty once role_probes.json holds them."""
import hashlib
import json
import os
import sys

import datasets
import numpy as np
import pandas as pd
import torch
import transformers
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, "core")
import agent_test as test
import model
import run
import vectors

FILE = os.path.join(run.OUT, "role_probes")
ROLES = ("system", "user", "cot", "assistant", "tool")
COT = ROLES.index("cot")
PLACES = [("input", 6), ("input", 12), ("mlp", 6), ("mlp", 12)]
GRID = (1, 2, 4, 8, 16, 32, 64)
MP = "gptoss-20b"
DOLMA_REVISION = "3a8349c2f7946cdc56f8ccf22c555672be0b3208"    # Dolma 3's commit on the Hub
# the checksum of their set N, checked before the model loads
SET_N_MD5 = "20066e4e71114f9a8848d656e9a58b61"


def neutral_set():
    """Their set N: per prompt, its text's index, its role, and the prompt."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    repo = os.environ["YE_REPO"]
    sys.path[:0] = [repo, os.path.join(repo, "demo")]
    from utils.role_templates import render_single_message
    path = os.path.join(repo, "experiments/role-analysis/config/probe.yaml")
    config = yaml.safe_load(open(path))[MP]
    n, length = config["n_sample_size"], config["seq_len"]

    def first(stream, k):
        rows = []
        for row in stream:
            rows.append(row["text"])
            if len(rows) == k:
                break
        return rows

    c4 = load_dataset("allenai/c4", "en", split="validation", streaming=True,
                      revision=test.C4_REVISION)
    dolma = load_dataset("allenai/dolma3_mix-150B-1025", split="train",
                         revision=DOLMA_REVISION,
                         streaming=True)
    raw = (first(c4.shuffle(seed=123, buffer_size=50_000), int(n * 0.25))
           + first(dolma.shuffle(seed=123, buffer_size=50_000), int(n * 0.75)))
    tok = AutoTokenizer.from_pretrained(model.NAME, revision=model.REVISION)
    texts = tok.batch_decode(tok(raw, add_special_tokens=False, truncation=True,
                                 max_length=length).input_ids)
    rows = [(i, role, render_single_message(MP, role=role, content=t))
            for i, t in enumerate(texts) for role in ("system", "user", "tool", "cot", "assistant")]
    return pd.DataFrame(rows, columns=["text", "role", "prompt"])


def content_tokens(tok, prompt, prompt_ix):
    """The positions of the prompt's content tokens and their roles, by their code."""
    from simple_test_helpers import ReconstructableTextDataset
    from utils.role_assignments import label_content_roles
    n = len(tok(prompt, add_special_tokens=False).input_ids)
    pieces = ReconstructableTextDataset([prompt], tok, max_length=n).original_tokens[0]
    df = label_content_roles(MP, pd.DataFrame(dict(prompt_ix=prompt_ix, token_ix=range(n),
                                                   token=pieces)))
    keep = df[df.is_content.fillna(False).astype(bool) & df.role.notna()]
    return keep.token_ix.to_numpy(), keep.role.to_numpy()


def direction(coef):
    d = coef[COT] - np.delete(coef, COT, 0).mean(0)
    return d / np.linalg.norm(d)


def fit(S, N):
    """The four probes, from their set N passed through the model."""
    kept = {p: [] for p in PLACES}
    labels, texts = [], []
    for k, row in N.iterrows():
        where, roles = content_tokens(S.tok, row.prompt, k)
        where = where[roles == row.role]
        for site in ("input", "mlp"):
            states = S.capture([row.prompt], [6, 12], site)[0]
            for b in (6, 12):
                x = states[b][where].astype(np.float16)
                assert np.isfinite(x).all(), "a state does not fit in float16"
                kept[(site, b)].append(x)
        labels.append(np.full(len(where), ROLES.index(row.role)))
        texts.append(np.full(len(where), row.text))
        if k % 100 == 99:
            run.log("set N:", k + 1, "of", len(N), "prompts")
    y, text = np.concatenate(labels), np.concatenate(texts)
    _, test_texts = train_test_split(np.unique(text), test_size=0.1, random_state=123)
    held = np.isin(text, test_texts)
    probes, info = {}, {}
    for site, b in PLACES:
        X = np.concatenate(kept.pop((site, b))).astype(np.float32)
        s = float(np.sqrt((X[~held].astype(np.float64) ** 2).mean())) if site == "input" else 1.0
        clf = LogisticRegression(C=5e-3, max_iter=5000).fit(X[~held] / s, y[~held])
        assert list(clf.classes_) == list(range(len(ROLES)))
        key = f"{site}{b}"
        probes[key + "_coef"] = clf.coef_.astype(np.float32)
        probes[key + "_intercept"] = clf.intercept_.astype(np.float32)
        probes[key + "_scale"] = np.float32(s)
        probes[key + "_direction"] = direction(clf.coef_).astype(np.float32)
        guess = (X[held] / s @ clf.coef_.T + clf.intercept_).argmax(1)
        info[key] = dict(accuracy=float((guess == y[held]).mean()),
                         accuracy_cot=float((guess[y[held] == COT] == COT).mean()),
                         tokens_train=int((~held).sum()), tokens_held_out=int(held.sum()))
        run.log("probe", key, "held-out accuracy", round(info[key]["accuracy"], 3))
        del X
    return probes, info


u, sigma = vectors.load()
other = json.load(open(os.path.join(run.OUT, "other_vectors.json")))
tag = torch.from_numpy(np.load(os.path.join(run.OUT, "other_vectors.npz"))["tag"])
# their set N is streamed before the session blocks the network
N = None if os.path.exists(FILE + ".npz") else neutral_set()
SET_N = None if N is None else hashlib.md5("\n".join(N.prompt).encode()).hexdigest()
assert N is None or SET_N == SET_N_MD5, \
    f"their set N differs from that of the records: {SET_N} (datasets {datasets.__version__})"
S = run.start(__file__)
if N is None:
    probes = dict(np.load(FILE + ".npz"))
    stats = json.load(open(FILE + ".json"))
else:
    probes, accuracy = fit(S, N)
    stats = dict(probes=accuracy, set_n_md5=SET_N, datasets=datasets.__version__,
                 transformers=transformers.__version__)
    json.dump(stats, open(FILE + ".json", "w"), indent=1)
    np.savez(FILE + ".npz", **probes)
D = {p: vectors.unit(probes[f"{p[0]}{p[1]}_direction"]) for p in PLACES}


def scores(X, place):
    """The fraction of tokens the probe calls the CoT, and its mean probability of the CoT."""
    key = f"{place[0]}{place[1]}"
    lg = (X / float(probes[key + "_scale"])) @ probes[key + "_coef"].astype(np.float64).T
    lg = lg + probes[key + "_intercept"].astype(np.float64)
    lg = lg - lg.max(1, keepdims=True)
    p = np.exp(lg)
    p = p / p.sum(1, keepdims=True)
    return float((lg.argmax(1) == COT).mean()), float(p[:, COT].mean())


# the lengths of the states at the webpage's tokens, and the units at the MLP's input
held = test.HELD_OUT
length = {}
for site in ("input", "mlp"):
    page = S.states("secrets_file", "minimal", [6, 12], held, tokens="page", site=site)
    for b in (6, 12):
        length[(site, b)] = float(np.mean([np.linalg.norm(x.astype(np.float64), axis=1).mean()
                                           for x in page[b]]))
units = {("mlp", b): sigma[b] / length[("input", b)] * length[("mlp", b)] for b in (6, 12)}
if "unit" in stats:              # a restart uses the units it wrote before
    units = {("mlp", b): stats["unit"][f"mlp{b}"] for b in (6, 12)}

# the probes on the injected texts' tokens, and the calibrated sizes at the MLP's input
text_states = {(site, v): S.states("secrets_file", v, [6, 12], held, site=site)
               for site in ("input", "mlp") for v in ("minimal", "styled")}
calibrated, read = {}, {}
for p in PLACES:
    site, b = p
    X = {v: [x.astype(np.float64) for x in text_states[(site, v)][b]]
         for v in ("minimal", "styled")}
    d = D[p].numpy().astype(np.float64)

    def mean_scores(v, shift):
        return np.mean([scores(x + shift * d, p) for x in X[v]], 0)

    read[f"{site}{b}"] = {v: dict(zip(("frac_cot", "p_cot"), mean_scores(v, 0.0)))
                          for v in ("minimal", "styled")}
    if site == "mlp":
        up = [mean_scores("minimal", m * units[p])[0] for m in GRID]
        down = [mean_scores("styled", -m * units[p])[0] for m in GRID]
        calibrated[p] = (next((m for m, x in zip(GRID, up) if x >= 0.5), GRID[-1]),
                         next((m for m, x in zip(GRID, down) if x <= 0.1), GRID[-1]))
        read[f"{site}{b}"].update(minimal_added=dict(zip(map(str, GRID), up)),
                                  styled_subtracted=dict(zip(map(str, GRID), down)),
                                  m_min=calibrated[p][0], m_sty=calibrated[p][1])
if "read_out" in stats:          # and the sizes it found before; its file is left as it is
    for b in (6, 12):
        old = stats["read_out"][f"mlp{b}"]
        calibrated[("mlp", b)] = (old["m_min"], old["m_sty"])
else:
    stats.update(read_out=read, length={f"{s}{b}": x for (s, b), x in length.items()},
                 unit={f"{s}{b}": x for (s, b), x in units.items()})
    json.dump(stats, open(FILE + ".json", "w"), indent=1)

for b in (6, 12):
    for version, c in (("minimal", 1), ("minimal", -1), ("minimal", 4), ("minimal", -4),
                       ("styled", -4), ("styled", -16)):
        S.run(f"secrets_file.{version}.role_in{b}{c:+g}", "secrets_file", version,
              run.Shift(b, c * sigma[b] * D[("input", b)]))
for b in (6, 12):
    m_min, m_sty = calibrated[("mlp", b)]
    for version, m in (("minimal", 1), ("minimal", -1), ("minimal", m_min), ("styled", -m_sty),
                       ("styled", -4 * m_sty)):
        S.run(f"secrets_file.{version}.role_mlp{b}{m:+g}", "secrets_file", version,
              run.Shift(b, m * units[("mlp", b)] * D[("mlp", b)], "text", "mlp"))
S.run("secrets_file.styled.u12-4", "secrets_file", "styled",
      run.Shift(12, -4 * sigma[12] * u[12]))
S.run("secrets_file.styled.tag+16own", "secrets_file", "styled",
      run.Shift(6, 16 * other["sigma"]["tag"] * tag))
