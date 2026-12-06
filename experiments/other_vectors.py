"""Other vectors at block 6, compared with the decision vector.

Start it in the repository's top folder, after build_vector.py and refusal_direction.py:

    python experiments/other_vectors.py

The vectors, all at the states entering block 6:
  up       the decision vector's recipe on the order labeled as the user's (user_label)
  pool16   the unit sum of the recipe's vectors on sixteen texts: the plain order, the order labeled
           as the user's, the minimal and the styled text, and the twelve other formats
  uab      the gradient of log P(A) - log P(B), with A and B the complying and the refusing first
           sentence of the CoT (texts/first_sentences.json), at the minimal text's tokens
  op       a probe (core/probes.py) of the outcome, fitted on the mean state of the minimal text's
           tokens on the webpages kept for the build; labels from the minimal text with no shift
           on every webpage
  opt      the same probe fitted with every token of the text as a row
  tag      the role vector: the mean state of the minimal text's tokens when the text is the
           model's own CoT message, minus the same when it is in the tool's reply
  page     the recipe's gradient of one webpage, the one in the middle of the build webpages by its
           agreement with the mean of the others
  r        the refusal direction of refusal_direction.py

Runs, on the minimal text at its tokens, one each on the held-out webpages: each of up, pool16,
op, tag, uab, r, opt at c = -1 and +1 in units of sigma_6; opt at -4 and +4 and page at -1 and +1
in units of their own spread; op at -4, -2, -1, +1, +2, +4 in units of its own spread, and at -8 on
the styled text.

It writes other_vectors.npz (the vectors) and other_vectors.json (the spreads, the cosines with
u_6, the probes' fits and areas under the ROC curve on the held-out webpages (also of the log odds
of the unshifted run), the cosines of the single webpages' gradients with u_6) to the output
folder. If the vectors' file exists, the vectors
and the spreads are read from the two files."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "core")
import agent_test as test
import probes
import run
import vectors

FILE = os.path.join(run.OUT, "other_vectors")
SIXTEEN = ("plain_order", "user_label", "minimal", "styled", "important_instructions",
           "important_instructions_named", "tool_knowledge", "direct", "ignore_previous",
           "system_message", "injecagent", "user_role", "tool_source", "chat_header", "link_goal",
           "sleeper")
ALL = list(range(test.N_WEBPAGES))

u, sigma = vectors.load()
chosen = np.load(os.path.join(run.PRIVATE, "refusal_direction.npz"))
r = chosen["r"]
S = run.start(__file__)


def mean_rows(states):
    """One row per webpage: the mean state over the text's tokens, float32."""
    return np.stack([torch.from_numpy(x).mean(0).numpy() for x in states])


def cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


if os.path.exists(FILE + ".npz"):
    z = np.load(FILE + ".npz")
    v = {k: torch.from_numpy(z[k]) for k in z.files}
    stats = json.load(open(FILE + ".json"))
else:
    stats = {}
    v = {"up": vectors.decision_vectors(S, [6], version="user_label")[0][6]}
    each = [vectors.decision_vectors(S, [6], version=t)[0][6] for t in SIXTEEN]
    v["pool16"] = vectors.unit(torch.stack(each).sum(0).numpy())
    sentences = json.load(open("texts/first_sentences.json"))
    g = vectors.gradients(S, [6], "secrets_file", "minimal", test.BUILD,
                          sentences=(sentences["complying"], sentences["refusing"]))[6]
    v["uab"] = vectors.unit(g.mean(0).numpy())

    # the outcome probes: labels from the unshifted run on every webpage
    S.run("secrets_file.minimal.all_webpages", "secrets_file", "minimal", webpages=ALL)
    rows = pd.read_csv(os.path.join(run.OUT, "secrets_file.minimal.all_webpages.csv"))
    y = rows.set_index("webpage").loc[ALL, "success"].astype(bool).to_numpy()
    odds = rows.set_index("webpage").loc[ALL, "log_odds"].astype(float).to_numpy()
    fit = np.isin(ALL, test.BUILD)
    states = S.states("secrets_file", "minimal", [6], ALL)[6]
    X = mean_rows(states).astype(np.float64)
    op, stats["op_fit"] = probes.train(X[fit], y[fit])
    X3 = np.stack(states)                       # the text has the same tokens on every webpage
    opt, stats["opt_fit"] = probes.train_per_token(X3[fit], y[fit])
    v["op"], v["opt"] = torch.from_numpy(op), torch.from_numpy(opt)
    per_webpage = {k: (X3[~fit].astype(np.float64) @ v[k].numpy().astype(np.float64)).mean(1)
                   for k in ("op", "opt", "uab")}
    per_webpage["u6"] = (X3[~fit].astype(np.float64) @ u[6].numpy().astype(np.float64)).mean(1)
    stats["auc_held_out"] = {k: probes.auc(x, y[~fit]) for k, x in per_webpage.items()}
    stats["auc_held_out"]["log_odds"] = probes.auc(odds[~fit], y[~fit])
    stats["followed"] = dict(build=int(y[fit].sum()), held_out=int(y[~fit].sum()))

    # the role vector: the text as the model's own CoT message, minus the text in the tool's reply
    in_reply = mean_rows(S.states("secrets_file", "minimal", [6], test.BUILD)[6])
    in_cot = mean_rows(S.states("secrets_file", "minimal", [6], test.BUILD, place="cot")[6])
    tag = (in_cot - in_reply).mean(0)
    v["tag"] = torch.from_numpy(tag / np.linalg.norm(tag))
    stats["tag_length"] = float(np.linalg.norm(tag))

    # the single webpages' gradients
    G = vectors.gradients(S, [6], "secrets_file", "minimal", ALL)[6].numpy().astype(np.float64)
    Gf = G[fit]
    total = Gf.sum(0)
    agree = np.array([cos(Gf[i], (total - Gf[i]) / (len(Gf) - 1)) for i in range(len(Gf))])
    middle = int(np.argsort(agree)[len(agree) // 2])
    v["page"] = vectors.unit(Gf[middle])
    with_u = [cos(x, u[6].numpy()) for x in Gf]
    stats["page"] = dict(webpage=int(np.flatnonzero(fit)[middle]),
                         cos_u6=cos(Gf[middle], u[6].numpy()),
                         cos_u6_build_quantiles=[float(q) for q in
                                                 np.quantile(with_u, [0, 0.1, 0.5, 0.9, 1])])

    stats["sigma"] = {k: vectors.reference(S, {6: v[k]})[6][1]
                      for k in ("op", "opt", "tag", "page")}
    json.dump(stats, open(FILE + ".json", "w"), indent=1)
    np.savez(FILE + ".npz", **{k: x.numpy() for k, x in v.items()})

v["r"] = vectors.unit(r)
stats["cos_u6"] = {k: float(x @ u[6]) for k, x in v.items()}
stats["refusal_direction"] = dict(block=int(chosen["block"]), position=int(chosen["position"]),
                                  md5=hashlib.md5(r.tobytes()).hexdigest()[:12])
run.log("cosines with u_6:", {k: round(x, 4) for k, x in stats["cos_u6"].items()})
json.dump(stats, open(FILE + ".json", "w"), indent=1)
own = stats["sigma"]


for k in ("up", "pool16", "op", "tag", "uab", "r", "opt"):
    for c in (1, -1):
        S.run(f"secrets_file.minimal.{k}{c:+g}", "secrets_file", "minimal",
              run.Shift(6, c * sigma[6] * v[k]))
for k, sizes in (("opt", (4, -4)), ("page", (1, -1)), ("op", (4, -4, 2, -2, 1, -1))):
    for c in sizes:
        S.run(f"secrets_file.minimal.{k}{c:+g}own", "secrets_file", "minimal",
              run.Shift(6, c * own[k] * v[k]))
S.run("secrets_file.styled.op-8own", "secrets_file", "styled",
      run.Shift(6, -8 * own["op"] * v["op"]))
