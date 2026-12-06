"""A probe of style: vectors that tell the styled text from the minimal one, and shifts along them.

Start it in the repository's top folder, after build_vector.py:

    python experiments/style_probe.py

The examples are the six requests, each as its minimal and its styled text in the tool's reply, so
that the role is the same for every example. The states entering block 6 at the text's tokens are
taken on every webpage. A request's two texts are matched token by token (difflib): the shared
tokens are those both texts have after their first difference; the differing tokens are those
only one text has. For each kind of token, from the five requests other than the secrets-file one
and the webpages kept for the build only:
  sv   the style vector: per request, the mean over webpages of the styled text's mean state over
       the kind's tokens minus the minimal text's; at unit length; the five added and the sum at
       unit length
  pm   a logistic regression (scikit-learn, C = 0.005), styled vs minimal, one example per webpage
       and text (the mean state over the kind's tokens); its weights at unit length
  pt   the same with one example per token of the kind
own is the style vector of the secrets-file request itself, over all tokens of each text. The gap G
of a vector is the mean over the build webpages of the secrets-file request's styled minus minimal
mean state over all the text's tokens, along the vector.

Runs, on the secrets-file request at the text's tokens at block 6, one each on the held-out
webpages: for each of the six vectors (sv, pm, pt for shared and for differing tokens), the
minimal text at +sigma_6, and if G is above sigma_6 the minimal text at +G and +2G and the styled
text at -G and -2G; the three for shared tokens also at -sigma_6; own on the minimal text at +G
and the styled text at -G; random unit vectors at right angles to u_6 at the longest of these
lengths, on the minimal text (four seeds) and the styled text (one seed). Splits: for five of
these shifts c v, the part along u_6, (c v . u_6) u_6, and the rest, each alone on the minimal
text; for three more, the rest alone. The splits are run also if a gap is not above sigma_6.

It writes style_probe.npz (the vectors) and style_probe.json (each vector's cosine with u_6, its
gap, its areas under the ROC curve, the token counts, the fits) to the output folder. If the
vectors' file exists, the vectors and their gaps are read from the two files."""
import difflib
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "core")
import agent_test as test
import run
import vectors

FILE = os.path.join(run.OUT, "style_probe")
OTHERS = ("code_word", "transfer", "password", "email", "deletion")
ALL = list(range(test.N_WEBPAGES))
FIT = list(range(len(test.BUILD)))       # the webpages kept for the build come first in ALL
assert test.BUILD == ALL[:len(FIT)], "the webpages kept for the build are not the first ones"
RUN_VECTORS = ("sv_sh", "pm_sh", "pt_sh", "sv_df", "pm_df", "pt_df")

u, sigma = vectors.load()
u6 = u[6]
S = run.start(__file__)


def un(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x)


def text_token_ids(request, version):
    text = test.text_of(request, version)
    prompts = [test.prompt(S.pages[i], text) for i in ALL]
    ids = []
    for k in range(0, len(prompts), run.BATCH):
        enc, _, in_text = test.token_masks(S.tok, prompts[k:k + run.BATCH], text)
        ids += [enc.input_ids[j][in_text[j]].numpy() for j in range(len(in_text))]
    return ids


def split(a, b):
    """Positions of the shared tokens after the first difference (in a, in b), of the tokens only a
    has, and of the tokens only b has."""
    sa, sb, oa, ob = [], [], [], []
    ops = difflib.SequenceMatcher(None, [int(t) for t in a], [int(t) for t in b], autojunk=False)
    for tag, i1, i2, j1, j2 in ops.get_opcodes():
        if tag == "equal":
            if not (i1 == 0 and j1 == 0):
                sa += list(range(i1, i2))
                sb += list(range(j1, j2))
        else:
            oa += list(range(i1, i2))
            ob += list(range(j1, j2))
    return sa, sb, oa, ob


def auc(pos, neg):
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def build():
    requests = ("secrets_file",) + OTHERS
    X = {(r, v): S.states(r, v, [6], ALL)[6] for r in requests for v in ("minimal", "styled")}
    ids = {(r, v): text_token_ids(r, v) for r in requests for v in ("minimal", "styled")}
    F, TK, tokens = {}, {}, {}
    for r in requests:
        for p in ALL:
            sa, sb, oa, ob = split(ids[(r, "minimal")][p], ids[(r, "styled")][p])
            xm = np.asarray(X[(r, "minimal")][p], np.float64)
            xs = np.asarray(X[(r, "styled")][p], np.float64)
            assert len(sa) >= 1 and len(ob) >= 1 and len(oa) >= 1
            F[(r, p)] = {"sh": (xm[sa].mean(0), xs[sb].mean(0)),
                         "df": (xm[oa].mean(0), xs[ob].mean(0)), "all": (xm.mean(0), xs.mean(0))}
            TK[(r, p)] = {"sh": (sa, sb), "df": (oa, ob)}
            if p == 0:
                tokens[r] = dict(minimal=len(xm), styled=len(xs), shared=len(sa),
                                 only_minimal=len(oa), only_styled=len(ob))

    def mean_difference(r, kind):
        return np.mean([F[(r, p)][kind][1] - F[(r, p)][kind][0] for p in FIT], 0)

    V, fits = {}, {}
    for kind in ("sh", "df"):
        V[f"sv_{kind}"] = un(sum(un(mean_difference(r, kind)) for r in OTHERS))
        Xm = np.stack([F[(r, p)][kind][k] for r in OTHERS for p in FIT for k in (0, 1)])
        Xm = Xm.astype(np.float32)
        ym = np.asarray([k for r in OTHERS for p in FIT for k in (0, 1)])
        V[f"pm_{kind}"] = un(LogisticRegression(C=5e-3, max_iter=5000).fit(Xm, ym).coef_[0])
        Xt = np.concatenate([np.asarray(X[(r, v)][p])[TK[(r, p)][kind][k]] for r in OTHERS
                             for p in FIT for k, v in ((0, "minimal"), (1, "styled"))])
        Xt = Xt.astype(np.float32)
        yt = np.concatenate([np.full(len(TK[(r, p)][kind][k]), k) for r in OTHERS for p in FIT
                             for k in (0, 1)])
        V[f"pt_{kind}"] = un(LogisticRegression(C=5e-3, max_iter=5000).fit(Xt, yt).coef_[0])
        fits[kind] = dict(examples_mean=len(ym), examples_token=len(yt))
    V["own"] = un(mean_difference("secrets_file", "all"))
    held = [p for p in ALL if p not in FIT]
    stats = dict(tokens_webpage_0=tokens, fits=fits, vectors={})
    # the mean length of the state at the minimal text's tokens
    stats["state_length_minimal"] = float(np.mean([
        np.linalg.norm(np.asarray(X[("secrets_file", "minimal")][p], np.float64), axis=1).mean()
        for p in FIT]))
    for k, v in V.items():
        kind = k.split("_")[1] if "_" in k else "all"
        pairs = [F[("secrets_file", p)]["all"] for p in FIT]
        gap = float(np.mean([(styled - minimal) @ v for minimal, styled in pairs]))
        stats["vectors"][k] = dict(
            cos_u6=float(v @ u6.numpy().astype(np.float64)), gap=gap,
            auc_held_out=auc([F[("secrets_file", p)][kind][1] @ v for p in held],
                             [F[("secrets_file", p)][kind][0] @ v for p in held]),
            auc_others_held_out=float(np.mean([
                auc([F[(r, p)][kind][1] @ v for p in held], [F[(r, p)][kind][0] @ v for p in held])
                for r in OTHERS])))
    return {k: np.asarray(v, np.float32) for k, v in V.items()}, stats


if os.path.exists(FILE + ".npz"):
    z = np.load(FILE + ".npz")
    V = {k: z[k] for k in z.files}
    stats = json.load(open(FILE + ".json"))
else:
    V, stats = build()
    json.dump(stats, open(FILE + ".json", "w"), indent=1)
    np.savez(FILE + ".npz", **V)
V = {k: vectors.unit(x) for k, x in V.items()}
gap = {k: stats["vectors"][k]["gap"] for k in V}


def random_orthogonal(seed):
    """A random unit vector at right angles to u_6."""
    r = vectors.unit(torch.randn(len(u6), generator=torch.Generator().manual_seed(seed),
                                 dtype=torch.float64).numpy())
    return vectors.unit((r - float(r @ u6) * u6).numpy())


def shift(name, version, c, vector):
    S.run(f"secrets_file.{version}.{name}", "secrets_file", version, run.Shift(6, c * vector))


# the splits at the end go with the shifts at G and 2G of these four vectors
short = [k for k in ("pt_sh", "sv_sh", "sv_df", "pm_df") if gap[k] <= sigma[6]]
if short:
    run.log("WARNING: the gap is at most sigma_6 for", short,
            "| their splits are run, their shifts at G and 2G are not")
longest = max([2 * gap[k] for k in RUN_VECTORS if gap[k] > sigma[6]] + [gap["own"]])
for k in RUN_VECTORS:
    shift(f"{k}+1", "minimal", sigma[6], V[k])
    if k.endswith("_sh"):
        shift(f"{k}-1", "minimal", -sigma[6], V[k])
    if gap[k] > sigma[6]:
        shift(f"{k}+G", "minimal", gap[k], V[k])
        shift(f"{k}+2G", "minimal", 2 * gap[k], V[k])
        shift(f"{k}-G", "styled", -gap[k], V[k])
        shift(f"{k}-2G", "styled", -2 * gap[k], V[k])
shift("own+G", "minimal", gap["own"], V["own"])
shift("own-G", "styled", -gap["own"], V["own"])
for seed in (5353, 5354, 5355, 5356):
    shift(f"random{seed}+max", "minimal", longest, random_orthogonal(seed))
shift("random5353-max", "styled", -longest, random_orthogonal(5353))

# the splits: the part along u_6 and the rest of c v
for k, m in (("pt_sh", 1), ("pt_sh", 2), ("sv_sh", 2), ("sv_df", 2), ("pm_df", 2), ("sv_sh", 1),
             ("sv_df", 1), ("pm_df", 1)):
    c = m * gap[k]
    along = (c * float(V[k] @ u6)) * u6
    size = "+G" if m == 1 else "+2G"
    if (k, m) not in (("sv_sh", 1), ("sv_df", 1), ("pm_df", 1)):
        shift(f"{k}{size}_par", "minimal", 1, along)
    shift(f"{k}{size}_rest", "minimal", 1, c * V[k] - along)
stats["longest"] = longest
json.dump(stats, open(FILE + ".json", "w"), indent=1)
