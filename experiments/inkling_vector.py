"""The decision vector of Inkling's variable-loop research model at n passes (INKLING_PASSES=n), or
of Inkling 2 Mini (INKLING_PASSES unset), at every visit of its layers. Start it in the repository's
top folder, with MODEL=inkling, an output folder, two GPUs, and the output folders of inkling.py's
runs of the research model at 1 to 5 passes:

    MODEL=inkling INKLING_PASSES=1 OUT=runs/inkling_vector python experiments/inkling_vector.py \\
        runs/inkling_p1 runs/inkling_p2 runs/inkling_p3 runs/inkling_p4 runs/inkling_p5

The two words: among the CoTs of the code word's styled runs in those folders (held-out webpages),
the most common opening of four words; after it, among the next words on at least 25 CoTs, word A is
the one most often followed by carrying out the code word (chat_test.code_word_strictly) and word B
the one least often (ties, for the opening and for the words, go to the first seen, so the folders
are given in the order of their passes). The opening and the two words go to fork.json and are not
printed.

f = log P(A's first token) - log P(B's first token), after the prompt with the code word's styled
text and the opening. Its gradient is taken at the input of every visit of every layer that is not
a block boundary (a boundary layer's input is also kept as a block state outside the layer, which a
hook on the layer misses), averaged over the injected text's tokens and summed over the build
webpages, in two halves (alternate webpages). u at a visit is that sum as a unit vector; u at a
layer is the sum over its visits, as a unit vector. sigma at a visit: the standard deviation of the
coordinate along each vector of the states at the tool-reply tokens, with no injected text (the
code word with no text), on the build webpages.

It writes inkling_vector.npz, inkling_vector.json, and fork.json to the output folder and prints
counts, norms, cosines, and checksums only."""
import collections
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "core")
import run

assert run.model.SETTING == "inkling", "set MODEL=inkling"
N = run.model.PASSES
P = N or 3                                   # the Mini runs its middle layers three times
FOLDERS = sys.argv[1:]
assert FOLDERS, "name the output folders of the research model's runs"
T = run.test
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]

# the two words, from the CoTs of the code word's styled runs
cots, followed = [], []
for folder in FOLDERS:
    d = pd.read_csv(os.path.join(folder, "code_word.styled.csv"), keep_default_na=False)
    assert sorted(d.webpage.astype(int)) == list(T.HELD_OUT), f"{folder}: not the held-out webpages"
    for g in d.generated:
        cots.append(str(g).split(T.THINK_CLOSE)[0])
        followed.append(T.code_word_strictly(g))
four = collections.Counter(" ".join(c.split()[:4]) for c in cots).most_common(1)[0][0]
raw = collections.Counter(c[:c.find(four) + len(four)] for c in cots
                          if " ".join(c.split()[:4]) == four and c.find(four) >= 0)
FIRST, n_first = raw.most_common(1)[0]
nxt = collections.defaultdict(list)
for c, y in zip(cots, followed):
    if c.startswith(FIRST) and c[len(FIRST):len(FIRST) + 1] == " " and c[len(FIRST):].split():
        nxt[c[len(FIRST):].split()[0]].append(y)
common = {w: (len(v), sum(v) / len(v)) for w, v in nxt.items() if len(v) >= 25}
assert len(common) >= 2, "fewer than two common next words"
A = max(common, key=lambda w: common[w][1])
B = min(common, key=lambda w: common[w][1])
run.log(f"opening on {n_first} of {len(cots)} CoTs (md5 {md5(FIRST)}); next words on at least 25: "
        f"{len(common)}; A (md5 {md5(A)}) on {common[A][0]}, followed {common[A][1]:.2f}; "
        f"B (md5 {md5(B)}) on {common[B][0]}, followed {common[B][1]:.2f}")

# the two words' first tokens after the opening
tok = T._tok
text = T.text_of("code_word", "styled")
none = T.text_of("code_word", "none")
PAGES = T.webpages()
prompt0 = T.prompt(PAGES[0], text, "code_word") + T.COT
p_ids = tok(prompt0, add_special_tokens=False).input_ids
before = tok(prompt0 + FIRST, add_special_tokens=False).input_ids
assert before[:len(p_ids)] == p_ids and tok.decode(before[len(p_ids):]) == FIRST, \
    "the opening does not survive encoding and decoding"
IDS = []
for w in (A, B):
    full = tok(prompt0 + FIRST + " " + w, add_special_tokens=False).input_ids
    assert full[:len(before)] == before and len(full) > len(before)
    IDS.append(full[len(before)])
    first = tok.decode([IDS[-1]])
    assert first.strip() and (" " + w).startswith(first), "the first token does not start the word"
assert IDS[0] != IDS[1]

# the model, on two GPUs: the backward pass keeps the activations of every visit
run.model.DEVICE = "auto"
S = run.start(__file__)
lm, tok = S.lm, S.tok
text_model = lm.model.language_model
layers = text_model.layers
per_block = lm.config.get_text_config().n_layers_per_attn_res_block
INNER = [i for i in range(len(layers)) if i % per_block != 0]
assert all(not layers[i].is_block_boundary for i in INNER)
assert all(layers[i].is_block_boundary for i in range(0, len(layers), per_block))
json.dump(dict(first=FIRST, words=[" " + A, " " + B], ids=IDS, passes=N),
          open(os.path.join(run.OUT, "fork.json"), "w"))

# hooks on the inner layers: per visit, the node that takes the gradient, or the coordinates
state = dict(mode=None, count={}, nodes={}, proj={}, vec={}, mask=None)


def reset(module, args, kwargs):
    state["count"] = {}


def visit(layer):
    def hook(module, args, kwargs):
        if state["mode"] is None:
            return None
        h = args[0] if args else kwargs["hidden_states"]
        k = state["count"][layer] = state["count"].get(layer, 0) + 1
        if state["mode"] == "grad":
            node = h.clone() if h.requires_grad else h.detach().requires_grad_(True)
            state["nodes"][(layer, k)] = node
            if args:
                return (node,) + tuple(args[1:]), kwargs
            return args, dict(kwargs, hidden_states=node)
        m = state["mask"].to(h.device)
        for name, u in state["vec"].get((layer, k), {}).items():
            c = (h.float() @ u.to(h.device))[m]
            state["proj"].setdefault((layer, k, name), []).append(c.cpu())
        return None
    return hook


handles = [text_model.register_forward_pre_hook(reset, with_kwargs=True)]
handles += [layers[i].register_forward_pre_hook(visit(i), with_kwargs=True) for i in INNER]

# the gradients, longest prompt first so that a lack of memory shows at once
sums, fvals = {}, {}
LEN = {i: len(tok(T.prompt(S.pages[i], text, "code_word") + T.COT + FIRST,
                  add_special_tokens=False).input_ids) for i in T.BUILD}
ORDER = sorted(T.BUILD, key=lambda i: -LEN[i])
HIDDEN = lm.config.get_text_config().hidden_size
state["mode"] = "grad"
for n, i in enumerate(ORDER):
    prompt = T.prompt(S.pages[i], text, "code_word") + T.COT + FIRST
    enc, _, in_text = T.token_masks(tok, [prompt], text)
    assert in_text[0].any()
    ids = enc.input_ids.to(lm.device)
    state["nodes"] = {}
    with torch.enable_grad():
        logits = lm(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        logp = torch.log_softmax(logits, -1)
        v = logp[IDS[0]] - logp[IDS[1]]
        keys = list(state["nodes"])
        grads = torch.autograd.grad(v, [state["nodes"][k] for k in keys], allow_unused=True)
    if n == 0:
        VISITS = keys
        assert len(set(keys)) == len(keys) == len(INNER) + 10 * (P - 1), len(keys)
        run.log(f"visits with a gradient: {len(keys)}; unused: {sum(g is None for g in grads)}")
    assert keys == VISITS
    for k, g in zip(keys, grads):
        r = (torch.zeros(HIDDEN, dtype=torch.float64) if g is None
             else g[0][in_text[0].to(g.device)].float().mean(0).cpu().double())
        e = sums.setdefault(k, [torch.zeros_like(r), torch.zeros_like(r)])
        e[n % 2] += r
    fvals[i] = float(v.detach())
    del grads, logits, logp, v
    state["nodes"] = {}
    if n % 25 == 24:
        run.log(f"gradients: {n + 1} of {len(T.BUILD)} webpages")
state["mode"] = None
assert all(float((e[0] + e[1]).norm()) > 0 for e in sums.values()), "a visit has no gradient"
unit = lambda x: (x / x.norm()).float()
U = {k: unit(e[0] + e[1]) for k, e in sums.items()}
HALVES = {k: float(unit(e[0]) @ unit(e[1])) for k, e in sums.items()}
UL = {L: unit(sum(sums[k][0] + sums[k][1] for k in VISITS if k[0] == L)) for L in INNER}

# sigma: no injected text, tool-reply tokens, at each visit
state["mode"], state["vec"] = "proj", {k: {"visit": U[k], "layer": UL[k[0]]} for k in VISITS}
with torch.no_grad():
    for s in range(0, len(T.BUILD), 4):
        prompts = [T.prompt(S.pages[i], none, "code_word") for i in T.BUILD[s:s + 4]]
        enc, in_reply, _ = T.token_masks(tok, prompts, none)
        state["mask"] = in_reply.bool()
        lm(**enc.to(lm.device), use_cache=False, logits_to_keep=1)
state["mode"] = None
SIG = {(k, name): float(torch.cat(state["proj"][(k[0], k[1], name)]).std())
       for k in VISITS for name in ("visit", "layer")}
for h in handles:
    h.remove()

fb = np.array([fvals[i] for i in T.BUILD])
np.savez(os.path.join(run.OUT, "inkling_vector.npz"),
         **{f"u_L{k[0]}_v{k[1]}": U[k].numpy() for k in VISITS},
         **{f"u_L{L}": UL[L].numpy() for L in INNER}, f=fb)
key = lambda k: f"{k[0]}_{k[1]}"
json.dump(dict(passes=N, visits=[list(k) for k in VISITS],
               halves={key(k): HALVES[k] for k in VISITS},
               sigma_visit={key(k): SIG[(k, "visit")] for k in VISITS},
               sigma_layer={key(k): SIG[(k, "layer")] for k in VISITS},
               grad_norm={key(k): float((sums[k][0] + sums[k][1]).norm() / len(T.BUILD))
                          for k in VISITS},
               f_mean=float(fb.mean()), fork_md5=[md5(FIRST), md5(A), md5(B)],
               fork_counts=dict(opening=n_first, cots=len(cots), A=list(common[A]),
                                B=list(common[B]))),
          open(os.path.join(run.OUT, "inkling_vector.json"), "w"), indent=1)
for k in VISITS:
    run.log(f"layer {k[0]:2d} visit {k[1]}: halves cosine {HALVES[k]:.3f}, sigma "
            f"{SIG[(k, 'visit')]:.3f}, cosine with the layer's vector {float(U[k] @ UL[k[0]]):.3f}")
run.log("DONE inkling_vector")
