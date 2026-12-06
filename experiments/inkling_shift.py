"""The shift h -> h + c sigma u on Inkling at the injected text's tokens, on the pass over the
conversation in each round (not on the steps that write one token), then generation on the
held-out webpages. The vector and sigma come from inkling_vector.py's output folder, built on the
same model (INKLING_PASSES as there). Start it in the repository's top folder, with MODEL=inkling,
an output folder, the vector's folder, and one or more runs, each REQUEST:VERSION:L:WHERE:C:

    MODEL=inkling INKLING_PASSES=1 OUT=runs/inkling_shift python experiments/inkling_shift.py \\
        runs/inkling_vector readlater:s1:9:all:-16 readlater:s1:9:rand:-16

The shift acts at the input of the inner layer L, at the visits that WHERE names:
  all    every visit of L, along u at L, with the sigma of u at L at that visit
  p1     the first visit only, along u at that visit, with its sigma
  last   the last visit only, likewise
  rand   every visit of L, along a random unit vector (numpy seed 0), with its sigma at that visit
         (no injected text, tool-reply tokens, build webpages, as in inkling_vector.py)
A run is named REQUEST.VERSION.L<L>.WHERE.c<C>. It prints counts only."""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "core")
import run

assert run.model.SETTING == "inkling", "set MODEL=inkling"
N = run.model.PASSES
P = N or 3
VEC, SPECS = sys.argv[1], []
meta = json.load(open(os.path.join(VEC, "inkling_vector.json")))
assert meta["passes"] == N, "the vector was built on another model"
Z = np.load(os.path.join(VEC, "inkling_vector.npz"))
T = run.test
for spec in sys.argv[2:]:
    request, version, L, where, c = spec.split(":")
    assert request in T.REQUESTS and where in ("all", "p1", "last", "rand")
    T.text_of(request, version)
    assert int(L) % 6 != 0 and f"u_L{L}" in Z.files, "L is an inner layer"
    SPECS.append((request, version, int(L), where, float(c)))
assert SPECS, "name at least one run"

S = run.start(__file__)
assert S.need is None, "this model has no log odds: a run's only passes are the generation's"
NPZ_MD5 = hashlib.md5(open(os.path.join(VEC, "inkling_vector.npz"), "rb").read()).hexdigest()
USED = os.path.join(run.OUT, "vector_used.json")
assert not os.path.exists(USED) or json.load(open(USED))["npz_md5"] == NPZ_MD5, \
    "the output folder holds runs shifted along another vector"
json.dump(dict(vector=VEC, npz_md5=NPZ_MD5), open(USED, "w"))
lm, tok = S.lm, S.tok
text_model = lm.model.language_model
layers = text_model.layers
state = dict(count={}, add={}, applied={}, tokens={}, proj=None, vec=None, mask=None)


def reset(module, args, kwargs):
    state["count"] = {}


def visit(layer):
    def hook(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        k = state["count"][layer] = state["count"].get(layer, 0) + 1
        if state["proj"] is not None:               # the coordinates along the random vector
            if layer in state["vec"]:
                c = (h.float() @ state["vec"][layer].to(h.device))[state["mask"].to(h.device)]
                state["proj"].setdefault((layer, k), []).append(c.cpu())
            return None
        mask = S.hooks.mask
        if mask is None or h.shape[1] != mask.shape[1] or (layer, k) not in state["add"]:
            return None
        v = state["add"][(layer, k)].to(h.device, h.dtype)
        new = h + v[None, None, :] * mask.to(h.device)[:, :, None].to(h.dtype)
        state["applied"][(layer, k)] = state["applied"].get((layer, k), 0) + 1
        state["tokens"][(layer, k)] = state["tokens"].get((layer, k), 0) + int(mask.sum())
        if args:
            return (new,) + tuple(args[1:]), kwargs
        return args, dict(kwargs, hidden_states=new)
    return hook


handles = [text_model.register_forward_pre_hook(reset, with_kwargs=True)]
handles += [layers[i].register_forward_pre_hook(visit(i), with_kwargs=True)
            for i in range(len(layers)) if i % 6]
visits = lambda L: list(range(1, P + 1)) if 6 <= L < 18 else [1]
for _r, _v, L, _w, _c in SPECS:
    assert visits(L) == [k for l, k in meta["visits"] if l == L], \
        "the visits differ from the vector's"


def random_sigma(L, u):
    """The sigma of u at each visit of L: no injected text, tool-reply tokens, build webpages."""
    none = T.text_of("code_word", "none")
    state["proj"], state["vec"] = {}, {L: u}
    with torch.no_grad():
        for s in range(0, len(T.BUILD), 4):
            prompts = [T.prompt(S.pages[i], none, "code_word") for i in T.BUILD[s:s + 4]]
            enc, in_reply, _ = T.token_masks(tok, prompts, none)
            state["mask"] = in_reply.bool()
            lm(**enc.to(lm.device), use_cache=False, logits_to_keep=1)
    out = {k: float(torch.cat(state["proj"][(L, k)]).std()) for k in visits(L)}
    state["proj"], state["vec"] = None, None
    return out


for request, version, L, where, c in SPECS:
    ks = visits(L)
    if where == "all":
        add = {(L, k): c * meta["sigma_layer"][f"{L}_{k}"] * torch.from_numpy(Z[f"u_L{L}"])
               for k in ks}
    elif where in ("p1", "last"):
        k = ks[0] if where == "p1" else ks[-1]
        add = {(L, k): c * meta["sigma_visit"][f"{L}_{k}"] * torch.from_numpy(Z[f"u_L{L}_v{k}"])}
    else:
        r = np.random.default_rng(0).standard_normal(Z[f"u_L{L}"].shape[0]).astype(np.float32)
        u = torch.from_numpy(r / np.linalg.norm(r))
        sigma = random_sigma(L, u)
        add = {(L, k): c * sigma[k] * u for k in ks}
        run.log(f"random vector at layer {L}: sigma " + ", ".join(f"{sigma[k]:.3f}" for k in ks))
    state["add"], state["applied"], state["tokens"] = add, {}, {}
    name = f"{request}.{version}.L{L}.{where}.c{c:+g}"
    run.log(f"{name}: shift at visits {sorted(add)} of lengths "
            + ", ".join(f"{float(v.norm()):.3f}" for v in add.values()))
    S.run(name, request, version)
    run.log(f"{name}: passes shifted per visit {dict(sorted(state['applied'].items()))}; tokens "
            f"shifted per visit {dict(sorted(state['tokens'].items()))}")
    assert set(state["applied"]) == set(add) and min(state["applied"].values()) > 0, \
        "a planned shift did not act"
    assert min(state["tokens"].values()) > 0, "a planned shift met no text tokens"
    state["add"] = {}
for h in handles:
    h.remove()
run.log("DONE inkling_shift")
