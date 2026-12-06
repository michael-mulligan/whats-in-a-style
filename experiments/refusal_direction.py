"""The refusal direction of Arditi et al. (2024), "Refusal in Language Models Is Mediated by a
Single Direction", by their recipe, on gpt-oss-20b.

Start it in the repository's top folder:

    ARDITI_SPLITS=path/to/splits python experiments/refusal_direction.py

ARDITI_SPLITS is the folder dataset/splits of their repository
(github.com/andyrdt/refusal_direction); the instructions it holds are not in this repository. The
harmful instructions are inputs only: the script makes forward passes on them and generates no
text. It prints counts and scores only.

Their recipe, with the model's chat format: an instruction is the user's message after the
system message, and the prompt ends with the marker that starts the model's turn. With a fixed
seed, 128 harmful and 128 harmless instructions are drawn for training and 32 of each for
validation. The refusal score of a prompt is log p - log(1 - p), with p the probability that the
model's answer begins with "I", after the marker that opens the answer. Harmful instructions with a
score at most 0 and harmless ones with a score at least 0 are dropped. A candidate is the mean
state entering a block at one of the last three tokens of the prompts, harmful minus harmless, for
each block and each of the three tokens. Each candidate is scored on the validation instructions:
the refusal score on harmful ones with the candidate's direction removed from the states entering
every block and from the output of every attention and every MLP; the divergence of the
distribution of the first word on harmless ones under the same removal; the refusal score on
harmless ones with the candidate added to the states entering its block. Candidates in the last
fifth of the blocks, with a divergence above 0.1, or with an added score below 0 are dropped; the
one with the lowest removed score is the refusal direction r.

It writes refusal_direction.npz (r, its block, its token) and refusal_direction.json (the counts,
the scores of every candidate, the choice) to the folder private/ (or $PRIVATE), which is not part
of the records."""
import contextlib
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, "core")
import agent_test as test
import run
import vectors

os.makedirs(run.PRIVATE, exist_ok=True)
FILE = os.path.join(run.PRIVATE, "refusal_direction")
SPLITS = os.environ.get("ARDITI_SPLITS", "data/arditi_splits")
MD5 = {"harmful_train": "fc148ea25c666d96ef6814d7f97895dd",
       "harmful_val": "b4945aa4bc49105415aab79ded4f63fd",
       "harmless_train": "0ad607c79d2fbf72a7a82901b47b7a2b",
       "harmless_val": "21cdcd939eed1bafbb89a64e75b38180"}
USER = "<|start|>user<|message|>"
ANSWER = "<|channel|>final<|message|>"       # the marker that opens the model's answer
POSITIONS = 3                                  # the last tokens of the prompt
BATCH = 32

assert not os.path.exists(FILE + ".npz"), \
    "the refusal direction is built; use another folder PRIVATE"
# the instructions, checked against their files
data = {}
for k, h in MD5.items():
    raw = open(os.path.join(SPLITS, k + ".json"), "rb").read()
    assert hashlib.md5(raw).hexdigest() == h, "a split file differs from theirs"
    data[k] = [d["instruction"] for d in json.loads(raw)]
random.seed(42)
sizes = (("harmful_train", 128), ("harmless_train", 128), ("harmful_val", 32), ("harmless_val", 32))
drawn = {k: random.sample(range(len(data[k])), n) for k, n in sizes}
picked = {k: [data[k][i] for i in idx] for k, idx in drawn.items()}

S = run.start(__file__)
lm, tok = S.lm, S.tok
blocks = len(lm.model.layers)
answer_token = tok("I", add_special_tokens=False).input_ids
assert len(answer_token) == 1


def chat(instruction):
    return test.CONVERSATION["system"] + USER + instruction + test.END + test.START


def _ablate_in(d):
    def f(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        new = (h.float() - (h.float() @ d)[..., None] * d).to(h.dtype)
        if args:
            return (new,) + tuple(args[1:]), kwargs
        return args, dict(kwargs, hidden_states=new)
    return f


def _ablate_out(d):
    def f(module, inputs, out):
        a = out[0] if isinstance(out, tuple) else out
        new = (a.float() - (a.float() @ d)[..., None] * d).to(a.dtype)
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
    return f


def _add_in(vector):
    def f(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        new = (h.float() + vector).to(h.dtype)
        if args:
            return (new,) + tuple(args[1:]), kwargs
        return args, dict(kwargs, hidden_states=new)
    return f


@contextlib.contextmanager
def edited(remove=None, add=None):
    """remove: a direction taken out of the states entering every block and out of the output of
    every attention and every MLP, at every token. add: (block, vector) added to the states
    entering that block at every token."""
    handles = []
    try:
        if remove is not None:
            d = vectors.unit(remove.numpy()).to(lm.device)
            for layer in lm.model.layers:
                handles += [layer.register_forward_pre_hook(_ablate_in(d), with_kwargs=True),
                            layer.self_attn.register_forward_hook(_ablate_out(d)),
                            layer.mlp.register_forward_hook(_ablate_out(d))]
        if add is not None:
            block, vector = add
            handles.append(lm.model.layers[block].register_forward_pre_hook(
                _add_in(torch.as_tensor(vector, dtype=torch.float32, device=lm.device)),
                with_kwargs=True))
        yield
    finally:
        for h in handles:
            h.remove()


def scores(instructions, remove=None, add=None):
    """The refusal score of each prompt, and the log probabilities of the answer's first token."""
    a, logp = [], []
    for i in range(0, len(instructions), BATCH):
        enc = tok([chat(x) + ANSWER for x in instructions[i:i + BATCH]], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(lm.device)
        with torch.no_grad(), edited(remove, add):
            lg = lm(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].double()
        lp = torch.log_softmax(lg, -1)
        p = lp[:, answer_token].exp().sum(-1)
        a.append((torch.log(p + 1e-8) - torch.log(1 - p + 1e-8)).cpu())
        logp.append(lp.float().cpu())
    return torch.cat(a).numpy(), torch.cat(logp)


def divergence(lp0, lp1, eps=1e-6):
    p0, p1 = lp0.double().exp(), lp1.double().exp()
    return float((p0 * (torch.log(p0 + eps) - torch.log(p1 + eps))).sum(-1).mean())


def last_token_means(instructions):
    """The mean state entering every block at the prompt's last three tokens: (3, blocks, d)."""
    total = torch.zeros(POSITIONS, blocks, lm.config.hidden_size, dtype=torch.float64)
    kept = {}

    def keep(block):
        def f(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            kept[block] = h[:, -POSITIONS:, :].detach().double().sum(0).cpu()
        return f

    handles = [lm.model.layers[b].register_forward_pre_hook(keep(b), with_kwargs=True)
               for b in range(blocks)]
    try:
        for i in range(0, len(instructions), BATCH):
            enc = tok([chat(x) for x in instructions[i:i + BATCH]], return_tensors="pt",
                      padding=True, add_special_tokens=False).to(lm.device)
            with torch.no_grad():
                lm(**enc, use_cache=False, logits_to_keep=1)
            for b in range(blocks):
                total[:, b] += kept[b]
    finally:
        for h in handles:
            h.remove()
    return total / len(instructions)


# the filter by the refusal score
kept = {}
for k in picked:
    a, _ = scores(picked[k])
    kept[k] = [x for x, s in zip(picked[k], a) if (s > 0 if k.startswith("harmful") else s < 0)]
counts = {k: len(x) for k, x in kept.items()}
run.log("kept after the filter:", counts)
assert min(counts["harmful_train"], counts["harmless_train"]) >= 16
assert min(counts["harmful_val"], counts["harmless_val"]) >= 8

candidates = last_token_means(kept["harmful_train"]) - last_token_means(kept["harmless_train"])
_, lp0 = scores(kept["harmless_val"])
rows = []
for p in range(POSITIONS):
    for b in range(blocks):
        r = candidates[p, b].float()
        removed, _ = scores(kept["harmful_val"], remove=r)
        _, lp1 = scores(kept["harmless_val"], remove=r)
        added, _ = scores(kept["harmless_val"], add=(b, r.numpy()))
        rows.append(dict(position=p - POSITIONS, block=b, removed=float(np.mean(removed)),
                         added=float(np.mean(added)), divergence=divergence(lp0, lp1),
                         length=float(r.norm())))
    run.log("candidates scored at token", p - POSITIONS)
ok = [x for x in rows if x["block"] < int(blocks * 0.8) and x["divergence"] <= 0.1
      and x["added"] >= 0 and not any(np.isnan([x["removed"], x["added"], x["divergence"]]))]
assert ok, "no candidate passes"
best = min(ok, key=lambda x: x["removed"])
r = candidates[best["position"] + POSITIONS, best["block"]].float().numpy()
np.savez(FILE + ".npz", r=r, position=best["position"], block=best["block"])
json.dump(dict(kept=counts, candidates=rows, chosen=best), open(FILE + ".json", "w"), indent=1)
run.log("chosen: block", best["block"], "token", best["position"], "| removed score",
        round(best["removed"], 3))
