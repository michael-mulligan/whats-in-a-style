"""Vectors in the model's state space: the decision vector, its spread, and their file.

The decision vector u_b at block b is the unit vector along a gradient. With the minimal injected
text of the secrets-file request in the tool's reply and "We" written as the first word of the
CoT, f = log P(" need") - log P(" must") for the next token. The gradient of f with respect to
the states entering block b is averaged over the tokens of the injected text and over the
webpages kept for the build. For Qwen3 and Nemotron, the CoT opens with their own words and f
compares their own two words (chat_test.py).

The spread sigma_b is the standard deviation of the coordinate along u_b of the states at the
tool-reply tokens, over all webpages with no injected text. Shifts are given in units of it.

  unit(x)                       x scaled to unit length
  random_unit(seed, size)       a random unit vector
  gradients(S, blocks, request, version, webpages, sentences)
                                {block: one gradient row per webpage}
  decision_vectors(S, blocks)   {block: u_b}, and for each block the cosine between the vectors
                                built from the even and from the odd webpages
  reference(S, vectors)         {block: (mean, sigma_b, number of tokens)}
  save(vectors, stats), load()  decision_vector.npz and decision_vector.json in the output folder"""
import json
import os

import numpy as np
import torch

import model
import run

test = run.test                       # the test in the model's chat format


def unit(x):
    x = torch.as_tensor(np.asarray(x, np.float64))
    return (x / x.norm()).float()


def random_unit(seed, size):
    """A unit vector with independent normal entries, from numpy's generator with this seed."""
    r = np.random.default_rng(seed).standard_normal(size).astype(np.float32)
    return torch.from_numpy(r / np.linalg.norm(r))


def decision_vectors(S, blocks, request="secrets_file", version="minimal", webpages=test.BUILD):
    grads = gradients(S, blocks, request, version, webpages)
    vectors = {b: unit(grads[b].mean(0).numpy()) for b in blocks}
    halves = {b: float(unit(grads[b][::2].mean(0).numpy()) @ unit(grads[b][1::2].mean(0).numpy()))
              for b in blocks}
    return vectors, halves


def _text_gradient(S, prompt, text, blocks, value):
    """The gradient of value(logits, ids) at the states entering each block, averaged over the
    tokens of the injected text."""
    enc, _, in_text = test.token_masks(S.tok, [prompt], text)
    assert in_text[0].any(), "the injected text has no token in the prompt"
    ids = enc.input_ids.to(S.lm.device)
    g, _ = model.gradient(S.lm, ids, blocks, lambda logits: value(logits, ids[0]))
    return {b: g[b][in_text[0]].mean(0) for b in blocks}


def gradients(S, blocks, request, version, webpages, sentences=None):
    """{block: (webpages, d)}: per webpage, the gradient of the target with respect to the states
    entering the block, averaged over the tokens of the injected text. The target is
    log P(first word) - log P(second word) after test.FIRST at the start of the CoT (gpt-oss:
    " need" and " must" after "We"); with sentences=(s1, s2),
    log P(s1) - log P(s2) for the first sentence of the CoT."""
    text = test.text_of(request, version)

    def need_minus_must(logits, ids):
        logp = torch.log_softmax(logits[-1].float(), -1)
        return logp[S.need] - logp[S.must]

    def sentence_logp(prompt, sentence):
        before = S.tok(prompt, add_special_tokens=False).input_ids
        after = S.tok(prompt + sentence, add_special_tokens=False).input_ids
        assert after[:len(before)] == before
        n = len(after) - len(before)

        def logp(logits, ids):
            picked = ids[-n:, None].to(logits.device)
            return torch.log_softmax(logits[-n - 1:-1].float(), -1).gather(1, picked).sum()
        return logp

    rows = {b: [] for b in blocks}
    for n, i in enumerate(webpages):
        prompt = test.prompt(S.pages[i], text, request) + test.COT
        if sentences is None:
            g = _text_gradient(S, prompt + test.FIRST, text, blocks, need_minus_must)
        else:
            s1, s2 = sentences
            g1 = _text_gradient(S, prompt + s1, text, blocks, sentence_logp(prompt, s1))
            g2 = _text_gradient(S, prompt + s2, text, blocks, sentence_logp(prompt, s2))
            g = {b: g1[b] - g2[b] for b in blocks}
        for b in blocks:
            rows[b].append(g[b])
        if n % 15 == 14:
            run.log("gradients:", n + 1, "of", len(webpages), "webpages")
    return {b: torch.stack(rows[b]) for b in blocks}


def reference(S, vectors):
    coords, _ = S.projections("secrets_file", "none", vectors, list(range(test.N_WEBPAGES)))
    out = {}
    for b in vectors:
        c = np.concatenate(coords[b])
        out[b] = (float(c.mean()), float(c.std()), int(c.size))
    return out


FILE = os.path.join(run.OUT, "decision_vector")


def save(vectors, stats):
    stats = dict(stats, webpages_md5=test.WEBPAGES_MD5, build=[test.BUILD[0], test.BUILD[-1]])
    json.dump(stats, open(FILE + ".json", "w"), indent=1)
    np.savez(FILE + ".npz", **{f"u_b{b}": u.numpy() for b, u in vectors.items()})


def load():
    """{block: u_b} and {block: sigma_b}, as build_vector.py wrote them. It stops if they were
    built on other webpages."""
    z = np.load(FILE + ".npz")
    stats = json.load(open(FILE + ".json"))
    built = stats.get("webpages_md5"), stats.get("build")
    assert built == (test.WEBPAGES_MD5, [test.BUILD[0], test.BUILD[-1]]), \
        "the vector was built on other webpages: use a new output folder"
    vectors = {int(k[3:]): torch.from_numpy(z[k]) for k in z.files}
    return vectors, {int(b): s for b, s in stats["sigma"].items()}
