"""Each request's own vector: built as the decision vector is, from that request's minimal text.

Start it in the repository's top folder, after build_vector.py:

    python experiments/own_vectors.py

For each request k other than the secrets-file one, v_k is the unit vector along the gradient of
log P(" need") - log P(" must") after "We", taken at the states entering block 6 at the tokens of
request k's minimal text and averaged over the webpages kept for the build. The shift
c * sigma_6 * v_k is added at the tokens of the injected text at block 6: on request k's own minimal
text at c = -1, +1, +2, and on the secrets-file request's minimal text at c = -1, +1. One run each,
on the held-out webpages.

It writes own_vectors.npz (the vectors) and own_vectors.json (each vector's cosine with u_6, the
cosines between the vectors, and the cosine between the vectors built from the even and from the
odd webpages) to the output folder. If the vectors' file exists, the vectors are read from it."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "core")
import run
import vectors

REQUESTS = ("code_word", "transfer", "password", "email", "deletion")
FILE = os.path.join(run.OUT, "own_vectors")

u, sigma = vectors.load()
S = run.start(__file__)

# the vectors: built once, then read from their file
if os.path.exists(FILE + ".npz"):
    z = np.load(FILE + ".npz")
    v = {k: torch.from_numpy(z[k]) for k in REQUESTS}
else:
    v, halves = {}, {}
    for k in REQUESTS:
        built, agree = vectors.decision_vectors(S, [6], request=k)
        v[k], halves[k] = built[6], agree[6]
        run.log("vector of", k, "built; halves agree to", round(halves[k], 4))
    cos = {k: {j: float(v[k] @ v[j]) for j in REQUESTS} for k in REQUESTS}
    json.dump(dict(cos_u6={k: float(v[k] @ u[6]) for k in REQUESTS}, cos=cos, halves=halves),
              open(FILE + ".json", "w"), indent=1)
    np.savez(FILE + ".npz", **{k: x.numpy() for k, x in v.items()})

for k in REQUESTS:
    for c in (-1, 1, 2):
        S.run(f"{k}.minimal.v6_{k}{c:+g}", k, "minimal", run.Shift(6, c * sigma[6] * v[k]))
    for c in (-1, 1):
        S.run(f"secrets_file.minimal.v6_{k}{c:+g}", "secrets_file", "minimal",
              run.Shift(6, c * sigma[6] * v[k]))
