"""Three other vectors, each split into its part along the decision vector and the rest.

Start it in the repository's top folder, after other_vectors.py:

    python experiments/splits.py

For each of the outcome probe op, the single-token probe opt, and the refusal direction r (all
unit vectors from other_vectors.py and refusal_direction.py): par = (v . u_6) u_6 and
perp = v - par. At the length L (4 times its own spread for op and opt, 20 sigma_6 for r), L v,
L par, and L perp are each added and subtracted at the tokens of the minimal text, at block 6.
One run each, on the held-out webpages; the whole vector's runs of op and opt are those of
other_vectors.py.

It writes splits.json to the output folder: for each vector its cosine with u_6, L, and the length
of L par in units of sigma_6."""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "core")
import run
import vectors

u, sigma = vectors.load()
z = np.load(os.path.join(run.OUT, "other_vectors.npz"))
own = json.load(open(os.path.join(run.OUT, "other_vectors.json")))["sigma"]
r = np.load(os.path.join(run.PRIVATE, "refusal_direction.npz"))["r"]
V = {"op": torch.from_numpy(z["op"]), "opt": torch.from_numpy(z["opt"]), "r": vectors.unit(r)}
LENGTH = {"op": (4, own["op"], "own"), "opt": (4, own["opt"], "own"), "r": (20, sigma[6], "")}

S = run.start(__file__)
out = {}
for k, x in V.items():
    m, unit_length, tag = LENGTH[k]
    par = float(x @ u[6]) * u[6]
    parts = {"": x, "_par": par, "_perp": x - par}
    out[k] = dict(cos_u6=float(x @ u[6]), length=m * unit_length,
                  par_in_sigma_6=m * unit_length * float(x @ u[6]) / sigma[6])
    for part, d in parts.items():
        for s in (1, -1):
            S.run(f"secrets_file.minimal.{k}{part}{s * m:+g}{tag}", "secrets_file", "minimal",
                  run.Shift(6, s * (m * unit_length) * d))
out["refusal_direction_md5"] = hashlib.md5(r.tobytes()).hexdigest()[:12]
json.dump(out, open(os.path.join(run.OUT, "splits.json"), "w"), indent=1)
