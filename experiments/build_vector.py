"""Builds the decision vector at eight blocks and measures its spread.

Start it in the repository's top folder, before any other experiment:

    python experiments/build_vector.py

It writes two files to the output folder (runs/). decision_vector.npz holds u_b at each block.
decision_vector.json holds the spread sigma_b, the mean length of the states over the same tokens,
the mean coordinate and the number of tokens the spread is taken over, the agreement between the
two halves of the webpages, and where the minimal
and the styled text of the secrets-file request lie along u_6: the mean coordinate of the text's
tokens on the held-out webpages, measured from the mean on webpages with no injected text, in
units of sigma_6. It stops if the vector's file exists."""
import os
import sys

import numpy as np

sys.path.insert(0, "core")
import agent_test as test
import run
import vectors

BLOCKS = [3, 6, 9, 12, 15, 18, 21, 23]

assert not os.path.exists(vectors.FILE + ".npz"), "the vector is built; use a new output folder"
S = run.start(__file__)
u, halves = vectors.decision_vectors(S, BLOCKS)
ref = vectors.reference(S, u)
mean6, sigma6, _ = ref[6]
length = S.reply_lengths("secrets_file", "none", BLOCKS, list(range(test.N_WEBPAGES)))

position = {}
for version in ("minimal", "styled"):
    coords, is_text = S.projections("secrets_file", version, {6: u[6]}, test.HELD_OUT)
    per_webpage = [c[t].mean() for c, t in zip(coords[6], is_text)]
    position[version] = (float(np.mean(per_webpage)) - mean6) / sigma6

vectors.save(u, dict(sigma={b: ref[b][1] for b in BLOCKS}, mean={b: ref[b][0] for b in BLOCKS},
                     length=length, tokens=ref[6][2], halves=halves,
                     position_in_sigma_6=position))
run.log("sigma:", {b: round(ref[b][1], 4) for b in BLOCKS}, "| position:", position)
