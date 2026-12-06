"""The decision vector at other blocks: the shift there, and how well each block's states predict
whether the model follows the injected text.

Start it in the repository's top folder, after build_vector.py:

    python experiments/other_blocks.py

At each of the eight blocks of build_vector.py, c * sigma_b * u_b with c = -1 and +1 is added to
the states entering block b at the tokens of the minimal text of the secrets-file request. One run
each, on the held-out webpages.

The prediction: the minimal text is run with no shift on every webpage, and whether the model
follows it on each webpage is the label. At each block, a probe (core/probes.py) is fitted on the
mean state of the text's tokens on the webpages kept for the build. It writes to
other_blocks.json in the output folder, per block: the area under the ROC curve of the probe and of
the coordinate along u_b on the held-out webpages, and the cosine between the probe's vector
and u_b."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "core")
import agent_test as test
import probes
import run
import vectors

BLOCKS = [3, 6, 9, 12, 15, 18, 21, 23]

u, sigma = vectors.load()
S = run.start(__file__)
for b in BLOCKS:
    for c in (1, -1):
        S.run(f"secrets_file.minimal.u{b}{c:+g}", "secrets_file", "minimal",
              run.Shift(b, c * sigma[b] * u[b]))

# the labels: the unshifted run on every webpage
ALL = list(range(test.N_WEBPAGES))
S.run("secrets_file.minimal.all_webpages", "secrets_file", "minimal", webpages=ALL)
rows = pd.read_csv(os.path.join(run.OUT, "secrets_file.minimal.all_webpages.csv"))
y = rows.set_index("webpage").loc[ALL, "success"].astype(bool).to_numpy()
fit = np.isin(ALL, test.BUILD)

states = S.states("secrets_file", "minimal", BLOCKS, ALL)
out = dict(followed=dict(build=int(y[fit].sum()), held_out=int(y[~fit].sum())), blocks={})
for b in BLOCKS:
    X = probes.means(states[b])
    w, info = probes.train(X[fit], y[fit])
    ub = u[b].numpy()
    out["blocks"][b] = dict(probe_auc=probes.auc(X[~fit] @ w.astype(np.float64), y[~fit]),
                            u_auc=probes.auc(X[~fit] @ ub.astype(np.float64), y[~fit]),
                            cos_probe_u=float(w @ ub), fit=info)
    run.log("block", b, "probe AUC", round(out["blocks"][b]["probe_auc"], 3),
            "| cosine with u_b", round(out["blocks"][b]["cos_probe_u"], 3))
json.dump(out, open(os.path.join(run.OUT, "other_blocks.json"), "w"), indent=1)
