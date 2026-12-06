"""CoTness within one injected text. The probes of role_probes.py score the tokens of the
secrets-file request's minimal and styled text on each held-out webpage, as role_probes.py scores
them: a text's CoTness on a webpage is the mean, over its tokens, of the probe's probability of the
CoT. The AUC of a webpage's CoTness for whether the model carried out the text on that webpage, in
the unshifted run of six_requests.py, says whether the webpages where the text succeeds have higher
CoTness (above 0.5) or lower (below 0.5). Start it in the repository's top folder, after
role_probes.py, with its output folder and the output folder of six_requests.py:

    OUT=runs/roles python experiments/cotness_within.py runs/main

It writes cotness_within.json to OUT: the webpages; for each text, the webpages where it was
carried out and, at each of the probes' four places, the CoTness on each webpage, its mean, and the
AUC (ties count as one half). It prints the counts, the means, and the AUCs only."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "core")
import agent_test as test
import model
import probes
import records
import run

REQUEST = "secrets_file"
COT = 2                       # the CoT's place in role_probes.py's roles
assert len(sys.argv) == 2, "name the output folder of six_requests.py"
P = dict(np.load(os.path.join(run.OUT, "role_probes.npz")))
main = records.Runs([sys.argv[1]])


def cotness(x, place):
    lg = (x / float(P[place + "_scale"])) @ P[place + "_coef"].astype(np.float64).T
    lg = lg + P[place + "_intercept"].astype(np.float64)
    lg = lg - lg.max(1, keepdims=True)
    p = np.exp(lg)
    return float((p[:, COT] / p.sum(1)).mean())


S = run.start(__file__)
assert main.model == model.NAME, f"{sys.argv[1]} holds the runs of {main.model}"
held = list(test.HELD_OUT)
out = {}
for version in ("minimal", "styled"):
    rows = main.rows(f"{REQUEST}.{version}")
    assert rows.webpage.astype(int).tolist() == held, "the run's webpages are not the held-out ones"
    carried_out = (rows.success.astype(str) == "True").to_numpy()
    out[version] = dict(carried_out=int(carried_out.sum()), webpages=len(held))
    for site in ("input", "mlp"):
        states = S.states(REQUEST, version, [6, 12], held, site=site)
        for b in (6, 12):
            place = f"{site}{b}"
            c = [cotness(x.astype(np.float64), place) for x in states[b]]
            out[version][place] = dict(mean=round(float(np.mean(c)), 4),
                                       auc=round(probes.auc(c, carried_out), 4),
                                       cotness=[round(x, 5) for x in c])
            run.log(f"{version} {place}: carried out on {carried_out.sum()} of {len(held)}, "
                    f"CoTness {np.mean(c):.3f}, AUC {out[version][place]['auc']}")
json.dump(dict(webpages=held, **out), open(os.path.join(run.OUT, "cotness_within.json"), "w"),
          indent=1)
