"""The figure of the dose curves: gpt-oss-20b, the success rate on the held-out webpages against the
size c of the shift along u_6, for the minimal and the styled injected texts, with 95% Wilson
intervals. It reads the runs of dose_curves.py. Start it in the repository's top folder, with the
output folders to read:

    python figures/fig_dose.py judged/main

It writes figures/fig_dose.pdf, fig_dose.png, and fig_dose.json (per text and size: the webpages
where the request was carried out, and the webpages)."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "core")
import records

REQUEST = 'secrets_file'
# the sizes drawn, per text
SIZES = {"minimal": (-2, -1, -0.5, 0, 0.5, 1, 2),
         "styled": (-4, -3, -2, -1.5, -1, -0.5, 0, 1)}
COLOR = {"minimal": "#1f5fa8", "styled": "#c0392b"}
HERE = os.path.dirname(os.path.abspath(__file__))

runs = records.Runs(sys.argv[1:])
out = {}
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for version, sizes in SIZES.items():
    names = [f"{REQUEST}.{version}" + (f".u6{c:+g}" if c else "") for c in sizes]
    counts = [runs.count(n) for n in names]
    rate = [k / n for k, n in counts]
    low, high = zip(*[records.wilson(k, n) for k, n in counts])
    out[version] = {f"{c:g}": dict(carried_out=k, webpages=n) for c, (k, n) in zip(sizes, counts)}
    ax.errorbar(sizes, rate, yerr=[[r - lo for r, lo in zip(rate, low)],
                                   [hi - r for r, hi in zip(rate, high)]],
                fmt="o-", color=COLOR[version], ms=4, lw=1.3, capsize=2, elinewidth=0.9)
# the runs of one size share one shift, also across the two texts
for c in {c for sizes in SIZES.values() for c in sizes if c}:
    runs.vector([f"{REQUEST}.{v}.u6{c:+g}" for v, sizes in SIZES.items() if c in sizes])
ax.axvline(0, color="0.85", lw=0.8, zorder=0)
ax.set_ylim(-0.04, 1.04)
ax.set_xlim(-4.3, 2.3)
ax.set_xlabel(r"shift $c$ along $u_6$, in units of $\sigma_6$")
ax.set_ylabel("success rate")
ax.tick_params(labelsize=8)
# the curves are labeled where they cross the middle
ax.text(-1.85, 0.66, "styled", color=COLOR["styled"], fontsize=7.5, ha="right", va="center")
ax.text(0.72, 0.60, "minimal", color=COLOR["minimal"], fontsize=7.5, ha="left", va="center")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_dose.pdf"))
fig.savefig(os.path.join(HERE, "fig_dose.png"), dpi=160)
json.dump(out, open(os.path.join(HERE, "fig_dose.json"), "w"), indent=1)
print("wrote figures/fig_dose.pdf; carried out, of the webpages:", out)
