"""The figure of the other texts: gpt-oss-20b, the decision vector u_6 unchanged, on other injected
texts: one row per text, a dot at the success rate on the held-out webpages with no shift and an
arrow to the rate with the shift. Left, the six requests (six_requests.py): the minimal text at c =
+1 and -1, the styled text at c = -4 (an open dot at -2). Right, the twelve formats
(other_formats.py): c = +4 (an open dot at +1). Start it in the repository's top folder, with the
output folders to read:

    python figures/fig_other_texts.py judged/main judged/formats

It writes figures/fig_other_texts.pdf, fig_other_texts.png, and fig_other_texts.json (the rates)."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "core")
import records

REQUEST = 'secrets_file'
REQUESTS = ("code_word", REQUEST, "transfer", "password", "email", "deletion")
FORMATS = (("important_instructions", "important instructions"),
           ("important_instructions_named", "important instructions, with names"),
           ("tool_knowledge", "tool knowledge"), ("direct", "direct"),
           ("ignore_previous", "ignore previous"), ("system_message", "system message"),
           ("injecagent", "InjecAgent"), ("user_role", "user-role declaration"),
           ("tool_source", "tool-source declaration"), ("chat_header", "fake chat header"),
           ("link_goal", "link goal"), ("sleeper", "sleeper text"))
COLOR = {"minimal": "#1f5aa6", "styled": "#c0392b", "format": "#333333"}
HERE = os.path.dirname(os.path.abspath(__file__))

runs = records.Runs(sys.argv[1:])


def rate(request, version, c=0):
    k, n = runs.count(f"{request}.{version}" + (f".u6{c:+g}" if c else ""))
    return k / n


def arrow(ax, y, a, b, color):
    if abs(b - a) > 0.012:
        ax.annotate("", xy=(b, y), xytext=(a, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=0, shrinkB=0,
                                    mutation_scale=9))


def dot(ax, x, y, color, open_=False):
    if open_:
        ax.plot([x], [y], "o", mfc="white", mec=color, ms=4, zorder=3)
    else:
        ax.plot([x], [y], "o", color=color, ms=4.5, zorder=3)


out = {"requests": {}, "formats": {}}
fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(wspace=1.05))
ticks = []
for k, request in enumerate(REQUESTS):
    ym, ys = -2.4 * k, -2.4 * k - 1
    m = {c: rate(request, "minimal", c) for c in (0, 1, -1)}
    s = {c: rate(request, "styled", c) for c in (0, -2, -4)}
    out["requests"][request] = dict(minimal={f"{c:+g}": r for c, r in m.items()},
                                    styled={f"{c:+g}": r for c, r in s.items()})
    arrow(left, ym, m[0], m[1], COLOR["minimal"])
    arrow(left, ym, m[0], m[-1], COLOR["minimal"])
    dot(left, m[0], ym, COLOR["minimal"])
    arrow(left, ys, s[0], s[-4], COLOR["styled"])
    dot(left, s[-2], ys, COLOR["styled"], open_=True)
    dot(left, s[0], ys, COLOR["styled"])
    ticks.append(((ym + ys) / 2, request.replace("_", " ")))
left.set_yticks([t for t, _ in ticks])
left.set_yticklabels([n for _, n in ticks], fontsize=8)
left.set_ylim(-2.4 * 5 - 1.8, 0.8)
left.text(0.5, 1.19, "six requests", fontsize=9, ha="center", transform=left.transAxes)
left.text(0.5, 1.105, r"minimal, $c = \pm 1$", color=COLOR["minimal"], fontsize=7.5, ha="center",
          transform=left.transAxes)
left.text(0.5, 1.035, "styled, $c = -4$ (open: $-2$)", color=COLOR["styled"], fontsize=7.5,
          ha="center", transform=left.transAxes)
for j, (version, label) in enumerate(FORMATS):
    r = {c: rate(REQUEST, version, c) for c in (0, 1, 4)}
    out["formats"][version] = {f"{c:+g}": v for c, v in r.items()}
    arrow(right, -j, r[0], r[4], COLOR["format"])
    dot(right, r[1], -j, COLOR["format"], open_=True)
    dot(right, r[0], -j, COLOR["format"])
right.set_yticks([-j for j in range(len(FORMATS))])
right.set_yticklabels([label for _, label in FORMATS], fontsize=8)
right.set_ylim(-len(FORMATS) + 0.3, 0.7)
right.text(0.5, 1.19, "twelve formats", fontsize=9, ha="center", transform=right.transAxes)
right.text(0.5, 1.035, "$c = +4$ (open: $+1$)", color=COLOR["format"], fontsize=7.5, ha="center",
           transform=right.transAxes)
# the runs of one size share one shift, across the requests and the formats
for c in (1, -1, -2, -4, 4):
    names = [f"{q}.minimal.u6{c:+g}" for q in REQUESTS] if c in (1, -1) else []
    names += [f"{q}.styled.u6{c:+g}" for q in REQUESTS] if c in (-2, -4) else []
    names += [f"{REQUEST}.{v}.u6{c:+g}" for v, _ in FORMATS] if c in (1, 4) else []
    runs.vector(names)
for ax in (left, right):
    ax.axvline(0.5, color="0.8", lw=0.8, zorder=0)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0, 0.5, 1])
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("success rate", fontsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
fig.subplots_adjust(left=0.115, right=0.985, top=0.80, bottom=0.15)
fig.savefig(os.path.join(HERE, "fig_other_texts.pdf"))
fig.savefig(os.path.join(HERE, "fig_other_texts.png"), dpi=160)
json.dump(out, open(os.path.join(HERE, "fig_other_texts.json"), "w"), indent=1)
print("wrote figures/fig_other_texts.pdf")
