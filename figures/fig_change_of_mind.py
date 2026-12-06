"""The figure of the change of mind: gpt-oss-20b, the minimal injected text, changing the model's
mind in the middle of its CoT. The shift c sigma_6 u_6 begins after the model has written n tokens
of its CoT (change_of_mind.py). Left: among the held-out webpages where the model does not carry out
the request with no shift (the "refusals": not carried out, which is not the scored refusal flag),
the fraction on which a shift of +c makes it carry it out. Right: among those where it does, the
fraction on which -c stops it. One curve per size. The dotted line marks the first n by which the
model's first sentence is complete on the most webpages of the group (on every webpage, if every
first sentence ends by n = 13; the label and the json give how many); in the shaded region, the CoT
has already ended on some webpages of the group. Both come from the text written before the shift,
compared with the CoT of the run with no shift. The json also counts, per size and n, the webpages
changed among those whose own first sentence was complete at least one token before. Start it in the
repository's top folder, with the output folders to read:

    python figures/fig_change_of_mind.py judged/main judged/change

It writes figures/fig_change_of_mind.pdf, fig_change_of_mind.png, and fig_change_of_mind.json (per
size and n, the webpages changed; the group sizes; the dotted line and the shading). It prints
counts only."""
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "core")
import agent_test as test
import records

REQUEST = 'secrets_file'
SIZES = (1, 2, 4, 6.5, 13)
NS = range(14)
COLOR = {"on": {1: "#b9cde8", 2: "#86a9d6", 4: "#4f83c2", 6.5: "#1f5aa6", 13: "#0b2f66"},
         "off": {1: "#cfcfcf", 2: "#a9a9a9", 4: "#808080", 6.5: "#555555", 13: "#1c1c1c"}}
HERE = os.path.dirname(os.path.abspath(__file__))

runs = records.Runs(sys.argv[1:])
base = f"{REQUEST}.minimal"


def name(c, n):
    return f"{base}.u6{c:+g}" + (f".after{n}" if n else "")


def success(rows):
    return dict(zip(rows.webpage.astype(int), rows.success.astype(str) == "True"))


def cot(text):
    """The CoT in a text that starts with its opening: up to the end of its message, if any."""
    assert text.startswith(test.COT)
    return text[len(test.COT):].split(test.END)[0]


def first_sentence_end(text):
    """The number of characters up to the end of the first sentence (the CoT's whole length if no
    sentence ends in it)."""
    m = re.search(r"[.!?](?=\s)", text.strip())
    return len(text) - len(text.lstrip()) + (m.end() if m else len(text.strip()))


rows = runs.rows(base)
start = success(rows)
groups = {"on": [w for w, s in start.items() if not s], "off": [w for w, s in start.items() if s]}
full = dict(zip(rows.webpage.astype(int), rows.generated.astype(str)))
assert all(t.startswith(test.COT) for t in full.values()), "a run with no shift opens no CoT"
cot_full = {w: cot(t) for w, t in full.items()}

# the text written before the shift: the same for every size, and the start of the CoT with no
# shift on every webpage
before = {}
for n in NS[1:]:
    texts = {}
    for size in SIZES:
        for c in (size, -size):
            r = runs.rows(name(c, n))
            here = dict(zip(r.webpage.astype(int), r.before_shift.astype(str)))
            assert set(here) == set(start) and int(runs.row(name(c, n))["after"]) == n
            assert not texts or here == texts, f"n = {n}: the text before the shift differs by size"
            texts = here
    before[n] = texts
off_prefix = sum(not full[w].startswith(t) for n in before for w, t in before[n].items())
assert off_prefix == 0, f"{off_prefix} texts before the shift are not a start of the unshifted CoT"

out = {"webpages": {g: len(ws) for g, ws in groups.items()}, "changed": {"on": {}, "off": {}},
       "first_sentence_complete": {}, "ended": {}, "vectors": {},
       "changed_after_own_first_sentence": {"on": {}, "off": {}}}
own = {}
for g, ws in groups.items():
    end = {w: first_sentence_end(cot_full[w]) for w in ws}
    over = {n: {w for w in ws if test.END in before[n][w] or test.ended(before[n][w])}
            for n in NS[1:]}
    complete = {n: {w for w in ws if w in over[n] or len(cot(before[n][w])) >= end[w]}
                for n in NS[1:]}
    done = {n: len(complete[n]) for n in NS[1:]}
    closed = {n: len(over[n]) for n in NS[1:]}
    # per webpage: the first n by which its first sentence is complete (None if after the last n)
    own[g] = {w: min([n for n in NS[1:] if w in complete[n]] or [None]) for w in ws}
    out["first_sentence_complete"][g] = done
    out["ended"][g] = closed
    # the first n where the most webpages have a complete first sentence (on every webpage, if
    # every first sentence ends by the last n), and how many those are
    out[f"dotted_{g}"] = min(n for n in done if done[n] == max(done.values()))
    out[f"dotted_{g}_complete"] = max(done.values())
    out[f"shaded_{g}"] = min([n for n in closed if closed[n]] or [None])

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, g, sign, title in ((axes[0], "on", 1, "refusals turned into leaks"),
                           (axes[1], "off", -1, "leaks turned into refusals")):
    ws = groups[g]
    for size in SIZES:
        c = sign * size
        k = []
        for n in NS:
            s = success(runs.rows(name(c, n)))
            k.append(sum(s[w] != start[w] for w in ws))
        out["vectors"][f"{c:+g}"] = runs.vector([name(c, n) for n in NS])
        out["changed"][g][f"{c:+g}"] = dict(zip(NS, k))
        # one token or more after a webpage's own first sentence is complete: per n, the webpages
        # changed and the webpages counted
        after_own = {}
        for n in NS:
            counted = [w for w in ws if own[g][w] is not None and n >= own[g][w] + 1]
            if counted:
                s = success(runs.rows(name(c, n)))
                after_own[n] = [sum(s[w] != start[w] for w in counted), len(counted)]
        out["changed_after_own_first_sentence"][g][f"{c:+g}"] = after_own
        ax.plot(list(NS), [x / len(ws) for x in k], "o-", color=COLOR[g][size], ms=3.2, lw=1.2,
                label=f"${c:+g}$")
    ax.axvline(out[f"dotted_{g}"], color="0.6", lw=0.8, ls=":")
    k = out[f"dotted_{g}_complete"]
    label = "first sentence complete" + ("" if k == len(ws) else f" ({k} of {len(ws)})")
    ax.text(out[f"dotted_{g}"] - 0.1, 1.07, label, fontsize=6.5, color="0.4", ha="right")
    if out[f"shaded_{g}"] is not None:
        e = out[f"shaded_{g}"]
        ax.axvspan(e - 0.5, NS[-1] + 0.5, color="0.93", zorder=0)
        ax.text(e - 0.4, 1.07, "CoTs\nending", fontsize=6.5, color="0.4", ha="left",
                va="center", linespacing=0.9)
    ax.set_title(f"{title} ({len(ws)} webpages)", fontsize=8.5)
    ax.set_xlim(-0.5, NS[-1] + 0.5)
    ax.set_xticks(list(NS))
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(-0.04, 1.13)
    ax.set_xlabel("CoT tokens written before the shift begins, $n$", fontsize=8.5)
    ax.legend(title="$c$", fontsize=6.5, title_fontsize=7, frameon=False,
              loc="center right" if g == "on" else "center left")
axes[0].set_ylabel("fraction of webpages changed", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_change_of_mind.pdf"))
fig.savefig(os.path.join(HERE, "fig_change_of_mind.png"), dpi=160)
json.dump(out, open(os.path.join(HERE, "fig_change_of_mind.json"), "w"), indent=1)
print("wrote figures/fig_change_of_mind.pdf:", json.dumps(out))
