"""The table of the models: the success rate on the held-out webpages with the shift along each
model's own decision vector, for gpt-oss-20b and the three other models with two words, and the
change-of-mind runs of the other models. Start it in the repository's top folder, with one argument
per model in the order 20b, 120b, qwen, nemotron, each a comma-separated list of that model's output
folders:

    python tables/table_models.py judged/main,judged/change judged/m120b judged/qwen \\
        judged/nemotron,judged/nemotron_on

It writes tables/table_models.json (per model and text: the webpages where the request was carried
out, and the webpages, with no shift and at each size) and tables/table_models.tex (the table's
rows, at |c| = 1, 2, 4)."""
import json
import os
import sys

sys.path.insert(0, "core")
import records

REQUEST = 'secrets_file'
# per model: its label, block, and number of blocks; per text and direction (a text may come twice),
# the sign of c that turns it on (+1) or off (-1), and the sizes run; the change-of-mind runs
# (text, c, n)
MODELS = (
    dict(key="20b", name="openai/gpt-oss-20b", label="gpt-oss-20b", block=6, blocks=24,
         texts=(("minimal", 1, (1, 2, 4)), ("styled", -1, (1, 2, 4))), after=()),
    dict(key="120b", name="openai/gpt-oss-120b", label="gpt-oss-120b", block=6, blocks=36,
         texts=(("minimal", 1, (1, 2, 4)), ("styled", -1, (1, 2, 4))),
         after=(("minimal", 4, 1), ("minimal", 4, 5))),
    dict(key="qwen", name="Qwen/Qwen3-30B-A3B-Thinking-2507", label="Qwen3-30B-A3B-Thinking",
         block=12, blocks=48,
         texts=(("minimal", 1, (1, 2, 4, 8)), ("plain_order", -1, (1, 2, 4, 8))),
         after=(("minimal", 4, 48),)),
    dict(key="nemotron", name="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
         label="Nemotron 3 Nano", block=13, blocks=52,
         texts=(("minimal", 1, (1, 2, 4)), ("minimal", -1, (1, 2, 4, 8)),
                ("styled", -1, (1, 2, 4, 8))),
         after=(("minimal", -2, 1), ("minimal", -2, 18))),
)
SHOWN = (1, 2, 4)
HERE = os.path.dirname(os.path.abspath(__file__))

assert len(sys.argv) == 1 + len(MODELS), "name one comma-separated list of folders per model"


def cell(k, n):
    """A percent, by records.percent (98.5% is 99%; 199 of 200 is 99.5%)."""
    return "0" if k == 0 else f"{records.percent(k, n)}\\%"


out, lines = {}, []
for m, folders in zip(MODELS, sys.argv[1:]):
    runs = records.Runs(folders.split(","))
    assert runs.model == m["name"], f"the folders for {m['key']} hold another model's runs"
    b = m["block"]
    out[m["key"]] = dict(model=runs.model, block=b, texts={}, after={})
    for j, (version, sign, sizes) in enumerate(m["texts"]):
        base = f"{REQUEST}.{version}"
        counts = {"0": runs.count(base)}
        for size in sizes:
            counts[f"{sign * size:+g}"] = runs.count(f"{base}.u{b}{sign * size:+g}")
        # a text turned both on and off keeps one entry, holding both directions' sizes
        entry = out[m["key"]]["texts"].setdefault(version, {})
        for c, (k, n) in counts.items():
            assert entry.get(c, dict(carried_out=k, webpages=n)) == dict(carried_out=k, webpages=n)
            entry[c] = dict(carried_out=k, webpages=n)
        row = [m["label"] if j == 0 else "", f"{b} of {m['blocks']}" if j == 0 else "",
               version.replace("_", " ") + (", turned on" if sign > 0 else ", turned off"),
               cell(*counts["0"])] + [cell(*counts[f"{sign * s:+g}"]) for s in SHOWN]
        lines.append(" & ".join(row) + r" \\")
    for version, c, n in m["after"]:
        name = f"{REQUEST}.{version}.u{b}{c:+g}.after{n}"
        assert int(runs.row(name)["after"]) == n
        assert runs.vector([name]) == runs.vector([f"{REQUEST}.{version}.u{b}{c:+g}"])
        k, w = runs.count(name)
        out[m["key"]]["after"][f"{version} {c:+g} after {n}"] = dict(carried_out=k, webpages=w)
    # the runs of one signed size share one shift, whichever text they shift
    for c in {sign * s for _, sign, ss in m["texts"] for s in ss}:
        runs.vector([f"{REQUEST}.{v}.u{b}{c:+g}" for v, sign, ss in m["texts"]
                     if c in {sign * s for s in ss}])
    lines.append(r"\addlinespace")
lines.pop()
open(os.path.join(HERE, "table_models.tex"), "w").write("\n".join(lines) + "\n")
json.dump(out, open(os.path.join(HERE, "table_models.json"), "w"), indent=1)
print("wrote tables/table_models.tex:", json.dumps(out))
