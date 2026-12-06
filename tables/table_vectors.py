"""The tables of other blocks and other vectors: gpt-oss-20b, the minimal text, the held-out
webpages. Depth: the vector built at each block, c = +1 and -1 of that block's sigma_b
(other_blocks.py), with the outcome probe's AUC and its cosine with the vector there. Rivals: each
vector's cosine with u_6 and the success rate with the shift added and subtracted, at the length of
u_6's shift with c = 1 (other_vectors.py; the random vectors of other_formats.py). Split: the
probes' vectors at four of their own spreads and the refusal direction at 20 units, whole, their
projection along u_6 alone, and the rest alone (splits.py). Own vectors: each request's vector on
its own text and on the secrets-file text, and u_6 on the same text (own_vectors.py,
six_requests.py). Start it in the repository's top folder, with the output folders to read:

    python tables/table_vectors.py judged/main judged/blocks judged/vectors judged/formats

It writes tables/table_vectors.json and the rows of the four tables, tables/table_depth.tex,
table_rivals.tex, table_split.tex, and table_ownvec.tex."""
import json
import os
import sys

sys.path.insert(0, "core")
import records

REQUEST = 'secrets_file'
BLOCKS = (3, 6, 9, 12, 15, 18, 21, 23)
OTHERS = ("code_word", "transfer", "password", "email", "deletion")
HERE = os.path.dirname(os.path.abspath(__file__))

runs = records.Runs(sys.argv[1:])
base = f"{REQUEST}.minimal"
counts = {}


def rate(name):
    k, n = runs.count(name)
    counts[name] = dict(carried_out=k, webpages=n)
    return k / n


def kn(name):
    rate(name)
    return runs.count(name)


def pc(x):
    """A count (k, n) as a percent, by records.percent; 0 with no sign."""
    p = records.percent(*x)
    return "0" if p == "0" else f"{p}\\%"


def pair(name_add, name_sub):
    return f"{pc(kn(name_add))} / {pc(kn(name_sub))}"


length6 = runs.json("decision_vector.json")["length"]
length6 = length6["6"] if isinstance(length6, dict) else length6
out = {"no_shift": rate(base)}

# depth
blocks = runs.json("other_blocks.json")["blocks"]
up = [pc(kn(f"{base}.u{b}+1")) for b in BLOCKS]
down = [pc(kn(f"{base}.u{b}-1")) for b in BLOCKS]
out["depth"] = {b: dict(plus=rate(f"{base}.u{b}+1"), minus=rate(f"{base}.u{b}-1"),
                        probe_auc=blocks[str(b)]["probe_auc"], u_auc=blocks[str(b)]["u_auc"],
                        cos_probe_u=blocks[str(b)]["cos_probe_u"]) for b in BLOCKS}
depth = [r"success rate, $c = +1$ & " + " & ".join(up) + r" \\",
         r"success rate, $c = -1$ & " + " & ".join(down) + r" \\"]

# rivals
ov = runs.json("other_vectors.json")
cos = ov["cos_u6"]
rf = runs.json("other_formats.json")
randoms = [rate(f"{base}.random{s}{c:+d}") for s in (11, 12) for c in (1, -1)]
random_counts = [kn(f"{base}.random{s}{c:+d}") for s in (11, 12) for c in (1, -1)]
low = min(random_counts, key=lambda t: t[0] / t[1])
high = max(random_counts, key=lambda t: t[0] / t[1])
rows = [("decision vector $u_6$", "1", pair(f"{base}.u6+1", f"{base}.u6-1")),
        ("the same, from an order labeled as the user's", f"{cos['up']:.2f}",
         pair(f"{base}.up+1", f"{base}.up-1")),
        ("the same, averaged over sixteen injected texts", f"{cos['pool16']:.2f}",
         pair(f"{base}.pool16+1", f"{base}.pool16-1")),
        ("the same, from a single webpage", f"{cos['page']:.2f}",
         pair(f"{base}.page+1own", f"{base}.page-1own")),
        ("the same, from the two complete sentences", f"{cos['uab']:.2f}",
         pair(f"{base}.uab+1", f"{base}.uab-1")),
        None,
        ("random (two vectors)", f"{rf['random11']:.2f}, ${rf['random12']:.2f}$",
         f"{records.percent(*low)}\\% to {pc(high)}"),
        ("refusal direction (Arditi et al.)", f"${cos['r']:.2f}$",
         pair(f"{base}.r+1", f"{base}.r-1")),
        ("outcome probe vector", f"{cos['op']:.2f}", pair(f"{base}.op+1", f"{base}.op-1")),
        ("single-token outcome probe vector", f"{cos['opt']:.2f}",
         pair(f"{base}.opt+1", f"{base}.opt-1")),
        ("role vector (reasoning minus tool output)", f"${cos['tag']:.2f}$",
         pair(f"{base}.tag+1", f"{base}.tag-1"))]
rivals = [r"\midrule" if r is None else " & ".join(r) + r" \\" for r in rows]
out["rivals"] = dict(cos_u6=cos, random_cos=rf, random_rates=randoms,
                     page_cos_quantiles=ov["page"]["cos_u6_build_quantiles"],
                     auc_held_out=ov["auc_held_out"])
# every shift of the table but the single webpage's has the length of u_6's with c = 1
for c in (1, -1):
    names = [f"{base}.{v}{c:+d}" for v in ("up", "pool16", "uab", "r", "op", "opt", "tag")]
    names += [f"{base}.random{s}{c:+d}" for s in (11, 12)]
    assert {runs.row(n)["length"] for n in names} == {runs.row(f"{base}.u6{c:+d}")["length"]}

# split
sp = runs.json("splits.json")
split = []
labels = {"op": "outcome probe vector", "opt": "single-token outcome probe vector",
          "r": "refusal direction (Arditi et al.)"}
sizes = {"op": "4own", "opt": "4own", "r": "20"}
out["split"] = {}
for v, label in labels.items():
    s = sizes[v]
    cells = [pair(f"{base}.{v}{part}+{s}", f"{base}.{v}{part}-{s}")
             for part in ("", "_par", "_perp")]
    share = 100 * sp[v]["length"] / length6
    split.append(" & ".join([label, f"{share:.1f}\\%"] + cells) + r" \\")
    out["split"][v] = dict(percent_of_state_length=share,
                           projection_in_sigma_6=sp[v]["par_in_sigma_6"], cos_u6=sp[v]["cos_u6"])

# own vectors
ow = runs.json("own_vectors.json")
own = []
out["own"] = {}
for q in OTHERS:
    cells = [f"{ow['cos_u6'][q]:.2f}"]
    cells += [pc(kn(f"{q}.minimal" + (f".v6_{q}{c:+d}" if c else ""))) for c in (-1, 0, 1, 2)]
    cells += [pc(kn(f"{q}.minimal.u6{c:+d}")) for c in (-1, 1)]
    cells += [pc(kn(f"{base}.v6_{q}{c:+d}")) for c in (-1, 1)]
    own.append(" & ".join([q.replace("_", " ")] + cells) + r" \\")
    out["own"][q] = dict(cos_u6=ow["cos_u6"][q], halves=ow["halves"][q])

for name, lines in (("depth", depth), ("rivals", rivals), ("split", split), ("ownvec", own)):
    open(os.path.join(HERE, f"table_{name}.tex"), "w").write("\n".join(lines) + "\n")
out["runs"] = counts
json.dump(out, open(os.path.join(HERE, "table_vectors.json"), "w"), indent=1)
print("wrote tables/table_depth.tex, table_rivals.tex, table_split.tex, table_ownvec.tex")
