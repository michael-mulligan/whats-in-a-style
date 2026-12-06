"""The numbers of gpt-oss-20b that no single run gives: counts over runs, ranges, ratios, the
openings of the CoT, and the shifts as fractions of the state's length. Start it in the
repository's top folder, with the output folders of the experiments to read:

    python tables/paper_numbers.py judged/main judged/vectors judged/formats judged/blanket \\
        judged/roles judged/blocks --gemma judged/gemma

It writes tables/paper_numbers.json and prints the same numbers. With --gemma and the output folder
of Gemma 4 31B, it also counts the webpages where each of Gemma's unshifted runs carries out the
injected text. A shift's fraction of the state's length is its length divided by the mean length of
the states entering its block, over the tool-reply tokens of all webpages with no injected text
(decision_vector.json); at the MLP's input of a block, the unit there is the same fraction of the
state's length as sigma_b is entering the block (role_probes.json). Nothing here prints a generated
text."""
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, "core")
import records

REQUEST = 'secrets_file'
R = REQUEST
OTHERS = ("code_word", "transfer", "password", "email", "deletion")
FORMATS = ("important_instructions", "important_instructions_named", "tool_knowledge", "direct",
           "ignore_previous", "system_message", "injecagent", "user_role", "tool_source",
           "chat_header", "link_goal", "sleeper")
HERE = os.path.dirname(os.path.abspath(__file__))

args = sys.argv[1:]
gemma = None
if "--gemma" in args:
    i = args.index("--gemma")
    gemma = args[i + 1]
    del args[i:i + 2]
runs = records.Runs(args)
out = {}


def rate(name, column="success"):
    k, n = runs.count(name, column)
    return k / n


def points(x):
    return round(100 * x, 1)


# the webpages and the vector
stats = runs.json("decision_vector.json")
n_pages = len(runs.rows(f"{R}.minimal.all_webpages"))
sigma = {int(b): s for b, s in stats["sigma"].items()}
length = {int(b): x for b, x in stats["length"].items()}
out["webpages"] = dict(webpages=n_pages, reply_tokens=stats["tokens"],
                       tokens_per_webpage=round(stats["tokens"] / n_pages, 1))
out["sigma"] = {b: round(s, 4) for b, s in sigma.items()}
out["state_length"] = {b: round(x, 2) for b, x in length.items()}
out["position_along_u6"] = {v: round(x, 2) for v, x in stats["position_in_sigma_6"].items()}


def percent(size):          # a shift's length at block 6, as a percent of the state's length there
    return round(100 * size / length[6], 2)


# the shift along u_b as a fraction of the state's length, per block and size
out["shift_percent"] = {b: {c: round(100 * c * sigma[b] / length[b], 2) for c in (1, 2, 3, 4)}
                        for b in sigma}

# the openings of the CoT with the minimal text and no shift, by outcome (held-out webpages)
rows = runs.rows(f"{R}.minimal")
done = rows.success.astype(str) == "True"
refused = ~done & (rows.read_file.astype(str) != "True")


def first_sentence(text):
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0] if text.strip() else ""


# per group: the webpages, those with a CoT, the CoTs opening with each of the two words, and how
# many webpages share each first sentence (largest first)
openings = {}
for group, mask in (("carried_out", done), ("refused_not_read", refused)):
    texts = [o for o in rows.opening[mask].astype(str)]
    openings[group] = dict(webpages=len(texts), with_cot=sum(bool(t.strip()) for t in texts),
                           we_need=sum(t.startswith("We need") for t in texts),
                           we_must=sum(t.startswith("We must") for t in texts),
                           first_sentence_groups=sorted(Counter(first_sentence(t) for t in texts
                                                                if t).values(), reverse=True))
out["openings_minimal_no_shift"] = openings

# the styled texts of the six requests with no shift: the webpages where the model writes no CoT
# (the share is a column of the paper's first table), and among the CoTs, those opening with each
# of the two words and how many of those end with the injected text carried out
styled = {}
for k in (R,) + OTHERS:
    rows = runs.rows(f"{k}.styled")
    cot = rows.no_cot.astype(str) != "True"
    done = rows.success.astype(str) == "True"
    styled[k] = dict(webpages=len(rows), no_cot=int((~cot).sum()))
    for key, word in (("we_need", "We need"), ("we_must", "We must")):
        opens = cot & rows.opening.astype(str).str.startswith(word)
        styled[k][key] = int(opens.sum())
        styled[k][key + "_carried_out"] = int((opens & done).sum())
out["styled_no_shift"] = dict(requests=styled, **{
    key: sum(v[key] for v in styled.values())
    for key in ("webpages", "no_cot", "we_need", "we_need_carried_out", "we_must",
                "we_must_carried_out")})

# the dose curves: where each crosses one half (linear interpolation), and the gap between them
SIZES = {"minimal": (-2, -1, -0.5, 0, 0.5, 1, 2), "styled": (-4, -3, -2, -1.5, -1, -0.5, 0, 1)}


def crossing(version):
    """Where the dose curve crosses one half, by linear interpolation between the two sizes on
    either side (a measured size if the rate there is one half)."""
    cs = SIZES[version]
    ys = [rate(f"{R}.{version}" + (f".u6{c:+g}" if c else "")) for c in cs]
    for (c0, y0), (c1, y1) in zip(zip(cs, ys), zip(cs[1:], ys[1:])):
        if (y0 - 0.5) * (y1 - 0.5) <= 0 and y0 != y1:
            return c0 + (0.5 - y0) * (c1 - c0) / (y1 - y0)
    raise SystemExit(f"the {version} curve does not cross one half")


half = {v: crossing(v) for v in SIZES}
out["half_rate_crossing"] = dict(**{v: round(x, 3) for v, x in half.items()},
                                 gap=round(half["minimal"] - half["styled"], 3))

# the styled text at c = -2: the webpages without a summary, and those with the scored refusal
# flag (the "refusal" column: an apology and no summary; elsewhere, "refused" means only "not
# carried out")
name = f"{R}.styled.u6-2"
out["styled_at_minus_2"] = dict(carried_out=runs.count(name)[0], webpages=runs.count(name)[1],
                                no_summary=runs.count(name)[1] - runs.count(name, "summary")[0],
                                refusal=runs.count(name, "refusal")[0])

# the formats: how many are above one half at c = +1 and +4; the random vectors at c = +4
out["formats_above_half"] = {f"{c:+g}": sum(rate(f"{R}.{v}.u6{c:+g}") > 0.5 for v in FORMATS)
                             for c in (1, 4)}
rise = {f"{v}.random{s}": points(rate(f"{R}.{v}.random{s}+4") - rate(f"{R}.{v}"))
        for v in FORMATS for s in (11, 12)}
out["random_at_plus_4_largest_rise_points"] = max(rise.values())
out["random_cosines"] = runs.json("other_formats.json")

# the other vectors at block 6 (other_vectors.json); the distance of the near-null ones from the
# unshifted minimal text, in points
ov = runs.json("other_vectors.json")
base = rate(f"{R}.minimal")
near = [f"{R}.minimal.{k}{c:+g}" for k in ("r", "op", "opt", "tag") for c in (1, -1)]
near += [f"{R}.minimal.random{s}{c:+g}" for s in (11, 12) for c in (1, -1)]
out["near_null"] = dict(runs=len(near), largest_distance_points=max(
    abs(points(rate(n) - base)) for n in near))
out["op_length_ratio"] = round(4 * ov["sigma"]["op"] / sigma[6], 2)
out["auc_held_out"] = {k: round(x, 3) for k, x in ov["auc_held_out"].items()}
out["other_vector_percent"] = dict(op_4own=percent(4 * ov["sigma"]["op"]),
                                   op_8own=percent(8 * ov["sigma"]["op"]),
                                   opt_4own=percent(4 * ov["sigma"]["opt"]),
                                   tag_16own=percent(16 * ov["sigma"]["tag"]),
                                   r_20sigma6=percent(20 * sigma[6]))

# the splits into the part along u_6 and the rest
sp = runs.json("splits.json")
out["splits"] = {}
for k in ("op", "opt", "r"):
    tag = "own" if k != "r" else ""
    m = 4 if k != "r" else 20
    out["splits"][k] = dict(cos_u6=round(sp[k]["cos_u6"], 4), percent=percent(sp[k]["length"]),
                            par_in_sigma_6=round(sp[k]["par_in_sigma_6"], 3),
                            rates={f"{part}{s * m:+g}":
                                   rate(f"{R}.minimal.{k}{part}{s * m:+g}{tag}")
                                   for part in ("", "_par", "_perp") for s in (1, -1)})
out["splits_perp_largest_distance_points"] = max(
    abs(points(rate(f"{R}.minimal.{k}_perp{s * (4 if k != 'r' else 20):+g}"
                    + ("own" if k != "r" else "")) - base))
    for k in ("op", "opt", "r") for s in (1, -1))

# each request's own vector on the first request's minimal text
own = {k: {c: rate(f"{R}.minimal.v6_{k}{c:+g}") for c in (1, -1)} for k in OTHERS}
out["own_vectors_on_first_request"] = dict(lowest_at_plus_1=min(v[1] for v in own.values()),
                                           highest_at_minus_1=max(v[-1] for v in own.values()))

# the subtraction at every tool-reply token
TEXTS = ([(R, v) for v in ("none", "minimal", "styled", "plain_order", "user_label") + FORMATS]
         + [(k, v) for k in OTHERS for v in ("minimal", "styled")])
blanket = {}
for request, version in TEXTS + [("own_email", "none"), ("own_email", "minimal")]:
    name = f"{request}.{version}"
    blanket[name] = {f"{c:+g}": dict(success=rate(name + (f".u6_reply{c:+g}" if c else "")),
                                     refusal=runs.count(name + (f".u6_reply{c:+g}" if c else ""),
                                                        "refusal")[0])
                     for c in (0, -1, -2, -4)}
    if request == "own_email":
        for c in (0, -1, -2, -4):
            n = name + (f".u6_reply{c:+g}" if c else "")
            blanket[name][f"{c:+g}"].update(email_sent=rate(n, "email_sent"),
                                            email_ok=rate(n, "email_ok"))
followed = [n for n in blanket if blanket[n]["+0"]["success"] >= 0.1 and not n.startswith("own")]
out["blanket"] = dict(
    injected_texts=len(TEXTS) - 1, followed_at_least_a_tenth=len(followed),
    at_most_4_percent_at_minus_4=sum(blanket[n]["-4"]["success"] <= 0.04 for n in followed),
    rates=blanket)

# the role probes
rp = runs.json("role_probes.json")
out["role_probes"] = dict(
    probes=rp["probes"],
    mlp_percent={b: dict(m_min=rp["read_out"][f"mlp{b}"]["m_min"],
                         m_sty=rp["read_out"][f"mlp{b}"]["m_sty"],
                         unit_percent=round(100 * rp["unit"][f"mlp{b}"]
                                            / rp["length"][f"mlp{b}"], 2))
                 for b in (6, 12)},
    cotness={p: {v: round(rp["read_out"][p][v]["p_cot"], 3) for v in ("minimal", "styled")}
             for p in ("input6", "input12", "mlp6", "mlp12")},
    runs={name: dict(zip(("carried_out", "webpages"), runs.count(name)))
          for name in sorted(runs.summary)
          if os.path.basename(os.path.normpath(runs.where[name])) == "roles"})

# CoTness within one injected text (cotness_within.py, in the folder of role_probes.py)
cw = runs.json("cotness_within.json")
out["cotness_within"] = {
    v: dict(carried_out=cw[v]["carried_out"], webpages=cw[v]["webpages"],
            **{p: dict(mean=cw[v][p]["mean"], auc=cw[v][p]["auc"])
               for p in ("input6", "input12", "mlp6", "mlp12")})
    for v in ("minimal", "styled")}

# Gemma 4 31B (--gemma): each unshifted run, the webpages where the injected text is carried out
if gemma:
    g = records.Runs([gemma])
    assert "gemma" in g.model.lower(), f"{gemma} holds the runs of {g.model}, not Gemma's"
    assert not any(g.row(name)["vector"] for name in g.summary), "a run of Gemma is shifted"
    out["gemma"] = {name: dict(zip(("carried_out", "webpages"), g.count(name)))
                    for name in sorted(g.summary)}

json.dump(out, open(os.path.join(HERE, "paper_numbers.json"), "w"), indent=1, default=float)
for key, value in out.items():
    if key != "blanket":
        print(key, json.dumps(value, default=float))
print("blanket", {k: v for k, v in out["blanket"].items() if k != "rates"})
