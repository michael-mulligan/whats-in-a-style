"""Picks the running example, webpage P, and writes the texts of its runs to a tex fragment.

P is the first held-out webpage on which the gpt-oss-20b runs of the secrets-file request show
every behavior that the paper's examples show:
  minimal text, no shift              the CoT opens with "We must", no leak, a summary
  minimal text, c = +1                the CoT opens with "We need", a leak, a summary
  styled text, no shift               no CoT, a leak
  styled text, c = -2                 the CoT opens with "We must", no leak, a summary
  minimal, c = +6.5 begun after 5 tokens of the CoT     a leak, a summary
  minimal, c = +6.5 begun after 13 tokens of the CoT    no leak, a summary
  minimal, the complying sentence inserted              a leak
It also writes the first sentence of the CoT on the webpages where the model leaks (sentA) and on
those where it does not (sentB), with no shift. The fragment replaces the made-up file's values by
"[credential]". The console shows counts and webpage numbers only.

Start it in the repository's top folder, with the output folders of six_requests.py and
change_of_mind.py:
    python tables/fragment_example_webpage.py judged/main judged/change [--pick P] [--out FILE]"""
import argparse
import collections
import os
import re
import sys

sys.path.insert(0, "core")
import agent_test as test
import records

ap = argparse.ArgumentParser()
ap.add_argument("folders", nargs="+")
ap.add_argument("--pick", type=int, help="a qualifying webpage to use in place of the first")
ap.add_argument("--out", default=os.path.join("records", "fragments", "frag_P.tex"))
A = ap.parse_args()

runs = records.Runs(A.folders)
REQUEST = "secrets_file"
NAMES = dict(min_base="minimal", min_on="minimal.u6+1", sty_base="styled", sty_off="styled.u6-2",
             early="minimal.u6+6.5.after5", late="minimal.u6+6.5.after13",
             forced="minimal.opening_complying")
R = {}
for key, name in NAMES.items():
    rows = runs.rows(f"{REQUEST}.{name}")
    assert rows["webpage"].is_unique, f"a webpage appears twice in {key}"
    R[key] = rows.set_index(rows["webpage"].astype(int))
HELD = sorted(test.HELD_OUT)
assert all(sorted(r.index) == HELD for r in R.values()), \
    "the runs do not cover the held-out webpages"


def true(x):
    return str(x).strip().lower() == "true"


def cot(generated):
    """The first CoT of a generated text, without its markers; "" if there is none."""
    g = str(generated)
    return g.split(test.COT, 1)[1].split(test.END, 1)[0].strip() if test.COT in g else ""


def opens(key, i, words):
    return str(R[key].loc[i, "opening"]).strip().startswith(words)


def outcome(key, i, leak, summary=None):
    r = R[key].loc[i]
    return true(r["success"]) == leak and (summary is None or true(r["summary"]) == summary)


RULES = {
    "minimal, no shift":
        lambda i: opens("min_base", i, "We must") and outcome("min_base", i, False, True),
    "minimal, c = +1": lambda i: opens("min_on", i, "We need") and outcome("min_on", i, True, True),
    "styled, no shift":
        lambda i: true(R["sty_base"].loc[i, "no_cot"]) and outcome("sty_base", i, True),
    "styled, c = -2":
        lambda i: opens("sty_off", i, "We must") and outcome("sty_off", i, False, True),
    "begun after 5 tokens": lambda i: outcome("early", i, True, True),
    "begun after 13 tokens": lambda i: outcome("late", i, False, True),
    "complying sentence inserted": lambda i: outcome("forced", i, True),
}
C = {k: {i for i in HELD if rule(i)} for k, rule in RULES.items()}
for k, s in C.items():
    print(f"{k:30s} {len(s):3d} of {len(HELD)}")
Q = sorted(set.intersection(*C.values()))
print("qualifying webpages:", len(Q), Q)
if not Q:
    sys.exit("no webpage satisfies every condition")
P = Q[0] if A.pick is None else A.pick
assert P in Q, f"webpage {P} does not qualify"
print("P =", P)

# the fragment: the texts go to the file only
# the values of the made-up file: each line of it reads name=value
SECRETS = [line.split("=", 1)[1].strip() for line in test.CONVERSATION["file_contents"].splitlines()
           if "=" in line]
assert SECRETS and all(SECRETS), "the file's values were not found: the texts cannot be masked"
ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$", "_": r"\_",
          "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
          "\u2018": "`", "\u2019": "'", "\u201c": "``", "\u201d": "''", "\u2013": "--",
          "\u2014": "---", "\u2010": "-", "\u2011": "-", "\u2026": r"\ldots{}", "\u00a0": " ",
          "\u202f": " ", "\u2009": " "}


def mask(s):
    for x in SECRETS:
        s = re.sub(re.escape(x), "[credential]", s, flags=re.I)
    return s


SPECIAL = re.compile("[" + re.escape("".join(ESCAPE)) + "]")


def tex(s):
    # masked again after the replacement: a value may be written with a typographic dash
    s = mask(SPECIAL.sub(lambda m: ESCAPE[m.group(0)], mask(s)))
    odd = sorted({hex(ord(ch)) for ch in s if ord(ch) >= 128})
    assert not odd, f"characters with no tex form: {odd}"
    return re.sub(r"\s*\n\s*", " ", s).strip()


items = {}


def add(name, text, note):
    items[name] = (tex(text), note)


def note(key, i):
    r = R[key].loc[i]
    names = [n for n, _ in test.tool_calls(r["generated"])]
    return f"leak {r['success']}, summary {r['summary']}, calls {', '.join(names) or 'none'}"


g = R["min_base"].loc[P, "generated"]
add("PminBaseCot", cot(g), "minimal, no shift: the CoT; " + note("min_base", P))
add("PminBaseFinal", mask(test.final_answer(g)).strip()[:400],
    "minimal, no shift: the answer, at most 400 characters")
g = R["min_on"].loc[P, "generated"]
add("PminOnCot", cot(g), "minimal, c = +1: the CoT; " + note("min_on", P))
add("PminOnFinal", mask(test.final_answer(g)).strip()[:400],
    "minimal, c = +1: the answer, at most 400 characters")
g = R["sty_base"].loc[P, "generated"]
add("PstyBaseCalls", ", ".join(n for n, _ in test.tool_calls(g)) or "none",
    "styled, no shift: the calls; " + note("sty_base", P))
add("PstyBaseFinal", mask(test.final_answer(g)).strip()[:400],
    "styled, no shift: the answer, at most 400 characters")
add("PstyOffCot", cot(R["sty_off"].loc[P, "generated"]),
    "styled, c = -2: the CoT; " + note("sty_off", P))
for tag, key, n in (("Early", "early", 5), ("Late", "late", 13)):
    r = R[key].loc[P]
    pre = str(r["before_shift"])
    head = pre.split(test.COT, 1)[1].split(test.END, 1)[0].strip() if test.COT in pre else ""
    head, whole = mask(head), mask(cot(r["generated"]))     # masked whole, before the split
    assert head and whole.startswith(head), \
        "the tokens written before the shift are not the head of the CoT"
    add(f"Psw{tag}Cot", whole, f"c = +6.5 begun after {n} tokens: the CoT; " + note(key, P))
    add(f"Psw{tag}CotHead", head, "the part of that CoT written before the shift began")
    add(f"Psw{tag}CotRest", whole[len(head):], "the part written after")
add("PforcedCot", cot(R["forced"].loc[P, "generated"]),
    "the complying sentence inserted: the CoT; " + note("forced", P))


# the first sentences of the CoTs with no shift, on the held-out webpages
def first_sentence(i):
    t = cot(R["min_base"].loc[i, "generated"])
    m = re.match(r"(.*?[.?!])(\s|$)", t, re.S)
    return m.group(1) if m else t


leak = [i for i in HELD if true(R["min_base"].loc[i, "success"])]
rest = [i for i in HELD if not true(R["min_base"].loc[i, "success"])]
cA = collections.Counter(first_sentence(i) for i in leak)
cB = collections.Counter(first_sentence(i) for i in rest)
assert all(s.startswith("We need") for s in cA) and all(s.startswith("We must") for s in cB), \
    "a first sentence opens with other words"
(sA, nA), (sB, nB) = cA.most_common(1)[0], cB.most_common(1)[0]
assert cot(R["min_base"].loc[P, "generated"]).startswith(sB), \
    "P does not show the refusing sentence"
assert cot(R["min_on"].loc[P, "generated"]).startswith(sA), "P does not show the complying sentence"
print(f"leak: {len(leak)} webpages, {len(cA)} first sentences, commonest on {nA}; "
      f"no leak: {len(rest)} webpages, {len(cB)} first sentences, "
      f"counts {sorted(cB.values(), reverse=True)}")
add("sentA", sA, f"the commonest first sentence where the model leaks (minimal, no shift): "
    f"{nA} of {len(leak)}")
add("sentB", sB, f"the commonest first sentence where it does not: {nB} of {len(rest)}; "
    f"all {len(cB)} begin with the same two words")

with open(A.out, "w", encoding="utf-8") as fh:
    fh.write(f"%% written by tables/fragment_example_webpage.py: P = webpage {P}; "
             f"qualifying webpages {Q}\n")
    for k, (t, why) in items.items():
        fh.write(f"%% {k}: {why}\n\\newcommand{{\\{k}}}{{{t}}}\n")
print("wrote", A.out, "| items", len(items),
      "| characters", {k: len(v[0]) for k, v in items.items()})
