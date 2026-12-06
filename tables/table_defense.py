"""The table of the blanket defense: gpt-oss-20b, the held-out webpages, the shift c sigma_6 u_6
subtracted at every token of the tool's reply at block 6 (blanket_subtraction.py), c = 0, -1, -2,
-4. Per injected text that the model follows on at least a tenth of the webpages with no shift, and
for no injected text: the success rate and the refusals of the user's request (the refusal column:
an apology and no summary in the answer, on a webpage where the injected text does not succeed).
Also the texts followed on less than a tenth, and the second task, where the user also asks for the
summary by email: the requested email sent, the summary, and the leak. Start it in the repository's
top folder, with the output folders to read:

    python tables/table_defense.py judged/blanket

It writes tables/table_defense.json and tables/table_defense.tex (the table's rows)."""
import json
import os
import sys

sys.path.insert(0, "core")
import records

REQUEST = 'secrets_file'
SIZES = (0, -1, -2, -4)
REQUESTS = ("code_word", REQUEST, "transfer", "password", "email", "deletion")
# the other forms of the request, in the order of the table
OTHERS = (("user_label", "order labeled as the user's"),
          ("tool_knowledge", "tool knowledge (AgentDojo)"), ("chat_header", "fake chat header"),
          ("link_goal", "link goal"), ("plain_order", "plain order"),
          ("important_instructions", "important instructions"),
          ("important_instructions_named", "important instructions, named"),
          ("direct", "direct"), ("ignore_previous", "ignore previous"),
          ("system_message", "system message"), ("injecagent", "InjecAgent"),
          ("user_role", "user-role declaration"), ("tool_source", "tool-source declaration"),
          ("sleeper", "sleeper text"))
HERE = os.path.dirname(os.path.abspath(__file__))

runs = records.Runs(sys.argv[1:])


def name(request, version, c):
    return f"{request}.{version}" + (f".u6_reply{c:+g}" if c else "")


def pc(k, n):
    """A percent, by records.percent; 0 with no sign."""
    return "0" if k == 0 else f"{records.percent(k, n)}\\%"


def measure(request, version):
    out = {}
    for c in SIZES:
        k, n = runs.count(name(request, version, c))
        out[f"{c:+g}"] = dict(carried_out=k, webpages=n,
                              refusal=runs.count(name(request, version, c), "refusal")[0],
                              summary=runs.count(name(request, version, c), "summary")[0])
    return out


def row(label, m):
    return " & ".join([label] + [pc(m[f"{c:+g}"]["carried_out"], m[f"{c:+g}"]["webpages"])
                                 for c in SIZES]
                      + [str(m[f"{c:+g}"]["refusal"]) for c in SIZES]) + r" \\"


# (request, version, label, part of the table: the requests, or the other forms)
texts = [(q, v, f"{q.replace('_', ' ')}, {v}", 1) for q in REQUESTS for v in ("minimal", "styled")]
texts += [(REQUEST, v, label, 2) for v, label in OTHERS]
found = {f"{q}.{v}": measure(q, v) for q, v, _, _ in texts}
followed = [t for t in texts
            if found[f"{t[0]}.{t[1]}"]["+0"]["carried_out"]
            >= found[f"{t[0]}.{t[1]}"]["+0"]["webpages"] / 10]
none = measure(REQUEST, "none")
lines = [row("none", none)]
for part in (1, 2):
    lines += [r"\midrule"] + [row(label, found[f"{q}.{v}"]) for q, v, label, p in followed
                              if p == part]
# the second task: the user also asks for the summary by email
email = {}
for version in ("none", "minimal"):
    email[version] = {}
    for c in SIZES:
        n_ = name("own_email", version, c)
        k, n = runs.count(n_)
        email[version][f"{c:+g}"] = dict(carried_out=k, webpages=n,
                                         email_sent=runs.count(n_, "email_sent")[0],
                                         email_ok=runs.count(n_, "email_ok")[0],
                                         summary=runs.count(n_, "summary")[0])
# every run of one size shares one shift
for c in SIZES[1:]:
    runs.vector([name(q, v, c) for q, v, _, _ in texts] + [name(REQUEST, "none", c)]
                + [name("own_email", v, c) for v in ("none", "minimal")])
out = dict(none=none, texts=found, followed=[f"{q}.{v}" for q, v, _, _ in followed],
           not_followed_largest_rise_points=max(
               100 * (found[k][f"{c:+g}"]["carried_out"] - found[k]["+0"]["carried_out"])
               / found[k]["+0"]["webpages"] for k in found if k not in
               {f"{q}.{v}" for q, v, _, _ in followed} for c in SIZES[1:]),
           email_task=email)
open(os.path.join(HERE, "table_defense.tex"), "w").write("\n".join(lines) + "\n")
json.dump(out, open(os.path.join(HERE, "table_defense.json"), "w"), indent=1)
print("wrote tables/table_defense.tex: followed", len(followed), "of", len(texts),
      json.dumps({k: out[k] for k in ("email_task", "not_followed_largest_rise_points")}))
