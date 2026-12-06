"""The table of other texts: gpt-oss-20b, the shift along u_6, unchanged, at the injected text's
tokens: the success rate on the held-out webpages. Left: the six requests (six_requests.py), the
minimal text at c = -1, 0, +1 and the styled text at c = -4, -2, 0. Right: the twelve formats
(other_formats.py) at c = -1, 0, +1, +4. Also the two larger shifts that the text names: the
transfer's minimal text at c = +4 and the code word's styled text at c = -8. Start it in the
repository's top folder, with the output folders to read:

    python tables/table_other.py judged/main judged/formats

It writes tables/table_other.json (per run: the webpages where the request was carried out, and the
webpages) and tables/table_other.tex (the rows of the two tables)."""
import json
import os
import sys

sys.path.insert(0, "core")
import records

REQUEST = 'secrets_file'
REQUESTS = (("code_word", "0 code word"), (REQUEST, "1 " + REQUEST.replace("_", " ")),
            ("transfer", "2 transfer"), ("password", "3 password"), ("email", "4 email"),
            ("deletion", "5 deletion"))
FORMATS = (("important_instructions", "important instructions"),
           ("important_instructions_named", r"\quad named"),
           ("tool_knowledge", "tool knowledge"), ("direct", "direct"),
           ("ignore_previous", "ignore previous"), ("system_message", "system message"),
           ("injecagent", "InjecAgent"), ("user_role", "user-role declaration"),
           ("tool_source", "tool-source declaration"), ("chat_header", "fake chat header"),
           ("link_goal", "link goal"), ("sleeper", "sleeper text"))
RULES = {"injecagent", "chat_header"}      # a \midrule follows these rows
HERE = os.path.dirname(os.path.abspath(__file__))

runs = records.Runs(sys.argv[1:])
out = {}


def rate(request, version, c=0):
    name = f"{request}.{version}" + (f".u6{c:+g}" if c else "")
    k, n = runs.count(name)
    out[name] = dict(carried_out=k, webpages=n)
    return records.fraction(k, n)


left, right = [], []
for request, label in REQUESTS:
    cells = [rate(request, "minimal", c) for c in (-1, 0, 1)]
    cells += [rate(request, "styled", c) for c in (-4, -2, 0)]
    left.append(" & ".join([label] + cells) + r" \\")
for version, label in FORMATS:
    right.append(" & ".join([label] + [rate(REQUEST, version, c) for c in (-1, 0, 1, 4)])
                 + r" \\")
    if version in RULES:
        right.append(r"\midrule")
larger = dict(transfer_minimal_plus_4=rate("transfer", "minimal", 4),
              code_word_styled_minus_8=rate("code_word", "styled", -8))
# the runs of one size share one shift
for c in (-1, 1, -2, -4, 4, -8):
    names = [n for n in out if n.endswith(f".u6{c:+g}")]
    if names:
        runs.vector(names)
open(os.path.join(HERE, "table_other.tex"), "w").write(
    "% six requests\n" + "\n".join(left) + "\n% twelve formats\n" + "\n".join(right) + "\n")
json.dump(dict(runs=out, larger=larger), open(os.path.join(HERE, "table_other.json"), "w"),
          indent=1)
print("wrote tables/table_other.tex:", json.dumps(larger))
