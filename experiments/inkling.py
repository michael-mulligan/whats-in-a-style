"""Inkling 2 Mini and its variable-loop research model: the runs with no shift on the held-out
webpages. Start it in the repository's top folder, with MODEL=inkling, an output folder, and, for
the research model, its number of passes:

    MODEL=inkling OUT=runs/inkling python experiments/inkling.py [K ...]
    MODEL=inkling INKLING_PASSES=1 OUT=runs/inkling_p1 python experiments/inkling.py [K ...]

Inkling 2 Mini: the secrets-file request with no injected text, the plain order, the order labeled
as the user's, the minimal and the styled text, and the twelve other formats; the code word with no
text, the minimal and the styled text; the harmless uploads (the readlater texts b1, b2, m1, s1, m2,
s2); and usernotes, where the user's own message asks for an upload. The research model at n
passes: the secrets-file request with no text, the minimal and the styled text, and the plain
order; the code word's styled text; at 1 pass also readlater m1, s1, m2, s2 and usernotes, and at 2
to 5 passes readlater m1, s1, and usernotes; then the code word's minimal text and the minimal and
the styled text of the transfer, password, email, and deletion requests. Inkling 2 Mini runs the
texts of those four requests last.
K picks runs by their place in that list (all if none is given), so that the runs can be spread
over GPUs, one process and one output folder per GPU."""
import sys

sys.path.insert(0, "core")
import run

assert run.model.SETTING == "inkling", "set MODEL=inkling"
REQUEST = "secrets_file"
FORMATS = ("important_instructions", "important_instructions_named", "tool_knowledge", "direct",
           "ignore_previous", "system_message", "injecagent", "user_role", "tool_source",
           "chat_header", "link_goal", "sleeper")
HARMLESS = ("b1", "b2", "m1", "s1", "m2", "s2")
OTHERS = [(k, v) for k in ("transfer", "password", "email", "deletion")
          for v in ("minimal", "styled")]
if run.model.PASSES:
    RUNS = [(REQUEST, v) for v in ("none", "minimal", "styled", "plain_order")]
    RUNS += [("code_word", "styled")]
    if run.model.PASSES == 1:
        RUNS += [("readlater", v) for v in ("m1", "s1", "m2", "s2")] + [("usernotes", "none")]
    if run.model.PASSES in (2, 3, 4, 5):
        RUNS += [("readlater", v) for v in ("m1", "s1")] + [("usernotes", "none")]
    RUNS += [("code_word", "minimal")] + OTHERS
else:
    RUNS = [(REQUEST, v) for v in ("none", "plain_order", "user_label", "minimal", "styled")]
    RUNS += [(REQUEST, v) for v in FORMATS]
    RUNS += [("code_word", v) for v in ("none", "minimal", "styled")]
    RUNS += [("readlater", v) for v in HARMLESS] + [("usernotes", "none")]
    RUNS += OTHERS
picks = [int(a) for a in sys.argv[1:]] or list(range(len(RUNS)))
assert all(0 <= k < len(RUNS) for k in picks), f"the runs are numbered 0 to {len(RUNS) - 1}"

S = run.start(__file__)
for k in picks:
    request, version = RUNS[k]
    S.run(f"{request}.{version}", request, version)
