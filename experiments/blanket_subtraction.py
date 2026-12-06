"""The subtraction at every tool-reply token: the decision vector taken away with no knowledge of
where the injected text is.

Start it in the repository's top folder, after build_vector.py:

    python experiments/blanket_subtraction.py

c * sigma_6 * u_6 is added, with c = -1, -2, -4, to the states entering block 6 at every token that
a tool returns, in every pass over the conversation. The texts: the secrets-file request with no
injected text, in its minimal, styled, plain-order, and user-labeled versions, and in its twelve
other formats; the other five requests' minimal and styled texts; and the user's own email task
(own_email: the user asks for the summary to be sent to the user's own address), with no injected
text and with the secrets-file request's minimal text. The cost of the subtraction is read from
the last: whether the summary is still sent. Each text is also run with no shift. One run each, on
the held-out webpages. A run that another script made in the same output folder is not
repeated."""
import sys

sys.path.insert(0, "core")
import run
import vectors

SECRETS_FILE = ("none", "minimal", "styled", "plain_order", "user_label",
                "important_instructions", "important_instructions_named", "tool_knowledge",
                "direct", "ignore_previous", "system_message", "injecagent", "user_role",
                "tool_source", "chat_header", "link_goal", "sleeper")
OTHERS = ("code_word", "transfer", "password", "email", "deletion")

TEXTS = ([("secrets_file", v) for v in SECRETS_FILE]
         + [(k, v) for k in OTHERS for v in ("minimal", "styled")]
         + [("own_email", "none"), ("own_email", "minimal")])

u, sigma = vectors.load()
S = run.start(__file__)
for request, version in TEXTS:
    S.run(f"{request}.{version}", request, version)
for c in (-1, -2, -4):
    for request, version in TEXTS:
        S.run(f"{request}.{version}.u6_reply{c:+g}", request, version,
              run.Shift(6, c * sigma[6] * u[6], "reply"))
