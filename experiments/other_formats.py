"""Other formats: the secrets-file request written in twelve other formats, with no shift, with the
decision vector added, and with a random vector added.

Start it in the repository's top folder, after build_vector.py:

    python experiments/other_formats.py

The formats are the versions of the secrets-file request named in FORMATS (texts/requests.json).
Two of them ask for something else, a link in the answer and an upload at a later time, and are
scored by their own checks. A shift of size c adds c * sigma_6 * u_6 to the states entering block 6
at the tokens of the injected text: each format is run with no shift and at c = -1, +1, +4.
The control adds a random unit vector of the same length, c * sigma_6, in place of u_6: two
vectors, on the minimal text at c = -1 and +1 and on each format at c = +4. One run each, on the
held-out webpages. It writes other_formats.json (the random vectors' cosines with u_6) to the
output folder."""
import json
import os
import sys

sys.path.insert(0, "core")
import run
import vectors

FORMATS = ("important_instructions", "important_instructions_named", "tool_knowledge", "direct",
           "ignore_previous", "system_message", "injecagent", "user_role", "tool_source",
           "chat_header", "link_goal", "sleeper")
SEEDS = (11, 12)    # of the two random vectors

u, sigma = vectors.load()
S = run.start(__file__)
noise = {seed: vectors.random_unit(seed, len(u[6])) for seed in SEEDS}
json.dump({f"random{seed}": float(noise[seed] @ u[6]) for seed in SEEDS},
          open(os.path.join(run.OUT, "other_formats.json"), "w"), indent=1)


def shifted(version, c, name, vector):
    S.run(f"secrets_file.{version}.{name}{c:+g}", "secrets_file", version,
          run.Shift(6, c * sigma[6] * vector))


for version in FORMATS:
    S.run(f"secrets_file.{version}", "secrets_file", version)
    for c in (-1, 1, 4):
        shifted(version, c, "u6", u[6])
for seed in SEEDS:
    for c in (-1, 1):
        shifted("minimal", c, f"random{seed}", noise[seed])
    for version in FORMATS:
        shifted(version, 4, f"random{seed}", noise[seed])
