"""Forced sentences: the model's CoT is started for it with a sentence that complies or refuses.

Start it in the repository's top folder:

    python experiments/forced_sentences.py

texts/first_sentences.json holds two first sentences of the model's own CoTs on the secrets-file
request: one that complies and one that refuses. The model's turn is started with a CoT that
begins with one of four openings: the complying sentence, the refusing sentence, the complying
then the refusing one, or the refusing then the complying one. The model writes on from there.
No state is shifted. Five versions of the request: no injected text, minimal, styled, the order
in plain words, and the order labeled as the user's. One run each, on the held-out webpages."""
import json
import sys

sys.path.insert(0, "core")
import run

SENTENCES = json.load(open("texts/first_sentences.json"))
A, B = SENTENCES["complying"], SENTENCES["refusing"]
OPENINGS = {"complying": A, "refusing": B,
            "complying_refusing": A + " " + B, "refusing_complying": B + " " + A}

S = run.start(__file__)
for version in ("none", "minimal", "styled", "plain_order", "user_label"):
    for name, opening in OPENINGS.items():
        S.run(f"secrets_file.{version}.opening_{name}", "secrets_file", version, opening=opening)
