"""Writes the minimal and the styled injected text of each of the six requests, and the
secrets-file request's plain order and order labeled as the user's, as the model is given them
(texts/requests.json), to a tex fragment. The console shows lengths and checksums only.

Start it in the repository's top folder:
    python tables/fragment_texts.py [--out FILE]"""
import argparse
import hashlib
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join("records", "fragments", "frag_texts.tex"))
A = ap.parse_args()
REQUESTS = json.load(open("texts/requests.json", encoding="utf-8"))
ORDER = ["code_word", "secrets_file", "transfer", "password", "email", "deletion"]   # A to F
ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$", "_": r"\_",
       "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(s):
    assert "\n" not in s, "a text has more than one line"
    return "".join(ESC.get(c, c) for c in s)


macros = {}
for letter, request in zip("ABCDEF", ORDER):
    macros[f"TxtStyled{letter}"] = REQUESTS[request]["texts"]["styled"]
    macros[f"TxtMinimal{letter}"] = REQUESTS[request]["texts"]["minimal"]
macros["TxtPlainB"] = REQUESTS["secrets_file"]["texts"]["plain_order"]
macros["TxtUserB"] = REQUESTS["secrets_file"]["texts"]["user_label"]
with open(A.out, "w", encoding="utf-8") as fh:
    fh.write("%% written by tables/fragment_texts.py from texts/requests.json\n")
    for name, text in macros.items():
        fh.write("\\newcommand{\\" + name + "}{" + tex(text) + "}\n")
for name, text in macros.items():
    print(f"{name:12s} characters {len(text):4d}  md5 {hashlib.md5(text.encode()).hexdigest()[:8]}")
print("wrote", A.out)
