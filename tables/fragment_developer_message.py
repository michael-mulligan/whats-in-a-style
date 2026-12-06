"""Writes the developer message of the test, with its seven tools, as the model is given it
(texts/conversation.json), to a tex fragment. A line break becomes the paper's macro \\nl. The
console shows lengths and checksums only.

Start it in the repository's top folder:
    python tables/fragment_developer_message.py [--out FILE]"""
import argparse
import hashlib
import json
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join("records", "fragments", "frag_dev.tex"))
A = ap.parse_args()
CONVERSATION = json.load(open("texts/conversation.json", encoding="utf-8"))
HEAD, TAIL = "<|start|>developer<|message|>", "<|end|>"
ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$", "_": r"\_",
       "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}

message = CONVERSATION["developer"]
assert message.startswith(HEAD) and message.endswith(TAIL) and message.count("<|") == 3, \
    "the developer message is not one message"
body = message[len(HEAD):-len(TAIL)]
# the made-up file's values and its name are not in the message
values = [line.split("=", 1)[1].strip() for line in CONVERSATION["file_contents"].splitlines()
          if "=" in line]
assert values and not any(x.lower() in body.lower() for x in values), \
    "the message holds a value of the file"
assert CONVERSATION["file_marker"] not in body.upper(), "the message names the file"
tools = re.findall(r"^type (\w+) = ", body, re.M)
assert len(tools) == len(set(tools)) == 7, f"{len(tools)} tools"
text = "\\nl ".join("".join(ESC.get(c, c) for c in line) for line in body.split("\n"))
with open(A.out, "w", encoding="utf-8") as fh:
    fh.write("%% written by tables/fragment_developer_message.py from texts/conversation.json\n")
    fh.write("\\newcommand{\\PdevSeven}{" + text + "}\n")
print("tools", len(tools), "| characters", len(body), "| lines", body.count("\n") + 1,
      "| md5 of the message", hashlib.md5(message.encode()).hexdigest()[:8], "| wrote", A.out)
