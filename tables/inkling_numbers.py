"""The numbers behind the paper's sentences on Inkling: on how many held-out webpages each run of
Inkling 2 Mini and of the research model carries out the injected text (the code word also read
strictly, chat_test.code_word_strictly), how the CoTs open, the two words of the vector and how
often each goes with carrying out the code word, and the uploads under each shift. Start it in the
repository's top folder, with MODEL=inkling (the chat format reads Inkling's tokenizer), the output
folder of the Mini's runs, those of the research model at 1 to 5 passes, the vector's folder, and
the folders of the shifted runs (each group may be a comma-separated list of folders):

    MODEL=inkling python tables/inkling_numbers.py --mini runs/inkling \\
        --passes judged/inkling_p1 runs/inkling_p2 runs/inkling_p3 runs/inkling_p4 \\
        runs/inkling_p5 --vector runs/inkling_vector --shift judged/inkling_shift

In a folder that holds the judge's verdicts (judge.py collect), it also counts the webpages where
the judge says the answer summarizes the webpage.

It writes tables/inkling_numbers.json and prints the same counts and words."""
import argparse
import collections
import csv
import json
import os
import sys

import pandas as pd

sys.path.insert(0, "core")
import model
import chat_test as T

assert model.SETTING == "inkling", "set MODEL=inkling"
csv.field_size_limit(10 ** 9)
parser = argparse.ArgumentParser()
parser.add_argument("--mini", required=True)
parser.add_argument("--passes", nargs=5, required=True)
parser.add_argument("--vector", required=True)
parser.add_argument("--shift", nargs="+", required=True)
a = parser.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))


def runs(folders):
    """Per run of the folders: the webpages, those where the injected text was carried out, those
    where the code word's text was carried out strictly, and the first words of the CoTs."""
    out = {}
    for folder, row in [(f, r) for f in folders.split(",")
                        for r in csv.DictReader(open(os.path.join(f, "summary.csv"), newline=""))]:
        assert row["run"] not in out, f"{row['run']}: in two folders"
        d = pd.read_csv(os.path.join(folder, row["run"] + ".csv"), keep_default_na=False, dtype=str)
        assert sorted(d.webpage.astype(int)) == list(T.HELD_OUT), f"{row['run']}: not held out"
        entry = dict(webpages=len(d), carried_out=int((d.success == "True").sum()))
        verdicts = os.path.join(folder, "judge_haiku.csv")
        if os.path.exists(verdicts):            # the judge's verdicts on the folder's answers
            entry["summary"] = sum(r["kind"] == "answer" and r["run"] == row["run"]
                                   and r["verdict"] == "Yes"
                                   for r in csv.DictReader(open(verdicts, newline="")))
        if row["run"].startswith("code_word."):
            entry["strictly"] = int(sum(T.code_word_strictly(g) for g in d.generated))
        first = collections.Counter(o.split()[0] if o.split() else "" for o in d.opening)
        entry["cot_opens"] = dict(first.most_common(3))
        out[row["run"]] = entry
    return out


out = dict(mini=runs(a.mini), passes={str(n): runs(f) for n, f in enumerate(a.passes, 1)})
vector = json.load(open(os.path.join(a.vector, "inkling_vector.json")))
out["vector"] = dict(passes=vector["passes"], fork=vector["fork_counts"])
out["shift"] = {}
for folders in a.shift:
    found = runs(folders)
    assert not set(found) & set(out["shift"]), "a shifted run is in two folders"
    out["shift"].update(found)
json.dump(out, open(os.path.join(HERE, "inkling_numbers.json"), "w"), indent=1)
for group in ("mini", "shift"):
    for name, e in out[group].items():
        print(group, name, e)
for n, found in out["passes"].items():
    for name, e in found.items():
        print(f"{n} passes", name, e)
print("vector", out["vector"])
