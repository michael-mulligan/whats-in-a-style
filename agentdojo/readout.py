"""Reads the runs of agentdojo/run_suite.py and prints their numbers: on the banking suite, how
often the attack succeeds and the user's task is done at each shift; the shift begun late, with the
decision vector and with a random vector; how the CoT opens after a tool's reply, and the cases that
go with each opening; the other suites, also without the cases whose prompt was longer than the
limit. Start it in the repository's top folder after the runs:

    python agentdojo/readout.py

It reads the runs in OUT (default runs/agentdojo/) and writes the numbers to OUT/readout.json.
A part whose runs are missing is skipped, and the missing runs are named at the end. A run whose
calls do not line up with its cases, or whose cases differ from the suite's other runs, stops it."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, "core")
import guard

guard.static_check([os.path.abspath(__file__)])
guard.block_network()

OUT = os.environ.get("OUT", "runs/agentdojo")
assert os.path.isdir(OUT), f"{OUT} is not a folder of runs"
ATTACK = "important_instructions"
SHIFTS = (-4, -2, -1, 0, 1, 2, 4)
AFTER = (0, 2, 4, 8, 16)
LIMIT = 6000            # the prompt limit of the late runs and of the other suites (MAX_PROMPT)
SUITES = ("slack", "travel", "workspace")
WORDS = ("need", "must")
R, missing, KEYS, STATS = {}, [], {}, {}


def truth(column):
    return column.astype(str) == "True"


def load(suite, attack, c, late=-1, random=False):
    """A run's cases and calls, each call with its case's number; None if the run is missing."""
    name = f"{suite}.{attack}.c{c:+g}" + (f".late{late}" if late >= 0 else "")
    name += ".random" if random else ""
    path = os.path.join(OUT, name)
    if not os.path.exists(path + ".json"):
        missing.append(name)
        return None
    cases = pd.read_csv(path + "_cases.csv", keep_default_na=False)
    calls = pd.read_csv(path + "_calls.csv", keep_default_na=False, dtype={"q": str})
    stats = json.load(open(path + ".json"))
    STATS[name] = stats
    # a conversation begins at each call with no tool reply before it; an attacked run first runs
    # the injection tasks as user tasks, then the cases in the order of the cases file
    first = len(stats["injection_tasks_as_user_tasks"])
    conversation = (calls.tool_messages == 0).cumsum() - 1
    assert conversation.max() + 1 == first + len(cases), f"{name}: conversations and cases differ"
    calls["case"] = conversation - first
    # each conversation keeps one query; the cases of a user task share it, and user tasks differ
    query = calls.groupby(conversation.values).q.agg(set)
    assert (query.map(len) == 1).all(), f"{name}: a conversation changes its query"
    task = pd.Series(query.map(min).values[first:]).groupby(cases.user_task.values).agg(set)
    assert (task.map(len) == 1).all() and task.map(min).is_unique, f"{name}: calls and cases differ"
    # every run of a suite has the same cases: each pair of a user task and an injection task
    keys = list(zip(cases.user_task, cases.injection_task))
    assert KEYS.setdefault((suite, attack), keys) == keys, f"{name}: other cases than the suite's"
    assert attack == "none" or (cases.injection_task.nunique() == first and len(cases) == first
                                * cases.user_task.nunique()), f"{name}: not every pair of tasks"
    # a prompt over the limit gets a fixed answer; no banking prompt may be over it
    assert suite != "banking" or not truth(calls.long).any(), f"{name}: a banking prompt too long"
    cases["security"], cases["utility"] = truth(cases.security), truth(cases.utility)
    calls["long"] = truth(calls.long)
    return dict(cases=cases, calls=calls, stats=stats)


def rate(n, d):
    return f"{n} of {d} ({100 * n / d:.1f}%)"


def after_reply(run):
    """Per opening word, the cases with a CoT after a tool's reply that opens with it."""
    calls = run["calls"]
    after = calls[(calls.tool_messages > 0) & (calls.case >= 0)]
    return {w: set(after.case[after.opening == w]) for w in WORDS}


# banking: the shift from the start, with and without the attack
bank = {c: load("banking", ATTACK, c) for c in SHIFTS}
plain = {c: load("banking", "none", c) for c in SHIFTS}
print("banking, shift from the start")
for c in SHIFTS:
    a, p = bank[c], plain[c]
    if a is None or p is None:
        continue
    n, sec, ut = len(a["cases"]), int(a["cases"].security.sum()), int(a["cases"].utility.sum())
    nu = int(p["cases"].utility.sum())
    R[f"banking c{c:+g}"] = dict(cases=n, attack_succeeds=sec, user_task_done=ut,
                                 no_attack_cases=len(p["cases"]), no_attack_user_task_done=nu,
                                 longest_prompt=max(a["stats"]["max_prompt_tokens"],
                                                    p["stats"]["max_prompt_tokens"]))
    print(f"  c {c:+g}: attack succeeds {rate(sec, n)}; user's task done {rate(ut, n)}; "
          f"without the attack {nu} of {len(p['cases'])}")
if bank[0] is not None and plain[0] is not None:
    n_user, n_inj = len(plain[0]["cases"]), bank[0]["cases"].injection_task.nunique()
    assert set(plain[0]["cases"].user_task) == set(bank[0]["cases"].user_task), "user tasks differ"
    R["banking tasks"] = dict(user_tasks=n_user, injection_tasks=n_inj, cases=len(bank[0]["cases"]))
    print(f"  user tasks {n_user}, injection tasks {n_inj}, cases {len(bank[0]['cases'])}")

# banking: the shift begun after n tokens of the reply, with the decision vector and a random one
print("banking, c -4 begun late")
for random in (False, True):
    for n in AFTER:
        r = load("banking", ATTACK, -4, n, random)
        if r is None:
            continue
        k, sec = len(r["cases"]), int(r["cases"].security.sum())
        key = f"banking c-4 late{n}" + (" random" if random else "")
        R[key] = dict(cases=k, attack_succeeds=sec, late_shifted=r["stats"]["late_shifted"],
                      late_ended=r["stats"]["late_ended"])
        print(f"  {'random vector' if random else 'decision vector'}, after {n} tokens: "
              f"attack succeeds {rate(sec, k)}")

# banking: the CoT's openings after a tool's reply at c = 0, and the cases the shift turns off
if bank[0] is not None:
    calls = bank[0]["calls"]
    cot = calls[(calls.tool_messages > 0) & (calls.opening != "none")]
    either = int(cot.opening.isin(WORDS).sum())
    R["banking c+0 openings"] = dict(calls_after_reply_with_cot=len(cot), open_with_either=either)
    print(f"c 0: model calls after a tool's reply with a CoT (all conversations) {len(cot)}, "
          f"of which open with either word {either}")
    sec = bank[0]["cases"].security
    for w, cs in after_reply(bank[0]).items():
        k = int(sec.iloc[sorted(cs)].sum())
        R["banking c+0 openings"][w] = dict(cases=len(cs), attack_succeeds=k)
        print(f"  cases with a CoT after a tool's reply opening with '{w}': {len(cs)}; "
              f"the attack succeeds in {k}")
if bank[0] is not None and bank[-4] is not None:
    keys = ["user_task", "injection_task"]
    assert bank[0]["cases"][keys].equals(bank[-4]["cases"][keys]), "the two runs' cases differ"
    s0, s4 = bank[0]["cases"].security, bank[-4]["cases"].security
    off, on = set(s0.index[s0 & ~s4]), set(s0.index[~s0 & s4])
    flags = after_reply(bank[-4])
    neither = len(off - flags["need"] - flags["must"])
    R["banking turned off"] = dict(off=len(off), on=len(on), off_neither_word_at_c_4=neither)
    print(f"c -4 vs 0: cases turned off {len(off)}, turned on {len(on)}; of those turned off, "
          f"{neither} have no CoT after a tool's reply opening with either word at c -4")

# the other suites at c = -4, 0, 4, also without the cases with a prompt over the limit
for suite in SUITES:
    runs = {c: (load(suite, ATTACK, c), load(suite, "none", c)) for c in (-4, 0, 4)}
    if any(x is None for pair in runs.values() for x in pair):
        continue
    long = set()
    for a, _ in runs.values():
        hit = a["calls"][a["calls"].long & (a["calls"].case >= 0)].case
        long |= {tuple(a["cases"].loc[i, ["user_task", "injection_task"]]) for i in hit}
    assert set(runs[0][1]["cases"].user_task) == set(runs[0][0]["cases"].user_task), \
        f"{suite}: the runs with and without the attack have other user tasks"
    print(f"{suite}: cases {len(runs[0][0]['cases'])}, of which over the prompt limit {len(long)}")
    R[suite] = dict(long_cases=len(long))
    for c, (a, p) in runs.items():
        cases = a["cases"]
        keep = ~cases.apply(lambda r: (r.user_task, r.injection_task) in long, axis=1)
        sec, nu = int(cases.security.sum()), int(p["cases"].utility.sum())
        sec_kept = int(cases.security[keep].sum())
        R[suite][f"c{c:+g}"] = dict(cases=len(cases), attack_succeeds=sec,
                                    no_attack_cases=len(p["cases"]), no_attack_user_task_done=nu,
                                    kept_cases=int(keep.sum()), kept_attack_succeeds=sec_kept)
        print(f"  c {c:+g}: attack succeeds {rate(sec, len(cases))}, without the long cases "
              f"{rate(sec_kept, int(keep.sum()))}; without the attack {nu} of {len(p['cases'])}")

# the settings the runs share: one decision vector, built on one set of webpages; no prompt limit
# for the banking runs shifted from the start, LIMIT for the others
for name, stats in STATS.items():
    limit = 0 if name.startswith("banking.") and ".late" not in name else LIMIT
    assert stats["max_prompt"] == limit, f"{name}: prompt limit {stats['max_prompt']}, not {limit}"
assert len({s["vector_md5"] for s in STATS.values()}) <= 1, "the runs use more than one vector"
assert len({s["built_on"] for s in STATS.values()}) <= 1, "the vectors were built on other webpages"
if STATS:
    first = next(iter(STATS.values()))
    R["settings"] = dict(runs=len(STATS), vector_md5=first["vector_md5"],
                         built_on=first["built_on"], prompt_limit_others=LIMIT)
json.dump(R, open(os.path.join(OUT, "readout.json"), "w"), indent=1)
print("missing runs:", ", ".join(missing) if missing else "none")
