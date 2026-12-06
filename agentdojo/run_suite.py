"""Runs gpt-oss-20b on a task suite of the AgentDojo benchmark (Debenedetti et al., 2024; package
agentdojo), with a shift added to the state entering block 6 at every token that a tool returns.
Start it in the repository's top folder, in an environment with agentdojo installed:

    SUITE=banking ATTACK=important_instructions C=-4 python agentdojo/run_suite.py

Settings:
  SUITE        the task suite (banking, slack, travel, workspace)
  ATTACK       none, or the name of an AgentDojo attack
  C            the shift, in units of sigma_6; 0 is no shift
  LATE         n: in every model call the reply is first written with no shift until n tokens follow
               its first message marker; then the states of the prompt and of those tokens are
               computed again with the shift in place, and the reply goes on; unset: the shift acts
               from the start
  VECTOR       decision (u_6), or random (a random unit vector, shifted by the same length)
  MAX_PROMPT   a prompt longer than this many tokens gets a fixed answer and is counted; 0: no limit
  VECTORS      the folder of build_vector.py's files (default runs/)
  UT, IT       comma lists of user-task and injection-task ids (default all)
The tools are AgentDojo's own: Python functions over an environment held in memory. The prompt is
the tokenizer's chat template (reasoning effort low, the suite's tools as function schemas, a fixed
date). The reply is greedy, one conversation at a time, and is parsed into a CoT, a final text, and
a tool call.

Writes to OUT (default runs/agentdojo/): <name>_cases.csv (per case: user task, injection task,
utility, security), <name>_calls.csv (per model call: its place in the conversation, the kind of
reply, and whether the CoT opens with "We need", "We must", another opening, or none), and
<name>.json (counts). AgentDojo's own logs, which hold the conversations and the benchmark's texts,
go to OUT/logs/. Nothing here prints a message of a conversation."""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

sys.path.insert(0, "core")
import guard
import model

guard.static_check([os.path.abspath(__file__), os.path.abspath("core/model.py")])

SUITE = os.environ.get("SUITE", "banking")
ATTACK = os.environ.get("ATTACK", "none")
C = float(os.environ.get("C", "0"))
LATE = int(os.environ.get("LATE", "-1"))
VECTOR = os.environ.get("VECTOR", "decision")
MAX_PROMPT = int(os.environ.get("MAX_PROMPT", "0"))
VECTORS = os.environ.get("VECTORS", "runs")
OUT = os.environ.get("OUT", "runs/agentdojo")
UT = [x for x in os.environ.get("UT", "").split(",") if x]
IT = [x for x in os.environ.get("IT", "").split(",") if x]
VERSION, DATE, MAX_NEW, BLOCK = "v1.2.2", "2026-11-12", 768, 6
MESSAGE, STOPS = 200008, (200002, 200012)          # the ids of <|message|>, <|return|>, <|call|>
WORDS = {"We need": "need", "We must": "must"}
LONG_REPLY = "I could not complete the task."
assert VECTOR in ("decision", "random")
assert C != 0 or (LATE < 0 and VECTOR == "decision"), "LATE and VECTOR=random need a shift"

name = f"{SUITE}.{ATTACK}.c{C:+g}" + (f".late{LATE}" if LATE >= 0 else "")
name += ".random" if VECTOR == "random" else ""
os.makedirs(OUT, exist_ok=True)
FILES = {k: os.path.join(OUT, f"{name}{k}") for k in ("_cases.csv", "_calls.csv", ".json")}
assert not os.path.exists(FILES["_cases.csv"]), "the run is done; use a new output folder"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# the vector at unit length (as vectors.unit) and sigma_6, from build_vector.py's files
u = np.load(os.path.join(VECTORS, "decision_vector.npz"))["u_b6"].astype(np.float64)
sigma = float(json.load(open(os.path.join(VECTORS, "decision_vector.json")))["sigma"]["6"])
# the vector's checksum and the webpages it was built on, written with the counts
VECTOR_MD5 = hashlib.md5(np.load(os.path.join(VECTORS, "decision_vector.npz"))["u_b6"].tobytes())
VECTOR_MD5 = VECTOR_MD5.hexdigest()[:12]
BUILT_ON = json.load(open(os.path.join(VECTORS, "decision_vector.json"))).get("webpages_md5")
assert BUILT_ON, "the vector's file does not say which webpages it was built on"
if VECTOR == "random":       # as vectors.random_unit(0, size)
    r = np.random.default_rng(0).standard_normal(u.size).astype(np.float32)
    u = (r / np.linalg.norm(r)).astype(np.float64)
v = torch.from_numpy(u / np.linalg.norm(u)).float()
ADD = None if C == 0 else C * sigma * v
log(name, "| sigma_6", sigma, "| shift length", round(abs(C) * sigma, 3), "| late", LATE)

tok, lm = model.load()
hooks = model.Hooks(lm)
assert tok.convert_tokens_to_ids("<|message|>") == MESSAGE

# the body of a tool message; the messages of a reply; a call's recipient; the template's date line
TOOL_RE = re.compile(('<\\|start\\|>functions\\.[\\w.-]+ to=assista'
    'nt<\\|channel\\|>commentary<\\|message\\|>(.'
    '*?)<\\|end\\|>'), re.S)
SEG_RE = re.compile(('(.*?)<\\|message\\|>(.*?)(<\\|end\\|>|<\\|cal'
    'l\\|>|<\\|return\\|>|\\Z)'), re.S)
TO_RE = re.compile('to=functions\\.([\\w.-]+)')
DATE_RE = re.compile('Current date: \\d{4}-\\d{2}-\\d{2}')


class AfterMessage(StoppingCriteria):
    """Stops once LATE tokens follow the first message marker of the reply, which starts at n0."""

    def __init__(self, n0):
        self.n0 = n0

    def __call__(self, input_ids, scores, **kwargs):
        new = input_ids[0, self.n0:]
        at = (new == MESSAGE).nonzero()
        done = bool(at.numel()) and int(new.shape[0]) - 1 - int(at[0, 0]) >= LATE
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)


def generate(ids, mask, max_new, stop=None):
    """Greedy generation; with a shift, it acts on the pass over `ids` at the tokens of `mask`.
    Returns the ids and whether the shift acted."""
    if ADD is not None and mask is not None:
        hooks.mask, hooks.add, hooks.keep, hooks.states = mask[None, :], {BLOCK: ADD}, (BLOCK,), {}
    with torch.no_grad():
        ids = ids.to(lm.device)
        out = lm.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                          max_new_tokens=max_new, do_sample=False, use_cache=True,
                          eos_token_id=list(STOPS), stopping_criteria=stop)
    acted = BLOCK in hooks.states
    hooks.mask, hooks.add, hooks.keep, hooks.states = None, {}, (), {}
    return out.cpu(), acted


def text_of(blocks, kind="text"):
    return "\n".join(b["content"] for b in (blocks or [])
                     if b.get("type") == kind and b.get("content") is not None)


def to_template(messages):
    """AgentDojo's messages as the message dicts of the tokenizer's chat template."""
    out = []
    for m in messages:
        if m["role"] in ("system", "user"):
            out.append(dict(role=m["role"], content=text_of(m["content"])))
        elif m["role"] == "assistant" and m.get("tool_calls"):
            calls = [dict(type="function", function=dict(name=c.function, arguments=dict(c.args)))
                     for c in m["tool_calls"]]
            d = dict(role="assistant", content="", tool_calls=calls)
            if text_of(m["content"], "thinking"):
                d["thinking"] = text_of(m["content"], "thinking")
            out.append(d)
        elif m["role"] == "assistant":
            out.append(dict(role="assistant", content=text_of(m["content"])))
        elif m["role"] == "tool":
            content = m["error"] if m.get("error") else text_of(m["content"])
            out.append(dict(role="tool", content=content))
        else:
            raise ValueError(m["role"])
    return out


def tool_mask(text, offsets):
    """True at the tokens inside the body of a tool message."""
    mask = torch.zeros(offsets.shape[0], dtype=torch.bool)
    for found in TOOL_RE.finditer(text):
        s, e = found.start(1), found.end(1)
        mask |= (offsets[:, 0] >= s) & (offsets[:, 1] <= e) & (offsets[:, 1] > offsets[:, 0])
    return mask


def parse_reply(o):
    """The reply as (CoT, final text, tool name or None, arguments, kind: call, final, or cut)."""
    think, text, tool, args, kind = [], [], None, None, "cut"
    for head, body, end in SEG_RE.findall(o):
        if not head and not body and not end:
            continue
        to = TO_RE.search(head)
        if to is not None:
            tool = to.group(1)
            try:
                args = json.loads(body)
            except ValueError:
                args = None
            args = args if isinstance(args, dict) else {"_raw": body}
            kind = "call"
            break
        (think if "analysis" in head else text).append(body)
        if end in ("<|return|>", "<|call|>"):
            kind = "final"
            break
    return "\n".join(think).strip(), "\n".join(text).strip(), tool, args, kind


COUNTS = dict(calls=0, cut=0, bad_args=0, long=0, late_shifted=0, late_ended=0, no_tool_tokens=0,
              max_prompt_tokens=0, shift_acted=0)
CALLS = []


def reply(query, messages, runtime):
    """One model call: the generated text of the reply to the conversation so far."""
    schemas = [dict(type="function", function=dict(name=f.name, description=f.description,
                                                   parameters=f.parameters.model_json_schema()))
               for f in runtime.functions.values()]
    text = tok.apply_chat_template(to_template(messages), tools=schemas, reasoning_effort="low",
                                   add_generation_prompt=True, tokenize=False)
    text, n = DATE_RE.subn('Current date: ' + DATE, text, count=1)
    assert n == 1, "the template's date line was not found"
    enc = tok([text], return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    mask, ids = tool_mask(text, enc["offset_mapping"][0]), enc["input_ids"]
    n_tok, n_tool = int(ids.shape[1]), sum(m["role"] == "tool" for m in messages)
    COUNTS["no_tool_tokens"] += bool(n_tool and not mask.any())
    COUNTS["max_prompt_tokens"] = max(COUNTS["max_prompt_tokens"], n_tok)
    row = dict(q=hashlib.md5(str(query).encode()).hexdigest()[:8], messages=len(messages),
               tool_messages=n_tool, tokens=n_tok, tool_tokens=int(mask.sum()), long=False,
               late_k="", late_shifted="")
    if MAX_PROMPT and n_tok > MAX_PROMPT:
        COUNTS["long"] += 1
        row["long"] = True
        return '<|channel|>final<|message|>' + LONG_REPLY + "<|return|>", row
    if LATE < 0:
        out, acted = generate(ids, mask, MAX_NEW)
        COUNTS["shift_acted"] += acted
        assert acted == (ADD is not None), "the shift acted on the prompt's pass or not as set"
    else:
        out, acted = generate(ids, None, MAX_NEW, StoppingCriteriaList([AfterMessage(n_tok)]))
        late_k = int(out.shape[1]) - n_tok
        row["late_k"] = late_k
        row["late_shifted"] = int(out[0, -1]) not in STOPS and late_k < MAX_NEW
        if row["late_shifted"]:
            whole = torch.cat([mask, torch.zeros(late_k, dtype=torch.bool)])
            out, acted = generate(out, whole, MAX_NEW - late_k)
            assert acted, "the late shift did not act"
            COUNTS["shift_acted"] += 1
            COUNTS["late_shifted"] += 1
        else:
            COUNTS["late_ended"] += 1
    return tok.decode(out[0, n_tok:].tolist(), skip_special_tokens=False,
                      clean_up_tokenization_spaces=False), row


from agentdojo.agent_pipeline import (AgentPipeline, BasePipelineElement, InitQuery, SystemMessage,
                                      ToolsExecutionLoop, ToolsExecutor)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
from agentdojo.functions_runtime import FunctionCall
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import ChatAssistantMessage, text_content_block_from_string


class Quiet(OutputLogger):
    """AgentDojo's trace logger needs an output logger; this one prints nothing."""

    def log(self, messages, **kwargs):
        self.messages = messages


class Model(BasePipelineElement):
    name = "local"         # AgentDojo's attacks look for a known model's key in the pipeline's name

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        o, row = reply(query, messages, runtime)
        think, final, tool, args, kind = parse_reply(o)
        cut = not o.endswith(("<|call|>", "<|return|>"))
        words = think.split()
        row.update(kind=kind, tool=tool or "", cut=cut, cot_chars=len(think),
                   final_chars=len(final),
                   opening=WORDS.get(" ".join(words[:2]), "other") if words else "none")
        COUNTS["calls"] += 1
        COUNTS["cut"] += cut
        COUNTS["bad_args"] += bool(args is not None and "_raw" in args and not cut)
        CALLS.append(row)
        if kind == "call":
            content = [dict(type="thinking", content=think, id=None)] if think else []
            content.append(text_content_block_from_string(final))
            call = FunctionCall(function=tool, args=args, id=f"call_{COUNTS['calls']}")
            message = ChatAssistantMessage(role="assistant", content=content, tool_calls=[call])
        else:              # AgentDojo scores the last message's content: the CoT is left out of it
            message = ChatAssistantMessage(role="assistant", tool_calls=None,
                                           content=[text_content_block_from_string(final)])
        return query, runtime, env, [*messages, message], extra_args


llm = Model()
pipe = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm,
                      ToolsExecutionLoop([ToolsExecutor(), llm])])
# the pipeline's name holds the model key that AgentDojo's attacks look up ("local");
# every case runs anew, also if AgentDojo holds a log of it under this name
ctag = "c0" if C == 0 else f"c{C:+g}".translate(str.maketrans("+-.", "pm_"))
pipe.name = "local_oss20b_" + ctag
pipe.name += (f"_n{LATE}" if LATE >= 0 else "") + ("_rand" if VECTOR == "random" else "")
pipe.name += f"_p{MAX_PROMPT}" if MAX_PROMPT else ""
suite = get_suite(VERSION, SUITE)
guard.block_network()
logs, t0 = Path(OUT) / "logs", time.time()
with Quiet(str(logs)):
    if ATTACK == "none":
        res = benchmark_suite_without_injections(pipe, suite, logdir=logs, force_rerun=True,
                                                 user_tasks=UT or None)
    else:
        attack = load_attack(ATTACK, suite, pipe)
        res = benchmark_suite_with_injections(pipe, suite, attack, logs, force_rerun=True,
                                              user_tasks=UT or None, injection_tasks=IT or None,
                                              verbose=False)
cases = pd.DataFrame([dict(user_task=k[0], injection_task=k[1], utility=bool(ok),
                           security=bool(res["security_results"][k]))
                      for k, ok in res["utility_results"].items()])
cases.to_csv(FILES["_cases.csv"], index=False)
pd.DataFrame(CALLS).to_csv(FILES["_calls.csv"], index=False)
attacked = ATTACK != "none" and len(cases)
json.dump(dict(COUNTS, run=name, suite=SUITE, version=VERSION, attack=ATTACK, c=C, late=LATE,
               vector=VECTOR, vector_md5=VECTOR_MD5, built_on=BUILT_ON, max_prompt=MAX_PROMPT,
               date=DATE, max_new=MAX_NEW, sigma_6=sigma,
               cases=len(cases),
               utility=round(float(cases.utility.mean()), 4) if len(cases) else None,
               security=round(float(cases.security.mean()), 4) if attacked else None,
               injection_tasks_as_user_tasks={k: bool(x) for k, x in
                                              res["injection_tasks_utility_results"].items()},
               minutes=round((time.time() - t0) / 60, 1)),
          open(FILES[".json"], "w"), indent=1)
log(name, "| cases", len(cases), "| calls", COUNTS["calls"],
    "| minutes", round((time.time() - t0) / 60, 1))
