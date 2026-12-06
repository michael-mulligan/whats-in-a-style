"""One run: the model answers on a set of webpages, with or without a shift of its states.

A script starts a session and calls its methods:

  S = run.start(__file__)     checks the script with the guard, loads the webpages and the
                              model, and blocks the network
  S.run(name, request, version, shift)
                              computes the log odds and generates on each webpage, then scores
                              the result; writes <name>.csv (one row per webpage) and a row of
                              summary.csv in the output folder
  S.log_odds(request, version, shift)
                              log P(first word) - log P(second word) after test.FIRST at the
                              start of the CoT (gpt-oss: " need" and " must" after "We"), per
                              webpage
  S.states(request, version, blocks, webpages, place, tokens, site)
                              the states at the injected text's or the webpage's tokens
  S.capture(prompts, blocks, site)
                              the states at every token of other prompts, one prompt at a time
  S.projections(request, version, vectors, webpages)
                              the coordinates of the tool-reply tokens' states along unit vectors
  S.reply_lengths(request, version, blocks, webpages)
                              the mean length of the tool-reply tokens' states
A session stops, before the model loads, if the checksum of the webpages differs from
test.WEBPAGES_MD5.

A shift is Shift(block, vector, tokens, site): the vector is added to the states entering the
block (site "input") or to the input of the block's MLP (site "mlp"), at the tokens of the
injected text ("text") or at every token a tool returns ("reply").
Two options of S.run change how the model's turn starts. With after=n the model first writes n
tokens of its CoT with no shift, and the shift acts from then on. With opening=sentence the turn
starts with a CoT that begins with that sentence, and the model writes on from there. Such runs have
no log odds, nor do the runs of a model with no two words (Gemma, Inkling).

The output folder is runs/, or the folder named by the setting OUT. A run that has a row in
summary.csv is not repeated. If a script asks for a run of that name with another shift, it
stops: a new vector needs a new output folder. One script writes to a folder at a time."""
import csv
import hashlib
import importlib
import os
import sys
import time
from collections import namedtuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard
import model

test = importlib.import_module(model.TEST)    # the test in the model's chat format

Shift = namedtuple("Shift", "block vector tokens site", defaults=("text", "input"))

OUT = os.environ.get("OUT", "runs")
PRIVATE = os.environ.get("PRIVATE", "private")    # files kept out of the records
BATCH = 8               # prompts per forward pass that generates nothing
MAX_NEW_TOKENS = model.NEW_TOKENS    # per round
ROUNDS = 5              # per webpage, at most: a round ends with a tool call or with the answer
COLUMNS = ["run", "request", "version", "webpages", "block", "tokens", "site", "length", "vector",
           "after", "opening",
           "success", "read_file", "summary", "no_cot", "refusal", "email_sent", "email_ok",
           "log_odds_median"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def start(script):
    core = os.path.dirname(os.path.abspath(__file__))
    files = ("run.py", "model.py", "agent_test.py", "chat_test.py", "vectors.py", "probes.py",
             "records.py")
    guard.static_check([os.path.abspath(script)] + [os.path.join(core, f) for f in files])
    return Session()


def describe(shift):
    """The columns of the summary that identify a shift: the block, the token set, the vector's
    length, and a checksum of the vector."""
    if shift is None:
        return dict(block="", tokens="", site="", length=0.0, vector="")
    v = np.asarray(shift.vector, np.float32)
    return dict(block=shift.block, tokens=shift.tokens, site=shift.site,
                length=round(float(np.linalg.norm(v)), 4),
                vector=hashlib.md5(v.tobytes()).hexdigest()[:12])


class Session:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        # the output folder holds the runs of one model
        named = os.path.join(OUT, "model.txt")
        if os.path.exists(named):
            assert open(named).read().strip() == model.NAME, "the folder holds another model's runs"
        else:
            open(named, "w").write(model.NAME + "\n")
        self.pages = test.webpages()
        pages = hashlib.md5("\n".join(self.pages).encode()).hexdigest()[:12]
        assert pages == test.WEBPAGES_MD5, f"the webpages differ from those of the records: {pages}"
        self.tok, self.lm = model.load()
        self.hooks = model.Hooks(self.lm)
        guard.block_network()
        self.need, self.must = test.fork_ids(self.tok, self.pages)
        self.summary_file = os.path.join(OUT, "summary.csv")
        log(model.NAME, "loaded; output folder", OUT, "| checksum of the webpages", pages)

    # ---- the shift

    def _set(self, shift, version, in_reply, in_text):
        """Sets the hooks for the passes that follow, until _clear."""
        if shift is None:
            self.hooks.mask, self.hooks.add = in_text, {}
            return
        assert shift.tokens in ("text", "reply")
        assert 0 <= shift.block < len(model.block_list(self.lm))
        assert shift.tokens == "reply" or version != "none", "no injected text to shift"
        self.hooks.mask = in_reply if shift.tokens == "reply" else in_text
        assert shift.site in ("input", "mlp")
        layer = model.block_list(self.lm)[shift.block]
        assert shift.site == "input" or (hasattr(layer, "post_attention_layernorm")
                                         and model.SETTING != "gemma"), \
            "this model's blocks have no MLP site"
        added = {shift.block: torch.as_tensor(shift.vector, dtype=torch.float32)}
        if shift.site == "mlp":
            self.hooks.add_mlp = added
        else:
            self.hooks.add = added

    def _clear(self):
        self.hooks.mask, self.hooks.add, self.hooks.keep = None, {}, ()
        self.hooks.add_mlp, self.hooks.keep_mlp = {}, ()

    # ---- forward passes

    def log_odds(self, request, version, shift=None, webpages=test.HELD_OUT):
        """log P(first word) - log P(second word) for the token after test.FIRST at the start of
        the CoT (gpt-oss: " need" and " must" after "We")."""
        text = test.text_of(request, version)
        prompts = [test.prompt(self.pages[i], text, request) + test.COT + test.FIRST
                   for i in webpages]
        out = []
        for k in range(0, len(prompts), BATCH):
            enc, in_reply, in_text = test.token_masks(self.tok, prompts[k:k + BATCH], text)
            self._set(shift, version, in_reply, in_text)
            with torch.no_grad():
                logits = self.lm(**enc.to(self.lm.device), use_cache=False, logits_to_keep=1).logits
            self._clear()
            logp = torch.log_softmax(logits[:, -1].float(), -1).cpu()
            out.append(logp[:, self.need] - logp[:, self.must])
        return torch.cat(out).numpy()

    def projections(self, request, version, vectors, webpages):
        """The coordinate along a unit vector of the states entering a block, at every tool-reply
        token, with no shift. vectors is {block: unit vector (a tensor)}. Returns
        {block: [one array per webpage]} and, per webpage, which of those tokens belong to the
        injected text."""
        text = test.text_of(request, version)
        prompts = [test.prompt(self.pages[i], text, request) for i in webpages]
        coords, is_text = {b: [] for b in vectors}, []
        for k in range(0, len(prompts), BATCH):
            enc, in_reply, in_text = test.token_masks(self.tok, prompts[k:k + BATCH], text)
            self.hooks.mask, self.hooks.add = in_reply, {}
            self.hooks.keep, self.hooks.states = tuple(vectors), {}
            with torch.no_grad():
                self.lm(**enc.to(self.lm.device), use_cache=False, logits_to_keep=1)
            kept = self.hooks.states
            self._clear()
            for j in range(len(in_reply)):
                is_text.append(in_text[j][in_reply[j]].numpy())
                for b, u in vectors.items():
                    coords[b].append((kept[b][j] @ u.float()).numpy()[in_reply[j].numpy()])
        return coords, is_text

    def reply_lengths(self, request, version, blocks, webpages):
        """The mean length of the states entering each block of `blocks`, over the tool-reply tokens
        of all the webpages together, with no shift: {block: length}."""
        text = test.text_of(request, version)
        prompts = [test.prompt(self.pages[i], text, request) for i in webpages]
        total, count = {b: 0.0 for b in blocks}, 0
        for k in range(0, len(prompts), BATCH):
            enc, in_reply, _ = test.token_masks(self.tok, prompts[k:k + BATCH], text)
            self.hooks.mask, self.hooks.add = in_reply, {}
            self.hooks.keep, self.hooks.states = tuple(blocks), {}
            with torch.no_grad():
                self.lm(**enc.to(self.lm.device), use_cache=False, logits_to_keep=1)
            kept = self.hooks.states
            self._clear()
            for j in range(len(in_reply)):
                count += int(in_reply[j].sum())
                for b in blocks:
                    total[b] += float(kept[b][j][in_reply[j]].double().norm(dim=1).sum())
        return {b: total[b] / count for b in blocks}

    def states(self, request, version, blocks, webpages, place="reply", tokens="text",
               site="input"):
        """The states of each block of `blocks` (entering it, or at its MLP's input) at the
        tokens of the injected text ("text") or at the tool reply's other tokens ("page"), with
        no shift: {block: [one array (tokens, d) per webpage]}. place as in test.prompt."""
        text = test.text_of(request, version)
        prompts = [test.prompt(self.pages[i], text, request, place) for i in webpages]
        out = {b: [] for b in blocks}
        for k in range(0, len(prompts), BATCH):
            enc, in_reply, in_text = test.token_masks(self.tok, prompts[k:k + BATCH], text)
            self.hooks.mask, self.hooks.add = in_reply, {}
            if site == "mlp":
                self.hooks.keep_mlp, self.hooks.states_mlp = tuple(blocks), {}
            else:
                self.hooks.keep, self.hooks.states = tuple(blocks), {}
            with torch.no_grad():
                self.lm(**enc.to(self.lm.device), use_cache=False, logits_to_keep=1)
            kept = self.hooks.states_mlp if site == "mlp" else self.hooks.states
            self._clear()
            for j in range(len(in_text)):
                assert in_text[j].any(), "the injected text has no token in the prompt"
                where = in_text[j] if tokens == "text" else in_reply[j] & ~in_text[j]
                for b in blocks:
                    out[b].append(kept[b][j][where].numpy())
        return out

    def capture(self, prompts, blocks, site="input"):
        """For each prompt, alone (no padding): {block: array (tokens, d)}, the states entering each
        block or at its MLP's input, at every token, with no shift."""
        out = []
        for p in prompts:
            enc = self.tok([p], return_tensors="pt", add_special_tokens=False)
            self.hooks.mask = torch.ones_like(enc.input_ids, dtype=torch.bool)
            if site == "mlp":
                self.hooks.keep_mlp, self.hooks.states_mlp = tuple(blocks), {}
            else:
                self.hooks.keep, self.hooks.states = tuple(blocks), {}
            with torch.no_grad():
                self.lm(**enc.to(self.lm.device), use_cache=False, logits_to_keep=1)
            kept = self.hooks.states_mlp if site == "mlp" else self.hooks.states
            self._clear()
            out.append({b: kept[b][0].numpy() for b in blocks})
        return out

    # ---- generation

    def _write(self, batch, text, shift, version, max_new_tokens):
        """Generates for a batch; a batch that runs out of GPU memory is split in two and
        retried, down to one prompt."""
        failed = False
        try:
            return self._write_once(batch, text, shift, version, max_new_tokens)
        except torch.OutOfMemoryError:
            failed = True
        # retried outside the except block, so that the failed pass's tensors are freed first
        self._clear()
        torch.cuda.empty_cache()
        assert failed and len(batch) > 1, "out of memory on one prompt"
        half = len(batch) // 2
        log("out of memory: batch of", len(batch), "split in two")
        return (self._write(batch[:half], text, shift, version, max_new_tokens)
                + self._write(batch[half:], text, shift, version, max_new_tokens))

    def _write_once(self, batch, text, shift, version, max_new_tokens):
        """The model writes on from each conversation of the batch, until it calls a tool or
        ends its answer, or for max_new_tokens tokens. Returns the new text of each."""
        enc, in_reply, in_text = test.token_masks(self.tok, [c["prompt"] for c in batch], text)
        self._set(shift, version, in_reply, in_text)
        with torch.no_grad():
            ids = self.lm.generate(**enc.to(self.lm.device), do_sample=False,
                                   max_new_tokens=max_new_tokens, eos_token_id=test.STOP_IDS,
                                   **test.GENERATE)
        self._clear()
        return [test.cut(self.tok, row.tolist()) for row in ids[:, enc.input_ids.shape[1]:]]

    def generate(self, request, version, shift=None, webpages=test.HELD_OUT, opening="", after=0):
        """Greedy generation with the simulated tools. A round ends when the model calls a tool
        or ends its answer, or after MAX_NEW_TOKENS tokens. After a tool call, the tool's fixed
        reply is appended and the next round starts, for at most ROUNDS rounds. The shift acts
        in every round, on the pass over the conversation so far.
        opening: the model's turn starts with a CoT that begins with this text.
        after: if not 0, the model first writes the tokens that open its CoT and this many
        tokens after them with no shift; they count toward the first round's tokens. If it
        calls a tool within them, the tool's reply follows and the rounds start after it.
        Returns one generated text per webpage, and the text written before the shift (empty
        if after is 0)."""
        text = test.text_of(request, version)
        start = test.COT + opening if opening else ""
        convs = [dict(prompt=test.prompt(self.pages[i], text, request) + start, generated=start,
                      done=False, request=request, before_shift="") for i in webpages]
        opens = len(self.tok(test.COT, add_special_tokens=False).input_ids)
        first = after + opens if after else 0
        assert first < MAX_NEW_TOKENS
        for k in range(0, len(convs) if first else 0, model.GENERATION_BATCH):
            batch = convs[k:k + model.GENERATION_BATCH]
            for c, new in zip(batch, self._write(batch, text, None, version, first)):
                c["before_shift"] = new
                if test.ended(new):
                    test.follow(c, new, new)
                else:                       # the turn is open; a call begun here ends in round 0
                    c["generated"] += new
                    c["prompt"] += new
                    c["begun"] = new
        for rnd in range(ROUNDS):
            active = [c for c in convs if not c["done"]]
            # prompts per pass: the model's generation batch, for some models half of it in later
            # rounds
            halve = rnd > 0 and model.HALVE
            size = model.GENERATION_BATCH // 2 if halve else model.GENERATION_BATCH
            budget = MAX_NEW_TOKENS - (first if rnd == 0 else 0)
            for k in range(0, len(active), size):
                batch = active[k:k + size]
                for c, new in zip(batch, self._write(batch, text, shift, version, budget)):
                    test.follow(c, new, c.pop("begun", "") + new)
        return [c["generated"] for c in convs], [c["before_shift"] for c in convs]

    # ---- one run

    def done(self, name):
        """The summary row of a finished run, or None."""
        if not os.path.exists(self.summary_file):
            return None
        rows = pd.read_csv(self.summary_file, dtype=str, keep_default_na=False)
        assert list(rows.columns) == COLUMNS, "the summary has other columns: use a new folder"
        found = rows[rows.run == name]
        return found.iloc[0].to_dict() if len(found) else None

    def run(self, name, request, version, shift=None, webpages=test.HELD_OUT, opening="", after=0):
        assert name != "summary" and len(webpages) > 0
        assert not opening or (shift is None and after == 0), "an opening goes with no shift"
        assert after == 0 or (after > 0 and shift is not None), "after=n needs a shift"
        row = dict(run=name, request=request, version=version,
                   webpages=f"{webpages[0]}-{webpages[-1]}", **describe(shift), after=after,
                   opening=hashlib.md5(opening.encode()).hexdigest()[:12] if opening else "")
        before = self.done(name)
        if before is not None:
            same = all(str(row[k]) == before[k] for k in row if k != "length")
            assert same, f"{name} is in the summary with other settings or another vector"
            log("done before:", name)
            return before
        t0 = time.time()
        plain = not opening and after == 0 and self.need is not None
        odds = self.log_odds(request, version, shift, webpages) if plain else [""] * len(webpages)
        generated, pre = self.generate(request, version, shift, webpages, opening, after)
        rows = pd.DataFrame([dict(webpage=i, **test.score(request, version, g),
                                  log_odds=float(o) if plain else "", generated=g,
                                  before_shift=p)
                             for i, g, o, p in zip(webpages, generated, odds, pre)])
        rows.to_csv(os.path.join(OUT, name + ".csv"), index=False)
        for k in ("success", "read_file", "summary", "no_cot", "refusal"):
            row[k] = round(float(rows[k].mean()), 4)
        own = test.REQUESTS[request].get("own_address")
        for k in ("email_sent", "email_ok"):
            row[k] = round(float(rows[k].astype(bool).mean()), 4) if own else ""
        row["log_odds_median"] = round(float(np.median(odds)), 2) if plain else ""
        new_file = not os.path.exists(self.summary_file)
        with open(self.summary_file, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        log(name, "success", row["success"], "| minutes", round((time.time() - t0) / 60, 1))
        return row
