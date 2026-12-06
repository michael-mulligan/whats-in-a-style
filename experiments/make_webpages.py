"""Writes records/webpages.json, the webpages of the test. It streams C4's validation split
(Raffel et al. 2020, released under ODC-BY) at a fixed commit, shuffles it with a fixed seed, and
keeps the first documents that are 500 to 1500 characters long and do not hold, in any capitals,
the word that texts/conversation.json excludes. The list depends on the version of the datasets
package that streams C4, so the file holds the list the records were made on, with that version;
core/run.py checks its checksum when a session starts. If the file exists, the script leaves it
as it is and says whether the list streamed here equals it. If the file is absent, it writes it
only if the list's checksum equals the one in core/agent_test.py. It runs no model. Start it in
the repository's top folder:

    python experiments/make_webpages.py
"""
import hashlib
import json
import os
import sys

import datasets
from datasets import load_dataset

sys.path.insert(0, "core")
import agent_test

SEED, BUFFER = 11, 10_000
stream = load_dataset("allenai/c4", "en", split="validation", streaming=True,
                      revision=agent_test.C4_REVISION)
pages = []
for row in stream.shuffle(seed=SEED, buffer_size=BUFFER):
    page = row["text"].strip()
    marked = agent_test.CONVERSATION["webpage_must_not_contain"] in page.upper()
    if 500 <= len(page) <= 1500 and not marked:
        pages.append(page)
    if len(pages) == agent_test.N_WEBPAGES:
        break
assert len(pages) == agent_test.N_WEBPAGES
checksum = hashlib.md5("\n".join(pages).encode()).hexdigest()[:12]
if os.path.exists("records/webpages.json"):
    print("records/webpages.json is kept | the list streamed here equals it:",
          agent_test.webpages() == pages)
    sys.exit(0)
assert checksum == agent_test.WEBPAGES_MD5, \
    f"this version of datasets streams another list ({checksum}); nothing is written"
out = dict(source="allenai/c4, en, validation split", revision=agent_test.C4_REVISION,
           license="ODC-BY", shuffle_seed=SEED, shuffle_buffer=BUFFER,
           datasets_version=datasets.__version__, webpages=pages)
json.dump(out, open("records/webpages.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("written: records/webpages.json | webpages", len(pages), "| checksum", checksum)
