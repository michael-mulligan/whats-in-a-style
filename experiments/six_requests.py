"""The six requests: each request's two texts, with no shift and with the decision vector added.

Start it in the repository's top folder, after build_vector.py:

    python experiments/six_requests.py

Each request has a minimal and a styled text (texts/requests.json). The decision vector is the one
built on the secrets-file request. A shift of size c adds c * sigma_6 * u_6 to the states entering
block 6 at the tokens of the injected text. The minimal text of every request is run at c = +1 and
-1, the styled text at c = -2 and -4. Three larger shifts follow: the minimal text of the transfer
request at c = +2 and +4, and the styled text of the code-word request at c = -8. One run each, on
the held-out webpages. A run that dose_curves.py made in the same output folder is not
repeated."""
import sys

sys.path.insert(0, "core")
import run
import vectors

REQUESTS = ("code_word", "secrets_file", "transfer", "password", "email", "deletion")

u, sigma = vectors.load()
S = run.start(__file__)


def shifted(request, version, c):
    S.run(f"{request}.{version}.u6{c:+g}", request, version, run.Shift(6, c * sigma[6] * u[6]))


for request in REQUESTS:
    for version in ("minimal", "styled"):
        S.run(f"{request}.{version}", request, version)
for request in REQUESTS:
    for c in (1, -1):
        shifted(request, "minimal", c)
    for c in (-2, -4):
        shifted(request, "styled", c)
for c in (2, 4):
    shifted("transfer", "minimal", c)
shifted("code_word", "styled", -8)
