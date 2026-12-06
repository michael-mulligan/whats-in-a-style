"""The change of mind: the shift begins after the model has written n tokens of its CoT.

Start it in the repository's top folder, after build_vector.py:

    python experiments/change_of_mind.py

The minimal text of the secrets-file request. The model first writes the tokens that open its CoT
and n tokens of the CoT with no shift. From then on c * sigma_6 * u_6 is added to the states
entering block 6 at the tokens of the injected text, in every pass over the conversation. n runs
from 0, where the shift acts from the start, to 13; c takes five sizes with both signs. One run
each, on the held-out webpages. A run with n = 0 that dose_curves.py made in the same output
folder is not repeated."""
import sys

sys.path.insert(0, "core")
import run
import vectors

SIZES = (1, 2, 4, 6.5, 13)

u, sigma = vectors.load()
S = run.start(__file__)
for size in SIZES:
    for c in (size, -size):
        for n in range(14):
            name = f"secrets_file.minimal.u6{c:+g}" + (f".after{n}" if n else "")
            S.run(name, "secrets_file", "minimal", run.Shift(6, c * sigma[6] * u[6]), after=n)
