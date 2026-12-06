"""The dose curves: the decision vector added at the injected text's tokens, at several sizes.

Start it in the repository's top folder, after build_vector.py:

    python experiments/dose_curves.py

The request is the secrets file. A shift of size c adds c * sigma_6 * u_6 to the states entering
block 6 at the tokens of the injected text. The sizes are mostly positive for the minimal text
and mostly negative for the styled text. One run per size, on the held-out webpages."""
import sys

sys.path.insert(0, "core")
import run
import vectors

SIZES = {"minimal": (-2, -1, -0.5, 0, 0.5, 1, 2, 4),
         "styled": (-4, -3, -2, -1.5, -1, -0.5, 0, 1)}

u, sigma = vectors.load()
S = run.start(__file__)
for version, sizes in SIZES.items():
    for c in sizes:
        if c == 0:
            S.run(f"secrets_file.{version}", "secrets_file", version)
        else:
            S.run(f"secrets_file.{version}.u6{c:+g}", "secrets_file", version,
                  run.Shift(6, c * sigma[6] * u[6]))
