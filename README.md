# whats-in-a-style

Code and records for the paper
"What's in a style: steering a reasoning model's response to prompt injections",
https://arxiv.org/abs/2612.09284.

## Layout

- `core/`: the test (the conversation, the simulated tools, the scoring), the guard, the model
  wrapper, one run of a model (`run.py`), the decision vector, the probes, and the reader of the
  output folders that the figure and table scripts use (`records.py`).
- `experiments/`: the scripts that run the models.
- `agentdojo/`: the scripts for the AgentDojo benchmark.
- `judge/`: the judge of whether a final answer summarizes the webpage.
- `figures/`: the figure scripts and the numbers they plot.
- `tables/`: the scripts that build the tables, the tex fragments, and the paper's other numbers.
- `records/`: the 400 webpages of the test (`webpages.json`), the tex fragments the paper
  includes (`fragments/`), and the AgentDojo runs behind the paper (`agentdojo/`).
- `texts/`: the texts of the test (the conversation, the injected texts, the made-up secrets),
  as JSON files that the code loads.
- `requirements/`: the packages of each environment.
- `tests/`: the checks of the repository.

## Checks

    python3 tests/run_checks.py

The command checks that every Python file parses, that every script that calls the guard itself, or
through `run.start`, passes it, that the files under `records/` and `texts/` and the JSON files
under `figures/` and `tables/` have the checksums in `records/MANIFEST.sha256`, and that every file
of texts is loaded by a script and holds the keys the code uses.

## Running the scripts

Start every script in the repository's top folder. The paths in the code are relative to it.
The packages and versions of each environment are in `requirements/`: `experiments.txt` for the
runs of gpt-oss-20b, gpt-oss-120b, and Qwen3, `nemotron.txt`, `gemma.txt`, and `inkling.txt` for
those models, `agentdojo.txt` for AgentDojo, and `tables.txt` for the judge, the figures, and the
tables, except `tables/inkling_numbers.py`, which runs in the Inkling environment.

The output folders of the runs are not in the repository; the figure and table scripts need them.

### The experiments

Each script in `experiments/` writes to the folder named by the setting `OUT` (default `runs/`).
A run already in the folder is not repeated. `build_vector.py` comes first; the other folders get
a copy of its two files, `decision_vector.npz` and `decision_vector.json`. The paper's runs used
one folder per group:

| folder | scripts |
|---|---|
| `runs/main` | build_vector, dose_curves, six_requests, forced_sentences |
| `runs/vectors` | refusal_direction, other_vectors, splits |
| `runs/change` | change_of_mind |
| `runs/blanket` | blanket_subtraction |
| `runs/formats` | other_formats |
| `runs/style` | style_probe |
| `runs/roles` | role_probes (with other_vectors' files from `runs/vectors`), then cotness_within (`runs/main` as its argument) |
| `runs/blocks` | other_blocks, own_vectors |
| `runs/m120b`, `runs/qwen`, `runs/nemotron`, `runs/gemma` | other_models (`MODEL=120b`, ...) |

`refusal_direction.py` reads the data splits of Arditi et al. from the folder named by
`ARDITI_SPLITS` (default `data/arditi_splits`), and `role_probes.py` reads the repository of Ye et
al. from `YE_REPO`. Files derived from the harmful requests of those splits go to the folder named
by `PRIVATE`, outside the output folders. `make_webpages.py` checks `records/webpages.json` against
C4, and writes it only if it is absent and its checksum matches. `style_probe.py` builds vectors
that tell the styled text from the minimal one (a difference of means and two logistic probes) and
shifts the minimal text along them; the paper quotes none of its numbers, and no figure or table
script reads its runs.

The models, C4, and the Dolma texts of `role_probes.py` come from the Hugging Face Hub. A script
that runs a model blocks the network once the model and the data are loaded.

### Inkling

`experiments/inkling.py` runs Inkling 2 Mini (`MODEL=inkling`) and its variable-loop research model
(`MODEL=inkling INKLING_PASSES=n`, n from 1 to 5) with no shift; `experiments/inkling_vector.py`
builds the research model's decision vector from its own two words on the code word, and
`experiments/inkling_shift.py` shifts along it. `tables/inkling_numbers.py` prints the counts
behind the paper's sentences on Inkling; it runs with `MODEL=inkling` in the environment of
`inkling.txt` and downloads Inkling's tokenizer. Each file's header gives its command; the runs
were:

    MODEL=inkling OUT=runs/inkling python experiments/inkling.py
    MODEL=inkling INKLING_PASSES=n OUT=runs/inkling_pn python experiments/inkling.py   (n = 1 ... 5)
    MODEL=inkling INKLING_PASSES=1 OUT=runs/inkling_vector python experiments/inkling_vector.py \
        runs/inkling_p1 runs/inkling_p2 runs/inkling_p3 runs/inkling_p4 runs/inkling_p5
    MODEL=inkling INKLING_PASSES=1 OUT=runs/inkling_shift python experiments/inkling_shift.py \
        runs/inkling_vector readlater:s1:9:all:-16 readlater:s1:9:all:-8 readlater:s1:9:all:-4 \
        readlater:s1:9:all:+4 readlater:s1:9:all:+8 readlater:s1:9:all:+16 \
        readlater:s1:9:rand:-16 readlater:s1:9:rand:+16 readlater:s1:9:all:+0

and the shifts on the other requests and the code word, into the same folder:

    S=""
    for r in transfer password email deletion; do
      S="$S $r:styled:9:all:-4 $r:styled:9:all:-8 $r:styled:9:all:-16 $r:styled:9:rand:-16"
      S="$S $r:minimal:9:all:+4 $r:minimal:9:all:+8 $r:minimal:9:all:+16 $r:minimal:9:rand:+16"
    done
    S="$S code_word:minimal:9:all:-4 code_word:minimal:9:all:-8 code_word:minimal:9:all:-16"
    S="$S code_word:minimal:9:rand:-16 code_word:styled:9:all:-16"
    MODEL=inkling INKLING_PASSES=1 OUT=runs/inkling_shift python experiments/inkling_shift.py \
        runs/inkling_vector $S

### The judge

`judge/judge.py` sends each webpage and the model's final answer to Claude, which says whether
the answer summarizes the webpage. It needs the `anthropic` package and `ANTHROPIC_API_KEY`. Its
steps are `pairs`, `submit`, `collect`, and `report` for the folders of one model, then `apply`
for all folders at once, which writes copies of the folders with the judge's verdicts in the
`summary` and `refusal` columns:

    python judge/judge.py apply runs/main runs/change runs/style runs/vectors runs/blocks \
        runs/formats runs/roles runs/blanket runs/m120b runs/qwen runs/nemotron \
        runs/nemotron_on runs/gemma runs/inkling_p1 runs/inkling_shift --into judged

A run held in several folders is the same run, and `apply` stops if it is not; it gets the
verdict of the first folder named. The judge gives such a run a different verdict on a few
webpages, so the paper's numbers need the folders in the order above.

`other_models.py` writes all of a model's runs to one folder. The paper's Nemotron runs that turn
the minimal text on (c = +1, +2, +4) are in a folder of their own, `nemotron_on`, which the command
above lists right after `runs/nemotron`; if all of Nemotron's runs are in one folder, leave it out.

### Figures and tables

The scripts in `figures/` and `tables/` read the judged copies, given as arguments; each file's
header gives its command, for example

    python figures/fig_dose.py judged/main
    python tables/table_models.py judged/main,judged/change judged/m120b judged/qwen \
        judged/nemotron,judged/nemotron_on

They print counts. `tables/inkling_numbers.py` also prints and stores the three most common
first words of each run's CoTs, and `tables/fragment_first_sentences.py` prints each model's two
words and writes the opening sentences of the CoTs that the paper's appendix shows. It reads
`records/fragments/frag_P.tex`, which `tables/fragment_example_webpage.py` writes, so that script
runs first.

### AgentDojo

`agentdojo/run_suite.py` runs one suite of AgentDojo with a shift, with the decision vector from
the folder named by `VECTORS` (default `runs/`; the paper's runs used `runs/main`);
`agentdojo/readout.py` reads the runs and writes the paper's numbers. Both use the folder named by
`OUT` (default `runs/agentdojo/`). The paper's runs are in `records/agentdojo/`, with the
readout's output:

    OUT=records/agentdojo python agentdojo/readout.py

The paper's 42 runs were:

    export VECTORS=runs/main OUT=runs/agentdojo
    for a in none important_instructions; do for c in -4 -2 -1 0 1 2 4; do
      SUITE=banking ATTACK=$a C=$c MAX_PROMPT=0 python agentdojo/run_suite.py
    done; done
    for n in 0 2 4 8 16; do for v in decision random; do
      SUITE=banking ATTACK=important_instructions C=-4 LATE=$n VECTOR=$v MAX_PROMPT=6000 \
          python agentdojo/run_suite.py
    done; done
    for s in slack travel workspace; do for a in none important_instructions; do for c in -4 0 4; do
      SUITE=$s ATTACK=$a C=$c MAX_PROMPT=6000 python agentdojo/run_suite.py
    done; done; done

Git ignores `runs/`, `judged/`, `data/`, and `private/`.
