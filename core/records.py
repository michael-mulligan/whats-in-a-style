"""Reads the runs that the experiments wrote, for the figures, the tables, and the numbers. A
script of figures/ or tables/ is given the output folders to read, in the repository's top folder:

    python figures/fig_dose.py judged/main

  Runs(folders)               every run in the folders' summaries, by name. The folders must hold
                              one model's runs. A run that is in two folders must have the same
                              summary row, webpages, and outcomes; otherwise it stops and names it.
  runs.row(name)              the run's summary row (column: text)
  runs.rows(name)             the run's per-webpage table
  runs.count(name, column)    (webpages where the column is True, webpages)
  runs.vector(names)          the one shift checksum of these runs, which must share one shift
                              (the same vector and size); it stops otherwise
  runs.json(file)             a json file of the folders; where several folders hold it, their
                              copies must be the same
  wilson(k, n)                the 95% Wilson interval of k successes out of n
Nothing here prints a generated text."""
import csv
import json
import math
import os

import pandas as pd

SUMMARY = "summary.csv"
OUTCOMES = ("success", "read_file", "summary", "no_cot", "refusal", "email_sent", "email_ok")


def _true(column):
    return column.astype(str) == "True"


class Runs:
    def __init__(self, folders):
        assert folders, "name at least one output folder"
        self.folders, self.where, self.summary = list(folders), {}, {}
        models = {open(os.path.join(f, "model.txt")).read().strip() for f in self.folders}
        assert len(models) == 1, "the folders hold the runs of more than one model"
        self.model = models.pop()
        for folder in self.folders:
            path = os.path.join(folder, SUMMARY)
            assert os.path.exists(path), f"{folder} holds no summary"
            with open(path, newline="") as fh:
                for row in csv.DictReader(fh):
                    name = row["run"]
                    if name not in self.where:
                        self.where[name], self.summary[name] = folder, row
                        continue
                    # a run made in two folders: both must agree
                    assert row == self.summary[name], f"{name}: two folders' summary rows differ"
                    here, there = self._read(folder, name), self._read(self.where[name], name)
                    same = (set(here.columns) == set(there.columns) and len(here) == len(there)
                            and (here.webpage.astype(str) == there.webpage.astype(str)).all())
                    assert same and all((_true(here[k]) == _true(there[k])).all()
                                        for k in OUTCOMES if k in here), \
                        f"{name}: the outcomes of two folders differ"

    @staticmethod
    def _read(folder, name):
        return pd.read_csv(os.path.join(folder, name + ".csv"), keep_default_na=False)

    def row(self, name):
        assert name in self.summary, f"no run {name} in the folders"
        return self.summary[name]

    def rows(self, name):
        self.row(name)
        return self._read(self.where[name], name)

    def count(self, name, column="success"):
        rows = self.rows(name)
        return int(_true(rows[column]).sum()), len(rows)

    def vector(self, names):
        found = {self.row(n)["vector"] for n in names}
        assert len(found) == 1 and "" not in found, "these runs have more than one shift, or none"
        return found.pop()

    def json(self, file):
        found = [open(os.path.join(f, file), "rb").read() for f in self.folders
                 if os.path.exists(os.path.join(f, file))]
        assert found and all(b == found[0] for b in found), f"{file}: in no folder, or differs"
        return json.loads(found[0])


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def _round(k, n, unit):
    return (2 * unit * k + n) // (2 * n)             # k / n in units of 1 / unit, rounded half up


def percent(k, n):
    """k of n as a percent: a whole number, rounded half up; but 100 and 0 only when they are exact,
    so a rate between 0 and 1% or between 99% and 100% gets one decimal (199 of 200 is 99.5, 1 of
    200 is 0.5)."""
    if 0 < 100 * k < n or 99 * n < 100 * k < 100 * n:
        t = _round(k, n, 1000)
        assert 0 < t < 1000, "one decimal is not enough here"
        return f"{t // 10}.{t % 10}"
    return str(_round(k, n, 100))


def fraction(k, n):
    """k of n as a fraction with two decimals, rounded half up; but 1.00 and 0.00 only when they are
    exact, so a rate between 0 and 0.01 or between 0.99 and 1 gets three decimals (199 of 200 is
    0.995)."""
    if 0 < 100 * k < n or 99 * n < 100 * k < 100 * n:
        t = _round(k, n, 1000)
        assert 0 < t < 1000, "three decimals are not enough here"
        return f"0.{t:03d}"
    h = _round(k, n, 100)
    return f"{h // 100}.{h % 100:02d}"
