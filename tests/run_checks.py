"""Checks of the repository.

Run from any folder:
    python3 tests/run_checks.py                    run every check
    python3 tests/run_checks.py --write-manifest   write the manifest from the files present

The checks:
1. Every Python file parses.
2. Every script that calls guard.static_check, itself or through run.start, passes it.
3. Every file under records/ and texts/ and every JSON file under figures/ and tables/ has the
   checksum listed in records/MANIFEST.sha256, and no such file is missing from the list.
4. Every file of texts is loaded by a script, each of its top-level keys is named in the code,
   and every key that the code reads from it by name is in it.
"""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "records", "MANIFEST.sha256")


def python_files():
    out = []
    for folder, subfolders, names in os.walk(ROOT):
        subfolders[:] = [d for d in subfolders if d != "__pycache__" and not d.startswith(".")]
        out += [os.path.join(folder, n) for n in names if n.endswith(".py")]
    return sorted(out)


def record_files():
    out = []
    for folder, subfolders, names in os.walk(os.path.join(ROOT, "records")):
        subfolders[:] = [d for d in subfolders if not d.startswith(".")]
        out += [os.path.join(folder, n) for n in names
                if n != os.path.basename(MANIFEST) and not n.startswith(".")]
    texts = os.path.join(ROOT, "texts")
    out += [os.path.join(texts, n) for n in os.listdir(texts)
            if not n.startswith(".") and os.path.isfile(os.path.join(texts, n))]
    for folder in ("figures", "tables"):
        where = os.path.join(ROOT, folder)
        out += [os.path.join(where, n) for n in os.listdir(where)
                if n.endswith(".json") and not n.startswith(".")]
    return sorted(os.path.relpath(p, ROOT) for p in out)


def sha256(path):
    with open(os.path.join(ROOT, path), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_parse():
    bad = []
    for p in python_files():
        try:
            with open(p) as fh:
                ast.parse(fh.read(), filename=p)
        except SyntaxError as e:
            bad.append(f"{os.path.relpath(p, ROOT)}: {e.msg} (line {e.lineno})")
    return len(python_files()), bad


def check_guard():
    path = os.path.join(ROOT, "core", "guard.py")
    spec = importlib.util.spec_from_file_location("guard", path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    n, bad = 0, []
    for p in python_files():
        with open(p) as fh:
            source = fh.read()
        if "guard.static_check" not in source and "run.start(" not in source:
            continue
        n += 1
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                guard.static_check([p])
        except SystemExit as e:
            bad.append(f"{os.path.relpath(p, ROOT)}: {e}")
    return n, bad


def check_manifest():
    with open(MANIFEST) as fh:
        lines = [line.rstrip("\n").split("  ", 1) for line in fh if line.strip()]
    listed = {path: digest for digest, path in lines}
    present = record_files()
    bad = [f"{p}: not in the manifest" for p in present if p not in listed]
    bad += [f"{p}: in the manifest, not present" for p in listed if p not in present]
    bad += [f"{p}: checksum differs" for p in present if p in listed and sha256(p) != listed[p]]
    return len(present), bad


def check_texts():
    """Every file of texts is loaded by a script, each of its top-level keys is named in the code,
    and every key that the code reads from it by a constant subscript is in it.

    A file is loaded by a top-level assignment whose value names it (texts/NAME.json); the name it
    is assigned to may be read directly or as a module's attribute.
    """
    trees = []
    for p in python_files():
        with open(p) as fh:
            trees.append(ast.parse(fh.read()))
    named, loads, reads = set(), {}, {}
    for tree in trees:
        named |= {c.value for c in ast.walk(tree)
                  if isinstance(c, ast.Constant) and isinstance(c.value, str)}
        for node in tree.body:
            if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
                continue
            files = [c.value for c in ast.walk(node) if isinstance(c, ast.Constant)
                     and isinstance(c.value, str) and c.value.startswith("texts/")]
            if files:
                loads.setdefault(node.targets[0].id, set()).add(os.path.basename(files[0]))
    for tree in trees:
        for s in ast.walk(tree):
            if not isinstance(s, ast.Subscript) or not isinstance(s.slice, ast.Constant):
                continue
            base = getattr(s.value, "id", "") or getattr(s.value, "attr", "")
            for name in loads.get(base, ()):
                reads.setdefault(name, set()).add(s.slice.value)
    loaded = set().union(*loads.values()) if loads else set()
    files = sorted(n for n in os.listdir(os.path.join(ROOT, "texts"))
                   if not n.startswith(".") and n.endswith(".json"))
    bad = []
    for name in files:
        with open(os.path.join(ROOT, "texts", name)) as fh:
            held = set(json.load(fh))
        if name not in loaded:
            bad.append(f"texts/{name}: loaded by no script")
        unnamed, missing = held - named, reads.get(name, set()) - held
        if unnamed or missing:
            bad.append(f"texts/{name}: {len(unnamed)} keys not named in the code, "
                       f"{len(missing)} keys read but not in the file")
    return len(files), bad


def main():
    if "--write-manifest" in sys.argv:
        files = record_files()
        with open(MANIFEST, "w") as fh:
            fh.writelines(f"{sha256(p)}  {p}\n" for p in files)
        print(f"DONE wrote {os.path.relpath(MANIFEST, ROOT)} with {len(files)} files")
        return 0
    failed = False
    checks = (("parse", check_parse), ("guard", check_guard), ("manifest", check_manifest),
              ("texts", check_texts))
    for name, check in checks:
        n, bad = check()
        print(f"{'FAIL' if bad else 'DONE'} {name}: {n} files, {len(bad)} failures")
        for line in bad:
            print("  " + line)
        failed = failed or bool(bad)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
