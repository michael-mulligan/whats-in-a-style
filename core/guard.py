"""Guard for the scripts that run a model on the simulated test.

The scripts only compare and store the text that a model writes. The guard looks for code that
could execute that text or send it anywhere.

static_check(paths) parses each file and stops the script if a file holds
  - an import of a module in BAD_MODULES;
  - a call of os.<name> for a name in BAD_OS;
  - a call of eval, compile, or __import__;
  - a call of exec whose argument neither calls open() nor names a variable that was assigned
    from an expression that calls open().
A script that runs a model passes its own path and the path of every file whose source it runs.
Installed packages are not checked, nor the code that role_probes.py imports from the
repository of Ye et al.

block_network() replaces the connect functions of Python's socket module by a function that
raises an error. A script calls it after it has loaded the model and the data."""
import ast, os, socket

BAD_MODULES = {"subprocess", "socket", "requests", "urllib", "urllib3", "http", "smtplib", "ftplib",
               "telnetlib", "paramiko", "pexpect", "shutil"}
BAD_OS = {"system", "popen", "remove", "unlink", "rmdir", "removedirs", "execv", "execve", "execl",
          "execle", "execlp", "execlpe", "execvp", "execvpe", "spawnl", "spawnle", "spawnlp",
          "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe", "fork", "kill"}
BAD_CALLS = {"eval", "compile", "__import__"}

def _has_open(node, file_names):
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "open":
            return True
        if isinstance(n, ast.Name) and n.id in file_names:
            return True
    return False

def _violations(path):
    tree = ast.parse(open(path).read(), filename=path); out = []
    # names bound to text read from a file
    file_names = {t.id for n in ast.walk(tree)
                  if isinstance(n, ast.Assign) and _has_open(n.value, set())
                  for t in n.targets if isinstance(t, ast.Name)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [f"import {a.name}" for a in n.names if a.name.split(".")[0] in BAD_MODULES]
        elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in BAD_MODULES:
            out.append(f"from {n.module} import ...")
        elif isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in BAD_CALLS:
                out.append(f"{f.id}(...)")
            if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                    and f.value.id == "os" and f.attr in BAD_OS):
                out.append(f"os.{f.attr}(...)")
            if (isinstance(f, ast.Name) and f.id == "exec"
                    and not (n.args and _has_open(n.args[0], file_names))):
                out.append("exec(...) on text not read from a file")
    return [f"{os.path.basename(path)}:{v}" for v in out]

def static_check(paths):
    bad = [v for p in paths for v in _violations(p)]
    if bad:
        raise SystemExit("guard: refusing to run, the harness contains: " + "; ".join(bad))
    print("guard: static check passed for", ", ".join(os.path.basename(p) for p in paths),
          flush=True)

def block_network():
    def blocked(*a, **k):
        raise RuntimeError("guard: network access is blocked while the model runs")
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    print("guard: network blocked", flush=True)
