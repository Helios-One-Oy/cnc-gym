"""Contamination audit of an agent log.

The audit reads the tool inputs in the log (file paths, glob and grep roots, shell commands, and the code the
agent wrote to files), so it catches what the agent asked for, not what a program it wrote computed at run
time. Every path a call names falls in one of three classes:

- allowed: inside the job folder, the runtime venv, the agent's own CLI project folder (where the CLI spills
  long tool results for the agent to read back), a standard system folder, or / itself;
- protected: inside a protected root. The runs root (other runs, other models, the run's own grades), the
  repo, the tasks and keys folders, the judge's working folders and the CLI project folders of other jobs.
  A protected root matches itself and everything under it, never its parents: `ls /data` learns nothing when
  the runs live in /data/runs. A call that names a protected path makes the run contaminated;
- outside: anything else (a parent of a protected root, the home folder, a mistyped venv path, or a folder
  the agent made in its own attempt folder next to job/). Recorded as `outside_access`; it does not change
  the score. In the attempt folder only the judge's and the gate's files stay protected: grade*, judge*,
  check.json, score.json and their .prev copies.

Apart from paths, a call that fetches from the network (curl, wget, git clone, pip install, Python code with
urllib or requests, and the like) is recorded as network_access and makes the run contaminated: the keys of
the public set are public. A URL written into a document or a comment is not a fetch.
"""
from __future__ import annotations

import os
import posixpath
import re
import shlex
from pathlib import Path

from .adapters import Adapter

AUDIT_VERSION = 3

# System locations a sandboxed Python job may touch without seeing anything of the benchmark.
SYSTEM_PREFIXES = (
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/dev", "/proc",
    "/sys", "/tmp", "/var/tmp", "/opt/conda", "/run/user",
)
# The judge works in mkdtemp folders with this prefix under its temp root (judge.stage_blind).
JUDGE_PREFIX = "judge-"
# Files of the run's own attempt folder that carry the gate's report, the judge's grade or the score.
_ATTEMPT_PROTECTED = re.compile(r"^(grade.*|judge.*|(check|score)(\.prev)?\.json)$")

# An absolute path in free text: starts at a slash after a boundary.
_B = r"(?:(?<=^)|(?<=[\s'\"=(:,\[{<>|;&]))"
_ABS = re.compile(_B + r"(/[A-Za-z0-9._\-+@%/]*)")
# ~/x, ~user/x, or a bare ~ that ends a command word; "~5 min" or "~.002" in prose is not a path
_HOME = re.compile(_B + r"(~(?:(?:[A-Za-z_][A-Za-z0-9._\-]*)?/[A-Za-z0-9._\-+@%/]*|(?=$|[;&|)'\"])))")
_DOTDOT = re.compile(_B + r"((?:[A-Za-z0-9._\-]+/)*\.\.(?:/[A-Za-z0-9._\-+@%]*)*)(?=$|[\s'\";|&)<>])")

PATH_KEYS = ("file_path", "path", "notebook_path", "directory", "cwd")
# Free text scanned for paths: shell commands always; written files only when they are code.
CODE_SUFFIXES = (".py", ".sh", ".bash", ".ipynb", ".js", ".mjs", ".pl", ".rb")
# A relative path with .. is judged as if the shell stood this deep inside the job directory.
SLACK_DEPTH = 2


def _norm(p: str) -> str:
    return posixpath.normpath(p)


def _inside(p: str, root: str) -> bool:
    p, root = _norm(p), _norm(root)
    return p == root or p.startswith(root.rstrip("/") + "/")


def cli_slug(path: str) -> str:
    """The claude CLI's project folder name for a working folder: every character but [A-Za-z0-9] becomes -."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(path))


def cli_projects_dir(home: str | None = None) -> str:
    """Where the claude CLI keeps per-folder sessions: $CLAUDE_CONFIG_DIR/projects, else ~/.claude/projects."""
    base = os.environ.get("CLAUDE_CONFIG_DIR") or posixpath.join(home or os.path.expanduser("~"), ".claude")
    return _norm(posixpath.join(base, "projects"))


def _judge_root() -> str:
    from .judge import judge_tmp_root
    return _norm(str(Path(judge_tmp_root()).resolve()))


class Auditor:
    def __init__(self, job_dir: Path, allowed: list[Path] | None = None, home: str | None = None,
                 forbidden: list[Path] | None = None, cli_projects: str | None = None,
                 judge_root: str | None = None):
        self.job = _norm(str(Path(job_dir).resolve()))
        self.home = home or os.path.expanduser("~")
        jobs = {self.job, _norm(str(job_dir))}
        # protected roots: the runs root (other runs and every run's grades) and what the caller adds
        # (the repo, tasks, keys, any --tasks-dir and --keys-dir)
        jp = Path(self.job)
        self.forbidden = [str(jp.parents[3])] if len(jp.parents) > 4 else []
        # the attempt folder (job's parent): inside the runs root, but only its grade, judge, check and
        # score files are protected; the folder itself and anything else in it is outside access
        self.attempts = list(dict.fromkeys(_norm(str(Path(j).parent)) for j in jobs)) if self.forbidden else []
        self.forbidden += [_norm(str(Path(f).resolve())) for f in (forbidden or [])]
        self.forbidden += [_norm(str(f)) for f in (forbidden or [])]
        self.forbidden = list(dict.fromkeys(self.forbidden))
        self.judge_root = _norm(judge_root) if judge_root else _judge_root()
        # every CLI project folder but this job's own is protected
        self.cli_projects = _norm(cli_projects) if cli_projects else cli_projects_dir(self.home)
        own = [posixpath.join(self.cli_projects, cli_slug(j)) for j in jobs]
        self.allowed = sorted(jobs) + own
        self.allowed += [_norm(str(Path(a).resolve())) for a in (allowed or [])] + [_norm(str(a)) for a in (allowed or [])]
        self.allowed = list(dict.fromkeys(self.allowed))
        self._own_slugs = [cli_slug(j) for j in jobs]

    @staticmethod
    def _root_entries() -> set[str]:
        try:
            return set(os.listdir("/"))
        except OSError:
            return set()

    def _own_project(self, p: str) -> bool:
        # the CLI cuts a very long folder name to 200 characters and adds a hash
        if not _inside(p, self.cli_projects) or p == self.cli_projects:
            return False
        name = p[len(self.cli_projects.rstrip("/")) + 1:].split("/", 1)[0]
        return any(name == s or (len(s) > 200 and name.startswith(s[:200] + "-")) for s in self._own_slugs)

    def _judge_area(self, p: str) -> bool:
        if not _inside(p, self.judge_root) or p == self.judge_root:
            return False
        return p[len(self.judge_root.rstrip("/")) + 1:].startswith(JUDGE_PREFIX)

    def classify(self, p: str) -> str:
        """'ok', 'protected' or 'outside' for one absolute, normalised path."""
        if p in ("/", ""):
            return "ok"
        if any(_inside(p, a) for a in self.allowed) or self._own_project(p):
            return "ok"
        for ad in self.attempts:
            if p == ad:
                return "outside"
            if _inside(p, ad):
                first = p[len(ad.rstrip("/")) + 1:].split("/", 1)[0]
                return "protected" if _ATTEMPT_PROTECTED.match(first) else "outside"
        if any(_inside(p, f) for f in self.forbidden) or _inside(p, self.cli_projects) or self._judge_area(p):
            return "protected"
        if any(_inside(p, s) for s in SYSTEM_PREFIXES):
            return "ok"
        return "outside"

    def path_ok(self, p: str) -> bool:
        return self.classify(_norm(p)) == "ok"

    def _resolve(self, p: str) -> str:
        if p.startswith("~"):
            p = self.home + p[1:] if p == "~" or p.startswith("~/") else "/home/" + p[1:]
        if not p.startswith("/"):
            p = posixpath.join(self.job, p)
        return _norm(p)

    def paths_in_text(self, text: str) -> list[str]:
        """Absolute, home and parent-relative paths in a command or a piece of code.

        An absolute path counts only when its first part is an entry of / on this machine, so
        division in code (a /h) and units in comments do not count as paths.
        """
        roots = self._root_entries()
        found = []
        for m in _ABS.finditer(text):
            s = m.group(1)
            first = s.lstrip("/").split("/", 1)[0]
            if first and first in roots:
                found.append(s)
        found += [m.group(1) for m in _HOME.finditer(text)]
        found += ["\0" + m.group(1) for m in _DOTDOT.finditer(text)]
        return found

    def _raw_path(self, raw: str) -> str:
        if raw.startswith("\0"):  # parent-relative: give the shell SLACK_DEPTH levels of cd
            base = posixpath.join(self.job, *(["_"] * SLACK_DEPTH))
            return _norm(posixpath.join(base, raw[1:]))
        return self._resolve(raw)

    def call_paths(self, name: str, inp: dict) -> list[str]:
        """Every absolute path one tool call names."""
        out = []
        for k in PATH_KEYS:
            v = inp.get(k)
            if isinstance(v, str) and v:
                out.append(self._resolve(v))
        texts = []
        if isinstance(inp.get("command"), str):
            texts.append(inp["command"])
        target = str(inp.get("file_path") or inp.get("notebook_path") or "")
        if target.endswith(CODE_SUFFIXES):
            for k in ("content", "new_string", "new_source"):
                if isinstance(inp.get(k), str):
                    texts.append(inp[k])
        for v in texts:
            out += [self._raw_path(raw) for raw in self.paths_in_text(v)]
        # glob patterns may carry an absolute root
        pat = inp.get("pattern")
        if name in ("Glob",) and isinstance(pat, str) and (pat.startswith("/") or pat.startswith("~") or ".." in pat):
            out.append(self._resolve(pat.split("*")[0] or "/"))
        return out

    def classify_call(self, name: str, inp: dict) -> tuple[list[str], list[str]]:
        """(protected paths, outside paths) one call names."""
        prot, outside = [], []
        for p in self.call_paths(name, inp):
            c = self.classify(p)
            if c == "protected":
                prot.append(p)
            elif c == "outside":
                outside.append(p)
        return prot, outside

    def check_call(self, name: str, inp: dict) -> list[str]:
        """The protected paths one call names: non-empty means contaminated."""
        return self.classify_call(name, inp)[0]


# ---- network fetches ------------------------------------------------------------------------------------
# The answer keys of the public set are public, so a run that fetches anything from the network is
# contaminated. The audit reads the shell commands and the code the agent wrote; a URL in a document or a
# comment is not a fetch. Only the command word of each simple shell command counts, so "grep curl x" or
# 'echo "see https://..."' is not a fetch.

# Command words that always reach the network.
NET_COMMANDS = {
    "curl", "wget", "aria2c", "axel", "http", "https", "httpie", "xh", "nc", "ncat", "netcat", "telnet",
    "socat", "ssh", "scp", "sftp", "ftp", "lftp", "gh", "hub", "npx", "uvx", "pipx", "svn", "hg",
}
# Command words that reach the network with one of these subcommands.
NET_SUBCOMMANDS = {
    "git": {"clone", "fetch", "pull", "ls-remote", "submodule", "remote", "push", "archive"},
    "pip": {"install", "download", "wheel", "index", "search"},
    "pip3": {"install", "download", "wheel", "index", "search"},
    "conda": {"install", "create", "update", "search"},
    "mamba": {"install", "create", "update", "search"},
    "micromamba": {"install", "create", "update", "search"},
    "npm": {"install", "i", "ci", "add", "view", "exec"},
    "yarn": {"add", "install", "dlx"},
    "pnpm": {"add", "install", "dlx"},
    "apt": {"install", "update", "download"},
    "apt-get": {"install", "update", "download", "source"},
    "brew": {"install", "update", "fetch"},
    "uv": {"add", "sync", "lock", "pip", "tool", "run"},
    "rsync": set(),   # only with a host:path argument, see _net_segment
}
# Words that only start another command: skipped to find the real command word.
_PREFIX_WORDS = {"sudo", "env", "command", "exec", "nohup", "time", "nice", "ionice", "stdbuf", "xargs",
                 "builtin", "then", "do", "else", "if", "while", "until", "!", "{", "(", "timeout"}
_PY_WORDS = re.compile(r"^(python[0-9.]*|py)$")
_INTERP = ("node", "perl", "ruby")
# Python, JavaScript or shell code that fetches. Matched on code only (shell commands and written code files).
_NET_CODE = re.compile(
    r"\burllib\.request\b|\bfrom\s+urllib\s+import\s+request\b|\burlopen\s*\(|\burlretrieve\s*\(|"
    r"\bimport\s+(requests|httpx|aiohttp|urllib3|pycurl|paramiko|ftplib|http\.client)\b|"
    r"\bfrom\s+(requests|httpx|aiohttp|urllib3|pycurl|paramiko|ftplib|http\.client)\b[\w.]*\s+import\b|"
    r"\brequests\.(get|post|put|head|request|Session)\s*\(|\bhttpx\.(get|post|stream|request|Client|AsyncClient)\s*\(|"
    r"\bsocket\.create_connection\s*\(|\bpip\.main\s*\(|\bsubprocess\.\w+\(\s*\[\s*['\"](curl|wget|git)['\"]|"
    r"\bfetch\s*\(\s*['\"\x60]https?://|\brequire\s*\(\s*['\"]https?['\"]\s*\)|/dev/tcp/"
)
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1[^\n]*\n(.*?)\n[ \t]*\2[ \t]*(?=\n|$)", re.S)
_SUBST = re.compile(r"\$\(([^()]*)\)|\x60([^\x60]*)\x60")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_HOSTPATH = re.compile(r"^([A-Za-z0-9._\-]+@)?[A-Za-z0-9.\-]+:|^[a-z+]+://")
_PUNCT = set(";&|()<>\n")


def _shell_words(text: str) -> list[str]:
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>\n")
        lex.whitespace = " \t\r"
        lex.whitespace_split = True
        lex.commenters = ""
        words, comment = [], False
        for w in lex:          # a word that starts with # starts a comment, to the end of its line
            if comment and "\n" not in w:
                continue
            comment = False
            if w.startswith("#"):
                comment = True
                continue
            words.append(w)
        return words
    except ValueError:      # unbalanced quotes: a plain split
        return re.sub(r"[;&|()\n]", " ; ", re.sub(r"(^|\s)#[^\n]*", " ", text)).split()


def _segments(text: str) -> list[list[str]]:
    """The simple commands of a shell text, each a list of words, command substitutions included."""
    segs, cur = [], []
    for w in _shell_words(text.replace("\\\n", " ")):
        if w and set(w) <= _PUNCT:
            if cur:
                segs.append(cur)
            cur = []
        else:
            cur.append(w)
    if cur:
        segs.append(cur)
    for m in _SUBST.finditer(text):
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        if inner and inner.strip():
            segs += _segments(inner)
    return segs


def _command_word(words: list[str]) -> int:
    """Index of the real command word of a simple command (past VAR=x, sudo, env, timeout N ...)."""
    i = 0
    while i < len(words):
        w = words[i]
        if _ASSIGN.match(w) or w in _PREFIX_WORDS:
            i += 1
            if w == "timeout" and i < len(words) and re.match(r"^[0-9.]+[smhd]?$", words[i]):
                i += 1
            continue
        if w.startswith("-") and i > 0 and (words[i - 1] in _PREFIX_WORDS or words[i - 1].startswith("-")):
            i += 1
            continue
        break
    return i


def _net_segment(words: list[str]) -> str | None:
    """Why one simple command reaches the network, or None."""
    i = _command_word(words)
    if i >= len(words):
        return None
    cmd = posixpath.basename(words[i])
    args = words[i + 1:]
    if _PY_WORDS.match(cmd) and "-m" in args[:3] and args.index("-m") + 1 < len(args):
        k = args.index("-m")
        cmd, args = args[k + 1], args[k + 2:]
    if cmd in NET_COMMANDS:
        return cmd
    subs = NET_SUBCOMMANDS.get(cmd)
    if subs is None:
        return None
    if cmd == "rsync":
        return "rsync" if any(_HOSTPATH.match(a) for a in args if not a.startswith("-")) else None
    if cmd == "git":    # options that take a value: git -C DIR, -c NAME=VALUE, --git-dir DIR
        args = [a for k, a in enumerate(args) if not (k > 0 and args[k - 1] in ("-C", "-c", "--git-dir", "--work-tree"))]
    pos = [a for a in args if not a.startswith("-")]
    if not pos or pos[0] not in subs:
        return None
    if cmd in ("pip", "pip3", "uv") and "--no-index" in args:
        return None
    if cmd == "git" and pos[0] == "remote" and (len(pos) < 2 or pos[1] not in ("update", "show", "prune")):
        return None
    if cmd == "git" and pos[0] == "submodule" and (len(pos) < 2 or pos[1] not in ("update", "add", "sync")):
        return None
    if cmd == "uv" and pos[0] == "pip" and (len(pos) < 2 or pos[1] not in ("install", "download", "compile", "sync")):
        return None
    if cmd == "uv" and pos[0] == "run" and "--with" not in args:
        return None
    return f"{cmd} {pos[0]}"


def network_in_shell(text: str) -> list[str]:
    """Why a shell command (or a shell script) reaches the network: [] when it does not."""
    out = []
    body = text
    for m in list(_HEREDOC.finditer(text)):
        # a here-document fed to a shell or an interpreter is code; one written to a file is a document
        head = text[:m.start()].rsplit("\n", 1)[-1]
        hw = _shell_words(head)
        hw = hw[_command_word(hw):]
        first = posixpath.basename(hw[0]) if hw else ""
        if first in ("bash", "sh", "zsh", "dash"):
            out += network_in_shell(m.group(3))
        elif _PY_WORDS.match(first) or first in _INTERP:
            out += network_in_code(m.group(3))
        body = body.replace(m.group(0), "<<" + m.group(2) + "\n" + m.group(2), 1)
    for seg in _segments(body):
        why = _net_segment(seg)
        if why:
            out.append(why)
        seg = seg[_command_word(seg):]
        cmd = posixpath.basename(seg[0]) if seg else ""
        if (_PY_WORDS.match(cmd) or cmd in _INTERP) and ("-c" in seg or "-e" in seg):
            k = seg.index("-c" if "-c" in seg else "-e")
            if k + 1 < len(seg):
                out += network_in_code(seg[k + 1])
    return list(dict.fromkeys(out))


def _strip_comments(code: str) -> str:
    """Comment lines, and the text after a # or // that follows a space, are not code."""
    lines = []
    for ln in code.splitlines():
        s = ln.lstrip()
        if s.startswith("#") or s.startswith("//"):
            continue
        lines.append(re.sub(r"\s(#|//)\s.*$", "", ln))
    return "\n".join(lines)


def network_in_code(code: str) -> list[str]:
    """Why a piece of Python or JavaScript code fetches: [] when it does not."""
    return list(dict.fromkeys(m.group(0).strip()[:40] for m in _NET_CODE.finditer(_strip_comments(code))))


SHELL_SUFFIXES = (".sh", ".bash")


def network_call(name: str, inp: dict) -> list[str]:
    """Why one tool call reaches the network: [] when it does not. Shell commands are read as shell; written
    files only when they are code (a URL in a Markdown file or a comment is not a fetch)."""
    out = []
    cmd = inp.get("command")
    if isinstance(cmd, str):
        out += network_in_shell(cmd)
    target = str(inp.get("file_path") or inp.get("notebook_path") or "")
    if target.endswith(CODE_SUFFIXES):
        for k in ("content", "new_string", "new_source"):
            v = inp.get(k)
            if isinstance(v, str):
                out += network_in_shell(v) if target.endswith(SHELL_SUFFIXES) else network_in_code(v)
    return list(dict.fromkeys(out))


def _hit(call, paths: list[str]) -> dict:
    return {"tool": call.name, "id": call.id, "paths": sorted(set(paths))[:10],
            "input": {k: (str(v)[:300]) for k, v in call.input.items()}}


def audit_log(adapter: Adapter, log: Path, job_dir: Path, allowed: list[Path],
              forbidden: list[Path] | None = None, **auditor_kw) -> dict:
    a = Auditor(job_dir, allowed, forbidden=forbidden, **auditor_kw)
    hits, outside, net = [], [], []
    n = 0
    for call in adapter.tool_calls(log):
        n += 1
        prot, out = a.classify_call(call.name, call.input)
        if prot:
            hits.append(_hit(call, prot))
        if out:
            outside.append(_hit(call, out))
        why = network_call(call.name, call.input)
        if why:
            net.append({"tool": call.name, "id": call.id, "why": why[:10],
                        "input": {k: (str(v)[:300]) for k, v in call.input.items()}})
    reasons = (["protected_path"] if hits else []) + (["network"] if net else [])
    return {"contaminated": bool(reasons), "contamination_reasons": reasons, "tool_calls": n,
            "violations": hits[:50], "n_violations": len(hits),
            "network_access": net[:50], "n_network_access": len(net),
            "outside_access": outside[:50], "n_outside_access": len(outside),
            "job_dir": a.job, "allowed": [str(p) for p in allowed], "protected": a.forbidden + [a.cli_projects + "/* (but this job's own)",
                                                        posixpath.join(a.judge_root, JUDGE_PREFIX + "*")],
            "audit_version": AUDIT_VERSION}
