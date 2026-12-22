"""Agent CLI adapters.

One small class per command-line agent. The runner only uses this interface, so another CLI
(gemini, say) is one more class. Two are implemented: claude (Claude Code) and codex (OpenAI Codex CLI).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# Text that marks a run that died from an API or quota error or a rate limit, not from the model's own work.
API_ERROR_RE = re.compile(
    r"API Error|rate.?limit|overloaded|\b(429|500|502|503|504|529)\b|ECONNREFUSED|ECONNRESET|"
    r"socket hang up|fetch failed|Connection error|Could not resolve|authentication_error|"
    r"invalid x-api-key|OAuth token|quota|upstream",
    re.IGNORECASE,
)


@dataclass
class AgentStats:
    """What the runner reads back from one agent log."""
    turns: int = 0
    input_tokens: int = 0          # uncached input
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    session_id: str | None = None
    result_text: str = ""
    result_seen: bool = False      # the CLI wrote its final result record
    is_error: bool = False         # the CLI said the session ended in an error
    api_error: bool = False        # the error came from the API (an API or quota error, a rate limit)
    error_text: str = ""
    cost_usd: float | None = None
    served_models: list = field(default_factory=list)   # model names on the assistant messages


    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def as_dict(self) -> dict:
        return {
            "turns": self.turns,
            "input_tokens": self.total_input_tokens,
            "input_tokens_uncached": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "session_id": self.session_id,
            "result_seen": self.result_seen,
            "is_error": self.is_error,
            "api_error": self.api_error,
            "error_text": self.error_text[:2000],
            "served_models": list(self.served_models),
        }


@dataclass
class ToolCall:
    name: str
    input: dict = field(default_factory=dict)
    id: str | None = None


EFFORTS = ("low", "medium", "high")   # xhigh and max are never allowed (cost)
DEFAULT_EFFORT = "high"
SYNTHETIC_MODELS = {"<synthetic>"}    # the CLI's own stand-in messages (API errors), not a served model


def check_effort(effort: str | None) -> str:
    e = (effort or DEFAULT_EFFORT).strip().lower()
    if e not in EFFORTS:
        raise ValueError(f"effort {effort!r} not allowed; use one of {', '.join(EFFORTS)}")
    return e


def model_matches(requested: str, served: str) -> bool:
    """True when the served model name is the requested one (an alias or a dated id counts)."""
    if served == requested:
        return True
    if requested in ("opus", "sonnet", "haiku", "fable"):
        return served.startswith(f"claude-{requested}-")
    # a dated snapshot of the requested id, e.g. claude-x-1-2 and claude-x-1-2-20261201
    return served.startswith(requested + "-") and served[len(requested) + 1:].isdigit()


def mismatched_models(requested: str, served) -> list[str]:
    return sorted(m for m in served or [] if m not in SYNTHETIC_MODELS and not model_matches(requested, m))


class Adapter:
    """Interface for one agent CLI."""

    name = "base"

    def agent_command(self, prompt: str, model: str, cwd: Path, effort: str = DEFAULT_EFFORT) -> list[str]:
        raise NotImplementedError

    def judge_command(self, prompt: str, model: str, cwd: Path, effort: str = DEFAULT_EFFORT) -> list[str]:
        return self.agent_command(prompt, model, cwd, effort)

    def health_command(self, model: str) -> list[str]:
        raise NotImplementedError

    def env(self, base: dict[str, str]) -> dict[str, str]:
        return dict(base)

    def private_roots(self) -> list[Path]:
        """Folders of the CLI that hold other runs' sessions; the audit protects them."""
        return []

    def collect(self, log: Path) -> None:
        """Called once after the agent process ends: copy what the CLI keeps elsewhere next to the log."""

    def parse_log(self, path: Path) -> AgentStats:
        raise NotImplementedError

    def tool_calls(self, path: Path) -> Iterator[ToolCall]:
        raise NotImplementedError


def _read_jsonl(path: Path) -> Iterator[dict]:
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return
    with fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                yield d


# Environment variables of a parent Claude Code session that must not leak into a child run.
_PARENT_SESSION_VARS = re.compile(
    r"^(CLAUDECODE|CLAUDE_CODE_(SESSION_ID|ENTRYPOINT|CHILD_.*|MESSAGING_.*|TASK_LIST_ID|EXECPATH|"
    r"SESSION_ATTENDED|EXPERIMENTAL_CODE_MODE|SIMPLE|SAFE_MODE)|CLAUDE_PID|CLAUDE_AGENT_SDK_VERSION|AI_AGENT|"
    r"CLAUDE_EFFORT)$"
)


class ClaudeAdapter(Adapter):
    """Claude Code in print mode with stream-json output.

    The child gets no user customizations (--safe-mode: no CLAUDE.md, skills, hooks, plugins; no MCP
    servers), so every model sees the same brief. Auth and the API endpoint come from the environment
    the claude CLI already uses on this machine.
    """

    name = "claude"
    exe = "claude"
    # The only tools the agent and the judge get: files and a shell. No subagents (keeps the agent count
    # and the audit honest), no web, no skills, no scheduling or messaging tools.
    tools = ["Bash", "Read", "Write", "Edit", "Glob", "Grep"]
    isolation = ["--safe-mode", "--strict-mcp-config", "--disable-slash-commands"]

    def _base(self, prompt: str, model: str, effort: str) -> list[str]:
        return [
            self.exe, "-p", prompt, "--model", model, "--effort", check_effort(effort),
            "--permission-mode", "bypassPermissions",
            "--output-format", "stream-json", "--verbose",
            *self.isolation, "--tools", ",".join(self.tools),
        ]

    def agent_command(self, prompt: str, model: str, cwd: Path, effort: str = DEFAULT_EFFORT) -> list[str]:
        return self._base(prompt, model, effort)

    def judge_command(self, prompt: str, model: str, cwd: Path, effort: str = DEFAULT_EFFORT) -> list[str]:
        return self._base(prompt, model, effort)

    def health_command(self, model: str) -> list[str]:
        return [self.exe, "-p", "reply with just: pong", "--model", model, *self.isolation, "--tools", ""]

    def env(self, base: dict[str, str]) -> dict[str, str]:
        env = {k: v for k, v in base.items() if not _PARENT_SESSION_VARS.match(k)}
        env["IS_SANDBOX"] = "1"
        env.setdefault("DISABLE_AUTOUPDATER", "1")
        return env

    def parse_log(self, path: Path) -> AgentStats:
        st = AgentStats()
        seen_msgs: dict[str, dict] = {}
        last_text = ""
        served: set[str] = set()
        for d in _read_jsonl(path):
            t = d.get("type")
            if d.get("session_id") and not st.session_id:
                st.session_id = d["session_id"]
            if t == "assistant" and not d.get("parent_tool_use_id"):
                msg = d.get("message") or {}
                if isinstance(msg.get("model"), str) and msg["model"]:
                    served.add(msg["model"])
                mid = msg.get("id") or f"_{len(seen_msgs)}"
                if msg.get("usage"):
                    seen_msgs[mid] = msg["usage"]
                else:
                    seen_msgs.setdefault(mid, {})
                for block in msg.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "text":
                        last_text = block.get("text") or last_text
                if d.get("error") or d.get("isApiErrorMessage"):
                    st.api_error = True
                    st.error_text = str(d.get("error") or last_text)
            elif t == "result":
                st.result_seen = True
                st.result_text = str(d.get("result") or "")
                st.is_error = bool(d.get("is_error")) or (d.get("subtype") not in (None, "success"))
                st.turns = int(d.get("num_turns") or 0)
                st.cost_usd = d.get("total_cost_usd")
                u = d.get("usage") or {}
                if u:
                    st.input_tokens = int(u.get("input_tokens") or 0)
                    st.cache_read_tokens = int(u.get("cache_read_input_tokens") or 0)
                    st.cache_write_tokens = int(u.get("cache_creation_input_tokens") or 0)
                    st.output_tokens = int(u.get("output_tokens") or 0)
                if st.is_error:
                    err = d.get("errors") or d.get("error") or st.result_text or d.get("subtype")
                    st.error_text = json.dumps(err) if not isinstance(err, str) else err
                    if API_ERROR_RE.search(st.error_text or ""):
                        st.api_error = True
                elif st.result_text.strip().startswith("API Error"):
                    st.api_error = True
                    st.error_text = st.result_text
        if not st.result_seen or (st.input_tokens + st.output_tokens) == 0:
            # killed before the result record: add up the assistant messages, once per message id
            st.input_tokens = sum(int(u.get("input_tokens") or 0) for u in seen_msgs.values())
            st.cache_read_tokens = sum(int(u.get("cache_read_input_tokens") or 0) for u in seen_msgs.values())
            st.cache_write_tokens = sum(int(u.get("cache_creation_input_tokens") or 0) for u in seen_msgs.values())
            st.output_tokens = sum(int(u.get("output_tokens") or 0) for u in seen_msgs.values())
        if not st.turns:
            st.turns = len(seen_msgs)
        st.served_models = sorted(served)
        if not st.result_seen and last_text.startswith("API Error"):
            st.api_error = True
            st.error_text = last_text
        return st

    def tool_calls(self, path: Path) -> Iterator[ToolCall]:
        for d in _read_jsonl(path):
            if d.get("type") != "assistant":
                continue
            for block in (d.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    inp = block.get("input")
                    yield ToolCall(block.get("name") or "", inp if isinstance(inp, dict) else {}, block.get("id"))


class CodexAdapter(Adapter):
    """OpenAI's Codex CLI in exec mode with JSONL output, on an API key.

    Isolation, to match the claude adapter: HOME and CODEX_HOME are empty folders of the harness, so no
    AGENTS.md, skills, config, plugins or MCP servers of the user reach the model; web search, subagents,
    apps, browser and image tools are off. The agent keeps a shell, a file editor and an image viewer.
    The environment is built from a short list, so no other secret of the machine reaches the run, and the
    CLI hides the API key from the commands the model runs.

    The CLI's own session file (the rollout) holds the model name and the tokens of every response and the
    full text of every file edit. collect() copies it next to the log as <log>.rollout.jsonl; tokens, served
    models and the audit's tool calls are read from it.
    """

    name = "codex"
    exe = "codex"
    key_vars = ("CODEX_API_KEY", "OPENAI_API_KEY")
    keep_vars = ("PATH", "LANG", "LC_ALL", "TERM", "TMPDIR", "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY",
                 "NO_PROXY", "USER", "LOGNAME")
    off = ("multi_agent", "apps", "plugins", "remote_plugin", "image_generation", "browser_use",
           "browser_use_external", "computer_use", "in_app_browser", "goals", "hooks", "tool_suggest",
           "skill_mcp_dependency_install")
    settings = ('web_search="disabled"', "project_doc_max_bytes=0", "allow_login_shell=false",
                "skills.bundled.enabled=false",
                'shell_environment_policy.exclude=["CODEX_*","*KEY*","*TOKEN*","*SECRET*"]')

    def __init__(self, home: Path | None = None):
        self._home = Path(home) if home else None

    @property
    def home(self) -> Path:
        if self._home is None:
            from .paths import home as gym_home
            self._home = gym_home() / "codex-home"
        return self._home

    def private_roots(self) -> list[Path]:
        return [self.home / ".codex" / "sessions"]      # the sessions of other runs

    def _base(self, prompt: str, model: str, effort: str) -> list[str]:
        cmd = [self.exe, "exec", "--json", "--model", model, "-c", f'model_reasoning_effort="{check_effort(effort)}"']
        for s in self.settings:
            cmd += ["-c", s]
        for f in self.off:
            cmd += ["--disable", f]
        return cmd + ["--no-subagents", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check",
                      "--ignore-user-config", "--ignore-rules", "--color", "never", prompt]

    def agent_command(self, prompt: str, model: str, cwd: Path, effort: str = DEFAULT_EFFORT) -> list[str]:
        return self._base(prompt, model, effort)

    def health_command(self, model: str) -> list[str]:
        return self._base("reply with just: pong", model, "low")

    def env(self, base: dict[str, str]) -> dict[str, str]:
        env = {k: base[k] for k in self.keep_vars if base.get(k)}
        key = next((base[k] for k in self.key_vars if base.get(k)), None)
        if key:
            env["CODEX_API_KEY"] = key
        (self.home / ".codex").mkdir(parents=True, exist_ok=True)
        env["HOME"] = str(self.home)
        env["CODEX_HOME"] = str(self.home / ".codex")
        return env

    @staticmethod
    def rollout_copy(log: Path) -> Path:
        return Path(log).with_suffix(".rollout.jsonl")

    def collect(self, log: Path) -> None:
        dest = self.rollout_copy(log)
        dest.unlink(missing_ok=True)
        tid = next((d.get("thread_id") for d in _read_jsonl(log) if d.get("type") == "thread.started"), None)
        if tid:
            for p in sorted((self.home / ".codex" / "sessions").rglob(f"rollout-*{tid}.jsonl")):
                shutil.copyfile(p, dest)

    @staticmethod
    def _usage(st: AgentStats, u: dict) -> None:
        cached, written = int(u.get("cached_input_tokens") or 0), int(u.get("cache_write_input_tokens") or 0)
        st.input_tokens = max(0, int(u.get("input_tokens") or 0) - cached - written)   # the CLI's total holds all
        st.cache_read_tokens, st.cache_write_tokens = cached, written
        st.output_tokens = int(u.get("output_tokens") or 0)

    def parse_log(self, path: Path) -> AgentStats:
        st = AgentStats()
        error = ""
        for d in _read_jsonl(path):
            t = d.get("type")
            item = d.get("item") or {}
            if t == "thread.started":
                st.session_id = d.get("thread_id")
            elif t == "item.completed" and item.get("type") == "agent_message":
                st.result_text = str(item.get("text") or "")
            elif t == "turn.completed":
                st.result_seen = True
                self._usage(st, d.get("usage") or {})
            elif t == "turn.failed":
                st.is_error = True
                error = str((d.get("error") or {}).get("message") or error or "turn failed")
            elif t == "error":        # also "reconnecting" notices; fatal only when the turn never completes
                error = str(d.get("message") or error)
        served: set[str] = set()
        for d in _read_jsonl(self.rollout_copy(path)):
            if d.get("type") != "token_usage_record":
                continue
            p = d.get("payload") or {}
            st.turns += 1
            if p.get("model"):
                served.add(str(p["model"]))
            if p.get("thread_token_usage"):       # running totals: right also for a run killed at the cap
                self._usage(st, p["thread_token_usage"])
        st.served_models = sorted(served)
        if st.is_error or not st.result_seen:
            st.error_text = error
            st.api_error = bool(error)
        return st

    _STDIN = re.compile(r"""write_stdin\s*\(\s*\{.*?\bchars\s*:\s*("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)""", re.S)

    def tool_calls(self, path: Path) -> Iterator[ToolCall]:
        rollout = self.rollout_copy(path)
        if not rollout.is_file():          # no session file: the commands are in the log, file contents are not
            for d in _read_jsonl(path):
                it = d.get("item") or {}
                if d.get("type") == "item.started" and it.get("type") == "command_execution":
                    yield ToolCall("Bash", {"command": str(it.get("command") or "")}, it.get("id"))
                elif d.get("type") == "item.started" and it.get("type") == "file_change":
                    for c in it.get("changes") or []:
                        yield ToolCall("Write", {"file_path": str(c.get("path") or "")}, it.get("id"))
            return
        for d in _read_jsonl(rollout):
            p = d.get("payload") or {}
            if d.get("type") == "response_item" and p.get("type") in ("custom_tool_call", "function_call"):
                src = str(p.get("input") or p.get("arguments") or "")
                for m in self._STDIN.finditer(src):       # text typed into a running program
                    s = m.group(1)[1:-1].replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
                    yield ToolCall("Stdin", {"file_path": "stdin.py", "content": s}, p.get("call_id"))
            if d.get("type") != "event_msg" or p.get("type") != "item_completed":
                continue
            it = p.get("item") or {}
            if it.get("type") == "CommandExecution":
                argv = it.get("command") or []
                shell = len(argv) >= 3 and argv[1] in ("-c", "-lc")
                cmd = argv[2] if shell else shlex.join(str(a) for a in argv)
                call = {"command": str(cmd)}
                cwd = str(it.get("cwd") or "").removeprefix("file://")
                if cwd:
                    call["cwd"] = cwd
                yield ToolCall("Bash", call, it.get("id"))
            elif it.get("type") == "FileChange":
                for name, c in (it.get("changes") or {}).items():
                    text = c.get("content")
                    if text is None:       # an edit: only the lines it adds
                        text = "\n".join(x[1:] for x in str(c.get("unified_diff") or "").splitlines()
                                         if x.startswith("+") and not x.startswith("+++"))
                    yield ToolCall("Write", {"file_path": str(name), "content": text}, it.get("id"))
                    if c.get("move_path"):
                        yield ToolCall("Write", {"file_path": str(c["move_path"])}, it.get("id"))
            elif it.get("type") == "ImageView":
                yield ToolCall("Read", {"file_path": str(it.get("path") or "").removeprefix("file://")}, it.get("id"))


ADAPTERS: dict[str, type[Adapter]] = {"claude": ClaudeAdapter, "codex": CodexAdapter}


def adapter_for(model: str, name: str | None = None) -> Adapter:
    """Pick the adapter by name, or by the model name when none is given."""
    if name:
        return ADAPTERS[name]()
    if model.startswith("claude") or model in ("opus", "sonnet", "haiku", "fable"):
        return ClaudeAdapter()
    if model.startswith(("gpt-", "codex-")):
        return CodexAdapter()
    raise SystemExit(f"no adapter for model {model!r}; known adapters: {', '.join(ADAPTERS)}")
