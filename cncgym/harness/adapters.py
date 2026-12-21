"""Agent CLI adapters.

One small class per command-line agent. The runner only uses this interface, so another CLI
(codex, gemini) is one more class. Only the claude adapter is implemented.
"""
from __future__ import annotations

import json
import os
import re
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


ADAPTERS: dict[str, type[Adapter]] = {"claude": ClaudeAdapter}


def adapter_for(model: str, name: str | None = None) -> Adapter:
    """Pick the adapter by name, or by the model name when none is given."""
    if name:
        return ADAPTERS[name]()
    if model.startswith("claude") or model in ("opus", "sonnet", "haiku", "fable"):
        return ClaudeAdapter()
    raise SystemExit(f"no adapter for model {model!r}; known adapters: {', '.join(ADAPTERS)}")
