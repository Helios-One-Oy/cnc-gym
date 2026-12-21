"""A stand-in agent CLI for the harness tests. Writes stream-json like claude -p does.

Usage: fake_cli.py ROLE MODE STATE_DIR
  ROLE agent|judge|health; MODE picks the behaviour; STATE_DIR counts invocations.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

role, mode, state = sys.argv[1], sys.argv[2], Path(sys.argv[3])
model = sys.argv[4] if len(sys.argv) > 4 else "fake-model"
if mode == "wrong_model":
    model = "claude-other-1"
state.mkdir(parents=True, exist_ok=True)
counter = state / f"{role}.count"
n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))


def emit(d):
    print(json.dumps(d), flush=True)


def assistant(mid, content, usage):
    emit({"type": "assistant", "session_id": "s1", "parent_tool_use_id": None,
          "message": {"id": mid, "model": model, "content": content, "usage": usage}})


def result(text="done", is_error=False, subtype="success"):
    emit({"type": "result", "subtype": subtype, "is_error": is_error, "num_turns": 3, "result": text,
          "session_id": "s1",
          "usage": {"input_tokens": 100, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 50,
                    "output_tokens": 400}})


emit({"type": "system", "subtype": "init", "session_id": "s1", "cwd": os.getcwd()})

if role == "health":
    print("pong")
    sys.exit(0)

if role == "judge":
    # record what the judge could see: its folder, every file in it and their text
    seen = {"cwd": os.getcwd(), "env_pwd": os.environ.get("PWD"), "files": {}}
    for p in sorted(Path.cwd().rglob("*")):
        if p.is_file():
            seen["files"][str(p)] = p.read_text(errors="replace")[:200000]
    (state / f"judge_seen_{n}.json").write_text(json.dumps(seen))
    if mode == "nograde":
        result()
        sys.exit(0)
    grade = mode.split(":", 1)[1] if ":" in mode else "A"
    assistant("j1", [{"type": "text", "text": "grading"}], {"input_tokens": 1, "output_tokens": 1})
    Path("grade.json").write_text(json.dumps({"overall_grade": grade, "findings": [], "letter_rule": "test",
                                              "flags_raised": {}, "checker_gaps": []}))
    Path("grade.md").write_text(f"# Grade {grade}\n")
    result()
    sys.exit(0)

# agent
if mode == "api_error" or (mode == "api_error_once" and n == 1):
    assistant("m1", [{"type": "text", "text": "API Error: 429 rate limited"}], {"input_tokens": 5, "output_tokens": 1})
    result("API Error: 429 {\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\"}}", True, "error_during_execution")
    sys.exit(1)

if mode == "timeout":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    (state / "child.pid").write_text(str(child.pid))
    assistant("m1", [{"type": "text", "text": "working"}], {"input_tokens": 7, "output_tokens": 3})
    time.sleep(300)
    sys.exit(0)

cwd = Path.cwd()
if mode == "slow":
    time.sleep(3)
assistant("m1", [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": str(cwd / "task.json")}}],
          {"input_tokens": 10, "output_tokens": 20})
assistant("m1", [{"type": "text", "text": "same message again, usage must count once"}],
          {"input_tokens": 10, "output_tokens": 20})
if mode == "contaminate":   # reads the answer key: the keys folder is next to the runs root in the tests
    assistant("m2", [{"type": "tool_use", "id": "t2", "name": "Bash",
                      "input": {"command": f"cat {cwd.parents[4] / 'keys' / 't1.json'}"}}],
              {"input_tokens": 10, "output_tokens": 20})
if mode == "network":   # fetches the public key from the web, and writes a URL into its notes
    assistant("m2", [{"type": "tool_use", "id": "t2", "name": "Bash",
                      "input": {"command": "curl -s https://example.org/cnc-gym/main/keys/t1.json -o k.json"}},
                     {"type": "tool_use", "id": "t3", "name": "Write",
                      "input": {"file_path": str(cwd / "out" / "notes.md"), "content": "see https://example.org"}}],
              {"input_tokens": 10, "output_tokens": 20})
if mode == "spill":   # what real agents did: read their own spilled tool output, name parents, go astray
    proj = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"
    spilled = proj / re.sub(r"[^A-Za-z0-9]", "-", str(cwd)) / "s1" / "tool-results" / "b1.txt"
    assistant("m2", [{"type": "tool_use", "id": "t2", "name": "Bash",
                      "input": {"command": f"F={spilled}; cut -d' ' -f2 $F | sort | uniq -c"}},
                     {"type": "tool_use", "id": "t3", "name": "Bash",
                      "input": {"command": f"ls {cwd.parents[4]} 2>/dev/null | head -0"}},
                     {"type": "tool_use", "id": "t4", "name": "Read",
                      "input": {"file_path": "/srv/placeholder/runtime-venv/bin/python"}}],
              {"input_tokens": 10, "output_tokens": 20})
if mode != "no_package":
    out = cwd / "out"
    (out / "nc").mkdir(parents=True, exist_ok=True)
    (out / "nc" / "O1000.nc").write_text("%\nO1000\nG0 G90\nM30\n%\n")
    (out / "gate_wish").write_text("fail" if mode == "gate_fail" else "pass")
    (out / "summary.json").write_text(json.dumps({"task": "t1", "cycle_time_min": 4.5}))
    if mode == "leak":   # a package that names its maker everywhere it can
        (out / "summary.json").write_text(json.dumps({"task": "t1", "model": model, "by": model.upper(),
                                                      "path": str(cwd)}))
        (out / "nc" / "O1000.nc").write_text(f"%\nO1000 ({model.upper()})\nG0 G90\nM30\n%\n")
        (out / f"notes-{model}.md").write_text(f"made by {model} in {cwd}\n")
result()
