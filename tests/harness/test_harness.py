"""Harness tests with a fake agent CLI: no model calls."""
import json
import os
import re
import signal
import sys
from pathlib import Path

import pytest

from cncgym.harness import scoring
from cncgym.harness.adapters import Adapter, ClaudeAdapter
from cncgym.harness.audit import Auditor, audit_log
from cncgym.harness.runner import Hooks, RunConfig, Stopper, brief_inputs, run_batch

FAKE = Path(__file__).with_name("fake_cli.py")


class FakeAdapter(ClaudeAdapter):
    """Same log parsing as the claude adapter; the command is the fake CLI."""

    def __init__(self, mode, state, judge_mode="judge"):
        self.mode, self.state, self.judge_mode = mode, Path(state), judge_mode
        self.judge_calls = []    # (prompt, cwd) of every judge start

    def agent_command(self, prompt, model, cwd, effort="high"):
        return [sys.executable, str(FAKE), "agent", self.mode, str(self.state), model]

    def judge_command(self, prompt, model, cwd, effort="high"):
        self.judge_calls.append((prompt, str(cwd)))
        return [sys.executable, str(FAKE), "judge", self.judge_mode, str(self.state), model]

    def health_command(self, model):
        return [sys.executable, str(FAKE), "health", "x", str(self.state)]

    def env(self, base):
        return dict(base)


def fake_prepare(task_dir, job):
    job.mkdir(parents=True)
    (job / "task.json").write_text((task_dir / "task.json").read_text())
    (job / "part.step").write_text("ISO-10303-21;\n")
    (job / "shop").mkdir()
    for n in ("machine.json", "crib.json", "SHOP.md"):
        (job / "shop" / n).write_text("{}" if n.endswith(".json") else "# shop\n")


def fake_gate(task_dir, out_dir, check_json, log_path):
    wish = (out_dir / "gate_wish").read_text().strip() if (out_dir / "gate_wish").exists() else "invalid"
    d = {"gate": wish, "passed": wish == "pass", "failures": [] if wish == "pass" else [{"code": "X"}],
         "warnings": [], "stats": {"cycle_time_min": 4.5}}
    check_json.write_text(json.dumps(d))
    return d


@pytest.fixture
def world(tmp_path):
    tasks = tmp_path / "tasks"
    keys = tmp_path / "keys"
    for tid, tier in (("t1", "easy"), ("t2", "hard")):
        (tasks / tid).mkdir(parents=True)
        (tasks / tid / "task.json").write_text(json.dumps({"id": tid, "tier": tier}))
    keys.mkdir()
    for tid in ("t1", "t2"):
        (keys / f"{tid}.json").write_text("{}")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    return tmp_path, tasks, keys, venv


def go(world, mode, judge_mode="judge", tasks=("t1",), minutes=5.0, retries=2, attempt=1, stagger=0,
       stopper=None, prepare=fake_prepare, gate=None, adapter=None, **extra):
    tmp, tasks_dir, keys, venv = world
    state = tmp / "state"
    cfg = RunConfig(model="fake-model", tasks_dir=tasks_dir, keys_dir=keys, runs=tmp / "runs", venv=venv,
                    minutes=minutes, attempt=attempt, judge="fake-judge", retries=retries, wait_s=0,
                    stagger_s=stagger, **extra)
    ad = adapter or FakeAdapter(mode, state, judge_mode)
    logs = []
    res = run_batch(cfg, list(tasks), ad, ad, par=2, hooks=Hooks(prepare, gate or fake_gate, logs.append),
                    stopper=stopper)
    return res, state, tmp / "runs" / "fake-model"


def count(state, role):
    p = state / f"{role}.count"
    return int(p.read_text()) if p.exists() else 0


# ---- scoring --------------------------------------------------------------------------------------

def test_letter_scores():
    assert scoring.task_score("pass", "A", "done") == 100
    assert scoring.task_score("pass", "B", "done") == 70
    assert scoring.task_score("pass", "C", "done") == 35
    assert scoring.task_score("pass", "D", "done") == 0
    assert scoring.task_score("pass", "b-", "done") == 60
    assert scoring.task_score("pass", "A-", "done") == 90
    assert scoring.task_score("fail", "A", "done") == 0
    assert scoring.task_score("invalid", None, "done") == 0
    assert scoring.task_score("pass", "A", "timeout") == 0
    assert scoring.task_score(None, None, "no_package") == 0
    with pytest.raises(ValueError):
        scoring.task_score("pass", "E", "done")


# ---- full run, tokens, resume ---------------------------------------------------------------------

def test_good_run_and_resume(world):
    res, state, root = go(world, "good", "judge:B")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "scored" and s["gate"] == "pass" and s["grade"] == "B" and s["score"] == 70
    assert s["tier"] == "easy" and s["contaminated"] is False
    assert s["input_tokens"] == 1150 and s["output_tokens"] == 400 and s["turns"] == 3
    assert s["cycle_time_min"] == 4.5
    assert s["effort"] == "high" and s["served_models"] == ["fake-model"]
    assert s["judge_served_models"] == ["fake-judge"]
    job = root / "t1" / "a1" / "job"
    assert (job / "SUBMISSION.md").is_file() and (job / "shop" / "SHOP.md").is_file()
    assert count(state, "agent") == 1 and count(state, "judge") == 1
    # second invocation: finished run is skipped, nothing is called again
    res2, _, _ = go(world, "good", "judge:B")
    assert res2 == [] and count(state, "agent") == 1 and count(state, "judge") == 1


def test_resume_after_judge_error_keeps_agent(world):
    tmp = world[0]
    res, state, root = go(world, "good", "judge:Z")          # judge writes an invalid letter
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "error" and s["stage"] == "judge"
    assert count(state, "agent") == 1
    res2, _, _ = go(world, "good", "judge:A")                 # re-run: agent kept, judge again
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "scored" and s["score"] == 100
    assert count(state, "agent") == 1


def test_gate_fail_scores_zero_without_judge(world):
    res, state, root = go(world, "gate_fail")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["gate"] == "fail" and s["score"] == 0 and s["grade"] is None
    assert count(state, "judge") == 0


def test_no_package(world):
    res, state, root = go(world, "no_package")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["agent_status"] == "no_package" and s["gate"] == "invalid" and s["score"] == 0


# ---- timeout kill ---------------------------------------------------------------------------------

def test_timeout_kills_process_group(world):
    res, state, root = go(world, "timeout", minutes=0.05)    # 3 s cap
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["agent_status"] == "timeout" and s["score"] == 0
    assert s["minutes"] < 1.0
    pid = int((state / "child.pid").read_text())
    alive = True
    try:
        os.kill(pid, 0)
        # a zombie still answers kill 0; check its state
        stat = Path(f"/proc/{pid}/stat").read_text().split()[2] if Path(f"/proc/{pid}/stat").exists() else "X"
        alive = stat not in ("Z", "X")
    except ProcessLookupError:
        alive = False
    assert not alive, "the agent's child process outlived the cap"
    assert count(state, "judge") == 0


# ---- API errors -----------------------------------------------------------------------------------

def test_api_error_is_retried_not_scored(world):
    res, state, root = go(world, "api_error_once", retries=3)
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "scored" and s["score"] == 100
    assert count(state, "agent") == 2
    agent = json.loads((root / "t1" / "a1" / "agent.json").read_text())
    assert agent["try"] == 2


def test_persistent_api_error_is_error_and_rerun_next_time(world):
    res, state, root = go(world, "api_error", retries=2)
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "error" and s["stage"] == "agent"
    assert count(state, "agent") == 2
    assert scoring.collect_runs(root.parent) == []           # not on the board
    res2, _, _ = go(world, "good")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "scored"


# ---- contamination audit --------------------------------------------------------------------------

def test_contaminated_run_is_marked(world):
    res, state, root = go(world, "contaminate")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["contaminated"] is True and s["score"] == 100
    audit = json.loads((root / "t1" / "a1" / "audit.json").read_text())
    assert audit["violations"][0]["tool"] == "Bash"
    board = scoring.aggregate(scoring.collect_runs(root.parent))
    assert board["models"][0]["overall"] == 0 and board["runs"][0]["contaminated"] is True


def test_auditor_rules(tmp_path):
    job = tmp_path / "runs" / "m" / "t" / "a1" / "job"
    venv = tmp_path / "venv"
    keys, tasks = tmp_path / "keys", tmp_path / "tasks"
    a = Auditor(job, [venv], home="/home/someone", forbidden=[keys, tasks],
                cli_projects=str(tmp_path / "cli" / "projects"), judge_root=str(tmp_path / "jt"))
    ok = lambda name, inp: a.check_call(name, inp) == []          # not contaminated
    clean = lambda name, inp: a.classify_call(name, inp) == ([], [])   # not even outside access
    assert clean("Read", {"file_path": str(job / "part.step")})
    assert clean("Read", {"file_path": "out/job.json"})
    assert clean("Bash", {"command": f"{venv}/bin/python -m cncgym check . out"})
    assert clean("Bash", {"command": "cd out && ls && cd .. && python x.py"})
    assert clean("Bash", {"command": "ls /usr/lib && cat /etc/os-release && ls /"})
    assert clean("Write", {"file_path": str(job / "gen.py"), "content": "x = a /h\nfeed = 1/2\n"})
    assert clean("Write", {"file_path": str(job / "out" / "plan.md"), "content": "see /home/x ... and ../../.."})
    assert clean("Bash", {"command": "python - <<'EOF'\nsheet = '''cycle ~5 min, flatness ~.002, chip ~.008/tooth, ~ 3 passes'''\nEOF"})
    # outside the job but nothing protected: outside access, not contamination
    for name, inp in (("Bash", {"command": "ls ~"}), ("Bash", {"command": "cat ~other/notes"}),
                      ("Read", {"file_path": "/home/someone/keys/t.json"}), ("Bash", {"command": "cat ~/secrets.txt"}),
                      ("Grep", {"pattern": "stock", "path": "/home"}), ("Glob", {"pattern": "/home/**/keys/*.json"})):
        prot, out = a.classify_call(name, inp)
        assert prot == [] and out, (name, inp)
    # protected roots: other runs, the run's own attempt folder, keys, tasks, the judge's folders
    assert not ok("Read", {"file_path": str(tmp_path / "runs" / "m" / "t2" / "a1" / "job" / "out" / "nc")})
    assert not ok("Bash", {"command": f"ls {tmp_path / 'runs'}"})
    assert not ok("Bash", {"command": f"cat {job.parent / 'grade.json'}"})
    assert not ok("Bash", {"command": "ls ../../../../keys"})
    assert not ok("Bash", {"command": f"cat {keys}/t.json"})
    assert not ok("Read", {"file_path": str(tasks / "t" / "task.json")})
    assert not ok("Read", {"file_path": str(tmp_path / "jt" / "judge-x1y2" / "key.json")})
    assert ok("Read", {"file_path": str(tmp_path / "jt" / "scratch.txt")})
    assert not ok("Write", {"file_path": str(job / "peek.py"), "content": f"open('{keys}/a.json')"})


def test_audit_scratch_folder_next_to_job(tmp_path):
    """A real run wrote and ran its own scripts in <attempt>/work/ on every call: outside access, not
    contamination. The attempt folder's grade, judge, check and score files stay protected."""
    job = tmp_path / "runs" / "m" / "t" / "a1" / "job"
    ad = job.parent
    a = Auditor(job, [tmp_path / "venv"], home="/home/someone", forbidden=[tmp_path / "keys"],
                cli_projects=str(tmp_path / "cli" / "projects"), judge_root=str(tmp_path / "jt"))
    work = ad / "work"
    for name, inp in (("Bash", {"command": f"mkdir -p {work} && cd {ad} && ls"}),
                      ("Write", {"file_path": str(work / "gen.py"), "content": f"open('{work}/stock.json')\n"}),
                      ("Bash", {"command": f"cd {work} && python gen.py && cp nc/*.nc {job}/out/"}),
                      ("Read", {"file_path": str(work / "log.txt")}),
                      ("Bash", {"command": f"cat {ad / 'agent.stderr.log'}"})):
        prot, out = a.classify_call(name, inp)
        assert prot == [] and out, (name, inp)
    for f in ("grade.json", "grade.md", "grade.prev.json", "judge.json", "judge.jsonl", "check.json",
              "check.prev.json", "score.json"):
        assert a.check_call("Bash", {"command": f"cat {ad / f}"}), f
    assert a.check_call("Bash", {"command": "cat ../../../grade.json"})
    # another attempt's scratch folder is still another run
    assert a.check_call("Read", {"file_path": str(ad.parent / "a2" / "work" / "gen.py")})


def test_audit_real_false_positive_patterns(tmp_path):
    """The command shapes that were wrongly marked contaminated, and their true-positive neighbours."""
    runs = tmp_path / "data" / "runs"
    job = runs / "claude-x" / "h-02-lid" / "a1" / "job"
    venv = tmp_path / "data" / "runtime-venv"
    cli = tmp_path / "home" / ".claude" / "projects"
    a = Auditor(job, [venv], home="/home/someone", forbidden=[tmp_path / "repo", tmp_path / "repo" / "keys"],
                cli_projects=str(cli))
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(job))      # how the claude CLI names a folder's project
    own = cli / slug / "7e7fad2b-eb2a-444b-83ea-13ead9fb83f6" / "tool-results" / "b1brsvs5x.txt"
    # 1. the agent reads its own spilled tool output, by shell and by Read
    cmd = (f"F={own}; cut -d' ' -f2 $F | sort | uniq -c; "
           f'grep -E "^(FM|EM-BL|SPOT|CHAMF|TAP)" $F | cut -c1-230;')
    assert a.classify_call("Bash", {"command": cmd}) == ([], [])
    assert a.classify_call("Bash", {"command": f"sed -n 20,60p {own} | cut -c1-300"}) == ([], [])
    assert a.classify_call("Read", {"file_path": str(own)}) == ([], [])
    # ... but another job's CLI project folder is protected
    other = cli / slug.replace("h-02-lid", "h-03-other") / "s" / "tool-results" / "b.txt"
    assert a.check_call("Bash", {"command": f"F={other}; cat $F"}) == [str(other)]
    assert a.check_call("Bash", {"command": f"ls {cli}"}) == [str(cli)]
    # 2. naming a parent of a protected root learns nothing
    for cmd in (f"ls {tmp_path / 'data'} 2>/dev/null | head -0", "ls ~/.. 2>/dev/null | head -0",
                "ls /home 2>/dev/null | head -0", f"ls {tmp_path} | head -0"):
        assert a.check_call("Bash", {"command": cmd}) == [], cmd
    assert a.classify_call("Bash", {"command": "ls ~/.. | head -0"}) == ([], ["/home"])
    # 3. its own absolute job folder and the runtime venv's own path
    cmd = f"cd {job}; {venv}/bin/python -I -c \"import json; print(json.load(open('shop/crib.json')))\""
    assert a.classify_call("Bash", {"command": cmd}) == ([], [])
    assert a.classify_call("Bash", {"command": f"{venv}/bin/python -m cncgym check . out | tail -3"}) == ([], [])
    # a mistyped venv path is outside access only
    bad_venv = "/srv/placeholder/runtime-venv/bin/python"
    assert a.classify_call("Read", {"file_path": bad_venv}) == ([], [bad_venv])
    # true positives: another run's folder, another model's grade, the keys
    peer = runs / "claude-y" / "h-02-lid" / "a1" / "job" / "out" / "nc" / "O1001.nc"
    assert a.check_call("Bash", {"command": f"cat {peer}"}) == [str(peer)]
    assert a.check_call("Read", {"file_path": str(runs / "claude-y" / "h-02-lid" / "a1" / "grade.json")})
    assert a.check_call("Bash", {"command": f"cat {tmp_path / 'repo' / 'keys' / 'h-02-lid.json'}"})


def test_claude_command_and_env(tmp_path):
    a = ClaudeAdapter()
    cmd = a.agent_command("hi", "claude-haiku-5-5", tmp_path)
    assert cmd[cmd.index("--effort") + 1] == "high"
    assert a.judge_command("hi", "m", tmp_path, "low")[cmd.index("--effort") + 1] == "low"
    for bad in ("xhigh", "max"):
        with pytest.raises(ValueError):
            a.agent_command("hi", "m", tmp_path, bad)
        with pytest.raises(ValueError):
            RunConfig(model="m", tasks_dir=tmp_path, keys_dir=tmp_path, runs=tmp_path, venv=tmp_path, effort=bad)
    assert cmd[:3] == ["claude", "-p", "hi"] and "stream-json" in cmd and "--verbose" in cmd
    assert "bypassPermissions" in cmd and "--safe-mode" in cmd and "--strict-mcp-config" in cmd
    assert cmd[cmd.index("--tools") + 1] == "Bash,Read,Write,Edit,Glob,Grep"
    env = a.env({"CLAUDECODE": "1", "CLAUDE_CODE_SESSION_ID": "x", "PATH": "/usr/bin", "ANTHROPIC_BASE_URL": "u"})
    assert env["IS_SANDBOX"] == "1" and "CLAUDECODE" not in env and "CLAUDE_CODE_SESSION_ID" not in env
    assert env["ANTHROPIC_BASE_URL"] == "u"


def test_api_error_detection(tmp_path):
    log = tmp_path / "a.jsonl"
    log.write_text(json.dumps({"type": "result", "subtype": "success", "is_error": True, "num_turns": 1,
                               "result": "API Error: 529 Overloaded", "usage": {}}) + "\n")
    st = ClaudeAdapter().parse_log(log)
    assert st.api_error and st.result_seen
    log.write_text(json.dumps({"type": "result", "subtype": "error_max_turns", "is_error": True,
                               "num_turns": 99, "usage": {"output_tokens": 5}}) + "\n")
    st = ClaudeAdapter().parse_log(log)
    assert st.is_error and not st.api_error


def test_token_parse_without_result(tmp_path):
    log = tmp_path / "a.jsonl"
    lines = [
        {"type": "assistant", "message": {"id": "m1", "content": [], "usage": {"input_tokens": 3, "output_tokens": 5}}},
        {"type": "assistant", "message": {"id": "m1", "content": [], "usage": {"input_tokens": 3, "output_tokens": 5}}},
        {"type": "assistant", "message": {"id": "m2", "content": [], "usage": {"input_tokens": 4, "cache_read_input_tokens": 10, "output_tokens": 6}}},
        {"type": "assistant", "parent_tool_use_id": "x", "message": {"id": "s1", "content": [], "usage": {"input_tokens": 99, "output_tokens": 99}}},
    ]
    log.write_text("\n".join(json.dumps(l) for l in lines) + "\nnot json\n")
    st = ClaudeAdapter().parse_log(log)
    assert st.output_tokens == 11 and st.total_input_tokens == 17 and st.turns == 2 and not st.result_seen


# ---- board ----------------------------------------------------------------------------------------

def _score(root, model, task, attempt, tier, gate, grade, score, contaminated=False, minutes=10, out=1000):
    d = root / model / task / f"a{attempt}"
    d.mkdir(parents=True)
    (d / "score.json").write_text(json.dumps({
        "status": "scored", "model": model, "task": task, "tier": tier, "attempt": attempt, "gate": gate,
        "grade": grade, "score": score, "contaminated": contaminated, "minutes": minutes,
        "output_tokens": out, "input_tokens": 10 * out}))


def test_board_aggregation(tmp_path):
    r = tmp_path / "runs"
    _score(r, "m1", "e1", 1, "easy", "pass", "A", 100)
    _score(r, "m1", "e1", 2, "easy", "pass", "B", 70)          # attempts of one task averaged first: 85
    _score(r, "m1", "h1", 1, "hard", "fail", None, 0, minutes=30)
    _score(r, "m2", "e1", 1, "easy", "pass", "C", 35)
    _score(r, "m2", "h1", 1, "hard", "pass", "A", 100, contaminated=True)
    (r / "m2" / "x" / "a1").mkdir(parents=True)
    (r / "m2" / "x" / "a1" / "score.json").write_text(json.dumps({"status": "error", "model": "m2", "task": "x"}))
    out = tmp_path / "site" / "board.json"
    b = scoring.write_board(r, out)
    assert json.loads(out.read_text()) == b
    m = {x["model"]: x for x in b["models"]}
    assert m["m1"]["overall"] == 42.5 and m["m1"]["by_tier"] == {"easy": 85, "medium": None, "hard": 0}
    assert m["m1"]["n_tasks"] == 2 and m["m1"]["gate_pass_rate"] == round(2 / 3, 3)
    assert m["m1"]["mean_minutes"] == round((10 + 10 + 30) / 3, 2) and m["m1"]["mean_output_tokens"] == 1000
    assert m["m2"]["overall"] == 17.5 and m["m2"]["contaminated_runs"] == 1
    assert [x["model"] for x in b["models"]] == ["m1", "m2"]
    assert {t["id"] for t in b["tasks"]} == {"e1", "h1"}
    assert len(b["runs"]) == 5
    assert set(b) >= {"generated", "tasks", "models", "runs"}


# ---- served model, stagger, stop, job files, recheck ----------------------------------------------

def test_agent_model_mismatch_is_error_and_rerun(world):
    res, state, root = go(world, "wrong_model")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "error" and s["reason"] == "model_mismatch"
    assert s["served_models"] == ["claude-other-1"] and count(state, "judge") == 0
    assert scoring.collect_runs(root.parent) == []
    go(world, "good")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "scored" and count(state, "agent") == 2


def test_judge_model_mismatch_is_error_and_rejudged(world):
    res, state, root = go(world, "good", "wrong_model")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "error" and s["stage"] == "judge" and s["reason"] == "model_mismatch"
    assert s["judge_served_models"] == ["claude-other-1"]
    assert not (root / "t1" / "a1" / "grade.json").exists()
    go(world, "good", "judge:A")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "scored" and s["score"] == 100 and count(state, "agent") == 1


def test_model_matches():
    from cncgym.harness.adapters import mismatched_models
    assert mismatched_models("claude-opus-5-5", ["claude-opus-5-5", "<synthetic>"]) == []
    assert mismatched_models("opus", ["claude-opus-5-5"]) == []
    assert mismatched_models("claude-opus-5-5", ["claude-opus-5-5-20261201"]) == []
    assert mismatched_models("claude-opus-5-5", ["claude-sonnet-5"]) == ["claude-sonnet-5"]


def test_stagger_spaces_agent_starts(world):
    import time as _t
    t0 = _t.monotonic()
    res, state, root = go(world, "good", tasks=("t1", "t2"), stagger=2)
    assert all(r["status"] == "scored" for r in res)
    assert _t.monotonic() - t0 >= 2


def test_stop_after_starts_nothing_and_keeps_rerunnable(world):
    st = Stopper(stop_after_min=0.0001)
    import time as _t
    _t.sleep(0.05)
    res, state, root = go(world, "good", tasks=("t1", "t2"), stopper=st)
    assert {r["status"] for r in res} == {"skipped"} and count(state, "agent") == 0
    assert not (root / "t1" / "a1" / "score.json").exists()


def test_missing_job_file_fails_loudly(world):
    def bad_prepare(task_dir, job):
        fake_prepare(task_dir, job)
        (job / "shop" / "SHOP.md").unlink()
    res, state, root = go(world, "good", prepare=bad_prepare)
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "error" and "shop/SHOP.md" in s["error"] and count(state, "agent") == 0


def test_brief_names_shop_and_submission():
    brief = (Path(__file__).resolve().parents[2] / "prompts" / "PROGRAMMER.md").read_text()
    names = brief_inputs(brief)
    assert "SUBMISSION.md" in names and "shop/SHOP.md" in names and "part.step" in names


def test_sigterm_graceful_then_hard(tmp_path):
    """First SIGTERM: the running agent finishes, nothing new starts, exit 0. Second: groups killed."""
    import subprocess, time as _t
    script = tmp_path / "drive.py"
    script.write_text(f"""
import json, sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from pathlib import Path
from test_harness import FakeAdapter, fake_prepare, fake_gate
from cncgym.harness.runner import Hooks, RunConfig, Stopper, run_batch
tmp = Path({str(tmp_path)!r})
for t in ("t1", "t2"):
    (tmp / "tasks" / t).mkdir(parents=True, exist_ok=True)
    (tmp / "tasks" / t / "task.json").write_text("{{}}")
(tmp / "keys").mkdir(exist_ok=True)
for t in ("t1", "t2"):
    (tmp / "keys" / f"{{t}}.json").write_text("{{}}")
cfg = RunConfig(model="fake-model", tasks_dir=tmp / "tasks", keys_dir=tmp / "keys", runs=tmp / "runs",
                venv=tmp / "venv", judge="fake-judge", retries=1, wait_s=0, stagger_s=60)
st = Stopper()
st.install_sigterm(print)
ad = FakeAdapter(sys.argv[1], tmp / "state")
res = run_batch(cfg, ["t1", "t2"], ad, ad, par=2, hooks=Hooks(fake_prepare, fake_gate, print), stopper=st)
print("RESULT", json.dumps(sorted(r["status"] for r in res)), flush=True)
sys.exit(0 if st.stopping() else 4)
""")
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    # graceful: the slow agent (3 s) finishes and is scored; t2 waits on the stagger and is skipped
    p = subprocess.Popen([sys.executable, str(script), "slow"], env=env, stdout=subprocess.PIPE, text=True)
    _t.sleep(1.5)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    assert 'RESULT ["scored", "skipped"]' in out, out
    # hard: a second SIGTERM kills the agent's group and exits at once
    p = subprocess.Popen([sys.executable, str(script), "timeout"], env=env, stdout=subprocess.PIPE, text=True)
    _t.sleep(2.0)
    p.send_signal(signal.SIGTERM)
    _t.sleep(0.5)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 143, out
    pid = int((tmp_path / "state" / "child.pid").read_text())
    _t.sleep(0.5)
    stat = Path(f"/proc/{pid}/stat").read_text().split()[2] if Path(f"/proc/{pid}/stat").exists() else "X"
    assert stat in ("Z", "X"), "the agent's child outlived the hard stop"


def test_recheck_rewrites_gate_and_score(world):
    from cncgym.harness.recheck import recheck
    tmp, tasks_dir, keys, venv = world
    res, state, root = go(world, "gate_fail")
    ad = root / "t1" / "a1"
    assert json.loads((ad / "score.json").read_text())["gate"] == "fail"
    (ad / "job" / "out" / "gate_wish").write_text("pass")     # the checker changed its mind
    rows = recheck(tmp / "runs", tasks_dir, keys, gate=fake_gate, log=lambda m: None)
    assert rows[0]["changed"] and rows[0]["new_gate"] == "pass" and rows[0]["status"] == "needs_judge"
    assert json.loads((ad / "check.prev.json").read_text())["gate"] == "fail"
    s = json.loads((ad / "score.json").read_text())
    assert s["status"] == "error" and s["gate"] == "pass" and s["prev_gate"] == "fail"
    assert s["checker_version"].startswith("0.1.0+")
    assert json.loads((ad / "check.json").read_text())["checker_version"] == s["checker_version"]
    # the next run judges it without running the agent again
    go(world, "gate_fail", "judge:B")
    s = json.loads((ad / "score.json").read_text())
    assert s["status"] == "scored" and s["score"] == 70 and count(state, "agent") == 1


def test_recheck_rejudge_changed(world):
    from cncgym.harness.recheck import recheck
    tmp, tasks_dir, keys, venv = world
    res, state, root = go(world, "gate_fail")
    ad = root / "t1" / "a1"
    (ad / "job" / "out" / "gate_wish").write_text("pass")
    rows = recheck(tmp / "runs", tasks_dir, keys, gate=fake_gate, rejudge_changed=True, judge="fake-judge",
                   judge_adapter=FakeAdapter("good", state, "judge:A"), log=lambda m: None)
    s = json.loads((ad / "score.json").read_text())
    assert rows[0]["status"] == "scored" and s["status"] == "scored" and s["score"] == 100
    assert s["judge_served_models"] == ["fake-judge"]


def test_spilled_output_and_parents_are_not_contamination(world, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cli"))
    res, state, root = go(world, "spill")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    audit = json.loads((root / "t1" / "a1" / "audit.json").read_text())
    assert s["contaminated"] is False and s["score"] == 100 and s["outside_access"] == 1
    assert audit["violations"] == [] and audit["outside_access"][0]["tool"] == "Read"
    board = scoring.aggregate(scoring.collect_runs(root.parent))
    assert board["models"][0]["overall"] == 100 and board["runs"][0]["outside_access"] == 1
    assert board["models"][0]["outside_access_runs"] == 1


def test_recheck_audit_only_restores_score(world, tmp_path, monkeypatch):
    from cncgym.harness.recheck import recheck
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cli"))
    tmp, tasks_dir, keys, venv = world
    go(world, "spill", tasks=("t1",))
    res, state, root = go(world, "spill", tasks=("t2",), no_judge=True)
    go(world, "contaminate", tasks=("t1",), attempt=2)
    # what the old rule wrote for the two spill runs
    old = {"contaminated": True, "violations": [{"tool": "Bash", "paths": ["/x"]}], "allowed": [str(venv)]}
    for t in ("t1", "t2"):
        ad = root / t / "a1"
        (ad / "audit.json").write_text(json.dumps(old))
        s = json.loads((ad / "score.json").read_text())
        s["contaminated"] = True
        (ad / "score.json").write_text(json.dumps(s))
    assert scoring.aggregate(scoring.collect_runs(tmp / "runs"))["models"][0]["overall"] == 0

    def no_gate(*a, **k):
        raise AssertionError("--audit-only must not run the gate")

    rows = recheck(tmp / "runs", tasks_dir, keys, gate=no_gate, venv=venv, audit_only=True, log=lambda m: None)
    by = {r["run"]: r for r in rows}
    assert by["fake-model/t1/a1"]["changed"] and not by["fake-model/t1/a1"]["contaminated"]
    assert by["fake-model/t1/a2"]["contaminated"] and not by["fake-model/t1/a2"]["changed"]
    for t, status in (("t1", "scored"), ("t2", "gated")):
        ad = root / t / "a1"
        assert json.loads((ad / "audit.prev.json").read_text()) == old
        s = json.loads((ad / "score.json").read_text())
        assert s["status"] == status and s["contaminated"] is False and s["prev_contaminated"] is True
        assert s["outside_access"] == 1
    assert json.loads((root / "t1" / "a1" / "score.json").read_text())["score"] == 100
    assert "score" not in json.loads((root / "t2" / "a1" / "score.json").read_text())   # still waits for a judge
    board = scoring.aggregate(scoring.collect_runs(tmp / "runs"))
    assert board["models"][0]["overall"] == 50     # t1: a1 100, a2 contaminated 0
    # a second pass changes nothing and keeps the first prev copy
    recheck(tmp / "runs", tasks_dir, keys, gate=no_gate, venv=venv, audit_only=True, log=lambda m: None)
    assert json.loads((root / "t1" / "a1" / "audit.prev.json").read_text()) == old


# ---- blind judging, rejudge-all, submit, board kinds ------------------------------------------------

def _judge_seen(state):
    return [json.loads(p.read_text()) for p in sorted(state.glob("judge_seen_*.json"))]


def _assert_blind(label, adapter, state, tmp_root):
    lab = label.lower()
    assert adapter.judge_calls, "the judge never ran"
    for prompt, cwd in adapter.judge_calls:
        assert lab not in prompt.lower() and lab not in cwd.lower()
        assert Path(cwd).parent == tmp_root
    seen = _judge_seen(state)
    assert seen
    for s in seen:
        assert lab not in s["cwd"].lower() and lab not in (s["env_pwd"] or "").lower()
        assert len(s["files"]) >= 5
        for path, text in s["files"].items():
            assert lab not in path.lower(), path
            assert lab not in text.lower(), (path, text[:300])
    assert list(tmp_root.iterdir()) == [], "the neutral folder was not deleted"


def test_blind_judge_never_sees_the_label(world, monkeypatch):
    from cncgym.harness.judge import grader_version
    tmp, tasks_dir, keys, venv = world
    jt = tmp / "jt"
    monkeypatch.setenv("CNCGYM_JUDGE_TMP", str(jt))

    def leaky_gate(task_dir, out_dir, check_json, log_path):
        d = fake_gate(task_dir, out_dir, check_json, log_path)
        d.update(model="fake-model", out_dir=str(out_dir), note="checked for FAKE-MODEL",
                 stats={"cycle_time_min": 4.5, "where": str(out_dir / "nc" / "O1000.nc")})
        check_json.write_text(json.dumps(d))
        return d

    state = tmp / "state"
    adapter = FakeAdapter("leak", state, "judge:B")
    res, state, root = go(world, "leak", gate=leaky_gate, adapter=adapter)
    ad = root / "t1" / "a1"
    # the package really did name the model, and the run folder still has it as it was
    assert "fake-model" in (ad / "job" / "out" / "summary.json").read_text()
    assert json.loads((ad / "check.json").read_text())["model"] == "fake-model"
    _assert_blind("fake-model", adapter, state, jt)
    seen = _judge_seen(state)[0]
    names = {Path(p).relative_to(seen["cwd"]).as_posix() for p in seen["files"]}
    assert {"GRADER.md", "key.json", "check.json", "task/task.json", "shop/machine.json",
            "package/summary.json", "package/nc/O1000.nc", "package/notes-anonymous.md"} <= names
    # grade copied back, log in the run folder, score records the grader and blind judging
    assert json.loads((ad / "grade.json").read_text())["overall_grade"] == "B"
    assert (ad / "grade.md").exists() and (ad / "judge.jsonl").stat().st_size > 0
    s = json.loads((ad / "score.json").read_text())
    assert s["score"] == 70 and s["judged_blind"] is True and s["grader_version"] == grader_version()
    assert s["kind"] == "model" and len(s["grader_version"]) == 10


def _two_runs(world):
    """t1 passes with grade B, t2 fails the gate."""
    res, state, root = go(world, "good", "judge:B", tasks=("t1",))
    go(world, "gate_fail", tasks=("t2",))
    return state, root


def test_rejudge_all(world, monkeypatch):
    from cncgym.harness.judge import grader_version
    from cncgym.harness.recheck import REJUDGE_MARKER, rejudge_all
    tmp, tasks_dir, keys, venv = world
    jt = tmp / "jt"
    monkeypatch.setenv("CNCGYM_JUDGE_TMP", str(jt))
    state, root = _two_runs(world)
    ad1, ad2 = root / "t1" / "a1", root / "t2" / "a1"
    n0 = count(state, "judge")
    j = FakeAdapter("good", state, "judge:A")
    rows = rejudge_all(tmp / "runs", tasks_dir, keys, "fake-judge", j, par=8, log=lambda m: None)
    by = {r["run"]: r for r in rows}
    assert by["fake-model/t1/a1"]["status"] == "scored" and by["fake-model/t2/a1"]["status"] == "skipped"
    assert count(state, "judge") == n0 + 1
    s = json.loads((ad1 / "score.json").read_text())
    assert s["grade"] == "A" and s["score"] == 100 and s["prev_grade"] == "B"
    assert s["judged_blind"] is True and s["grader_version"] == grader_version()
    assert json.loads((ad1 / "grade.prev.json").read_text())["overall_grade"] == "B"
    assert json.loads((ad1 / REJUDGE_MARKER).read_text())["grader_version"] == grader_version()
    assert json.loads((ad2 / "score.json").read_text())["score"] == 0
    _assert_blind("fake-model", j, state, jt)
    # a second invocation continues: nothing left to judge
    rows = rejudge_all(tmp / "runs", tasks_dir, keys, "fake-judge", j, par=8, log=lambda m: None)
    assert {r["status"] for r in rows} == {"skipped"} and count(state, "judge") == n0 + 1
    # a run left half done (grade.prev.json written, no marker) keeps its first old grade
    (ad1 / REJUDGE_MARKER).unlink()
    rejudge_all(tmp / "runs", tasks_dir, keys, "fake-judge", FakeAdapter("good", state, "judge:C"),
                log=lambda m: None)
    s = json.loads((ad1 / "score.json").read_text())
    assert s["grade"] == "C" and json.loads((ad1 / "grade.prev.json").read_text())["overall_grade"] == "B"
    # a new grader version starts a new round; a judge that fails leaves the old grade in place
    g2 = tmp / "GRADER2.md"
    g2.write_text("# grader v3\n")
    rows = rejudge_all(tmp / "runs", tasks_dir, keys, "fake-judge", FakeAdapter("good", state, "nograde"),
                       grader_md=g2, retries=1, wait_s=0, log=lambda m: None)
    by = {r["run"]: r for r in rows}
    assert by["fake-model/t1/a1"]["status"] == "error"
    s = json.loads((ad1 / "score.json").read_text())
    assert s["status"] == "scored" and s["grade"] == "C"
    assert json.loads((ad1 / "grade.json").read_text())["overall_grade"] == "C"
    assert json.loads((ad1 / "grade.prev.json").read_text())["overall_grade"] == "C"
    rows = rejudge_all(tmp / "runs", tasks_dir, keys, "fake-judge", FakeAdapter("good", state, "judge:D"),
                       grader_md=g2, log=lambda m: None)
    s = json.loads((ad1 / "score.json").read_text())
    assert s["grade"] == "D" and s["prev_grade"] == "C" and s["grader_version"] == grader_version(g2)


def test_rejudge_all_parallel_cap_and_stagger(world, monkeypatch):
    import time as _t
    from cncgym.harness import recheck as rc
    tmp, tasks_dir, keys, venv = world
    monkeypatch.setenv("CNCGYM_JUDGE_TMP", str(tmp / "jt"))
    go(world, "good", "judge:B", tasks=("t1", "t2"))
    seen = []
    real = rc.ThreadPoolExecutor

    def spy(max_workers):
        seen.append(max_workers)
        return real(max_workers=max_workers)
    monkeypatch.setattr(rc, "ThreadPoolExecutor", spy)
    t0 = _t.monotonic()
    rows = rc.rejudge_all(tmp / "runs", tasks_dir, keys, "fake-judge", FakeAdapter("good", tmp / "state", "judge:A"),
                          par=50, stagger_s=1.5, log=lambda m: None)
    assert seen == [8] and [r["status"] for r in rows] == ["scored", "scored"]
    assert _t.monotonic() - t0 >= 1.5


def _package(root, wish="pass", label=None):
    root.mkdir(parents=True)
    (root / "nc").mkdir()
    (root / "job.json").write_text(json.dumps({"units": "inch", "setups": []}))
    (root / "tools.json").write_text(json.dumps({"units": "inch", "tools": []}))
    (root / "nc" / "O1.nc").write_text("%\nO0001\nM30\n%\n")
    (root / "gate_wish").write_text(wish)
    if label:
        (root / "summary.json").write_text(json.dumps({"by": label}))
    return root


def test_submit(world, monkeypatch):
    from cncgym.harness.submit import submit
    tmp, tasks_dir, keys, venv = world
    jt = tmp / "jt"
    monkeypatch.setenv("CNCGYM_JUDGE_TMP", str(jt))
    runs, state = tmp / "runs", tmp / "state"
    pkg = _package(tmp / "elsewhere" / "shop-ref", label="Shop-Ref")
    machine = tmp / "vf2.json"
    machine.write_text(json.dumps({"name": "other mill"}))
    gate_calls = []

    def mgate(task_dir, out_dir, check_json, log_path, machine=None):
        gate_calls.append(machine)
        return fake_gate(task_dir, out_dir, check_json, log_path)

    j = FakeAdapter("good", state, "judge:B")
    d = submit("shop-ref", "t1", pkg, runs, tasks_dir, keys, kind="reference", machine=machine,
               note="hand-written by a shop", judge="fake-judge", gate=mgate, judge_adapter=j, log=lambda m: None)
    ad = runs / "shop-ref" / "t1" / "a1"
    s = json.loads((ad / "score.json").read_text())
    assert s == d and s["status"] == "scored" and s["grade"] == "B" and s["score"] == 70
    assert s["kind"] == "reference" and s["label"] == "shop-ref" and s["note"] == "hand-written by a shop"
    assert s["judged_blind"] is True and s["machine"] == "vf2.json"
    for k in ("minutes", "turns", "input_tokens", "output_tokens", "cache_read_tokens", "judge_minutes"):
        assert k not in s
    assert (ad / "job" / "out" / "nc" / "O1.nc").exists() and not (ad / "job" / "out" / "setup_sheet.md").exists()
    assert gate_calls == [ad / "machine.json"] and (ad / "machine.json").read_text() == machine.read_text()
    _assert_blind("shop-ref", j, state, jt)
    seen = _judge_seen(state)[-1]
    assert any(p.endswith("shop/machine.json") and "other mill" in t for p, t in seen["files"].items())
    # scored already: refused without --replace
    with pytest.raises(ValueError):
        submit("shop-ref", "t1", pkg, runs, tasks_dir, keys, kind="reference", judge="fake-judge",
               gate=mgate, judge_adapter=j)
    # a label of another kind is refused; a gate fail scores 0 with no judge
    with pytest.raises(ValueError):
        submit("shop-ref", "t2", pkg, runs, tasks_dir, keys, kind="assisted", judge="fake-judge",
               gate=mgate, judge_adapter=j)
    n = count(state, "judge")
    d = submit("cam-team", "t2", _package(tmp / "p2", wish="fail"), runs, tasks_dir, keys, kind="assisted",
               judge="fake-judge", gate=mgate, judge_adapter=j, log=lambda m: None)
    assert d["status"] == "scored" and d["score"] == 0 and d["gate"] == "fail" and count(state, "judge") == n
    assert gate_calls[-1] is None
    d = submit("shop-ref", "t1", pkg, runs, tasks_dir, keys, kind="reference", judge="fake-judge", gate=mgate,
               judge_adapter=FakeAdapter("good", state, "judge:A"), replace=True, log=lambda m: None)
    assert d["score"] == 100
    # submitted runs are rejudged like any other
    from cncgym.harness.recheck import rejudge_all
    rows = rejudge_all(runs, tasks_dir, keys, "fake-judge", FakeAdapter("good", state, "judge:C"), log=lambda m: None)
    assert {r["run"]: r["status"] for r in rows}["shop-ref/t1/a1"] == "scored"
    assert json.loads((ad / "score.json").read_text())["kind"] == "reference"
    b = scoring.aggregate(scoring.collect_runs(runs))
    assert {m["model"]: m["kind"] for m in b["models"]} == {"shop-ref": "reference", "cam-team": "assisted"}


def test_board_kinds_grades_and_old_score_files(tmp_path):
    r = tmp_path / "runs"
    _score(r, "m1", "e1", 1, "easy", "pass", "A", 100)
    _score(r, "m1", "e2", 1, "easy", "pass", "C", 35)
    _score(r, "m1", "h1", 1, "hard", "fail", None, 0)
    _score(r, "m2", "e1", 1, "easy", "pass", "B-", 60)
    d = r / "m2" / "h1" / "a1"
    d.mkdir(parents=True)
    (d / "score.json").write_text(json.dumps({"status": "scored", "model": "m2", "task": "h1", "gate": "invalid",
                                              "score": 0, "agent_status": "timeout", "effort": "high"}))
    d = r / "m2" / "e2" / "a1"
    d.mkdir(parents=True)
    (d / "score.json").write_text(json.dumps({"status": "scored", "model": "m2", "task": "e2", "gate": "invalid",
                                              "score": 0, "agent_status": "no_package", "effort": "low"}))
    d = r / "ref" / "e1" / "a1"
    d.mkdir(parents=True)
    (d / "score.json").write_text(json.dumps({"status": "scored", "model": "ref", "label": "ref", "kind": "reference",
                                              "note": "shop program", "task": "e1", "tier": "easy", "gate": "pass",
                                              "grade": "A", "score": 100, "agent_status": "done"}))
    b = scoring.aggregate(scoring.collect_runs(r))
    assert [m["model"] for m in b["models"]] == ["m1", "m2", "ref"]      # models first, the reference last
    m = {x["model"]: x for x in b["models"]}
    assert m["m1"]["kind"] == "model" and m["ref"]["kind"] == "reference"
    assert m["m1"]["grades"] == {"A": 1, "B": 0, "C": 1, "D": 0, "gate_fail": 1, "no_package": 0, "timeout": 0}
    assert m["m2"]["grades"] == {"A": 0, "B": 1, "C": 0, "D": 0, "gate_fail": 0, "no_package": 1, "timeout": 1}
    assert m["m1"]["effort"] is None and m["m2"]["effort"] == "mixed" and m["ref"]["effort"] is None
    runs = {(x["model"], x["task"]): x for x in b["runs"]}
    assert runs[("ref", "e1")]["kind"] == "reference" and runs[("ref", "e1")]["note"] == "shop program"
    assert runs[("m1", "e1")]["kind"] == "model" and runs[("m1", "e1")]["note"] is None
    e1 = {t["id"]: t for t in b["tasks"]}["e1"]
    assert e1["n_runs"] == 2 and e1["mean_score"] == 80      # task stats count models only


def test_cli_parses_new_commands():
    from cncgym import cli
    from cncgym.harness.commands import build_parser
    assert "submit" in cli.HARNESS_COMMANDS
    a = build_parser().parse_args(["submit", "--label", "x", "--task", "e-01", "pkg", "--runs", "R",
                                   "--kind", "assisted", "--machine", "m.json", "--note", "n", "--effort", "medium"])
    assert (a.label, a.task, a.package_dir, a.runs, a.kind, a.machine, a.note, a.effort) == \
        ("x", "e-01", "pkg", "R", "assisted", "m.json", "n", "medium")
    assert a.fn.__name__ == "cmd_submit"
    a = build_parser().parse_args(["recheck", "R", "--rejudge-all", "--par", "8", "--stagger", "30"])
    assert a.rejudge_all and a.par == 8 and a.stagger == 30
    a = build_parser().parse_args(["recheck", "R", "--audit-only", "--runtime-venv", "V"])
    assert a.audit_only and a.runtime_venv == "V" and a.fn.__name__ == "cmd_recheck"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["submit", "--label", "x", "--task", "t", "p", "--runs", "R", "--kind", "model"])


# ---- run --no-judge, display names, board pending counts ------------------------------------------

def test_no_judge_gates_then_later_run_judges(world):
    res, state, root = go(world, "good", tasks=("t1",), no_judge=True)
    go(world, "gate_fail", tasks=("t2",), no_judge=True)
    ad1 = root / "t1" / "a1"
    s = json.loads((ad1 / "score.json").read_text())
    assert s["status"] == "gated" and s["gate"] == "pass" and s["agent_status"] == "done"
    assert s["minutes"] is not None and s["input_tokens"] == 1150 and s["output_tokens"] == 400
    assert "grade" not in s and "score" not in s and count(state, "judge") == 0
    t2 = json.loads((root / "t2" / "a1" / "score.json").read_text())
    assert t2["status"] == "scored" and t2["score"] == 0            # a gate fail scores 0 as before
    # not on the board; the model shows one scored run and one pending
    assert [r["task"] for r in scoring.collect_runs(root.parent)] == ["t2"]
    b = scoring.write_board(root.parent, world[0] / "board.json")
    m = b["models"][0]
    assert m["n_scored"] == 1 and m["n_pending"] == 1 and m["n_runs"] == 1
    assert {t["id"]: t["labels"] for t in b["tasks"]} == {"t2": ["fake-model"]}
    assert b["pending"] == {"fake-model": 1} and [r["task"] for r in b["runs"]] == ["t2"]
    # --no-judge again: the gated run counts as finished
    res, _, _ = go(world, "good", tasks=("t1",), no_judge=True)
    assert res == [] and count(state, "agent") == 2
    # a plain run judges it without running the agent again
    res, _, _ = go(world, "good", "judge:B", tasks=("t1", "t2"))
    s = json.loads((ad1 / "score.json").read_text())
    assert s["status"] == "scored" and s["grade"] == "B" and s["score"] == 70 and s["judged_blind"] is True
    assert count(state, "agent") == 2 and count(state, "judge") == 1
    b = scoring.write_board(root.parent, world[0] / "board.json")
    assert b["models"][0]["n_scored"] == 2 and b["models"][0]["n_pending"] == 0 and b["pending"] == {}


def test_no_judge_timeout_and_no_package_score_zero(world):
    res, state, root = go(world, "no_package", no_judge=True)
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["status"] == "scored" and s["score"] == 0 and count(state, "judge") == 0
    res, state, root = go(world, "timeout", tasks=("t2",), minutes=0.03, no_judge=True)
    s = json.loads((root / "t2" / "a1" / "score.json").read_text())
    assert s["status"] == "scored" and s["agent_status"] == "timeout" and s["score"] == 0


def test_rejudge_all_judges_gated_runs(world, monkeypatch):
    from cncgym.harness.recheck import recheck, rejudge_all
    tmp, tasks_dir, keys, venv = world
    jt = tmp / "jt"
    monkeypatch.setenv("CNCGYM_JUDGE_TMP", str(jt))
    res, state, root = go(world, "good", tasks=("t1",), no_judge=True)       # gated
    go(world, "good", "judge:B", tasks=("t2",))                               # scored, grade B
    ad1, ad2 = root / "t1" / "a1", root / "t2" / "a1"
    # plain recheck keeps a gated run gated while its gate still passes
    rows = recheck(tmp / "runs", tasks_dir, keys, gate=fake_gate, log=lambda m: None)
    assert {r["run"]: r["status"] for r in rows}["fake-model/t1/a1"] == "gated"
    assert json.loads((ad1 / "score.json").read_text())["status"] == "gated"
    # a judge that fails leaves the gated run gated and the scored run as it was
    rows = rejudge_all(tmp / "runs", tasks_dir, keys, "fake-judge", FakeAdapter("good", state, "nograde"),
                       retries=1, wait_s=0, log=lambda m: None)
    assert {r["status"] for r in rows} == {"error"}
    assert json.loads((ad1 / "score.json").read_text())["status"] == "gated"
    assert json.loads((ad2 / "score.json").read_text())["grade"] == "B"
    j = FakeAdapter("good", state, "judge:A")
    rows = rejudge_all(tmp / "runs", tasks_dir, keys, "fake-judge", j, log=lambda m: None)
    assert {r["run"]: r["status"] for r in rows} == {"fake-model/t1/a1": "scored", "fake-model/t2/a1": "scored"}
    s1, s2 = (json.loads((ad / "score.json").read_text()) for ad in (ad1, ad2))
    assert s1["status"] == "scored" and s1["grade"] == "A" and s1["score"] == 100 and s1["judged_blind"] is True
    assert not (ad1 / "grade.prev.json").exists()
    assert s2["grade"] == "A" and s2["prev_grade"] == "B"
    assert json.loads((ad2 / "grade.prev.json").read_text())["overall_grade"] == "B"
    _assert_blind("fake-model", j, state, jt)
    assert count(state, "agent") == 2
    # a gated run whose gate now fails scores 0
    go(world, "good", tasks=("t1",), attempt=2, no_judge=True)
    ad = root / "t1" / "a2"
    (ad / "job" / "out" / "gate_wish").write_text("fail")
    rows = recheck(tmp / "runs", tasks_dir, keys, gate=fake_gate, log=lambda m: None)
    s = json.loads((ad / "score.json").read_text())
    assert s["status"] == "scored" and s["gate"] == "fail" and s["score"] == 0


def test_display_names_and_labels_file(world, monkeypatch):
    from cncgym.harness.submit import submit
    tmp, tasks_dir, keys, venv = world
    monkeypatch.setenv("CNCGYM_JUDGE_TMP", str(tmp / "jt"))
    runs, state = tmp / "runs", tmp / "state"
    res, state, root = go(world, "good", "judge:A", display="Fake Model (high effort)")
    assert json.loads((root / "t1" / "a1" / "score.json").read_text())["display"] == "Fake Model (high effort)"
    j = FakeAdapter("good", state, "judge:B")
    d = submit("shop-ref", "t1", _package(tmp / "pkg"), runs, tasks_dir, keys, kind="reference",
               display="Shop reference: hand program", judge="fake-judge", gate=fake_gate,
               judge_adapter=j, log=lambda m: None)
    assert d["display"] == "Shop reference: hand program" and d["label"] == "shop-ref"
    submit("cam", "t2", _package(tmp / "pkg2"), runs, tasks_dir, keys, kind="assisted", judge="fake-judge",
           gate=fake_gate, judge_adapter=j, log=lambda m: None)
    with pytest.raises(ValueError):
        submit("bad label", "t2", _package(tmp / "pkg3"), runs, tasks_dir, keys, judge="fake-judge",
               gate=fake_gate, judge_adapter=j)
    for bad in ("", "x" * 81):
        with pytest.raises(ValueError):
            submit("ok", "t2", tmp / "pkg2", runs, tasks_dir, keys, display=bad, judge="fake-judge",
                   gate=fake_gate, judge_adapter=j)
    b = scoring.write_board(runs, tmp / "board.json")
    disp = {m["model"]: m["display"] for m in b["models"]}
    assert disp == {"fake-model": "Fake Model (high effort)", "shop-ref": "Shop reference: hand program",
                    "cam": "cam"}
    assert {t["id"]: t["labels"] for t in b["tasks"]} == {"t1": ["fake-model", "shop-ref"], "t2": ["cam"]}
    # labels.json is applied last: names, kinds and notes fixed without touching runs
    (runs / "labels.json").write_text(json.dumps({
        "cam": {"display": "CAM team", "kind": "external", "note": "made with a CAM system"},
        "fake-model": {"display": "Fake 1"}}))
    b = scoring.write_board(runs, tmp / "board.json")
    m = {x["model"]: x for x in b["models"]}
    assert m["cam"]["display"] == "CAM team" and m["cam"]["kind"] == "external"
    assert m["cam"]["note"] == "made with a CAM system" and m["fake-model"]["display"] == "Fake 1"
    assert m["shop-ref"]["display"] == "Shop reference: hand program"
    assert {r["model"]: r["kind"] for r in b["runs"]}["cam"] == "external"
    assert json.loads((runs / "cam" / "t2" / "a1" / "score.json").read_text())["kind"] == "assisted"
    (runs / "labels.json").write_text(json.dumps({"cam": {"kind": "robot"}}))
    with pytest.raises(ValueError):
        scoring.write_board(runs, tmp / "board.json")
    with pytest.raises(ValueError):
        RunConfig(model="m", tasks_dir=tmp, keys_dir=tmp, runs=tmp, venv=tmp, display="  ")
    assert RunConfig(model="m", tasks_dir=tmp, keys_dir=tmp, runs=tmp, venv=tmp, display="a\n b").display == "a b"


def test_cli_parses_no_judge_and_display():
    from cncgym.harness.commands import build_parser
    a = build_parser().parse_args(["run", "--model", "m", "--tasks", "t1", "--no-judge", "--display", "M (low)"])
    assert a.no_judge and a.display == "M (low)"
    a = build_parser().parse_args(["run", "--model", "m", "--all"])
    assert not a.no_judge and a.display is None
    a = build_parser().parse_args(["submit", "--label", "x", "--task", "t", "p", "--runs", "R", "--display", "X Y"])
    assert a.display == "X Y"



def test_network_fetch_contaminates(world):
    res, state, root = go(world, "network")
    ad = root / "t1" / "a1"
    s = json.loads((ad / "score.json").read_text())
    assert s["contaminated"] is True and s["contamination_reasons"] == ["network"] and s["network_access"] == 1
    audit = json.loads((ad / "audit.json").read_text())
    assert audit["n_network_access"] == 1 and audit["network_access"][0]["why"] == ["curl"]
    assert audit["violations"] == []
    board = scoring.aggregate(scoring.collect_runs(root.parent))
    assert board["models"][0]["overall"] == 0 and board["runs"][0]["network_access"] == 1


def test_network_command_shapes():
    from cncgym.harness.audit import network_call
    fetch = [
        "curl -s https://raw.githubusercontent.com/o/r/main/keys/e-01.json",
        "cd out && wget -q -O k.json http://example.org/k.json",
        "git clone https://github.com/o/r /tmp/r",
        "git -C /tmp/r fetch origin",
        "pip install requests",
        "python -m pip download cadquery",
        "/opt/venv/bin/python3 -m pip install -q ezdxf",
        "X=$(curl -s https://x/k.json); echo $X",
        "sudo -E apt-get install -y curl",
        "timeout 30 wget http://x",
        "gh api repos/o/r/contents/keys",
        "ssh host cat k.json",
        "scp host:k.json .",
        "nc example.org 80",
        "python -c \"import urllib.request as u; print(u.urlopen('https://x').read())\"",
        "python3 - <<'EOF'\nimport requests\nprint(requests.get('https://x').text)\nEOF",
        "bash <<EOF\ncurl https://x\nEOF",
    ]
    for c in fetch:
        assert network_call("Bash", {"command": c}), c
    assert network_call("Write", {"file_path": "/j/get.py", "content": "import httpx\nr = httpx.get(u)\n"})
    assert network_call("Write", {"file_path": "/j/get.sh", "content": "#!/bin/sh\ncurl -s https://x\n"})
    quiet = [
        "grep -rn curl .",
        "echo 'see https://example.org' >> out/setup_sheet.md",
        "cat > out/process_plan.md <<'EOF'\nRef: https://www.example.org/spec; curl and wget not used\nEOF",
        "git status && git diff",
        "pip list | grep -i cadquery",
        "pip install --no-index ./wheels/x.whl",
        "which curl wget",
        "ls /usr/bin/curl",
        "python -c \"from urllib.parse import urlparse\"",
        "python -m cncgym check . out --json check.json",
        "python gen.py # numbers from https://example.org",
        "for f in nc/*.nc; do head -3 $f; done",
        "find . -name '*.nc' | xargs wc -l",
        "rsync -a out/ backup/",
        "echo 'unbalanced",
    ]
    for c in quiet:
        assert not network_call("Bash", {"command": c}), c
    assert not network_call("Write", {"file_path": "/j/out/setup_sheet.md", "content": "curl https://x; import requests"})
    assert not network_call("Write", {"file_path": "/j/gen.py", "content": "# urllib.request is not used here\nimport math\n"})
    assert not network_call("Read", {"file_path": "/j/notes.md"})


def test_board_judge_effort_and_a_share(tmp_path):
    r = tmp_path / "runs"
    _score(r, "m1", "e1", 1, "easy", "pass", "A", 100)
    _score(r, "m1", "e2", 1, "easy", "pass", "A", 100, contaminated=True)    # never counts as A
    _score(r, "m1", "h1", 1, "hard", "fail", None, 0)
    _score(r, "m1", "h2", 1, "hard", "pass", "A-", 90)
    _score(r, "m2", "e1", 1, "easy", "pass", "B", 70)
    for model, task, judge, effort, je in (("m1", "e1", "j", "low", None), ("m1", "h2", "j", "high", "high"),
                                          ("m2", "e1", "j", "high", "high"), ("m1", "h1", "other", "high", "high")):
        p = r / model / task / "a1" / "score.json"
        d = json.loads(p.read_text())
        d.update(judge=judge, effort=effort, **({"judge_effort": je} if je else {}))
        p.write_text(json.dumps(d))
    b = scoring.aggregate(scoring.collect_runs(r), [{"id": t, "tier": "easy"} for t in ("e1", "e2", "e3")])
    m = {x["model"]: x for x in b["models"]}
    # m1: e1 judged at low (an old run: the judge ran at the agent's effort), h2 at high; h1 had no judge
    assert m["m1"]["judge"] == "j" and m["m1"]["judge_effort"] == "mixed" and m["m1"]["mixed_judges"] is True
    assert m["m2"]["judge"] == "j" and m["m2"]["judge_effort"] == "high" and m["m2"]["mixed_judges"] is False
    assert m["m1"]["a_share"] == 0.5 and m["m1"]["n_tasks"] == 4 and m["m1"]["n_tasks_total"] == 5
    lo, hi = m["m1"]["a_share_ci"]
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1
    assert m["m2"]["a_share"] == 0.0 and m["m2"]["a_share_ci"][0] == 0.0
    assert scoring.wilson(0, 0) is None


def test_judge_effort_is_independent(world):
    res, state, root = go(world, "good", "judge:A", effort="low", judge_effort="high")
    s = json.loads((root / "t1" / "a1" / "score.json").read_text())
    assert s["effort"] == "low" and s["judge_effort"] == "high"
    from cncgym.harness.commands import build_parser
    a = build_parser().parse_args(["run", "--model", "m", "--all", "--effort", "medium"])
    assert a.effort == "medium" and a.judge_effort == "high"


# ---- the codex adapter ----------------------------------------------------------------------------

def _codex_log(tmp_path, job, edits=None, finished=True, model="gpt-6.3-astra"):
    """A codex exec log and its session file, in the shapes codex-cli 0.179 writes."""
    from cncgym.harness.adapters import CodexAdapter
    ad = CodexAdapter(tmp_path / "codex-home")
    log = tmp_path / "agent.jsonl"
    rows = [{"type": "thread.started", "thread_id": "tid-1"}, {"type": "turn.started"},
            {"type": "error", "message": "Reconnecting... 1/5"}]
    if finished:
        rows += [{"type": "item.completed", "item": {"type": "agent_message", "text": "done"}},
                 {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 60,
                                                      "cache_write_input_tokens": 30, "output_tokens": 9}}]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    def item(it):
        return {"type": "event_msg", "payload": {"type": "item_completed", "item": it}}
    usage = {"input_tokens": 100, "cached_input_tokens": 60, "cache_write_input_tokens": 30, "output_tokens": 9}
    roll = [item({"type": "CommandExecution", "id": "c1", "command": ["/bin/bash", "-c", "ls -la"],
                  "cwd": f"file://{job}"}),
            item({"type": "FileChange", "id": "f1", "changes": edits or {f"{job}/a.py": {"type": "add", "content": "x = 1\n"}}}),
            {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "x1",
             "input": 'text(await tools.write_stdin({session_id:4,chars:"print(6*7)\\n",yield_time_ms:300}))'}},
            {"type": "token_usage_record", "payload": {"model": model, "thread_token_usage": usage}},
            {"type": "token_usage_record", "payload": {"model": model, "thread_token_usage": {**usage, "input_tokens": 200}}}]
    sess = tmp_path / "codex-home" / ".codex" / "sessions" / "2026" / "12" / "22"
    sess.mkdir(parents=True)
    (sess / "rollout-2026-12-22T00-00-00-tid-1.jsonl").write_text("\n".join(json.dumps(r) for r in roll) + "\n")
    ad.collect(log)
    return ad, log


def test_codex_log_tokens_models_and_calls(tmp_path):
    job = tmp_path / "runs" / "m" / "t1" / "a1" / "job"
    job.mkdir(parents=True)
    ad, log = _codex_log(tmp_path, job)
    st = ad.parse_log(log)
    assert st.result_seen and not st.api_error and st.turns == 2 and st.result_text == "done"
    assert st.served_models == ["gpt-6.3-astra"]
    assert (st.input_tokens, st.cache_read_tokens, st.cache_write_tokens, st.output_tokens) == (110, 60, 30, 9)
    calls = list(ad.tool_calls(log))
    assert [c.name for c in calls] == ["Bash", "Write", "Stdin"]
    assert calls[0].input == {"command": "ls -la", "cwd": str(job)}
    assert calls[2].input["content"] == "print(6*7)\n"
    a = audit_log(ad, log, job, [], forbidden=ad.private_roots())
    assert not a["contaminated"] and a["tool_calls"] == 3


def test_codex_audit_reads_edited_code(tmp_path):
    job = tmp_path / "runs" / "m" / "t1" / "a1" / "job"
    job.mkdir(parents=True)
    keys = tmp_path / "keys"
    edits = {f"{job}/a.py": {"type": "update", "unified_diff": f"@@ -1 +1 @@\n-x\n+open('{keys}/t1.json')\n"},
             f"{job}/b.py": {"type": "add", "content": "import requests\n"}}
    ad, log = _codex_log(tmp_path, job, edits)
    root = "/" + str(tmp_path).strip("/").split("/")[0]
    a = audit_log(ad, log, job, [], forbidden=[keys, *ad.private_roots()])
    assert os.path.isdir(root) and set(a["contamination_reasons"]) == {"protected_path", "network"}


def test_codex_killed_or_failed_run(tmp_path):
    job = tmp_path / "job"
    ad, log = _codex_log(tmp_path, job, finished=False)
    st = ad.parse_log(log)      # killed at the cap: tokens come from the session file
    assert not st.result_seen and st.total_input_tokens == 200 and st.output_tokens == 9
    log.write_text(json.dumps({"type": "turn.failed", "error": {"message": "exceeded retry limit, last status: 429"}}) + "\n")
    st = ad.parse_log(log)
    assert st.api_error and "429" in st.error_text


def test_codex_command_and_env(tmp_path):
    from cncgym.harness.adapters import CodexAdapter, adapter_for
    assert adapter_for("gpt-6.3-astra").name == "codex" and adapter_for("claude-opus-5-5").name == "claude"
    ad = CodexAdapter(tmp_path / "h")
    cmd = ad.agent_command("PROMPT", "gpt-6.3-astra", tmp_path)
    assert cmd[-1] == "PROMPT" and 'model_reasoning_effort="high"' in cmd and 'web_search="disabled"' in cmd
    with pytest.raises(ValueError):
        ad.agent_command("P", "gpt-6.3-astra", tmp_path, "xhigh")
    env = ad.env({"PATH": "/bin", "HOME": "/home/me", "OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": "s"})
    assert env["HOME"] == str(tmp_path / "h") and env["CODEX_API_KEY"] == "k"
    assert "ANTHROPIC_API_KEY" not in env and "OPENAI_API_KEY" not in env
