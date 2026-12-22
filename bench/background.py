"""What the summary says about commands started in the background, measured with no model.

Hermes answers a background start at once, with ``"exit_code": 0`` and the text "Background
process started". The command has not finished: its exit status arrives later, in the result of a
``process_manage`` call (``process`` in older sessions) that names the session id, or in a notice that
Hermes adds as a user row. Up to 0.4.5 the summary listed the started command as "succeeded (exit 0)",
filed the real exit under the process call's action alone (``wait``), and so let a wait on any other
process count as its fix. Now the start reads "started in the background", the exit takes its place
whenever it is reported, and a failure is filed under the command itself, which is what a retry repeats.

Part 1 needs nothing but this repo. Every case is a short session built from the result shapes of
Hermes since v0.21.7 (``tests/test_engine.py`` builds the same results with Hermes's own code,
so a rewording there fails a test). For each case the script lists statements the transcript does
not support and counts the ones the summary makes:

* ``exit_1``: started, then a wait reports exit 1, then a wait on another process reports exit 0;
* ``never_polled``: started, and nothing more;
* ``start_after_failure``: the command fails in the foreground, then is started in the background;
* ``start_after_failure_merged``: the same with a compaction between the two;
* ``wait_timeout``: the wait window ends and the process is still running;
* ``killed_then_polled``: the agent kills the process, then polls it (exit -15);
* ``one_exit_read_three_times``: a poll, a wait and a log of one exited process;
* ``spawn_failed``: the background start itself fails (exit -1 and an error);
* ``prefix_id``: two processes, each waited on by a short form of its session id;
* ``exit_in_the_next_compaction``: started in one compaction, exit 1 reported in the next, then
  read once more;
* ``exit_in_a_notice``: started, and the notice of a user row reports exit 1;
* ``moved_mid_run``: the command fails, is run again, and Hermes moves that run to the background
  before it has finished ("no exit status yet");
* ``exit_0_of_an_earlier_start``: started, then the same command fails in the foreground, then the
  background run reports exit 0. That run was started before the failure, so nothing has fixed it.

``outcome_under_a_tight_budget`` is the second count: six background commands whose exit the
transcript states (three failed, two exited 0, one was killed) in a session too long for a
6,000-char summary to keep every report in its log. It counts the commands whose line in Commands
Run states the real outcome, and the failed ones whose failure Blocked lists.

Part 2 is optional and reads private data (``--corpus``, the frozen sessions of ``bench/bench.py``).
It counts the background starts and the process calls there and how the summary lists them. Only
counts are printed.

    python3 bench/background.py
    python3 bench/background.py --corpus ~/.cache/hermes-vcc-engine/corpus.json
    python3 bench/background.py --repo <older checkout>

Exit code 1 when a summary makes one of the listed statements, when a command of the second count
is not listed with its real outcome, when a failure of the second count is not in Blocked, or when
that summary is over its budget.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
BIG = 10**7  # a budget that never binds
TIGHT = 6000  # the engine's default minimum budget, in chars
START_OUTPUT = "Background process started"
PROCESS_TOOLS = ("process_manage", "process")

# --------------------------------------------------------------------------------------
# Hermes's result shapes since v0.21.7. tests/test_engine.py compares them with Hermes's code.
# --------------------------------------------------------------------------------------


def started(sid: str, pid: int = 4242) -> dict:
    """terminal(background=true), and a foreground command Hermes moved to the background at its start."""
    return {"output": START_OUTPUT, "session_id": sid, "pid": pid, "exit_code": 0, "error": None}


def spawn_failed(reason: str = "Failed to start background process: [Errno 2] No such file or directory") -> dict:
    return {"output": "", "exit_code": -1, "error": reason}


def exited(command: str, exit_code: int, output: str, reason: str = "exited", status: str = "exited") -> dict:
    """wait on a process that has exited (no session id), and kill on one that had already exited."""
    return {"status": status, "command": command, "exit_code": exit_code, "completion_reason": reason,
            "termination_source": "process.kill" if reason == "killed" else "", "output": output}


def polled(sid: str, command: str, output: str, exit_code=None, reason: str = "exited") -> dict:
    """poll: running without an exit code, exited with one."""
    data = {"session_id": sid, "command": command, "status": "running" if exit_code is None else "exited",
            "pid": 4242, "uptime_seconds": 7, "output_preview": output}
    if exit_code is not None:
        data.update(exit_code=exit_code, completion_reason=reason,
                    termination_source="process.kill" if reason == "killed" else "")
    return data


def logged(sid: str, command: str, output: str, has_exited: bool = True) -> dict:
    return {"session_id": sid, "command": command, "status": "exited" if has_exited else "running",
            "output": output, "total_lines": len(output.splitlines()), "showing": f"{len(output.splitlines())} lines"}


def timed_out(command: str, output: str) -> dict:
    return {"status": "timeout", "command": command, "output": output, "process_running": True,
            "timeout_note": "Wait window of 30s elapsed \u2014 the process is still running. This is not an error. "
                            "Poll again later or use terminal(background=true, notify_on_complete=true) next time "
                            "for automatic notification."}


def moved(sid: str, output: str) -> dict:
    """terminal: a foreground command Hermes moved to the background mid-run (the user sent a message)."""
    return {"output": output, "exit_code": None, "error": None, "status": "yielded_to_background", "session_id": sid,
            "pid": 4242, "notify_on_complete": True, "note": "The user sent a message while this command was running"}


def killed(sid: str, output: str) -> dict:
    return {"status": "killed", "session_id": sid, "completion_reason": "killed",
            "termination_source": "process.kill", "output": output}


def notice(sid: str, command: str, exit_code: int, output: str) -> str:
    """The text of the user row Hermes adds when a process ends that was to be reported."""
    how = "completed normally" if exit_code == 0 else "exited"
    return f"[IMPORTANT: Background process {sid} {how} (exit code {exit_code}).\nCommand: {command}\nOutput:\n{output}]"


# --------------------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------------------

_rows = itertools.count(1)


def _user(text: str) -> dict:
    return {"role": "user", "content": text, "_row_id": next(_rows)}


def _turn(name: str, payload: dict, **args) -> list[dict]:
    call_id = f"c{next(_rows)}"
    return [
        {"role": "assistant", "content": "", "_row_id": next(_rows),
         "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(payload), "tool_name": name,
         "_row_id": next(_rows)},
    ]


def _start(command: str, sid: str, **args) -> list[dict]:
    return _turn("terminal", started(sid), command=command, **args)


def _run(command: str, output: str, exit_code: int) -> list[dict]:
    return _turn("terminal", {"output": output, "exit_code": exit_code, "error": None}, command=command)


def _process(action: str, sid, payload: dict, tool: str = "process_manage") -> list[dict]:
    return _turn(tool, payload, action=action, session_id=sid)


PYTEST = "pytest -q tests/"
A, B = "proc_4dae56ca81f6", "proc_9c01aa22bb33"


def cases() -> dict[str, list[list[dict]]]:
    """Case name -> the turns of each compaction, in order (one list is one compaction)."""
    ask = _user("run the tests in the background")
    return {
        "exit_1": [[ask, *_start(PYTEST, A, background=True),
                    *_process("wait", A, exited(PYTEST, 1, "3 failed, 45 passed")),
                    *_process("wait", B, exited("sleep 1", 0, ""))]],
        "never_polled": [[ask, *_start(PYTEST, A, background=True)]],
        "start_after_failure": [[ask, *_run(PYTEST, "3 failed, 45 passed", 1), *_start(PYTEST, A, background=True)]],
        "start_after_failure_merged": [[ask, *_run(PYTEST, "3 failed, 45 passed", 1)],
                                       [*_start(PYTEST, A, background=True)]],
        "wait_timeout": [[ask, *_start(PYTEST, A, background=True),
                          *_process("wait", A, timed_out(PYTEST, "collecting ..."))]],
        "killed_then_polled": [[ask, *_start(PYTEST, A, background=True),
                                *_process("kill", A, killed(A, "collecting ...")),
                                *_process("poll", A, polled(A, PYTEST, "collecting ...", -15, "killed"))]],
        "one_exit_read_three_times": [[ask, *_start(PYTEST, A, background=True),
                                       *_process("poll", A, polled(A, PYTEST, "3 failed, 45 passed", 1)),
                                       *_process("wait", A, exited(PYTEST, 1, "3 failed, 45 passed")),
                                       *_process("log", A, logged(A, PYTEST, "3 failed, 45 passed"))]],
        "spawn_failed": [[ask, *_turn("terminal", spawn_failed(), command=PYTEST, background=True)]],
        "prefix_id": [[ask, *_start(PYTEST, A, background=True), *_start("make build", B, background=True),
                       *_process("wait", "4dae", exited(PYTEST, 1, "3 failed, 45 passed")),
                       *_process("wait", "proc_9c01", exited("make build", 0, "built"))]],
        "exit_in_the_next_compaction": [[ask, *_start(PYTEST, A, background=True)],
                                        [*_process("wait", A, exited(PYTEST, 1, "3 failed, 45 passed")),
                                         *_process("poll", A, polled(A, PYTEST, "3 failed, 45 passed", 1))]],
        "exit_in_a_notice": [[ask, *_start(PYTEST, A, background=True), _user(notice(A, PYTEST, 1, "3 failed, 45 passed"))]],
        "moved_mid_run": [[ask, *_run(PYTEST, "3 failed, 45 passed", 1),
                           *_turn("terminal", moved(A, "collecting ..."), command=PYTEST)]],
        "exit_0_of_an_earlier_start": [[ask, *_start(PYTEST, A, background=True),
                                        *_run(PYTEST, "3 failed, 45 passed", 1),
                                        *_process("wait", A, exited(PYTEST, 0, "48 passed"))]],
    }


def tight_sid(i: int) -> str:
    """The session id of the ``i``-th command of ``tight_session``."""
    return f"proc_{i:012x}"


def tight_session() -> tuple[list[dict], dict[str, str]]:
    """A long session with six background commands, and the outcome the transcript states for each."""
    plan = [("pytest -q tests/unit", 1), ("make lint", 0), ("npm run build", 2), ("cargo test --all", 101),
            ("python scripts/migrate.py", 0), ("python -m http.server 8123", "killed")]
    turns = [_user("run the checks in the background and keep working on the parser")]
    truth: dict[str, str] = {}
    for i, (command, end) in enumerate(plan):
        sid = tight_sid(i)
        turns += _start(command, sid, background=True)
        for j in range(6):  # other work while the process runs
            turns += _turn("read_file", {"content": "line\n" * 400}, path=f"/repo/src/parser_{i}_{j}.py")
        if end == "killed":
            turns += _process("kill", sid, killed(sid, "Serving HTTP on 127.0.0.1 port 8123"))
            truth[command] = "killed"
        else:
            turns += _process("wait", sid, exited(command, end, f"output of run {i}\n" + "x" * 900))
            truth[command] = "succeeded (exit 0)" if end == 0 else f"failed (exit {end})"
    for i in range(40):  # the rest of the session, which pushes the lines above out of the log
        turns += _turn("search_files", {"total_count": 3, "files": ["a.py", "b.py", "c.py"]},
                       pattern=f"token_{i}", path="/repo/src")
    return turns, truth


# --------------------------------------------------------------------------------------
# Reading a summary
# --------------------------------------------------------------------------------------


def chain(projector, compactions: list[list[dict]], budget: int = BIG, **kwargs) -> str:
    """The summary after every compaction of a case, each one handed to the next."""
    body = None
    for turns in compactions:
        body = projector.project(turns, budget_chars=budget, previous=body, **kwargs)
    return body or ""


def read(projector, body: str) -> dict:
    sections = projector.split_sections(body)[1]
    commands = {}
    for bullet in projector._bullets(sections.get(projector.COMMANDS_HEADING, "")):
        command, _, outcome = bullet.partition("` — ")
        commands[command.lstrip("`")] = outcome
    return {"commands": commands,
            "blocked": projector._bullets(sections.get(projector.BLOCKED_HEADING, "")),
            "fixes": projector._bullets(sections.get(projector.FIXES_HEADING, ""))}


def _says(view: dict, command: str, word: str) -> bool:
    return word in view["commands"].get(command, "")


def wrong_statements(name: str, view: dict) -> dict[str, bool]:
    """Statement -> whether the summary of case ``name`` makes it. None of them is supported by the transcript."""
    blocked, fixes = view["blocked"], view["fixes"]
    in_blocked = any("3 failed" in b and f"terminal `{PYTEST}` \u2014 ERROR exit 1" in b for b in blocked)
    if name in ("exit_1", "exit_in_a_notice"):
        return {"the started command is listed as succeeded": _says(view, PYTEST, "succeeded"),
                "its failure is marked fixed by a wait on another process": bool(fixes),
                "its failure is not in Blocked under the command": not in_blocked}
    if name == "never_polled":
        return {"the started command is listed as succeeded": _says(view, PYTEST, "succeeded")}
    if name in ("start_after_failure", "start_after_failure_merged"):
        return {"the background start is counted as the fix of the failure": bool(fixes),
                "the failure is missing from Blocked": not in_blocked,
                "the started command is listed as succeeded": _says(view, PYTEST, "succeeded")}
    if name == "moved_mid_run":
        return {"the unfinished run is counted as the fix of the failure": bool(fixes),
                "the failure is missing from Blocked": not in_blocked,
                "the unfinished run is listed as succeeded": _says(view, PYTEST, "succeeded")}
    if name == "exit_0_of_an_earlier_start":
        return {"the failure is marked fixed by a run that was started before it": bool(fixes),
                "the failure is missing from Blocked": not in_blocked}
    if name == "wait_timeout":
        return {"the running command is listed with an outcome": _says(view, PYTEST, "succeeded")
                or _says(view, PYTEST, "failed") or _says(view, PYTEST, "killed"),
                "the ended wait window is in Blocked": bool(blocked)}
    if name == "killed_then_polled":
        return {"the kill is listed in Blocked as a failure": bool(blocked),
                "the killed command is listed as succeeded": _says(view, PYTEST, "succeeded")}
    if name in ("one_exit_read_three_times", "exit_in_the_next_compaction"):
        return {"one failure is in Blocked more than once": len(blocked) > 1,
                "one exit is listed as more than one run": _says(view, PYTEST, "times")
                or view["commands"].get(PYTEST, "").count("failed") > 1,
                "the started command is listed as succeeded": _says(view, PYTEST, "succeeded"),
                "the ended command is listed as running": _says(view, PYTEST, "started"),
                "its failure is not in Blocked under the command": not in_blocked}
    if name == "spawn_failed":
        return {"the failed start is not listed as failed (exit -1)": view["commands"].get(PYTEST) != "failed (exit -1)",
                "the failed start is missing from Blocked": not any("Failed to start" in b for b in blocked)}
    if name == "prefix_id":
        return {"the failed command is listed as succeeded": _says(view, PYTEST, "succeeded"),
                "its failure is marked fixed by a wait on another process": bool(fixes),
                "its failure is missing from Blocked": not in_blocked,
                "the other command is listed as failed": _says(view, "make build", "failed")}
    raise KeyError(name)


def tight_counts(projector) -> dict:
    turns, truth = tight_session()
    body = projector.project(turns, budget_chars=TIGHT)
    view = read(projector, body)
    failed = [c for c, outcome in truth.items() if outcome.startswith("failed")]
    wait_lines = sum(1 for line in body.splitlines() if "← process_manage" in line)
    return {"budget_chars": TIGHT, "summary_chars": len(body), "background_commands": len(truth),
            "process_result_lines_left_in_the_log": wait_lines,
            "commands_listed_with_their_real_outcome": sum(_says(view, c, outcome) for c, outcome in truth.items()),
            "failed_commands": len(failed),
            "failures_in_blocked": sum(any(f"terminal `{c}` \u2014 ERROR exit" in b for b in view["blocked"]) for c in failed)}


# --------------------------------------------------------------------------------------
# Part 2: the frozen sessions. Counts only.
# --------------------------------------------------------------------------------------


def _json(text: str):
    try:
        value = json.loads(text) if text.lstrip().startswith("{") else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _proofs():
    """``bench/proofs.py``, which reads the notices of Hermes and prints a long command as an entry does."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_background_proofs", BENCH / "proofs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def corpus_counts(projector, sessions) -> dict:
    proofs = _proofs()
    limits = projector.Limits(max_commands=10**6)
    out = {"sessions": 0, "terminal_results": 0, "command_lines": 0, "background_starts": 0,
           "commands_started_in_the_background": 0, "of_them_listed_as_started_in_the_background": 0,
           "of_them_listed_as_succeeded_with_no_exit_reported": 0,
           "process_calls": 0, "process_calls_shown_with_their_session_id": 0, "sessions_with_either": 0}
    for _, messages in sessions:
        out["sessions"] += 1
        body = projector.project(messages, budget_chars=BIG, limits=limits)
        view = read(projector, body)
        out["command_lines"] += len(view["commands"])
        calls: dict[str, tuple[str, dict]] = {}
        either = False
        started: dict[str, set] = {}  # command as listed -> its background session ids
        exits: set = set()  # session ids that a process result or a notice reports the exit of
        for message in messages:
            for tc in message.get("tool_calls") or []:
                fn = tc.get("function") or {}
                calls[tc.get("id")] = (fn.get("name") or "", _json(fn.get("arguments") or "") or {})
            if message.get("role") == "user":
                exits.add(proofs.Notice(projector.content_text(message.get("content"))).sid)
            if message.get("role") != "tool":
                continue
            name, args = calls.get(message.get("tool_call_id"), ("", {}))
            if name == "terminal":
                out["terminal_results"] += 1
                data = _json(projector.content_text(message.get("content"))) or {}
                if data.get("output") == START_OUTPUT and isinstance(data.get("session_id"), str):
                    either = True
                    out["background_starts"] += 1
                    command = proofs.printed_target(projector, str(args.get("command") or ""))
                    started.setdefault(command, set()).add(data["session_id"])
            elif name in PROCESS_TOOLS:
                either = True
                out["process_calls"] += 1
                sid = str(args.get("session_id") or "")
                data = _json(projector.content_text(message.get("content"))) or {}
                ended = data.get("status") == "killed" or (
                    data.get("status") in ("exited", "already_exited") and type(data.get("exit_code")) is int)
                if sid and ended:  # a short form of the id stands for every id it starts
                    prefix = sid if sid.startswith("proc_") else f"proc_{sid}"
                    exits.update(s for ids in started.values() for s in ids if s.startswith(prefix))
                if sid and any(f"→ {name}: `" in line and sid in line for line in body.splitlines()):
                    out["process_calls_shown_with_their_session_id"] += 1
        out["sessions_with_either"] += either
        for command, ids in started.items():
            outcome = view["commands"].get(command, "")
            out["commands_started_in_the_background"] += 1
            out["of_them_listed_as_started_in_the_background"] += "started in the background" in outcome
            out["of_them_listed_as_succeeded_with_no_exit_reported"] += (
                "succeeded (exit 0)" in outcome and not ids & exits)
    return out


def run(args) -> int:
    sys.path.insert(0, str(Path(args.repo) / "vcc"))
    import projector

    report: dict = {"cases": {}}
    wrong = total = 0
    for name, compactions in cases().items():
        made = wrong_statements(name, read(projector, chain(projector, compactions)))
        report["cases"][name] = {"statements_checked": len(made), "wrong": [s for s, bad in made.items() if bad]}
        wrong += sum(made.values())
        total += len(made)
    report["wrong_statements"] = wrong
    report["statements_checked"] = total
    tight = report["outcome_under_a_tight_budget"] = tight_counts(projector)
    if args.corpus:
        report["corpus"] = corpus_counts(projector, json.loads(Path(args.corpus).read_text(encoding="utf-8")))
    print(json.dumps(report, indent=1))
    full = (tight["commands_listed_with_their_real_outcome"] == tight["background_commands"]
            and tight["failures_in_blocked"] == tight["failed_commands"]
            and tight["summary_chars"] <= TIGHT)
    return 0 if not wrong and full else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=str(BENCH.parent), help="plugin checkout to measure")
    ap.add_argument("--corpus", default="", help="frozen sessions written by bench/bench.py --write-golden (private)")
    args = ap.parse_args()
    args.repo = str(Path(args.repo).expanduser().resolve())
    if args.corpus:
        args.corpus = str(Path(args.corpus).expanduser().resolve())
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
