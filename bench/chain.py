"""What a second and later compaction says, measured with no model and no private data.

From the second compaction on, the summary step gets the previous summary and the turns after it,
and the projector merges the two (``projector._merge_previous``). This script counts where that
merged summary states something that is not so. Everything is generated here, and only counts are
printed.

Part 1, the projector alone (needs nothing but this repo). A session is projected once, and again
in three chained passes cut the way Hermes cuts: the first three messages are protected at the
first compaction and join the window at the second. It counts:

* sessions whose Goal differs from the single projection, and whose log is out of order;
* Commands Run entries that differ from the single projection, with the default merge (no
  inherited outcome is dropped) and with ``Limits.cap_inherited_outcomes`` (four groups in all);
* the outcome text of one flaky command after eight passes;
* what Relevant Files says after 55 files were written and a later pass touched none;
* what the "lines omitted" note says after three passes under a tight budget, against the lines
  that are really gone.

With ``--before <older checkout>``, part 1 also runs each version's own chain of compactions on
generated sessions (``chains_against_before``: the sessions of the tests, the fuzzed ones of
``bench/bench.py``, the cases of ``bench/background.py``, 12 random background sessions, a session
whose failed command quotes ``user: postgres``, and 12 random mixed sessions with long user turns,
web, patch and file failures, a typed focus or none, a memory block or none and three session ids;
each cut into 2, 3 and 5 parts, at every budget from 4,000 to 24,000 chars in steps of 500). Each is
cut two ways: in even parts, and as Hermes cuts (the first three messages are protected at the first
compaction and join the window at the second, where the newer version is told which leading turns
are older than the previous summary, ``older_turns``). The chains are compared summary by summary,
at the same budget. Every user line and failed result is followed by its message
id: in each later summary it is whole (as the version's own projection of all the turns so far
prints it), shortened, or gone. A summary is worse when it drops a line the older checkout's summary
printed, or shortens one that summary printed whole (a failed result this checkout no longer reads
as a failure is dropped only when its message id is nowhere in the summary), or when it leaves out
a Blocked entry the older summary printed whole that is still unresolved, while its Blocked counts it
and another list section still prints an entry, or with no count. A version's chain carries what its
earlier summaries kept, so this measures more than the merge: a summary that keeps more hands the
next one more to fit. So each worse summary is projected again by the newer version on the previous
summary the older version's chain wrote, and counted as worse on the same input or only through the
chain. ``same_input_against_before`` gives both versions the same input: the previous summary written
by one version's chain of the earlier parts (at 6,000, 12,000 and 24,000 chars and with no budget),
and the last part at every budget from 4,000 to 24,000 chars in steps of 1,000, the sessions cut in
2 and 3 parts both ways; with the older version as the writer this is the first compaction after an
upgrade. ``single_against_before`` does the same for one projection of three generated
sessions at every budget from 2,000 to 16,000 chars in steps of 50, with no session id (the log
header of this release is longer there), a 6-char one and a 24-char one.

Part 2, through the real ``compress()`` of this checkout, four compactions in a row, on a throwaway
``HERMES_HOME`` with the summary model call replaced by a function that raises. Every message
carries its own sequence number, so the order of the log is read from the text and not from row
ids, which Hermes re-issues. Four runs:

* ``several_user_turns``: user turns between tool rounds, a tail that starts with tool rows;
* ``several_user_turns_ids_reissued``: the same, and every row left after a compaction gets a new,
  higher row id, as Hermes's session database does;
* ``one_request``: one user request, then tool rounds only;
* ``resumed``: as the second run, but each compaction is done by a new engine and Hermes's
  in-memory tail marker is gone, as after a restart.

For the summaries of compactions 2, 3 and 4 it counts lines that come after a newer line, lines of
rows newer than the previous summary that were put before a line of that summary, and summaries
whose Goal is not the session's first request. Hermes restates the request it is working on at
every compaction, and that copy is projected each time; these repeats are counted on their own and
left out of the order count (``docs/BACKLOG.md`` item 19).

Part 3, optional, on real compaction windows (``--events`` with ``--before``). Each frozen window of
``bench/certainty.py`` goes through the real ``compress()`` of this checkout, and what the engine
hands the projector is captured. Where that includes an earlier vcc summary, the same input is
projected again by the projector of the ``--before`` checkout (a worktree of an older tag, say), and
the two results are compared: the omitted-lines count, the command entries, the Relevant Files note,
the log lines kept. A new engine compacts each window once, so no window has turns from before its
summary; this part measures the merge, not the order. Only counts are printed; no transcript text
leaves this machine.

    ~/.hermes/tools/python-*/bin/python3 -I bench/chain.py
    python3 bench/chain.py --projector-only
    python3 bench/chain.py --projector-only --before <older checkout>
    ~/.hermes/tools/python-*/bin/python3 -I bench/chain.py --events <events.json> --before <older checkout>

Exit code 1 when a check fails: a line of a newer row before a line of the previous summary in any
run, or, in the three runs with one engine, a line out of order or a Goal that is not the first
request, or, in part 3, a summary over its budget, or, with ``--before``, a later summary of the
generated chains that is worse than the older checkout's (on the same input or only through the
chain) or over its budget, a summary of the same-input part that is worse or over its budget, or a
single projection that drops or shortens a line the older checkout's printed.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import re
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
BIG = 10**7  # a budget that never binds
ENGINE_RUNS = ("several_user_turns", "several_user_turns_ids_reissued", "one_request", "resumed")
FIRST_REQUEST = "Audit the repo and clean up the logging module."
_SEQ = re.compile(r"seq(\d+)")
_USER_LINE = re.compile(r"\[(?:#|t)\d+\] user: ")
_OMITTED = re.compile(r"… (\d+) (?:older log line\(s\)|more line\(s\)) omitted")
_USER_REF = re.compile(r"(\[(?:#|t)\d+\]) user: ")
_FAILED_REF = re.compile(r"(\[(?:#|t)\d+\]) ← \S+ ERROR")
CHAIN_BUDGETS = range(4_000, 24_001, 500)  # from below the engine's default minimum (6,000) up
CHAIN_PARTS = (2, 3, 5)
# How a session is cut into compactions: in even parts, and as Hermes cuts it (the first three messages
# are protected at the first compaction and join the window at the second, with ``older_turns``).
CHAIN_CUTS = ("even", "hermes")
GENERATED_BACKGROUND_SESSIONS = 12
GENERATED_MIXED_SESSIONS = 12
# The same input for both versions: a previous summary written by one of them, then the last part.
SAME_INPUT_WRITTEN_AT = (6_000, 12_000, 24_000, 10**7)
SAME_INPUT_BUDGETS = range(4_000, 24_001, 1_000)
SAME_INPUT_PARTS = (2, 3)
_LIST_HEADINGS = ("## Blocked", "## Errors & Fixes", "## Error Names Seen", "## Relevant Files", "## Commands Run")
_BLOCKED_REF = re.compile(r"(\[(?:#|t)\d+\]) (\S+) ")
# Every form of the count line of a list section (projector._left_out_note), and the one form up to 0.4.5.
_LEFT_OUT = re.compile(r"… (?:Older entries left out(?: to fit the size limit)?: \d+\."
                       r"|Up to \d+ older entries left out(?:\.|; a command below may have run before too\.))")
_WORDS = ("lint test build export docs check bench deploy fixtures schema report config cache index "
          "parser loader writer column order nightly region month verify module handler").split()


def _load_bench():
    """``bench/bench.py`` as a module: its throwaway ``HERMES_HOME`` is reused."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_bench_setup", BENCH / "bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def log_lines(projector, body: str) -> list[str]:
    log = projector.split_sections(body)[1].get(projector.LOG_HEADING, "")
    return [line.strip() for line in log.splitlines() if line.lstrip().startswith("[")]


def omitted_stated(projector, body: str) -> int:
    """The number of omitted log lines a summary states, both note forms added."""
    log = projector.split_sections(body)[1].get(projector.LOG_HEADING, "")
    return sum(int(m.group(1)) for m in map(_OMITTED.match, log.splitlines()) if m)


# --------------------------------------------------------------------------------------
# Part 1: the projector alone
# --------------------------------------------------------------------------------------


def _align(msgs: list[dict], i: int) -> int:
    while i < len(msgs) and msgs[i].get("role") == "tool":
        i += 1
    return i


def _takes(func, name: str) -> bool:
    return name in inspect.signature(func).parameters


def chained(projector, msgs: list[dict], limits=None) -> str:
    """Three passes cut as Hermes cuts: the first three messages join the window at the second."""
    extra = {"limits": limits} if limits is not None else {}
    h = _align(msgs, 3)
    head, rest = msgs[:h], msgs[h:]
    a, b = _align(rest, len(rest) // 3), _align(rest, 2 * len(rest) // 3)
    summary = projector.project(rest[:a], budget_chars=BIG, session_id="s", **extra)
    older = {"older_turns": len(head)} if _takes(projector.project, "older_turns") else {}
    summary = projector.project(head + rest[a:b], budget_chars=BIG, session_id="s", previous=summary, **older, **extra)
    return projector.project(rest[b:], budget_chars=BIG, session_id="s", previous=summary, **extra)


def chained_against_single(projector, t) -> dict:
    sessions = [t.fix_the_build()] + [t.long_session(120, 1500, seed) for seed in range(4)]
    out = {"sessions": len(sessions), "goal_differs": 0, "log_out_of_order": 0, "command_entries": 0,
           "command_entries_not_identical": 0, "command_entry_chars_single": 0, "command_entry_chars_chained": 0}
    capped = None
    if "cap_inherited_outcomes" in getattr(projector.Limits, "__dataclass_fields__", {}):
        capped = projector.Limits(cap_inherited_outcomes=True)
        out["command_entries_not_identical_with_cap_inherited_outcomes"] = 0
    for msgs in sessions:
        one = projector.split_sections(projector.project(msgs, budget_chars=BIG, session_id="s"))[1]
        two = projector.split_sections(chained(projector, msgs))[1]
        out["goal_differs"] += one.get(projector.GOAL_HEADING) != two.get(projector.GOAL_HEADING)
        ids = [int(re.match(r"\[#(\d+)\]", line).group(1))
               for line in two[projector.LOG_HEADING].splitlines() if line.startswith("[#")]
        out["log_out_of_order"] += any(y < x for x, y in zip(ids, ids[1:]))
        entries = projector._bullets(one.get(projector.COMMANDS_HEADING, ""))
        merged = projector._bullets(two.get(projector.COMMANDS_HEADING, ""))
        out["command_entries"] += len(entries)
        out["command_entries_not_identical"] += len([e for e in entries if e not in merged])
        out["command_entry_chars_single"] += sum(map(len, entries))
        out["command_entry_chars_chained"] += sum(map(len, merged))
        if capped is not None:
            three = projector.split_sections(chained(projector, msgs, capped))[1]
            merged = projector._bullets(three.get(projector.COMMANDS_HEADING, ""))
            out["command_entries_not_identical_with_cap_inherited_outcomes"] += len(
                [e for e in entries if e not in merged])
    return out


def flaky_command(projector, t) -> dict:
    """One command that fails, passes and fails again in every pass, eight passes."""
    def one_pass(i: int) -> list[dict]:
        rows: list[dict] = []
        for j, code in enumerate((1, 0, 1)):
            rows += t.terminal_turn(f"f{i}-{j}", "make test", "out", code)
        return rows

    passes = [one_pass(i) for i in range(8)]

    def entry(body: str) -> str:
        return projector._bullets(projector.split_sections(body)[1][projector.COMMANDS_HEADING])[0]

    def shape(text: str) -> dict:
        return {"groups": text.count(", then ") + 1, "chars": len(text), "marked_as_cut": "… then " in text}

    def in_passes(**extra) -> dict:
        summary = None
        for rows in passes:
            summary = projector.project(rows, budget_chars=BIG, previous=summary, **extra)
        return shape(entry(summary))

    single = projector.project([row for rows in passes for row in rows], budget_chars=BIG)
    out = {"runs": 24, "chained": in_passes(), "single": shape(entry(single))}
    if "cap_inherited_outcomes" in getattr(projector.Limits, "__dataclass_fields__", {}):
        out["chained_with_cap_inherited_outcomes"] = in_passes(limits=projector.Limits(cap_inherited_outcomes=True))
    return out


def repeated_command(projector, t) -> dict:
    """One command that succeeds twice in each of three passes: six runs, one group."""
    summary = None
    rows_all: list[dict] = []
    for i in range(3):
        rows = t.terminal_turn(f"r{i}-0", "make lint", "ok") + t.terminal_turn(f"r{i}-1", "make lint", "ok")
        rows_all += rows
        summary = projector.project(rows, budget_chars=BIG, previous=summary)
    single = projector.project(rows_all, budget_chars=BIG)

    def entry(body: str) -> str:
        return projector._bullets(projector.split_sections(body)[1][projector.COMMANDS_HEADING])[0]

    return {"chained_equals_single": entry(summary) == entry(single), "chained_chars": len(entry(summary)),
            "single_chars": len(entry(single))}


def files_after_a_pass_with_no_file(projector, t) -> dict:
    """55 files written, then a pass that touches no file."""
    rows: list[dict] = []
    for i in range(55):
        rows += [t.assistant("", [t.call(f"w{i}", "write_file", path=f"/repo/src/file_{i}.py", content="x")]),
                 t.result(f"w{i}", {"success": True}, "write_file")]
    first = projector.project(rows, budget_chars=BIG)
    second = projector.project(t.terminal_turn("z", "make", "ok"), budget_chars=BIG, previous=first)
    section = projector.split_sections(second)[1][projector.FILES_HEADING]
    note = section.splitlines()[0]
    stated = re.search(r"(\d+) older entries omitted", note)
    return {"files_touched": 55, "listed": len(projector._bullets(section)),
            "says_every_file": note.startswith("Every file"),
            "stated_omitted": int(stated.group(1)) if stated else 0}


def omitted_note_over_three_passes(projector, t, budget: int = 12_000) -> dict:
    msgs = t.long_session(180, 600, seed=3)
    a, b = _align(msgs, len(msgs) // 3), _align(msgs, 2 * len(msgs) // 3)
    summary, stated = None, []
    for part in (msgs[:a], msgs[a:b], msgs[b:]):
        summary = projector.project(part, budget_chars=budget, previous=summary)
        stated.append(omitted_stated(projector, summary))
    total = len(log_lines(projector, projector.project(msgs, budget_chars=BIG)))
    kept = len(log_lines(projector, summary))
    return {"log_lines": total, "kept_at_the_end": kept, "really_omitted": total - kept,
            "stated_after_each_pass": stated, "understated_by": total - kept - stated[-1]}


def _parts(msgs: list[dict], k: int) -> list[list[dict]]:
    cuts = [0] + [_align(msgs, len(msgs) * j // k) for j in range(1, k)] + [len(msgs)]
    return [msgs[a:b] for a, b in zip(cuts, cuts[1:]) if b > a]


def _ref_lines(projector, body: str) -> dict:
    """(message id, kind) -> line, for the user lines and failed results of a summary's log."""
    out = {}
    for line in log_lines(projector, body):
        user = _USER_REF.match(line)
        failed = None if user else _FAILED_REF.match(line)
        if user or failed:
            out[((user or failed).group(1), "user" if user else "failed")] = line
    return out


def generated_background_session(t, seed: int) -> list[dict]:
    """A random session of foreground runs, background starts and process calls, reads and patches.

    A background run has a fixed exit code from its start. A poll, wait or log may report it (then the
    run has exited), report output only, or (a wait) time out; a kill reports the kill and leaves the
    run as it was, and a later report gives the run's own exit code. After the exit every report
    gives that code, and a kill answers that the run had already exited."""
    import random

    rng = random.Random(9000 + seed)
    msgs = [t.user("Move the reports service to the new config loader and keep the nightly export working.")]
    procs: dict[str, dict] = {}
    n = 0

    def cid() -> str:
        nonlocal n
        n += 1
        return f"g{seed}_{n}"

    for _ in range(rng.randint(40, 110)):
        r = rng.random()
        if r < 0.12:
            msgs.append(t.user("please " + " ".join(rng.choice(_WORDS) for _ in range(rng.randint(3, 60)))))
        elif r < 0.35:
            code = rng.choice([0, 0, 1, 2])
            msgs += t.terminal_turn(cid(), f"make -C ~/work/reports {rng.choice(_WORDS)}",
                                    ("error: " if code else "") + "x" * rng.randint(20, 1500), code)
        elif r < 0.5:
            c, sid = cid(), f"proc_{rng.getrandbits(48):012x}"
            cmd = f"make -C ~/work/reports {rng.choice(_WORDS)} &"
            procs[sid] = {"cmd": cmd, "code": rng.choice([0, 0, 1, 2]), "running": True}
            msgs += [t.assistant("", [t.call(c, "terminal", command=cmd, background=True)]),
                     t.result(c, t.background_started(sid, pid=rng.randint(1000, 9999)), "terminal")]
        elif r < 0.75:
            if not procs:
                continue
            sid = rng.choice(sorted(procs))
            proc = procs[sid]
            action = rng.choice(["poll", "wait", "wait", "log", "kill"])
            c = cid()
            out = "partial " + "y" * rng.randint(10, 400)
            if proc["running"]:
                if action == "poll" and rng.random() < 0.5:
                    payload = t.process_polled(sid, proc["cmd"], out)
                elif action == "log" and rng.random() < 0.5:
                    payload = t.process_logged(sid, proc["cmd"], out, has_exited=False)
                elif action == "kill":
                    payload = t.process_killed(sid, out)
                elif action == "wait" and rng.random() < 0.2:
                    payload = t.process_timed_out(proc["cmd"], out)
                else:
                    text = ("error: " if proc["code"] else "") + "z" * rng.randint(10, 800)
                    payload = (t.process_polled(sid, proc["cmd"], text, proc["code"]) if action == "poll"
                               else t.process_logged(sid, proc["cmd"], text) if action == "log"
                               else t.process_exited(proc["cmd"], proc["code"], text))
                    proc["running"] = False
            else:
                payload = (t.process_polled(sid, proc["cmd"], out, proc["code"]) if action == "poll"
                           else t.process_logged(sid, proc["cmd"], out) if action == "log"
                           else t.process_exited(proc["cmd"], proc["code"], out, status="already_exited")
                           if action == "kill" else t.process_exited(proc["cmd"], proc["code"], out))
            msgs += [t.assistant("", [t.call(c, "process_manage", action=action, session_id=sid)]),
                     t.result(c, payload, "process_manage")]
        elif r < 0.88:
            c, path = cid(), f"/home/u/work/reports/src/{rng.choice(_WORDS)}.py"
            msgs += [t.assistant("", [t.call(c, "read_file", path=path)]),
                     t.result(c, {"content": "1|x\n" * rng.randint(5, 200), "total_lines": 10}, "read_file")]
        else:
            c, path = cid(), f"/home/u/work/reports/src/{rng.choice(_WORDS)}.py"
            payload = ({"success": True, "diff": "-a\n+b", "files_modified": [path]} if rng.random() < 0.8 else
                       {"success": False, "error": "Could not find a match for old_string in the file"})
            msgs += [t.assistant("", [t.call(c, "patch", path=path, old_string="a", new_string="b")]),
                     t.result(c, payload, "patch")]
    return msgs


_QUOTED_USER = "psql: error: connection failed\nhost: db\nuser: {name}\nFATAL: password authentication failed"


def _words(rng, low: int, high: int) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(rng.randint(low, high)))


def generated_mixed_session(t, seed: int) -> tuple[list[dict], dict]:
    """A random session and the options it is projected with (a typed focus or none, a memory block or
    none, a session id of 0, 1 or 24 chars). User turns of 1 to 900 words go between terminal,
    ``read_file``, ``patch`` and ``web_search`` calls, some of which fail; a quarter of the failing
    commands print ``user: <name>``, as a database client that echoes its settings does."""
    import random

    rng = random.Random(7000 + seed)
    msgs = [t.user("Get the reports service onto the new config loader. " + _words(rng, 1, 120))]
    n = 0
    for _ in range(rng.randint(5, 140)):
        n += 1
        c, r = f"m{seed}_{n}", rng.random()
        if r < 0.2:
            msgs.append(t.user(_words(rng, 1, 900)))
        elif r < 0.5:
            code = rng.choice([0, 0, 1, 2])
            out = ("error: " if code else "") + _words(rng, 2, 250)
            if code and rng.random() < 0.25:
                out = _QUOTED_USER.format(name=rng.choice(("postgres", "reports", "admin"))) + "\n" + out
            msgs += t.terminal_turn(c, f"make -C ~/work/reports {rng.choice(_WORDS)}", out, code)
        elif r < 0.65:
            path = f"/home/u/work/reports/src/{rng.choice(_WORDS)}.py"
            payload = ({"content": "1|x\n" * rng.randint(5, 200), "total_lines": 10} if rng.random() < 0.8
                       else {"success": False, "error": f"File not found: {path}"})
            msgs += [t.assistant("", [t.call(c, "read_file", path=path)]), t.result(c, payload, "read_file")]
        elif r < 0.82:
            path = f"/home/u/work/reports/src/{rng.choice(_WORDS)}.py"
            payload = ({"success": True, "diff": "-a\n+b", "files_modified": [path]} if rng.random() < 0.7 else
                       {"success": False, "error": "Could not find a match for old_string in the file. "
                        + _words(rng, 0, 60)})
            msgs += [t.assistant("", [t.call(c, "patch", path=path, old_string="a", new_string="b")]),
                     t.result(c, payload, "patch")]
        else:
            query = _words(rng, 2, 8)
            payload = (t.untrusted("web_search", {"success": True, "data": {"web": [
                {"title": _words(rng, 2, 6), "url": f"https://example.org/{rng.choice(_WORDS)}",
                 "description": _words(rng, 5, 40)} for _ in range(rng.randint(1, 5))]}})
                if rng.random() < 0.7 else {"success": False, "error": "Search failed: " + _words(rng, 2, 40)})
            msgs += [t.assistant("", [t.call(c, "web_search", query=query)]), t.result(c, payload, "web_search")]
    options = {"focus": rng.choice([None, None, "config loader", "error"]),
               "memory_context": rng.choice(["", "Deploys go through the staging cluster. " * rng.randint(1, 40)]),
               "session_id": rng.choice(["", "s", "20261205_101010_a1b2c3d4"])}
    return msgs, options


def quoted_user_session(t) -> list[dict]:
    """A failed command whose output quotes ``user: postgres``, then twelve long user turns, each followed
    by a long failing command. Up to 0.4.5 an inherited line that contained `` user: `` was kept like a
    user line; this is the case that showed a release dropping such a failed result."""
    msgs = [t.user("Check why the reports job cannot reach the database."),
            *t.terminal_turn("q0", "psql -h db -c 'select 1'", _QUOTED_USER.format(name="postgres"), 1)]
    for i in range(12):
        msgs += [t.user(f"Step {i}: " + "look at the loader settings and the nightly export again " * 9),
                 *t.terminal_turn(f"q{i + 1}", f"make -C ~/work/reports step{i}", "error: " + "x" * 500, 1)]
    return msgs


def chain_sessions(t) -> list[tuple]:
    """The generated sessions of the chain comparison: those of the tests, the fuzzed ones of
    ``bench/bench.py``, the background-process cases of ``bench/background.py`` (each case's
    compactions joined into one session), 12 random background sessions, the session of
    ``quoted_user_session`` and 12 random sessions of ``generated_mixed_session``. An entry is
    ``(name, messages)``, or ``(name, messages, options)`` with the options both versions project with."""
    import importlib.util

    sessions = [("fix", t.fix_the_build()), ("home", t.home_project_session()), ("lookalike", t.lookalike_commands()),
                ("inherited_cut", t.inherited_cut_session()), ("quoted_user", quoted_user_session(t))]
    sessions += [(f"long-{seed}", t.long_session(120, 1500, seed)) for seed in range(4)]
    sessions += [(name, msgs) for name, msgs in _load_bench()._synthetic_sessions() if "fuzz" in name]
    spec = importlib.util.spec_from_file_location("vcc_background_cases", BENCH / "background.py")
    background = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(background)
    sessions.append(("background-tight", background.tight_session()[0]))
    sessions += [(f"background-{name}", [row for part in parts for row in part]) for name, parts in background.cases().items()]
    sessions += [(f"background-generated-{seed}", generated_background_session(t, seed))
                 for seed in range(GENERATED_BACKGROUND_SESSIONS)]
    sessions += [(f"mixed-generated-{seed}", *generated_mixed_session(t, seed)) for seed in range(GENERATED_MIXED_SESSIONS)]
    return sessions


def _cut(msgs: list[dict], k: int, how: str) -> list[tuple[list[dict], int]]:
    """The compactions of a chain, each as (its turns, how many leading turns are older than the previous
    summary). ``even``: ``k`` parts of about the same size. ``hermes``: as Hermes cuts, the first three
    messages are protected at the first compaction and join the window at the second, in front of the
    turns after the first summary; the rest of the session is split into ``k`` parts."""
    h = _align(msgs, 3)
    pieces = _parts(msgs[h:], k)
    if how == "even" or not 0 < h < len(msgs) or len(pieces) < 2:
        return [(piece, 0) for piece in _parts(msgs, k)]
    return [(pieces[0], 0), (msgs[:h] + pieces[1], h), *((piece, 0) for piece in pieces[2:])]


def _chain_project(mod, turns: list[dict], older: int, budget: int, previous, options: dict) -> str:
    """One compaction of a chain by ``mod``: ``older_turns`` only for a version whose ``project()`` takes it."""
    extra = {"older_turns": older} if older and _takes(mod.project, "older_turns") else {}
    return mod.project(copy.deepcopy(turns), budget_chars=budget, previous=previous, **extra, **options)


def _blocked(projector, body: str) -> dict:
    """(message id, tool) -> entry, for the Blocked entries of a summary."""
    out = {}
    for entry in projector._bullets(projector.split_sections(body)[1].get(projector.BLOCKED_HEADING, "")):
        match = _BLOCKED_REF.match(entry)
        if match:
            out[match.groups()] = entry
    return out


def _counts_and_others(projector, body: str) -> tuple[bool, bool]:
    """Whether Blocked has a count line, and whether another list section prints an entry."""
    sections = projector.split_sections(body)[1]
    counted = any(_LEFT_OUT.fullmatch(line.strip()) for line in sections.get(projector.BLOCKED_HEADING, "").splitlines())
    others = any(projector._bullets(sections.get(h, "")) for h in _LIST_HEADINGS if h != projector.BLOCKED_HEADING)
    return counted, others


_FATES = [f"{where}_{kind}_{fate}" for where in ("current", "inherited") for kind in ("user", "failed")
          for fate in ("dropped", "shortened", "kept_more")]
_BLOCKED_FATES = ("blocked_counted_while_another_list_prints", "blocked_gone_without_a_count",
                  "blocked_counted_with_no_other_list_entry")


def _tally() -> dict:
    return {"later_summaries": 0, "summaries_worse": 0, "summaries_over_budget": 0, **dict.fromkeys(_FATES, 0),
            "failed_no_longer_read_as_failed": 0, **dict.fromkeys(_BLOCKED_FATES, 0)}


def compare_summary(new, old, was: str, now: str, seen: list[dict], current: set, budget: int, out: dict,
                    options: dict | None = None) -> bool:
    """One later summary of each version at the same budget, added to ``out``; True when the newer one is worse.

    ``seen`` is every turn compacted so far, in order, and ``current`` the refs of the turns of this
    compaction. A user line or failed result (as the older version reads it) that the older summary
    printed is dropped when the newer summary prints no line of that message, and shortened when the
    older one printed it whole and the newer one prints it cut. A failed result the newer version no
    longer reads as a failure is dropped only when its message id is nowhere in the newer summary, so its
    outcome is not stated in any form. A Blocked entry the older summary printed whole, which the newer
    version still holds as unresolved, is lost when the newer summary leaves it out: worse when Blocked
    counts it while another list section still prints an entry, or when nothing counts it."""
    options = options or {}
    out["later_summaries"] += 1
    out["summaries_over_budget"] += len(now) > budget
    full_old = old.project(copy.deepcopy(seen), budget_chars=BIG, **options)
    full_new = new.project(copy.deepcopy(seen), budget_chars=BIG, **options)
    whole_old, whole_new = _ref_lines(old, full_old), _ref_lines(new, full_new)
    printed_old, printed_new = _ref_lines(old, was), _ref_lines(new, now)
    worse = False
    for key, line in whole_old.items():
        a, b = printed_old.get(key), printed_new.get(key)
        state_old = "gone" if a is None else "whole" if a == line else "short"
        tag = f"{'current' if key[0] in current else 'inherited'}_{key[1]}"
        if key[1] == "failed" and key not in whole_new:  # no longer read as a failure
            out["failed_no_longer_read_as_failed"] += 1
            if state_old != "gone" and key[0] not in now:
                out[f"{tag}_dropped"] += 1
                worse = True
            continue
        state_new = "gone" if b is None else "whole" if b == whole_new[key] else "short"
        if state_old != "gone" and state_new == "gone":
            out[f"{tag}_dropped"] += 1
            worse = True
        elif state_old == "whole" and state_new == "short":
            out[f"{tag}_shortened"] += 1
            worse = True
        elif (state_old, state_new) in (("gone", "short"), ("gone", "whole"), ("short", "whole")):
            out[f"{tag}_kept_more"] += 1
    entries_old, all_old = _blocked(old, was), _blocked(old, full_old)
    entries_new, unresolved = _blocked(new, now), _blocked(new, full_new)
    counted, others = _counts_and_others(new, now)
    for key, entry in entries_old.items():
        if all_old.get(key) != entry or key not in unresolved or key in entries_new:
            continue  # not whole before, resolved now, or still printed
        if counted and others:
            out["blocked_counted_while_another_list_prints"] += 1
            worse = True
        elif counted:
            out["blocked_counted_with_no_other_list_entry"] += 1
        else:
            out["blocked_gone_without_a_count"] += 1
            worse = True
    out["summaries_worse"] += worse
    return worse


def _compare_one(new, old, was: str, now: str, seen: list[dict], current: set, budget: int, out: dict,
                 options: dict) -> tuple[bool, bool]:
    """``compare_summary`` for one summary, added to ``out``: whether the newer one is worse, and whether
    it also prints a line the older one left out, or whole where the older one cut it."""
    mine = _tally()
    worse = compare_summary(new, old, was, now, seen, current, budget, mine, options)
    for key, value in mine.items():
        out[key] = out.get(key, 0) + value
    return worse, any(value for key, value in mine.items() if key.endswith("_kept_more"))


def _session(item: tuple) -> tuple[str, list[dict], dict]:
    name, msgs, *rest = item
    return name, msgs, {"session_id": "s", **(rest[0] if rest else {})}


def chains_against_before(new, old, t, budgets=CHAIN_BUDGETS, parts=CHAIN_PARTS, cuts=CHAIN_CUTS,
                          sessions=None) -> dict:
    """Each version's own chain, compared summary by summary at the same budget (``compare_summary``).

    Every session of ``chain_sessions`` (or ``sessions``) is cut into each number of ``parts`` in each
    way of ``cuts`` (``_cut``). With ``hermes`` the newer version is told at the second compaction which
    leading turns are older than the previous summary, as the engine tells it; a version whose
    ``project()`` has no ``older_turns`` takes all of them as newer, as 0.4.5 did.

    Each version's chain carries what its own earlier summaries kept, so a later summary of the two can
    differ only because its previous summary did. A worse summary is projected again by the newer
    version on the previous summary the older version's chain wrote: ``worse_on_the_same_input`` counts
    those still worse there, ``worse_only_through_the_chain`` the others. ``worse_but_keeping_more``
    counts the worse summaries that also print a line the older one left out (or cut). Counts only."""
    out = {"chains": 0, **_tally(), "worse_on_the_same_input": 0, "worse_only_through_the_chain": 0,
           "worse_but_keeping_more": 0}
    worse_in: dict[str, int] = {}
    for item in (chain_sessions(t) if sessions is None else sessions):
        name, msgs, options = _session(item)
        for how in cuts:
            for k in parts:
                pieces = _cut(msgs, k, how)
                for budget in budgets:
                    out["chains"] += 1
                    was = now = None
                    seen: list[dict] = []
                    for i, (piece, older) in enumerate(pieces):
                        seen = (piece[:older] + seen + piece[older:]) if older else seen + piece
                        previous = was
                        was = _chain_project(old, piece, older, budget, was, options)
                        now = _chain_project(new, piece, older, budget, now, options)
                        if i == 0:
                            continue
                        current = {f"[#{m['_row_id']}]" for m in piece if "_row_id" in m}
                        worse, more = _compare_one(new, old, was, now, seen, current, budget, out, options)
                        if worse:
                            where = f"{name}, {k} parts, {how}"
                            worse_in[where] = worse_in.get(where, 0) + 1
                            out["worse_but_keeping_more"] += more
                            again = _chain_project(new, piece, older, budget, previous, options)
                            still = compare_summary(new, old, was, again, seen, current, budget, _tally(), options)
                            out["worse_on_the_same_input" if still else "worse_only_through_the_chain"] += 1
    out["worse_in"] = worse_in
    return out


def same_input_against_before(new, old, t, written_at=SAME_INPUT_WRITTEN_AT, budgets=SAME_INPUT_BUDGETS,
                              parts=SAME_INPUT_PARTS, cuts=CHAIN_CUTS, sessions=None) -> dict:
    """Both versions given the same input: the previous summary, written by one version's chain of the
    earlier parts at each budget of ``written_at``, and the last part, projected by each at every budget of
    ``budgets`` and compared as in ``compare_summary``. With the older version as the writer this is the
    first compaction after an upgrade; with the newer one it isolates the merge and the fit from what each
    version's own earlier summaries carried. ``worse_but_keeping_more`` counts the worse summaries that
    also print a line the older one left out (or cut). Counts only."""
    out: dict = {}
    for writer_name, writer in (("written_by_the_older_checkout", old), ("written_by_this_checkout", new)):
        row = {"projections": 0, **_tally(), "worse_but_keeping_more": 0}
        worse_in: dict[str, int] = {}
        for item in (chain_sessions(t) if sessions is None else sessions):
            name, msgs, options = _session(item)
            for how in cuts:
                for k in parts:
                    pieces = _cut(msgs, k, how)
                    if len(pieces) < 2:
                        continue
                    *earlier, (last, older) = pieces
                    for written in written_at:
                        previous, seen = None, []
                        for piece, n in earlier:
                            seen = (piece[:n] + seen + piece[n:]) if n else seen + piece
                            previous = _chain_project(writer, piece, n, written, previous, options)
                        seen = (last[:older] + seen + last[older:]) if older else seen + last
                        current = {f"[#{m['_row_id']}]" for m in last if "_row_id" in m}
                        for budget in budgets:
                            row["projections"] += 1
                            was = _chain_project(old, last, older, budget, previous, options)
                            now = _chain_project(new, last, older, budget, previous, options)
                            worse, more = _compare_one(new, old, was, now, seen, current, budget, row, options)
                            if worse:
                                where = f"{name}, {k} parts, {how}"
                                worse_in[where] = worse_in.get(where, 0) + 1
                                row["worse_but_keeping_more"] += more
        row.pop("later_summaries")
        row["worse_in"] = worse_in
        out[writer_name] = row
    return out


HEADER_BUDGETS = range(2_000, 16_001, 50)
HEADER_SESSION_IDS = ("", "abc123", "20261205_101010_a1b2c3d4")  # none, 6 chars, 24 chars


def single_against_before(new, old, t, budgets=HEADER_BUDGETS, session_ids=HEADER_SESSION_IDS) -> dict:
    """One projection per budget of three generated sessions, both versions, with no session id, a
    6-char one and a 24-char one. Without an id the log header of this release is 32 chars longer than 0.4.5's
    (it names ``session_id='<this session id>'``). Every user line and failed result (as the older
    version reads it) is followed by its message id, as in ``chains_against_before``. Counts only."""
    sessions = {"engine_tests_40_rounds": [{"role": "system", "content": "You are Hermes."}, *t.fix_the_build(),
                                           *t.long_session(40, 1500), t.user("what's next?")],
                "long_session_120": t.long_session(120, seed=0), "home_project_session": t.home_project_session()}
    out: dict = {"projections": 0}
    for sid in session_ids:
        row = {"user_dropped": 0, "user_shortened": 0, "failed_dropped": 0, "failed_shortened": 0, "kept_more": 0}
        for msgs in sessions.values():
            whole_old = _ref_lines(old, old.project(copy.deepcopy(msgs), budget_chars=BIG, session_id=sid))
            whole_new = _ref_lines(new, new.project(copy.deepcopy(msgs), budget_chars=BIG, session_id=sid))
            for budget in budgets:
                out["projections"] += 1
                was = _ref_lines(old, old.project(copy.deepcopy(msgs), budget_chars=budget, session_id=sid))
                now = _ref_lines(new, new.project(copy.deepcopy(msgs), budget_chars=budget, session_id=sid))
                for key, line in whole_old.items():
                    a, b = was.get(key), now.get(key)
                    state_old = "gone" if a is None else "whole" if a == line else "short"
                    state_new = "gone" if b is None else "whole" if b == whole_new.get(key) else "short"
                    if state_old != "gone" and state_new == "gone":
                        row[f"{key[1]}_dropped"] += 1
                    elif state_old == "whole" and state_new == "short":
                        row[f"{key[1]}_shortened"] += 1
                    elif (state_old, state_new) in (("gone", "short"), ("gone", "whole"), ("short", "whole")):
                        row["kept_more"] += 1
        out[f"session_id_of_{len(sid)}_chars"] = row
    return out


def projector_part(projector, before=None) -> dict:
    sys.path.insert(0, str(BENCH.parent / "tests"))
    import transcripts as t

    report = {
        "chained_against_single": chained_against_single(projector, t),
        "one_command_run_six_times": repeated_command(projector, t),
        "one_flaky_command_over_eight_passes": flaky_command(projector, t),
        "relevant_files": files_after_a_pass_with_no_file(projector, t),
        "omitted_note": omitted_note_over_three_passes(projector, t),
    }
    if before is not None:
        report["single_against_before"] = single_against_before(projector, before, t)
        report["chains_against_before"] = chains_against_before(projector, before, t)
        report["same_input_against_before"] = same_input_against_before(projector, before, t)
    return report


# --------------------------------------------------------------------------------------
# Part 2: four compactions through the real engine
# --------------------------------------------------------------------------------------


class _Session:
    """Builds messages that each carry their own sequence number, in the text and as the row id."""

    def __init__(self) -> None:
        self.n = 0

    def _next(self) -> int:
        self.n += 1
        return self.n

    def user(self, text: str) -> dict:
        n = self._next()
        return {"role": "user", "content": f"(seq{n}) {text}", "_row_id": n}

    def tool_round(self, fail: bool = False) -> list[dict]:
        a, b = self._next(), self._next()
        call = {"id": f"c{a}", "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": f"make step # seq{a}"})}}
        return [{"role": "assistant", "content": "", "_row_id": a, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": f"c{a}", "tool_name": "terminal", "_row_id": b,
                 "content": json.dumps({"output": f"seq{b} " + "x" * 60, "exit_code": int(fail), "error": None})}]

    def segment(self, with_user_turns: bool, first: bool = False, rounds: int = 30) -> list[dict]:
        out = [self.user(FIRST_REQUEST)] if first else []
        for i in range(rounds):
            out += self.tool_round(fail=i % 6 == 5)
            if with_user_turns and i % 10 == 7:
                out.append(self.user(f"Looks good, continue with part {i}."))
        return out


def _reissue_ids(messages: list[dict], next_id: int, drop_marker: bool) -> int:
    """Give every row after the system prompt a new, higher row id, as a compaction's re-insert does."""
    for msg in messages:
        if msg.get("role") == "system":
            continue
        msg["_row_id"] = next_id
        next_id += 1
        if drop_marker:
            msg.pop("_compaction_tail", None)
    return next_id


def _order_counts(lines: list[str], previous_lines: list[str]) -> dict:
    """Order of a log by the sequence numbers in its text; a repeated user line is counted on its own."""
    seen_users: set[int] = set()
    seqs: list[int] = []
    in_previous: list[bool] = []
    repeats = 0
    previous = set(previous_lines)
    previous_seqs = [int(m.group(1)) for m in map(_SEQ.search, previous_lines) if m]
    newest_before = max(previous_seqs, default=-1)
    for line in lines:
        m = _SEQ.search(line)
        if not m:
            continue
        seq = int(m.group(1))
        if _USER_LINE.match(line):
            if seq in seen_users:
                repeats += 1
                continue
            seen_users.add(seq)
        seqs.append(seq)
        in_previous.append(line in previous)
    out_of_order = sum(1 for x, y in zip(seqs, seqs[1:]) if y < x)
    # A line of a row newer than everything the previous summary held, ahead of one of its lines.
    last_inherited = max((i for i, flag in enumerate(in_previous) if flag), default=-1)
    newer_first = sum(1 for i, seq in enumerate(seqs[:last_inherited + 1])
                      if not in_previous[i] and newest_before >= 0 and seq > newest_before)
    return {"lines_out_of_order": out_of_order, "newer_lines_before_the_previous_summary": newer_first,
            "repeated_user_lines": repeats}


def engine_run(cc, engine_mod, projector, name: str) -> dict:
    def new_engine():
        eng = engine_mod.VccEngine(config={"context": {"vcc": {"fallback_to_llm": False}}},
                                   config_context_length=100_000)
        eng.tail_token_budget = 50  # a small verbatim tail, so every round compacts
        eng._session_id = "chain"
        engaged = getattr(eng, "_vcc_engaged", None)
        if callable(engaged) and not engaged():
            raise SystemExit("chain: the engine would hand the summary to a model instead of projecting; refusing to run")
        return eng

    session = _Session()
    with_user_turns = name != "one_request"
    eng = new_engine()
    messages = [{"role": "system", "content": "You are Hermes."}] + session.segment(with_user_turns, first=True)
    next_id = 100_000
    previous_lines: list[str] = []
    report = {"summaries": 0, "lines_out_of_order": 0, "newer_lines_before_the_previous_summary": 0,
              "repeated_user_lines": 0, "goal_is_not_the_first_request": 0, "per_compaction": []}
    for compaction in range(1, 5):
        if name == "resumed" and compaction > 1:
            eng = new_engine()
        messages = eng.compress(messages, force=True)
        if eng._vcc_fallbacks:
            raise AssertionError("the projection failed; the engine had to fall back")
        (handoff,) = [m for m in messages if eng._is_context_summary_message(m)]
        body = handoff["content"] if isinstance(handoff["content"], str) else json.dumps(handoff["content"])
        lines = log_lines(projector, body)
        if compaction > 1:
            counts = _order_counts(lines, previous_lines)
            goal = projector.split_sections(body)[1].get(projector.GOAL_HEADING, "")
            counts["goal_is_not_the_first_request"] = int(FIRST_REQUEST not in goal)
            report["summaries"] += 1
            for key, value in counts.items():
                report[key] += value
            report["per_compaction"].append({"compaction": compaction, **counts})
        previous_lines = lines
        if name in ("several_user_turns_ids_reissued", "resumed"):
            messages = copy.deepcopy(messages) if name == "resumed" else messages
            next_id = _reissue_ids(messages, next_id, drop_marker=name == "resumed")
            for msg in session.segment(with_user_turns):
                msg["_row_id"] = next_id
                next_id += 1
                messages.append(msg)
        else:
            messages = messages + session.segment(with_user_turns)
    return report


def engine_part(args) -> dict:
    bench = _load_bench()
    bench._setup(Path(args.repo), Path(args.hermes_dir))
    import agent.context_compressor as cc
    import engine as engine_mod
    import projector

    def no_model(*_a, **_k):
        raise AssertionError("bench/chain.py makes no model call")

    cc.call_llm = no_model
    report = {"four_compactions_through_the_engine":
              {name: engine_run(cc, engine_mod, projector, name) for name in ENGINE_RUNS}}
    if getattr(args, "events", None):
        report["merge_on_real_windows"] = real_windows_part(args, cc, engine_mod, projector)
    return report


# --------------------------------------------------------------------------------------
# Part 3: the merge on real windows, against an older checkout
# --------------------------------------------------------------------------------------


def _load_projector(checkout: Path, name: str):
    import importlib.util

    path = checkout / "vcc" / "projector.py"
    spec = importlib.util.spec_from_file_location(name, path if path.is_file() else checkout / "projector.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def compare_merge(new, old, turns: list, kwargs: dict) -> dict:
    """One captured projector call with an earlier vcc summary, projected by both projectors. Counts only."""
    previous, budget = kwargs["previous"], kwargs["budget_chars"]
    takes = inspect.signature(old.project).parameters
    after = new.project(turns, **kwargs)
    before = old.project(turns, **{k: v for k, v in kwargs.items() if k in takes})

    def commands(mod, body):
        return mod._bullets(mod.split_sections(body)[1].get(mod.COMMANDS_HEADING, ""))

    def files_note(mod, body):
        return mod.split_sections(body)[1].get(mod.FILES_HEADING, "").split("\n", 1)[0]

    was, now = commands(old, before), commands(new, after)
    stated_before = omitted_stated(new, previous)
    inherited = log_lines(new, previous)
    had_files_count = "older entries omitted" in files_note(new, previous)
    lines_before, lines_after = log_lines(old, before), log_lines(new, after)
    return {
        "previous_summaries_with_an_omitted_note": int(stated_before > 0),
        "note_smaller_than_the_one_before_it": {"before": int(omitted_stated(old, before) < stated_before),
                                               "after": int(omitted_stated(new, after) < stated_before)},
        "omitted_lines_stated": {"before": omitted_stated(old, before), "after": omitted_stated(new, after)},
        "command_entries": len(was),
        "command_entries_changed": sum(a != b for a, b in zip(was, now)) + abs(len(was) - len(now)),
        "command_entry_chars": {"before": sum(map(len, was)), "after": sum(map(len, now))},
        "previous_summaries_with_files_omitted": int(had_files_count),
        "says_every_file_after_files_were_omitted": {
            "before": int(had_files_count and files_note(old, before).startswith("Every file")),
            "after": int(had_files_count and files_note(new, after).startswith("Every file"))},
        "inherited_log_lines": len(inherited),
        "inherited_lines_that_only_contain_user_colon": sum(
            1 for line in inherited if " user: " in line and not _USER_LINE.match(line)),
        "log_lines_kept": {"before": len(lines_before), "after": len(lines_after)},
        "windows_with_fewer_log_lines": int(len(lines_after) < len(lines_before)),
        "windows_with_more_log_lines": int(len(lines_after) > len(lines_before)),
        "goal_changed": int(new.split_sections(after)[1].get(new.GOAL_HEADING)
                            != old.split_sections(before)[1].get(old.GOAL_HEADING)),
        "summaries_over_budget": int(len(after) > budget),
    }


def _add(total: dict, row: dict) -> None:
    for key, value in row.items():
        if isinstance(value, dict):
            _add(total.setdefault(key, {}), value)
        else:
            total[key] = total.get(key, 0) + value


def real_windows_part(args, cc, engine_mod, projector) -> dict:
    old = _load_projector(Path(args.before), "vcc_projector_before")
    events = json.loads(Path(args.events).read_text(encoding="utf-8"))
    report: dict = {"windows": len(events), "with_an_earlier_vcc_summary": 0, "turns_older_than_the_summary": 0}
    real_project = projector.project
    for event in events:
        ctx = int(event["ctx"])
        eng = engine_mod.VccEngine(config={"context": {"vcc": {"fallback_to_llm": False}}}, config_context_length=ctx)
        eng.update_model(model="bench/local", context_length=ctx)
        eng._session_id = event["sid"]
        engaged = getattr(eng, "_vcc_engaged", None)
        if callable(engaged) and not engaged():
            raise SystemExit("chain: the engine would hand the summary to a model instead of projecting; refusing to run")
        seen: list[tuple[list, dict]] = []

        def project(turns, _seen=seen, **kwargs):
            _seen.append((list(turns), dict(kwargs)))
            return real_project(turns, **kwargs)

        projector.project = project
        try:
            eng.compress(copy.deepcopy(event["convo"]), force=True)
        finally:
            projector.project = real_project
        if eng._vcc_fallbacks or len(seen) != 1:
            continue  # nothing was projected for this window (too small to compact)
        turns, kwargs = seen[0]
        previous = kwargs.get("previous") or ""
        if projector.LOG_MARKER not in projector.split_sections(previous)[1].get(projector.LOG_HEADING, ""):
            continue
        report["with_an_earlier_vcc_summary"] += 1
        report["turns_older_than_the_summary"] += int(bool(kwargs.get("older_turns")))
        _add(report, compare_merge(projector, old, turns, kwargs))
    return report


def failed_checks(report: dict) -> list[str]:
    failed = []
    single = (report.get("projector") or {}).get("single_against_before") or {}
    if any(row.get(key) for row in single.values() if isinstance(row, dict)
           for key in ("user_dropped", "user_shortened", "failed_dropped", "failed_shortened")):
        failed.append("single projections: a user line or failed result that the older checkout printed is "
                      "dropped, or one it printed whole is shortened")
    chains = (report.get("projector") or {}).get("chains_against_before") or {}
    if chains.get("summaries_worse"):
        failed.append(f"generated chains: {chains['summaries_worse']} later summaries drop or shorten a user line or "
                      "failed result that the older checkout's summary printed, or leave out a Blocked entry it "
                      "printed while another list section prints entries "
                      f"({chains.get('worse_on_the_same_input', 0)} of them also on the previous summary the older "
                      "checkout's chain wrote)")
    if chains.get("summaries_over_budget"):
        failed.append("generated chains: a summary is over its budget")
    for writer, row in ((report.get("projector") or {}).get("same_input_against_before") or {}).items():
        if row.get("summaries_worse") or row.get("summaries_over_budget"):
            failed.append(f"same input ({writer.replace('_', ' ')}): {row.get('summaries_worse', 0)} summaries drop or "
                          "shorten a user line or failed result that the older checkout printed from the same input, "
                          "or leave out a Blocked entry it printed while another list section prints entries; "
                          f"{row.get('summaries_over_budget', 0)} over the budget")
    if (report.get("merge_on_real_windows") or {}).get("summaries_over_budget"):
        failed.append("real windows: a summary is over its budget")
    for name, run in (report.get("four_compactions_through_the_engine") or {}).items():
        if run["newer_lines_before_the_previous_summary"]:
            failed.append(f"{name}: a line of a newer row is before a line of the previous summary")
        if name != "resumed" and (run["lines_out_of_order"] or run["goal_is_not_the_first_request"]):
            failed.append(f"{name}: a line out of order, or a Goal that is not the first request")
    return failed


def main() -> int:
    # Before the chdir below: Hermes's bootstrap can restart the script, and finds it through sys.argv[0].
    sys.argv[0] = str(Path(__file__).resolve())
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hermes-dir", default=os.environ.get("HERMES_AGENT_DIR", "~/.hermes/hermes-agent"))
    ap.add_argument("--repo", default=str(BENCH.parent), help="plugin checkout to measure")
    ap.add_argument("--projector-only", action="store_true", help="skip the parts that need Hermes")
    ap.add_argument("--events", help="frozen windows written by bench/certainty.py freeze (part 3; private data)")
    ap.add_argument("--before", help="an older checkout of this plugin to compare the chains (part 1) and the merge "
                                     "(part 3, with --events) with")
    args = ap.parse_args()
    if (args.events and not args.before) or (args.events and args.projector_only):
        ap.error("--events needs --before, and does not go with --projector-only")
    for name in ("hermes_dir", "repo", "events", "before"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "vcc" if (repo / "vcc" / "projector.py").is_file() else repo))
    report: dict = {}
    if not args.projector_only:
        os.chdir(os.path.expanduser("~"))  # keep Hermes's cwd-sensitive helpers away from the repo
        report.update(engine_part(args))
    import projector

    before = _load_projector(Path(args.before), "vcc_projector_before") if args.before else None
    report = {"projector": projector_part(projector, before), **report}
    report["failed_checks"] = failed_checks(report)
    print(json.dumps(report, indent=1))
    return 1 if report["failed_checks"] else 0


if __name__ == "__main__":
    sys.exit(main())
