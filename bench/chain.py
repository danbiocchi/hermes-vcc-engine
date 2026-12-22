"""What a second and later compaction says, measured with no model and no private data.

From the second compaction on, the summary step gets the previous summary and the turns after it, and the
projector merges the two (``projector._merge_previous``). Everything here is generated, and only counts are
printed. bench/proofs.py checks what a merged summary states against the rows, and bench/fit.py counts what is
left after five compactions. This script asks three other questions:

1. ``chained_against_one``: is a session that was compacted three times told as if it was compacted once? No
   budget binds, and the cuts are Hermes's: the first three messages are protected at the first compaction and
   join the window at the second, in front of the newer turns (``older_turns``). The Goal and every line of the
   log have to be the same, in the same order. List entries that differ are counted by section: a process that
   ends, or a file that is named by another path, after the compaction that listed it is told differently.
2. ``after_an_upgrade`` (``--before <older checkout>``): that version writes the summary of the first two thirds
   of a session, and both versions merge the last third into it, at the same budget. What each result still
   holds is counted as in bench/fit.py.
3. ``four_compactions_through_the_engine``: the real ``compress()`` of this checkout, four times in a row, on a
   throwaway ``HERMES_HOME`` with the summary model call replaced by a function that raises. Every message
   carries its own sequence number, so the order of the log is read from the text and not from row ids, which
   Hermes re-issues. Four runs:

   * ``several_user_turns``: user turns between tool rounds, a tail that starts with tool rows;
   * ``several_user_turns_ids_reissued``: the same, and every row left after a compaction gets a new,
     higher row id, as Hermes's session database does;
   * ``one_request``: one user request, then tool rounds only;
   * ``resumed``: as the second run, but each compaction is done by a new engine and Hermes's
     in-memory tail marker is gone, as after a restart.

   For the summaries of compactions 2, 3 and 4 it counts lines that come after a newer line, lines of rows newer
   than the previous summary that were put before a line of that summary, user lines that say again what an
   older line says (Hermes restates the request it is working on at every compaction), and summaries whose Goal
   is not the session's first request.

    ~/.hermes/tools/python-*/bin/python3 -I bench/chain.py
    python3 bench/chain.py --projector-only [--before <older checkout>]

Exit code 1 when a check fails: a Goal or a log that three compactions tell differently from one; a summary after
an upgrade that breaks one of the rules of bench/fit.py; in any engine run, a line of a newer row before a line of
the previous summary, a repeated user line or a Goal that is not the first request; or, in the three runs with one
engine, a line out of order. A new engine did not see which rows were the protected head, so ``resumed`` can log
them behind the summary.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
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


def _load(name: str, path: Path | None = None):
    """Another file of this folder, or the projector of another checkout, as a module."""
    spec = importlib.util.spec_from_file_location(f"vcc_chain_{name}", path or BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def log_lines(projector, body: str) -> list[str]:
    log = projector.split_sections(body)[1].get(projector.LOG_HEADING, "")
    return [line.strip() for line in log.splitlines() if line.lstrip().startswith("[")]


# --------------------------------------------------------------------------------------
# The projector alone
# --------------------------------------------------------------------------------------


def chained(projector, msgs: list[dict], cuts: list[int]) -> str:
    """Three compactions cut as Hermes cuts: the first three messages join the window at the second."""
    head = next(i for i in range(3, len(msgs) + 1) if i == len(msgs) or msgs[i]["role"] != "tool")
    first, second = (max(cut, head) for cut in cuts)
    summary = projector.project(msgs[head:first], budget_chars=BIG, session_id="s")
    summary = projector.project(msgs[:head] + msgs[first:second], budget_chars=BIG, session_id="s", previous=summary, older_turns=head)
    return projector.project(msgs[second:], budget_chars=BIG, session_id="s", previous=summary)


def chained_against_one(projector, proofs, sessions) -> dict:
    out = {"sessions": 0, "goal_differs": 0, "log_differs": 0, "log_lines": 0, "entries": {}}
    for _, msgs, *_ in sessions:
        if len(proofs.consecutive_cuts(msgs)) < 2:  # too short for three
            continue
        one = projector.project(msgs, budget_chars=BIG, session_id="s")
        two = chained(projector, msgs, proofs.consecutive_cuts(msgs))
        a, b = projector.split_sections(one)[1], projector.split_sections(two)[1]
        out["sessions"] += 1
        out["goal_differs"] += a.get(projector.GOAL_HEADING) != b.get(projector.GOAL_HEADING)
        out["log_lines"] += len(log_lines(projector, one))
        out["log_differs"] += log_lines(projector, one) != log_lines(projector, two)
        for heading in (projector.BLOCKED_HEADING, projector.FIXES_HEADING, projector.ERROR_NAMES_HEADING,
                        projector.FILES_HEADING, projector.COMMANDS_HEADING):
            mine, theirs = ({line.rstrip() for line in part.get(heading, "").splitlines() if line.startswith("- ")} for part in (a, b))
            row = out["entries"].setdefault(heading.removeprefix("## "), {"of_one_projection": 0, "told_differently": 0})
            row["of_one_projection"] += len(mine)
            row["told_differently"] += len(mine - theirs)
    return out


def after_an_upgrade(new, old, proofs, fit, sessions) -> dict:
    """``old`` writes the summary of the first two parts, and both merge the third into it."""
    out: dict = {}
    for budget in fit.BUDGETS:
        rows = {"the_session_has": {}, "this_checkout": {}, "the_older_one": {}}
        broken = dict.fromkeys(fit.BROKEN, 0)
        for _, msgs, *_ in sessions:
            cuts, ledger = proofs.consecutive_cuts(msgs), proofs.Ledger(new, msgs)
            previous = proofs.chained(old, msgs[:cuts[1]], cuts[:1], budget, "s")
            given = {"session_id": "s", "previous": previous}
            for name, version in (("this_checkout", new), ("the_older_one", old)):
                body = version.project(msgs[cuts[1]:], budget_chars=budget, **given)
                of, shown = fit.held(version, body, ledger)
                for row, counts in ((rows["the_session_has"], of if version is new else {}), (rows[name], shown)):
                    for column, n in counts.items():
                        row[column] = row.get(column, 0) + n
                if version is new:
                    faults = fit.entry_counts(new, body, new.project(msgs[cuts[1]:], budget_chars=BIG, **given))
                    faults["over_budget"] = int(len(body) > budget)
                    broken = {kind: n + faults[kind] for kind, n in broken.items()}
        out[str(budget)] = {**rows, "broken_in_this_checkout": broken}
    return out


def projector_part(projector, before=None) -> dict:
    sys.path.insert(0, str(BENCH.parent / "tests"))
    import transcripts

    proofs, fit = _load("proofs"), _load("fit")
    report = {"chained_against_one": chained_against_one(projector, proofs, proofs.generated(transcripts))}
    if before is not None:
        sessions = [*fit.generated(transcripts).items(), ("home", transcripts.home_project_session())]
        report["after_an_upgrade"] = after_an_upgrade(projector, before, proofs, fit, sessions)
    return report


# --------------------------------------------------------------------------------------
# Four compactions through the real engine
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


def engine_run(engine_mod, projector, name: str) -> dict:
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
    _load("bench")._setup(Path(args.repo), Path(args.hermes_dir))  # from here on Hermes runs on a throwaway home
    import agent.context_compressor as cc
    import engine as engine_mod
    import projector

    def no_model(*_a, **_k):
        raise AssertionError("bench/chain.py makes no model call")

    cc.call_llm = no_model
    return {"four_compactions_through_the_engine": {name: engine_run(engine_mod, projector, name) for name in ENGINE_RUNS}}


def failed_checks(report: dict) -> list[str]:
    failed = []
    parts = report.get("projector") or {}
    against = parts.get("chained_against_one") or {}
    if against.get("goal_differs") or against.get("log_differs"):
        failed.append("three compactions tell the Goal or the log differently from one")
    for budget, row in (parts.get("after_an_upgrade") or {}).items():
        if any(row["broken_in_this_checkout"].values()):
            failed.append(f"after an upgrade, at {budget} chars: a summary breaks a rule of bench/fit.py")
    for name, run in (report.get("four_compactions_through_the_engine") or {}).items():
        if run["newer_lines_before_the_previous_summary"]:
            failed.append(f"{name}: a line of a newer row is before a line of the previous summary")
        if run["repeated_user_lines"] or run["goal_is_not_the_first_request"]:
            failed.append(f"{name}: a user line said twice, or a Goal that is not the first request")
        if name != "resumed" and run["lines_out_of_order"]:
            failed.append(f"{name}: a line out of order")
    return failed


def main() -> int:
    # Before the chdir below: Hermes's bootstrap can restart the script, and finds it through sys.argv[0].
    sys.argv[0] = str(Path(__file__).resolve())
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hermes-dir", default=os.environ.get("HERMES_AGENT_DIR", "~/.hermes/hermes-agent"))
    ap.add_argument("--repo", default=str(BENCH.parent), help="plugin checkout to measure")
    ap.add_argument("--projector-only", action="store_true", help="skip the part that needs Hermes")
    ap.add_argument("--before", help="an older checkout of this plugin, for what the first compaction after an upgrade keeps")
    args = ap.parse_args()
    for name in ("hermes_dir", "repo", "before"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    sys.path.insert(0, str(Path(args.repo) / "vcc"))
    report: dict = {}
    if not args.projector_only:
        os.chdir(os.path.expanduser("~"))  # keep Hermes's cwd-sensitive helpers away from the repo
        report.update(engine_part(args))
    import projector

    before = _load("older_projector", Path(args.before) / "vcc" / "projector.py") if args.before else None
    report = {"projector": projector_part(projector, before), **report}
    report["failed_checks"] = failed_checks(report)
    print(json.dumps(report, indent=1))
    return 1 if report["failed_checks"] else 0


if __name__ == "__main__":
    sys.exit(main())
