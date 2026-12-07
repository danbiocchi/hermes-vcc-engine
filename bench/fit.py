"""What the budget fit does when the sections alone are over the budget, measured with no model.

Up to 0.4.5 ``projector._fit`` made room in the session log first (steps 1 to 3), and when the
summary was still too long with one log line left, the text was cut blindly: the first two thirds
and the last third, joined wherever that fell. In this release the list sections leave out whole entries,
counted, before a user turn or failed result of the log is cut, and Blocked's newest entries go only
before one is dropped. This script counts what such a summary states. Only counts are printed.

For every summary it counts:

* whether the last resort was reached (the last render of the fit is over the budget);
* headings lost: sections the same input has at a budget that never binds, missing here;
* entries printed, and how many of them are whole and in place: byte for byte an entry the
  unfitted projection has under the same heading;
* entries in the wrong form for their heading: a command under Relevant Files, a line that is not
  ``Name (first at [#N])`` under Error Names Seen, an entry without ``fixed at`` (or ``fixed later``)
  under Errors & Fixes, and so on. The next compaction reads every bullet back as an entry of its heading;
* entries gone without a count: entries of the same projection with no budget and no caps that are
  neither printed whole nor counted on a count line (a cap's entries are counted in this release);
* in part 2, the log lines printed, and the failed-result lines a previous summary printed with how
  many of them the summary has whole and in any form, followed by position
  (``failed_result_lines_from_a_previous_summary``).

Part 1 needs nothing but this repo:

* ``one_session``: 30 failing commands and 45 patched files, at 6,000, 8,000, 13,104, 20,000, 25,000
  and 30,000 chars, with the entries and the 30 failed-result lines of the log (whole, shortened or
  dropped), and the lowest budget from which Blocked prints all 30 entries (steps of 100);
* ``budget_sweep``: the same session with an earlier summary and a memory block, at every budget
  from 1,200 to 20,000 chars in steps of 100, to find where the last resort stops being reached;
* ``compactions_in_a_row``: 30 generated sessions compacted one after another at 5,000, 6,000 and
  8,000 chars, each summary handed to the next compaction.

Part 2 is optional and reads private data (``--events``, the frozen windows of
``bench/certainty.py``). Each window goes through the real ``compress()`` on a throwaway
``HERMES_HOME`` with the summary model call replaced by a function that raises:

* ``each_window_alone``: a new engine per window;
* ``one_engine_per_session``: the windows of one session, in order, through one engine, so every
  summary is merged into the next. This is a simulation, not a recording: the windows were frozen
  from separate compactions and each is a full window, so a real session hands the second
  compaction less new material than this does.

With ``--before <older checkout>`` every captured input is also projected by that checkout's
projector, and where that one reaches its last resort the two results are compared. In
``one_engine_per_session`` that projector also keeps its own chain: each later window is projected
by it with the same turns and budget and its own previous summary, and every user line and failed
result its summary printed is followed by message ref in this checkout's summary
(``against_the_older_checkouts_own_chain``: dropped, or printed whole there and cut here). A worse
summary is projected again by this checkout on the previous summary the older one's chain wrote:
``worse_on_the_same_input`` counts those still worse there.

    python3 bench/fit.py
    ~/.hermes/tools/python-*/bin/python3 -I bench/fit.py --events <events.json> [--before <older checkout>]

Exit code 1 when a check fails: a summary over its budget anywhere; in part 1, the last resort
reached, a heading lost, an entry not whole and in place or one gone without a count at 6,000 chars
or more, or an entry in the wrong form or not whole and in place in the compactions in a row; in
part 2, an entry in the wrong form or not whole and in place, or, with ``--before``, a later summary
that drops or cuts a user line or failed result the older checkout's own chain printed.
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import inspect
import json
import os
import re
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
BIG = 10**7  # a budget that never binds
FLOOR = 6000  # the engine's default minimum budget, in chars (context.vcc.min_budget_tokens: 1500)
ONE_SESSION_BUDGETS = (6000, 8000, 13104, 20000, 25000, 30000)
BLOCKED_SWEEP = range(6000, 40001, 100)  # where Blocked prints every entry of the stated session
ROW_BUDGETS = (5000, 6000, 8000)
_REF = r"\[(?:#|t)\d+\]"
_ENTRY = re.compile(_REF + r" \S+ (?:`[^`]*` )?— ")
_FIXED = re.compile(r" → fixed (?:at " + _REF + r"|later \(message id not kept\))$")
_NAME = re.compile(r"[A-Za-z0-9]+ \(first at " + _REF + r"\)")
_COMMAND = re.compile(r"`.*` — (?:… then )?(?:no result recorded|ran \(no exit code\)|succeeded|failed"
                      r"|started in the background|killed)")
# Every form of the count line of a list section (projector._left_out_note), and the one form up to 0.4.5.
_LEFT_OUT = re.compile(r"… (?:Older entries left out(?: to fit the size limit)?: (\d+)\."
                       r"|Up to (\d+) older entries left out(?:\.|; a command below may have run before too\.))")
_FILES_OMITTED = re.compile(r"Files read or changed with a file tool \((?:up to )?(\d+) older entries omitted\)\.")


def _load_bench():
    """``bench/bench.py`` as a module: its throwaway ``HERMES_HOME`` is reused."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_bench_setup", BENCH / "bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_projector(checkout: Path, name: str):
    import importlib.util

    path = checkout / "vcc" / "projector.py"
    spec = importlib.util.spec_from_file_location(name, path if path.is_file() else checkout / "projector.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def in_form(projector, heading: str, entry: str) -> bool:
    """Whether ``entry`` has the form the projector writes under ``heading``."""
    if heading == projector.BLOCKED_HEADING:
        return _ENTRY.match(entry) is not None and _FIXED.search(entry) is None
    if heading == projector.FIXES_HEADING:
        return _ENTRY.match(entry) is not None and _FIXED.search(entry) is not None
    if heading == projector.ERROR_NAMES_HEADING:
        return _NAME.fullmatch(entry) is not None
    if heading == projector.FILES_HEADING:  # a path is free text: only a command entry or a ref-led line is wrong here
        return _COMMAND.match(entry) is None and re.match(_REF + " ", entry) is None
    if heading == projector.COMMANDS_HEADING:
        return entry.startswith("`") and "` — " in entry
    return True


def stated(projector, body: str) -> int:
    """Entries a summary says it left out of its list sections, all notes added."""
    sections = projector.split_sections(body)[1]
    total = 0
    for heading in lists(projector):
        for line in sections.get(heading, "").splitlines():
            note = _LEFT_OUT.fullmatch(line.strip()) or _FILES_OMITTED.fullmatch(line.strip())
            if note:
                total += int(next(group for group in note.groups() if group))
    return total


def lists(projector) -> tuple[str, ...]:
    """The headings of the five list sections. The free-text sections hold no entries of ours."""
    return (projector.BLOCKED_HEADING, projector.FIXES_HEADING, projector.ERROR_NAMES_HEADING,
            projector.FILES_HEADING, projector.COMMANDS_HEADING)


def uncapped(projector, kwargs: dict) -> dict:
    """``kwargs`` for the same projection with no budget and the caps of the list sections out of the
    way, where this checkout has them: it holds every entry the summary has to print or count."""
    limits = kwargs.get("limits") or projector.Limits()
    caps = {name: 10**6 for name in ("max_blocked", "max_fixes", "max_error_names", "max_files", "max_commands")
            if hasattr(limits, name)}
    return {**kwargs, "budget_chars": BIG, "limits": dataclasses.replace(limits, **caps)}


def entry_counts(projector, body: str, unfitted: str, every: str | None = None) -> dict:
    """Counts for one fitted summary against the projection of the same input with no budget.

    ``every`` is that projection with the caps out of the way too (``uncapped``). Then
    ``gone_without_a_count`` is the number of its entries that are neither whole and in place here
    nor counted on a count line: every entry a cap or the budget fit left out has to be counted.
    Up to 0.4.5 what a cap left out had no count. Counts carried from an earlier summary are upper
    bounds and are in both. Without ``every``, the projection with the caps stands in for it, and
    only what the budget fit took is checked."""
    got, full = projector.split_sections(body)[1], projector.split_sections(unfitted)[1]
    known = projector.split_sections(every)[1] if every is not None else full
    printed = whole = wrong = available = accounted = 0
    by_section = {}
    for heading in lists(projector):
        bullets = projector._bullets(got.get(heading, ""))
        printed += len(bullets)
        wrong += sum(not in_form(projector, heading, entry) for entry in bullets)
        have = collections.Counter(projector._bullets(full.get(heading, "")))
        available += sum(have.values())
        whole += sum((collections.Counter(bullets) & have).values())
        all_of_them = collections.Counter(projector._bullets(known.get(heading, "")))
        accounted += sum(all_of_them.values()) - sum((collections.Counter(bullets) & all_of_them).values())
        by_section[heading.removeprefix("## ")] = len(bullets)
    gone = available - whole
    counted = stated(projector, body) - stated(projector, every if every is not None else unfitted)
    return {"headings_lost": sum(heading not in got for heading in full),
            "entries_printed": printed, "whole_and_in_place": whole,
            "not_whole_or_not_in_place": printed - whole, "in_the_wrong_form": wrong,
            "entries_gone": gone,
            "gone_without_a_count": max(0, accounted - max(0, counted)),
            "entries_by_section": by_section}


_FAILED_LINE = re.compile(r"(" + _REF + r") ← \S+ ERROR")


def _log_lines(projector, body: str) -> list[str]:
    return [line.strip() for line in projector.split_sections(body)[1].get(projector.LOG_HEADING, "").splitlines()
            if line.lstrip().startswith("[")]


def _fates(projector, full: list[str], fitted: list[str]) -> list[str]:
    """For each line of ``full``, by position: whole, shortened or dropped in ``fitted``. The fit only
    drops and shortens lines, so ``fitted`` is ``full`` with lines missing or cut, in the same order.
    By position, because an identical line elsewhere in the log (the same row in the new turns, say)
    must not count a dropped line as kept (as ``bench/proofs.py`` and ``bench/focus.py`` do)."""
    lengths = [n for n in (getattr(projector, "_KEPT_SHORT", 160), getattr(projector, "_KEPT_SHORTER", 0)) if n]
    out, start = ["dropped"] * len(full), 0
    for line in fitted:
        for i in range(start, len(full)):
            short = len(line) < len(full[i]) and line in {projector.elide(full[i], n) for n in lengths}
            if full[i] == line or short:
                out[i], start = ("shortened" if short else "whole"), i + 1
                break
    return out


def failed_results_inherited(projector, project, turns: list, kwargs: dict, body: str, unfitted: str) -> dict:
    """The failed-result lines a previous summary printed: of them, how many this summary has whole
    (as the same projection with no budget has them) and how many in any form. The fit protects the
    failed results of the turns being compacted, and these only from being dropped before the other
    droppable lines. ``project`` is the real ``project()`` of ``projector``. With ``older_turns`` the
    lines in front are not only the previous summary's, so nothing is counted there (as in
    ``bench/proofs.py``)."""
    if not kwargs.get("previous") or kwargs.get("older_turns"):
        return {"of": 0, "whole": 0, "present": 0}
    full = _log_lines(projector, unfitted)
    alone = _log_lines(projector, project(turns, **{**kwargs, "budget_chars": BIG, "previous": None}))
    fates = _fates(projector, full, _log_lines(projector, body))
    mine = [fate for line, fate in zip(full[:len(full) - len(alone)], fates) if _FAILED_LINE.match(line)]
    return {"of": len(mine), "whole": mine.count("whole"), "present": len(mine) - mine.count("dropped")}


class Watch:
    """Tells whether a ``project()`` call reached the last resort of the fit.

    The fit renders once per step and returns the first render that fits. What comes after the last
    render (the blind cut up to 0.4.5, the line-boundary guard since) does not render again, so the
    last resort was reached exactly when the last render is over the budget."""

    def __init__(self, projector):
        self.projector, self.sizes = projector, []
        self._project = projector.project  # the real one: part 2 puts a recorder in its place
        self._render = real = projector._render

        def render(*args, **kwargs):
            text = real(*args, **kwargs)
            self.sizes.append(len(text))
            return text

        projector._render = render

    def close(self) -> None:
        self.projector._render = self._render

    def project(self, turns, **kwargs) -> tuple[str, bool]:
        del self.sizes[:]
        body = self._project(turns, **kwargs)
        return body, bool(self.sizes) and self.sizes[-1] > max(200, int(kwargs["budget_chars"]))


_USER_LINE = re.compile(r"(" + _REF + r") user: ")


def _ref_lines(projector, body: str) -> dict:
    """(message ref, "user" or "failed") -> line, for the user lines and failed results of a log."""
    out: dict = {}
    for line in _log_lines(projector, body):
        user = _USER_LINE.match(line)
        match = user or _FAILED_LINE.match(line)
        if match:
            out.setdefault((match.group(1), "user" if user else "failed"), line)
    return out


def against_own_chain(new, old, body: str, unfitted: str, was: str, was_unfitted: str) -> dict:
    """One later summary of this checkout against the older checkout's, each from its own chain of
    summaries, at the same budget: the user lines and failed results the older one printed that this
    one drops, or printed whole (as its own projection with no budget has them) that this one cuts.
    Followed by message ref. A failed result this checkout does not read as one is dropped only when
    its ref is nowhere in the summary. Counts only."""
    row = {"summaries": 1, "summaries_worse": 0, **{f"{kind}_{fate}": 0 for kind in ("user", "failed")
                                                       for fate in ("dropped", "shortened")}}
    whole_old, whole_new = _ref_lines(old, was_unfitted), _ref_lines(new, unfitted)
    printed_new = _ref_lines(new, body)
    for key, line in _ref_lines(old, was).items():
        now = printed_new.get(key)
        if key[1] == "failed" and key not in whole_new:
            lost = key[0] not in body
            row["failed_dropped"] += lost
        elif now is None:
            lost = True
            row[f"{key[1]}_dropped"] += 1
        else:
            lost = line == whole_old.get(key) and now != whole_new.get(key)
            row[f"{key[1]}_shortened"] += lost
        row["summaries_worse"] = int(row["summaries_worse"] or lost)
    return row


def _add(total: dict, row: dict) -> None:
    for key, value in row.items():
        if isinstance(value, dict):
            _add(total.setdefault(key, {}), value)
        else:
            total[key] = total.get(key, 0) + value


# --------------------------------------------------------------------------------------
# Part 1: the projector alone
# --------------------------------------------------------------------------------------


def stated_session(t) -> list[dict]:
    """30 failing commands and 45 patched files: sections that alone are over a small budget."""
    msgs = [t.user("Migrate the service and keep the old endpoints working.")]
    for i in range(30):
        msgs += t.terminal_turn(
            f"c{i}", f"cd /srv/app && ./scripts/run_step.sh --stage {i} --config deploy/stage_{i}.yaml --verbose",
            "Traceback (most recent call last):\n" + f"RuntimeError: stage {i} failed: " + "detail " * 60, 1)
    for i in range(45):
        path = f"/srv/app/services/module_{i}/handlers.py"
        msgs += [t.assistant("", [t.call(f"w{i}", "patch", path=path, old_string="a", new_string="b")]),
                 t.result(f"w{i}", {"success": True, "files_modified": [path]}, "patch")]
    for i, msg in enumerate(msgs):
        msg["_row_id"] = 1000 + i  # the same refs on every run, so the sizes are the same too
    return msgs


def one_session(watch: Watch, t) -> dict:
    """The stated session at each of ``ONE_SESSION_BUDGETS``: the entry counts, and the 30 failed-result
    lines of the log, whole, shortened or dropped (by position, against the projection with no budget).
    ``blocked_prints_every_entry_from``: the lowest budget of ``BLOCKED_SWEEP`` from which Blocked
    prints all of its entries at every budget of the sweep."""
    projector = watch.projector
    msgs = stated_session(t)
    unfitted = projector.project(msgs, budget_chars=BIG)
    every = projector.project(msgs, **uncapped(projector, {}))
    full = _log_lines(projector, unfitted)
    report: dict = {}
    for budget in ONE_SESSION_BUDGETS:
        body, reached = watch.project(msgs, budget_chars=budget)
        fates = [fate for line, fate in zip(full, _fates(projector, full, _log_lines(projector, body)))
                 if _FAILED_LINE.match(line)]
        report[str(budget)] = {"chars": len(body), "last_resort_reached": int(reached),
                               **entry_counts(projector, body, unfitted, every),
                               "failed_result_lines": {"of": len(fates), **{f: fates.count(f) for f in
                                                                           ("whole", "shortened", "dropped")}}}
    blocked = len(projector._bullets(projector.split_sections(unfitted)[1].get(projector.BLOCKED_HEADING, "")))
    short = [budget for budget in BLOCKED_SWEEP if len(projector._bullets(projector.split_sections(
        projector.project(msgs, budget_chars=budget))[1].get(projector.BLOCKED_HEADING, ""))) < blocked]
    report["blocked_entries"] = blocked
    report["blocked_prints_every_entry_from"] = (max(short) + BLOCKED_SWEEP.step if short else BLOCKED_SWEEP.start)
    return report


def budget_sweep(watch: Watch, t) -> dict:
    """The stated session on top of a summary of itself, with the task, the Goal and a memory block
    at their full length, at many budgets: where the last resort stops being reached."""
    msgs = stated_session(t)
    msgs[0] = t.user("Migrate the service and keep the old endpoints working. " + "Every endpoint has a contract test. " * 30)
    previous = watch.projector.project(msgs, budget_chars=BIG, session_id="s")
    later = [*msgs[1:], t.user("Now the second half, stage by stage. " + "Stop at the first stage that fails twice. " * 20)]
    kwargs = {"session_id": "s", "previous": previous, "memory_context": "Deploys go through the staging cluster. " * 80}
    budgets = range(1200, 20001, 100)
    reached, lost, marker_lost, over = [], [], [], 0
    for budget in budgets:
        body, last = watch.project(later, budget_chars=budget, **kwargs)
        unfitted = watch.projector.project(later, budget_chars=BIG, **kwargs)
        sections = watch.projector.split_sections(body)[1]
        over += len(body) > budget
        if last:
            reached.append(budget)
        if entry_counts(watch.projector, body, unfitted)["headings_lost"]:
            lost.append(budget)
        if watch.projector.LOG_MARKER not in sections.get(watch.projector.LOG_HEADING, ""):
            marker_lost.append(budget)
    return {"budgets": len(budgets), "last_resort_reached_at": len(reached),
            "highest_budget_that_reaches_it": max(reached, default=0),
            "a_heading_lost_at": len(lost), "highest_budget_that_loses_a_heading": max(lost, default=0),
            "log_heading_or_marker_lost_at": len(marker_lost), "summaries_over_budget": over}


def compactions_in_a_row(watch: Watch, t, budget: int, rounds: int = 30) -> dict:
    report = {"compactions": rounds, "last_resort_reached": 0, "summaries_with_an_entry_in_the_wrong_form": 0,
              "in_the_wrong_form": 0, "entries_printed": 0, "not_whole_or_not_in_place": 0, "entries_gone": 0,
              "gone_without_a_count": 0, "summaries_over_budget": 0, "summaries_that_are_not_read_back_as_our_own": 0}
    summary = None
    for seed in range(rounds):
        turns = t.long_session(30, seed=seed)
        kwargs = {"session_id": "s", "previous": summary}
        body, reached = watch.project(turns, budget_chars=budget, **kwargs)
        unfitted = watch.projector.project(turns, budget_chars=BIG, **kwargs)
        every = watch.projector.project(turns, **uncapped(watch.projector, kwargs))
        counts = entry_counts(watch.projector, body, unfitted, every)
        report["last_resort_reached"] += reached
        report["summaries_with_an_entry_in_the_wrong_form"] += bool(counts["in_the_wrong_form"])
        for key in ("in_the_wrong_form", "entries_printed", "not_whole_or_not_in_place", "entries_gone", "gone_without_a_count"):
            report[key] += counts[key]
        report["summaries_over_budget"] += len(body) > budget
        report["summaries_that_are_not_read_back_as_our_own"] += (
            watch.projector.LOG_MARKER not in watch.projector.split_sections(body)[1].get(watch.projector.LOG_HEADING, ""))
        summary = body
    return report


def projector_part(projector) -> dict:
    sys.path.insert(0, str(BENCH.parent / "tests"))
    import transcripts as t

    watch = Watch(projector)
    try:
        return {"one_session": one_session(watch, t),
                "budget_sweep": budget_sweep(watch, t),
                "compactions_in_a_row": {str(b): compactions_in_a_row(watch, t, b) for b in ROW_BUDGETS}}
    finally:
        watch.close()


# --------------------------------------------------------------------------------------
# Part 2: real windows through the engine (private data, counts only)
# --------------------------------------------------------------------------------------


def _measure(watch: Watch, old_watch, turns: list, kwargs: dict, body: str, reached: bool) -> dict:
    projector = watch.projector
    unfitted = watch.project(turns, **{**kwargs, "budget_chars": BIG})[0]
    every = watch.project(turns, **uncapped(projector, kwargs))[0]
    row = {"summaries": 1, "last_resort_reached": int(reached),
           "summaries_that_lost_a_heading": 0, "summaries_over_budget": int(len(body) > kwargs["budget_chars"]),
           **entry_counts(projector, body, unfitted, every)}
    row["summaries_that_lost_a_heading"] = int(bool(row["headings_lost"]))
    row["log_lines_printed"] = len(_log_lines(projector, body))
    row["failed_result_lines_from_a_previous_summary"] = failed_results_inherited(
        projector, watch._project, turns, kwargs, body, unfitted)
    if old_watch is not None:
        old = old_watch.projector
        takes = inspect.signature(old.project).parameters
        given = {k: v for k, v in kwargs.items() if k in takes}
        was, was_reached = old_watch.project(turns, **given)
        if was_reached:
            before = entry_counts(old, was, old_watch.project(turns, **{**given, "budget_chars": BIG})[0])
            now, then = row["whole_and_in_place"], before["whole_and_in_place"]
            row["where_the_older_checkout_reached_its_last_resort"] = {
                "summaries": 1, "whole_and_in_place": {"before": then, "after": now},
                "fewer_than_before": int(now < then), "as_many": int(now == then), "more_than_before": int(now > then),
                "headings_lost": {"before": before["headings_lost"], "after": row["headings_lost"]},
                "in_the_wrong_form": {"before": before["in_the_wrong_form"], "after": row["in_the_wrong_form"]}}
    return row


def real_windows_part(args, engine_mod, projector, make_engine=None) -> dict:
    """``make_engine(event)`` builds the engine for a window; the default is the benchmark's engine at
    the window's context size."""
    events = json.loads(Path(args.events).read_text(encoding="utf-8"))
    watch = Watch(projector)
    old_watch = Watch(_load_projector(Path(args.before), "vcc_projector_before")) if args.before else None
    real_project = projector.project

    def bench_engine(event):
        ctx = int(event["ctx"])
        eng = engine_mod.VccEngine(config={"context": {"vcc": {"fallback_to_llm": False}}}, config_context_length=ctx)
        eng.update_model(model="bench/local", context_length=ctx)
        return eng

    def new_engine(event):
        eng = (make_engine or bench_engine)(event)
        eng._session_id = event["sid"]
        engaged = getattr(eng, "_vcc_engaged", None)
        if callable(engaged) and not engaged():
            raise SystemExit("fit: the engine would hand the summary to a model instead of projecting; refusing to run")
        return eng

    chains: dict = {}  # per session: the older checkout's own last summary

    def own_chain(key, turns: list, kwargs: dict, body: str) -> dict | None:
        """The older checkout's projector given the same turns and budget and its own previous summary."""
        old = old_watch.projector
        takes = inspect.signature(old.project).parameters
        given = {k: v for k, v in kwargs.items() if k in takes}
        if kwargs.get("previous"):
            given["previous"] = chains.get(key) or kwargs["previous"]
        was = old_watch.project(turns, **given)[0]
        chains[key] = was
        if not kwargs.get("previous"):
            return None
        was_unfitted = old_watch.project(turns, **{**given, "budget_chars": BIG})[0]
        row = against_own_chain(projector, old, body, watch.project(turns, **{**kwargs, "budget_chars": BIG})[0],
                                was, was_unfitted)
        row["worse_on_the_same_input"] = 0
        if row["summaries_worse"]:  # this checkout given the previous summary the older one's chain wrote
            same = {**kwargs, "previous": given["previous"]}
            again = against_own_chain(projector, old, watch.project(turns, **same)[0],
                                      watch.project(turns, **{**same, "budget_chars": BIG})[0], was, was_unfitted)
            row["worse_on_the_same_input"] = again["summaries_worse"]
        return row

    def compact(eng, event, key=None):
        """One ``compress()``; the row of counts for what it projected, or None when it projected nothing."""
        seen: list[tuple[list, dict, str, bool]] = []

        def project(turns, **kwargs):
            body, reached = watch.project(turns, **kwargs)
            seen.append((list(turns), dict(kwargs), body, reached))
            return body

        fallbacks = eng._vcc_fallbacks
        projector.project = project
        try:
            eng.compress(copy.deepcopy(event["convo"]), force=True)
        finally:
            projector.project = real_project
        if eng._vcc_fallbacks != fallbacks or len(seen) != 1:
            return None
        row = _measure(watch, old_watch, *seen[0])
        if key is not None and old_watch is not None:
            versus = own_chain(key, *seen[0][:3])
            if versus:
                row["against_the_older_checkouts_own_chain"] = versus
        return row

    report: dict = {"windows": len(events), "each_window_alone": {}, "one_engine_per_session": {}}
    engines: dict = {}
    try:
        for event in events:
            row = compact(new_engine(event), event)
            if row:
                _add(report["each_window_alone"], row)
        for event in events:
            key = (int(event["ctx"]), event["sid"])
            first = key not in engines
            if first:
                engines[key] = new_engine(event)
            row = compact(engines[key], event, key)
            if row:
                part = report["one_engine_per_session"].setdefault(
                    f"context_{key[0]}", {"first_compactions": {}, "later_compactions": {}})
                _add(part["first_compactions" if first else "later_compactions"], row)
    finally:
        watch.close()
        if old_watch is not None:
            old_watch.close()
    report["one_engine_per_session"]["sessions"] = len(engines)
    return report


def failed_checks(report: dict) -> list[str]:
    failed = []
    part = report.get("projector") or {"one_session": {}, "compactions_in_a_row": {}}
    for budget, row in part["one_session"].items():
        if not budget.isdigit():
            continue
        if row["chars"] > int(budget):
            failed.append(f"one session at {budget}: over the budget")
        if int(budget) >= FLOOR and (row["last_resort_reached"] or row["headings_lost"]
                                     or row["not_whole_or_not_in_place"] or row["gone_without_a_count"]):
            failed.append(f"one session at {budget}: the last resort was reached, a heading is lost, "
                          "an entry is not whole or one is gone without a count")
    sweep = part.get("budget_sweep")
    if sweep and (sweep["summaries_over_budget"] or sweep["log_heading_or_marker_lost_at"]):
        failed.append("budget sweep: a summary over its budget, or one without the log heading and marker")
    if sweep and (sweep["highest_budget_that_reaches_it"] >= FLOOR or sweep["highest_budget_that_loses_a_heading"] >= FLOOR):
        failed.append(f"budget sweep: the last resort is reached or a heading is lost at {FLOOR} chars or more")
    for budget, row in part["compactions_in_a_row"].items():
        if (row["summaries_over_budget"] or row["in_the_wrong_form"] or row["not_whole_or_not_in_place"]
                or row["summaries_that_are_not_read_back_as_our_own"]):
            failed.append(f"compactions in a row at {budget}: over the budget, an entry in the wrong form or not whole, "
                          "or a summary that is not read back as our own")
        if int(budget) >= FLOOR and (row["last_resort_reached"] or row["gone_without_a_count"]):
            failed.append(f"compactions in a row at {budget}: the last resort was reached, or an entry is gone without a count")
    real = report.get("real_windows") or {}
    rows = [real.get("each_window_alone") or {}]
    for part in (real.get("one_engine_per_session") or {}).values():
        if isinstance(part, dict):
            rows += [part["first_compactions"], part["later_compactions"]]
    if any(row.get("summaries_over_budget") or row.get("in_the_wrong_form") or row.get("not_whole_or_not_in_place")
           for row in rows):
        failed.append("real windows: a summary over its budget, or an entry in the wrong form or not whole and in place")
    worse = sum((row.get("against_the_older_checkouts_own_chain") or {}).get("summaries_worse", 0) for row in rows)
    if worse:
        failed.append(f"real windows: {worse} later summaries drop or cut a user line or failed result that the older "
                      "checkout's own chain printed at the same budget")
    return failed


def main() -> int:
    # Before the chdir below: Hermes's bootstrap can restart the script, and finds it through sys.argv[0].
    sys.argv[0] = str(Path(__file__).resolve())
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hermes-dir", default=os.environ.get("HERMES_AGENT_DIR", "~/.hermes/hermes-agent"))
    ap.add_argument("--repo", default=str(BENCH.parent), help="plugin checkout to measure")
    ap.add_argument("--events", help="frozen windows written by bench/certainty.py freeze (part 2; private data)")
    ap.add_argument("--before", help="an older checkout of this plugin to compare with on the same inputs (part 2)")
    args = ap.parse_args()
    if args.before and not args.events:
        ap.error("--before needs --events")
    for name in ("hermes_dir", "repo", "events", "before"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    repo = Path(args.repo)
    report: dict = {}
    if args.events:
        bench = _load_bench()
        bench._setup(repo, Path(args.hermes_dir))
        os.chdir(os.path.expanduser("~"))  # keep Hermes's cwd-sensitive helpers away from the repo
        import agent.context_compressor as cc
        import engine as engine_mod

        def no_model(*_a, **_k):
            raise AssertionError("bench/fit.py makes no model call")

        cc.call_llm = no_model
    else:
        sys.path.insert(0, str(repo / "vcc" if (repo / "vcc" / "projector.py").is_file() else repo))
    import projector

    report["projector"] = projector_part(projector)
    if args.events:
        report["real_windows"] = real_windows_part(args, engine_mod, projector)
    report["failed_checks"] = failed_checks(report)
    print(json.dumps(report, indent=1))
    return 1 if report["failed_checks"] else 0


if __name__ == "__main__":
    sys.exit(main())
