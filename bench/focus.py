"""What Hermes's automatic focus hint does to the session log, measured with no model.

On every automatic compaction (and on ``/compress`` with no topic) Hermes hands the summary step a
focus string it builds itself from the last three user turns: ``Recent user focus:`` and one
``- <turn>`` line each. Used as a focus topic, its words mark a large share of the log as "keep",
and the budget fit then has to shorten or drop user turns and failed results to make room. The
engine recognises the hint and does not use it as a topic. A topic typed with ``/compress <topic>``
is used as before.

This script shows the difference on real compactions. Each window goes through the real
``compress()`` of this checkout, so Hermes builds and passes the hint itself. The arguments the
engine hands the projector are captured, and the same input is projected four ways:

* ``hint_as_topic``: Hermes's hint used as a focus topic (what the engine did up to 0.4.5);
* ``hint_without_header``: the same without Hermes's header words, to show that the user's own
  words mark just as widely;
* ``engine``: the focus this checkout's engine really passed;
* ``no_focus``: no focus at all.

Every log line of the unfitted projection is then followed by position into each fitted log:
whole, shortened (to 160 chars, or to 80 before any is dropped), or gone. Counting by position matters: a set of line texts would
count a dropped line as kept whenever an identical line survives.

Windows are the frozen ones of ``bench/certainty.py`` (``events.json`` in its folder, private, under
``~/.cache``; ``VCC_CERTAINTY_DIR`` or ``--events`` names another set) or, with ``--synthetic``,
generated sessions that end in a user turn whose ordinary words match most of the log. Hermes runs
on a throwaway ``HERMES_HOME`` and the summary model call is replaced by a function that raises.
Only counts are printed; no transcript text leaves this machine.

The four variants above all use this checkout's projector, so they show what the focus does and
nothing else. ``--before <checkout>`` compares the whole change with an older checkout of this
plugin (a ``git archive`` of the last release, say): the same captured input is projected by that
checkout's projector, given Hermes's hint as its focus as every release up to 0.4.5 did, and
compared window by window with what this checkout's engine wrote, at the same budget. Per window it
follows each user line and failed-result line (of the window's own turns, and the ones the previous
summary's log printed) by its message ref: one the older output printed that this one drops, and
one it printed whole that this one cuts (a failed result that this checkout no longer reads as a
failure counts where its line is still printed). It also counts them whole and present in any form,
and the Blocked entries the older output printed whole that this one leaves out while it states a
count under Blocked and another list section still prints an entry.

    ~/.hermes/tools/python-*/bin/python3 -I bench/focus.py
    ~/.hermes/tools/python-*/bin/python3 -I bench/focus.py --synthetic
    ~/.hermes/tools/python-*/bin/python3 -I bench/focus.py --before <older checkout>

Exit code 1 when a window fails a check: an output over its budget, or fewer user or failed-result
lines (whole, or present in any form) with the engine's focus than with the hint as a topic; with
``--before``, also one such line the older checkout printed that is now gone, or printed whole that
is now cut, or a Blocked entry it printed whole that is now only a count while another section still
prints entries.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
# The folder bench/certainty.py freezes its windows into, by the same rule.
DEFAULT_EVENTS = Path(os.environ.get("VCC_CERTAINTY_DIR",
                                     str(Path.home() / ".cache" / "hermes-vcc-engine" / "certainty"))) / "events.json"
VARIANTS = ("hint_as_topic", "hint_without_header", "engine", "no_focus")
SHORT = 160  # projector._fit shortens a kept line to this many chars (step 2), and up to 0.4.5 only to this

_USER_LINE = re.compile(r"\[(?:#|t)\d+\] user: ")
_FAILED_LINE = re.compile(r"\[(?:#|t)\d+\] ← \S+ ERROR")
# The last user turn of a synthetic session: plain words that occur all over a coding log.
SYNTHETIC_LAST_TURN = "please check the file and the test output again"
# A synthetic session is compacted nearly whole (a 50-token tail, as the engine tests do) into the
# 8,000 chars the other synthetic measurements use, so the fit has to go past its first step.
SYNTHETIC = {"context": 98_304, "options": {"max_budget_tokens": 2000}, "tail_token_budget": 50}


def _load_bench():
    """``bench/bench.py`` as a module: its throwaway ``HERMES_HOME`` and its engine guard are reused."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_bench_setup", BENCH / "bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def log_lines(projector, body: str) -> list[str]:
    """The ``[#N]`` lines of a projection's session log, in order."""
    log = projector.split_sections(body)[1].get(projector.LOG_HEADING, "")
    return [line.strip() for line in log.splitlines() if line.lstrip().startswith("[")]


def cut_forms(projector):
    """``line -> {forms}``: what the budget fit of ``projector`` can cut a kept log line to.

    Step 2 cuts it to 160 chars. In this release step 2b cuts a line that is already cut to 80 chars
    before step 3 drops any, and that form is cut from the whole line too (``projector._KEPT_SHORTER``)."""
    lengths = [n for n in (getattr(projector, "_KEPT_SHORT", SHORT), getattr(projector, "_KEPT_SHORTER", 0)) if n]
    return lambda line: {projector.elide(line, n) for n in lengths}


def fates(full: list[str], fitted: list[str], shorten) -> list[str]:
    """For each line of the unfitted log, by position: ``whole``, ``short`` or ``gone`` in the fitted one.

    The fit only drops and shortens, so the fitted log is the unfitted one with lines missing or
    cut, in the same order. ``shorten(line)`` gives the cut form of a line, or a set of the forms
    it can have (``cut_forms``). Each fitted line is matched to the first unfitted line at or after
    the previous match that equals it whole or cut. Identical lines have the same class, so which
    of them a match lands on does not change a count."""
    out = ["gone"] * len(full)
    short = [{form} if isinstance(form := shorten(line), str) else set(form) for line in full]
    start = 0
    for line in fitted:
        for i in range(start, len(full)):
            if full[i] == line or line in short[i]:
                out[i] = "whole" if full[i] == line else "short"
                start = i + 1
                break
    return out


def classify(full: list[str], inherited: int) -> list[str]:
    """``user`` and ``failed`` are the lines the fit must protect; the first ``inherited`` lines come
    from an earlier vcc summary, where the projector keeps a user line (read by its ``[ref] user: ``
    prefix, as here) and nothing else."""
    kinds = []
    for i, line in enumerate(full):
        if i < inherited:
            kinds.append("user_inherited" if _USER_LINE.match(line) else "other")
        elif _USER_LINE.match(line):
            kinds.append("user")
        elif _FAILED_LINE.match(line):
            kinds.append("failed")
        else:
            kinds.append("other")
    return kinds


def measure(projector, call: dict, hint_prefix: str) -> dict:
    """One captured projector call, projected with each focus; counts only."""
    kwargs = dict(call["kwargs"])
    turns, budget = call["turns"], kwargs["budget_chars"]
    unfitted = dict(kwargs, budget_chars=10**9, focus=None)
    full = log_lines(projector, projector.project(turns, **unfitted))
    current = log_lines(projector, projector.project(turns, **dict(unfitted, previous=None)))
    kinds = classify(full, len(full) - len(current))
    hint = call["hint"]
    auto_hint = bool(hint and hint_prefix and hint.startswith(hint_prefix))
    # A window where Hermes passed no hint has nothing to compare: every variant is the same call.
    focus = {"hint_as_topic": hint, "hint_without_header": hint[len(hint_prefix):] if auto_hint else hint,
             "engine": kwargs.get("focus"), "no_focus": None}
    row = {"auto_hint": auto_hint,
           "previous": bool(kwargs.get("previous")), "lines": len(full),
           "log_chars": sum(len(line) for line in full), "variants": {}}
    for name in VARIANTS:
        body = call["body"] if name == "engine" else projector.project(turns, **dict(kwargs, focus=focus[name]))
        fitted = log_lines(projector, body)
        fate = fates(full, fitted, cut_forms(projector))
        counts = {f"{kind}_{state}": 0 for kind in ("user", "user_inherited", "failed", "other")
                  for state in ("whole", "short", "gone")}
        for kind, state in zip(kinds, fate):
            counts[f"{kind}_{state}"] += 1
        counts["whole_line_chars"] = sum(len(line) for line, state in zip(full, fate) if state == "whole")
        counts["log_chars_kept"] = sum(map(len, fitted))  # every fitted line is one of ``full``, whole or cut
        counts["over_budget"] = int(len(body) > budget)
        row["variants"][name] = counts
    return row


def _both(counts: dict, kind: str, state: str) -> int:
    return counts[f"{kind}_{state}"] + (counts[f"user_inherited_{state}"] if kind == "user" else 0)


def totals(rows: list[dict]) -> dict:
    report = {"windows": len(rows), "windows_with_hermes_hint": sum(r["auto_hint"] for r in rows),
              "windows_with_previous_summary": sum(r["previous"] for r in rows),
              "log_lines": sum(r["lines"] for r in rows), "log_chars": sum(r["log_chars"] for r in rows)}
    first = rows[0]["variants"][VARIANTS[0]] if rows else {}
    lines_of = {kind: sum(first.get(f"{kind}_{s}", 0) for s in ("whole", "short", "gone"))
                for kind in ("user", "user_inherited", "failed", "other")}
    for name in VARIANTS:
        per = [r["variants"][name] for r in rows]
        total = {key: sum(c[key] for c in per) for key in (per[0] if per else {})}
        users = sum(total.get(f"{k}_{s}", 0) for k in ("user", "user_inherited") for s in ("whole", "short", "gone"))
        failed = sum(total.get(f"failed_{s}", 0) for s in ("whole", "short", "gone"))
        report[name] = {
            "user_lines": {"of": users, "whole": _both(total, "user", "whole"),
                           "shortened": _both(total, "user", "short"), "dropped": _both(total, "user", "gone")},
            "user_lines_from_an_earlier_summary": {
                "of": sum(total.get(f"user_inherited_{s}", 0) for s in ("whole", "short", "gone")),
                "whole": total.get("user_inherited_whole", 0)},
            "failed_result_lines": {"of": failed, "whole": total.get("failed_whole", 0),
                                    "shortened": total.get("failed_short", 0), "dropped": total.get("failed_gone", 0)},
            "other_lines": {"whole": total.get("other_whole", 0), "shortened": total.get("other_short", 0),
                            "dropped": total.get("other_gone", 0)},
            "all_lines_whole": sum(total.get(f"{k}_whole", 0) for k in lines_of),
            "all_lines_present": sum(total.get(f"{k}_{s}", 0) for k in lines_of for s in ("whole", "short")),
            "whole_line_chars": total.get("whole_line_chars", 0),
            "log_chars_kept": total.get("log_chars_kept", 0),
            "windows_with_a_user_or_failed_line_shortened_or_dropped": sum(
                1 for c in per if any(c[f"{k}_{s}"] for k in ("user", "user_inherited", "failed")
                                      for s in ("short", "gone"))),
            "outputs_over_budget": total.get("over_budget", 0),
        }
    return report


def regressions(rows: list[dict]) -> dict:
    """Windows where the engine's focus protects fewer user or failed-result lines than the hint as a topic."""
    worse = {"user_whole": 0, "user_present": 0, "failed_whole": 0, "failed_present": 0}
    better = dict(worse)
    for r in rows:
        before, after = r["variants"]["hint_as_topic"], r["variants"]["engine"]
        pairs = {
            "user_whole": (_both(before, "user", "whole"), _both(after, "user", "whole")),
            "user_present": (_both(before, "user", "whole") + _both(before, "user", "short"),
                             _both(after, "user", "whole") + _both(after, "user", "short")),
            "failed_whole": (before["failed_whole"], after["failed_whole"]),
            "failed_present": (before["failed_whole"] + before["failed_short"],
                               after["failed_whole"] + after["failed_short"]),
        }
        for key, (old, new) in pairs.items():
            worse[key] += int(new < old)
            better[key] += int(new > old)
    return {"windows_worse": worse, "windows_better": better}


_REF = re.compile(r"(\[(?:#|t)\d+\]) (user: |← )")
_LIST_HEADINGS = ("## Blocked", "## Errors & Fixes", "## Error Names Seen", "## Relevant Files", "## Commands Run")
# Every form of the count line of a list section (projector._left_out_note), and the one form up to 0.4.5.
_LEFT_OUT = re.compile(r"… (?:Older entries left out(?: to fit the size limit)?: \d+\."
                       r"|Up to \d+ older entries left out(?:\.|; a command below may have run before too\.))")


def _load_projector(checkout: Path, name: str):
    """The projector module of another checkout, under its own module name."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, checkout / "vcc" / "projector.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def inherited_lines(projector, turns: list, kwargs: dict, unfitted: str) -> int:
    """How many of the first log lines of ``unfitted`` (the projection with no budget) are the previous
    summary's: the lines the same projection without ``previous`` does not have. By position, as
    ``bench/proofs.py`` (under_pressure) and ``bench/fit.py`` count them, so a line of these turns whose
    text repeats a line of the previous log is not taken for an inherited one. None when ``older_turns``
    is set: the turns older than the previous summary come first then."""
    if not kwargs.get("previous") or kwargs.get("older_turns"):
        return 0
    alone = projector.project(turns, **dict(kwargs, previous=None, budget_chars=10**9))
    return len(log_lines(projector, unfitted)) - len(log_lines(projector, alone))


def _states(projector, unfitted: str, body: str, inherited: int = 0) -> list[tuple[str, str, str, str]]:
    """(ref, kind, "failed" or "", whole/short) for every user and result line ``body`` prints.

    ``kind`` is "user", "result", or "inherited result" for a result line among the first ``inherited``
    lines of the log of ``unfitted``: those an earlier summary printed (``inherited_lines``)."""
    full = log_lines(projector, unfitted)
    out = []
    for i, (line, state) in enumerate(zip(full, fates(full, log_lines(projector, body), cut_forms(projector)))):
        match = _REF.match(line)
        if match and state != "gone":
            kind = "user" if match.group(2) == "user: " else "inherited result" if i < inherited else "result"
            out.append((match.group(1), kind, "failed" if _FAILED_LINE.match(line) else "", state))
    return out


def _bullets(projector, body: str, heading: str) -> list[str]:
    section = projector.split_sections(body)[1].get(heading, "")
    return [line[2:] for line in section.splitlines() if line.startswith("- ")]


def against_before(old, new, call: dict) -> dict:
    """One captured call: what the older checkout's projector writes (Hermes's hint as the focus, the
    arguments it takes) against what this checkout's engine wrote. Counts only."""
    import inspect

    kwargs = dict(call["kwargs"])
    takes = inspect.signature(old.project).parameters
    old_kwargs = {k: v for k, v in kwargs.items() if k in takes} | {"focus": call["hint"]}
    turns, budget = call["turns"], kwargs["budget_chars"]
    before = old.project(turns, **old_kwargs)
    before_full = old.project(turns, **dict(old_kwargs, budget_chars=10**9))
    after, after_full = call["body"], new.project(turns, **dict(kwargs, budget_chars=10**9))
    previous = kwargs.get("previous") or ""
    was = _states(old, before_full, before, inherited_lines(old, turns, old_kwargs, before_full))
    now = _states(new, after_full, after, inherited_lines(new, turns, kwargs, after_full))
    failed_refs = {(ref, kind) for ref, kind, failed, _ in was + now if kind != "user" and failed}

    def count(states, kind):
        if kind == "user":
            picked = [s for ref, k, _, s in states if k == "user"]
        else:  # a result line that either checkout reads as a failure
            picked = [s for ref, k, _, s in states if k == kind and (ref, k) in failed_refs]
        return {"whole": picked.count("whole"), "present": len(picked)}

    def lost(kind):
        """Lines of ``kind`` the older output printed that this one drops, and printed whole that it cuts,
        each line followed by its message ref."""
        def states(rows):
            return {(ref, k): s for ref, k, _, s in rows
                    if k == kind and (kind == "user" or (ref, k) in failed_refs)}
        old_states, new_states = states(was), states(now)
        return {"dropped": sum(1 for key in old_states if key not in new_states),
                "cut": sum(1 for key, s in old_states.items() if s == "whole" and new_states.get(key) == "short")}

    row = {"budget": budget, "previous": bool(previous)}
    for kind, name in (("user", "user"), ("result", "failed"), ("inherited result", "failed_inherited")):
        row[name] = {"before": count(was, kind), "after": count(now, kind), "lines_lost": lost(kind)}
    row["failed_no_longer_read_as_failed"] = sum(
        1 for ref, k, failed, _ in now if k != "user" and not failed and (ref, k) in failed_refs)
    # Blocked entries the older output printed whole (a blind cut could end inside one).
    full_blocked = set(_bullets(old, before_full, "## Blocked"))
    printed = [b.partition(" — ")[0] for b in _bullets(old, before, "## Blocked") if b in full_blocked]
    listed = {b.partition(" — ")[0] for b in _bullets(new, after, "## Blocked")}
    counted = any(_LEFT_OUT.fullmatch(line.strip())
                  for line in new.split_sections(after)[1].get("## Blocked", "").splitlines())
    others = any(_bullets(new, after, h) for h in _LIST_HEADINGS if h != "## Blocked")
    gone = [key for key in printed if key not in listed]
    row["blocked"] = {"printed_whole_before": len(printed),
                      "left_out_while_other_sections_print": len(gone) if counted and others else 0,
                      "not_listed_for_another_reason": 0 if counted and others else len(gone)}
    row["sections_chars"] = {"before": len(before) - len("\n".join(log_lines(old, before))),
                             "after": len(after) - len("\n".join(log_lines(new, after)))}
    row["over_budget"] = int(len(after) > budget)
    return row


KINDS = ("user", "failed", "failed_inherited")


def before_totals(rows: list[dict]) -> dict:
    """Totals over the windows, and the windows where this checkout keeps fewer than the older one."""
    report: dict = {"windows": len(rows)}
    worse = {f"{kind}_{state}": 0 for kind in KINDS for state in ("whole", "present")}
    better = dict(worse)
    for kind in KINDS:
        for state in ("whole", "present"):
            report[f"{kind}_lines_{state}"] = {side: sum(r[kind][side][state] for r in rows)
                                               for side in ("before", "after")}
    for r in rows:
        for kind in KINDS:
            for state in ("whole", "present"):
                old, now = r[kind]["before"][state], r[kind]["after"][state]
                worse[f"{kind}_{state}"] += int(now < old)
                better[f"{kind}_{state}"] += int(now > old)
    report["windows_worse"] = worse
    report["windows_better"] = better
    report["lines_lost"] = {kind: {how: sum(r[kind]["lines_lost"][how] for r in rows) for how in ("dropped", "cut")}
                            for kind in KINDS}
    # The windows that fail, by position in the input, with their counts (no text).
    report["failing_windows"] = [
        {"window": i, "budget": r["budget"], "previous": r["previous"],
         **{kind: r[kind] for kind in KINDS}, "blocked": r["blocked"], "sections_chars": r["sections_chars"]}
        for i, r in enumerate(rows) if _fails(r)]
    report["failed_results_no_longer_read_as_failed"] = sum(r["failed_no_longer_read_as_failed"] for r in rows)
    report["blocked"] = {key: sum(r["blocked"][key] for r in rows) for key in rows[0]["blocked"]} if rows else {}
    report["sections_chars"] = {side: sum(r["sections_chars"][side] for r in rows) for side in ("before", "after")}
    report["outputs_over_budget"] = sum(r["over_budget"] for r in rows)
    return report


def _fails(row: dict) -> bool:
    """A user line or failed result (of these turns, or printed by the previous summary) that the older
    output printed and this one drops, or printed whole and this one cuts, line by line; a Blocked entry
    left out while another section prints entries; or over the budget. Fewer lines in total is then
    impossible, and a line lost is not hidden by another one kept that the older output did not keep."""
    return bool(row["blocked"]["left_out_while_other_sections_print"] or row["over_budget"] or any(
        row[kind]["lines_lost"][how] for kind in KINDS for how in ("dropped", "cut")))


def _synthetic_windows() -> list[tuple[str, int, list[dict]]]:
    sys.path.insert(0, str(BENCH.parent / "tests"))
    import transcripts as t

    system = {"role": "system", "content": "You are Hermes."}
    return [(f"synthetic-{seed}", SYNTHETIC["context"],
             [system, *t.long_session(120, output_chars=1500, seed=seed), t.user(SYNTHETIC_LAST_TURN)])
            for seed in range(4)]


def run(args) -> int:
    bench = _load_bench()
    bench._setup(Path(args.repo), Path(args.hermes_dir))
    import agent.context_compressor as cc
    import engine as engine_mod
    import projector

    def no_model(*_a, **_k):
        raise AssertionError("bench/focus.py makes no model call")

    cc.call_llm = no_model

    if args.synthetic:
        windows = _synthetic_windows()
    else:
        events = json.loads(Path(args.events).read_text(encoding="utf-8"))
        windows = [(e["sid"], int(e["ctx"]), e["convo"]) for e in events]

    # Hermes's own header, from Hermes's own function: the part of the hint before the first user turn.
    probe = "vccprobe"
    derive = getattr(cc.ContextCompressor, "_derive_auto_focus_topic", None)
    sample = derive([{"role": "user", "content": probe}]) if callable(derive) else None
    hint_prefix = sample[: -len(probe)] if isinstance(sample, str) and sample.endswith(probe) else ""

    old = _load_projector(Path(args.before), "vcc_projector_before") if args.before else None
    rows, before_rows = [], []
    real_project = projector.project
    for sid, ctx, convo in windows:
        options = {"fallback_to_llm": False, **(SYNTHETIC["options"] if args.synthetic else {})}
        eng = engine_mod.VccEngine(config={"context": {"vcc": options}}, config_context_length=ctx)
        eng.update_model(model="bench/local", context_length=ctx)
        eng._session_id = sid
        if args.synthetic:
            eng.tail_token_budget = SYNTHETIC["tail_token_budget"]
        engaged = getattr(eng, "_vcc_engaged", None)
        if callable(engaged) and not engaged():
            raise SystemExit("focus: the engine would hand the summary to a model instead of projecting; refusing to run")
        seen: list[dict] = []
        hints: list = []
        inner = eng._generate_summary

        def generate(turns, focus_topic=None, *a, _inner=inner, **k):
            hints.append(focus_topic)
            return _inner(turns, focus_topic, *a, **k)

        def project(turns, _seen=seen, **kwargs):
            body = real_project(turns, **kwargs)
            _seen.append({"turns": list(turns), "kwargs": kwargs, "body": body})
            return body

        eng._generate_summary = generate
        projector.project = project
        try:
            eng.compress(copy.deepcopy(convo), force=True)
        finally:
            projector.project = real_project
        if eng._vcc_fallbacks or len(seen) != 1 or len(hints) != 1:
            continue  # nothing was projected for this window (too small to compact)
        rows.append(measure(projector, dict(seen[0], hint=hints[0]), hint_prefix))
        if old is not None:
            before_rows.append(against_before(old, projector, dict(seen[0], hint=hints[0])))

    report = totals(rows)
    report["windows_skipped"] = len(windows) - len(rows)
    report["engine_against_hint_as_topic"] = regressions(rows)
    failed = bool(not rows or sum(report[name]["outputs_over_budget"] for name in VARIANTS)
                  or any(report["engine_against_hint_as_topic"]["windows_worse"].values()))
    if old is not None:
        report["against_before"] = before_totals(before_rows)
        ours = report["against_before"]
        failed = failed or bool(ours["failing_windows"])
    print(json.dumps(report, indent=1))
    return 1 if failed else 0


def main() -> int:
    # Before the chdir below: Hermes's bootstrap can restart the script, and finds it through sys.argv[0].
    sys.argv[0] = str(Path(__file__).resolve())
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--events", default=str(DEFAULT_EVENTS), help="frozen windows written by bench/certainty.py freeze")
    ap.add_argument("--hermes-dir", default=os.environ.get("HERMES_AGENT_DIR", "~/.hermes/hermes-agent"))
    ap.add_argument("--repo", default=str(BENCH.parent), help="plugin checkout to measure")
    ap.add_argument("--synthetic", action="store_true", help="use generated sessions (needs no private data)")
    ap.add_argument("--before", help="an older checkout of this plugin to compare the whole change with")
    args = ap.parse_args()
    for name in ("events", "hermes_dir", "repo", "before"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    os.chdir(os.path.expanduser("~"))  # keep Hermes's cwd-sensitive helpers away from the repo
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
