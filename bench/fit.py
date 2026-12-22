"""What a summary still holds after five compactions in a row, measured on generated sessions with no model.

Each session is compacted in five parts, each summary handed to the next as ``previous``, at three budgets.
After the last one the table shows, next to what the whole session has:

* user lines: requests with a line in the log, and those whose line has the full text;
* files and commands that the lists name;
* open failures: calls that failed with no later success, stated in Blocked or by their result in the log;
* other log lines: calls, good results, replies, and failures that were mended since.

What the session has is read from its rows by the reader of ``bench/proofs.py``, not by a projector. And for each
of the five summaries, in the column "broken", where 0 is the only good number:

* a summary over its budget; a heading lost that the same input has with no budget;
* an entry that is not, byte for byte, one the same input has under that heading with no budget;
* a list entry or log line that the size limit took and the count of its section does not have. (What the caps
  of a section leave out is missing in both projections: bench/proofs.py checks that count.)

``--against <checkout>`` (more than once if wanted) prints the same for another version, each on its own chain.

    python3 bench/fit.py [--against <checkout>]

Exit code 1 when something is broken in this checkout. The other versions are only shown.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import re
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
BIG = 10**7  # a budget that never binds
BUDGETS = (8000, 13104, 19660)
COMPACTIONS = 5
STEPS = 300
COLUMNS = ("user lines", "whole", "files", "commands", "open failures", "other log lines", "chars", "broken")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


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


def generated(t) -> dict[str, list[dict]]:
    sessions = load("vcc_bench_sessions", BENCH / "sessions.py")
    out = {"1 step in 8 fails": sessions.failing_session(t, 8, STEPS), "1 step in 4 fails": sessions.failing_session(t, 4, STEPS),
           "30 failures and 45 files": stated_session(t)}
    for msgs in out.values():
        for i, msg in enumerate(msgs):
            msg["_row_id"] = 1000 + i
    return out


# What one summary may not do, against the projection of the same input with no budget

def lists(projector) -> tuple[str, ...]:
    return (projector.BLOCKED_HEADING, projector.FIXES_HEADING, projector.ERROR_NAMES_HEADING,
            projector.FILES_HEADING, projector.COMMANDS_HEADING)


def bullets(section: str) -> list[str]:
    return [line.rstrip() for line in section.splitlines() if line.startswith("- ") and line[2:].strip()]


def left_out(section: str) -> int:
    """How many entries or log lines a section says it does not show."""
    note = re.search(r"^(?:\u2026 )?(?:Up to (\d+) older entries left out|Older entries left out[^:\n]*: (\d+)"
                     r"|Files read or changed with a file tool \((?:up to )?(\d+) older entries omitted\)"
                     r"|(\d+) older log line\(s\) omitted)", section, re.MULTILINE)
    return int(next(group for group in note.groups() if group)) if note else 0


def log_lines(projector, summary: str) -> list[str]:
    log = projector.split_sections(summary)[1].get(projector.LOG_HEADING, "")
    return [line for line in log.splitlines() if re.match(r"\[(?:#|t)\d+\] ", line)]


def entry_counts(projector, body: str, unfitted: str) -> dict:
    """What the size limit did to ``body``, against ``unfitted``: the same input with a budget that never binds."""
    got, full = projector.split_sections(body)[1], projector.split_sections(unfitted)[1]
    out = collections.Counter(headings_lost=sum(1 for heading in full if heading not in got))
    everywhere = {entry for heading in lists(projector) for entry in bullets(full.get(heading, ""))}
    for heading in lists(projector):
        have, shown = (collections.Counter(bullets(part.get(heading, ""))) for part in (full, got))
        strange = shown - have
        gone = sum((have - shown).values())
        out["not_whole_or_not_in_place"] += sum(strange.values())
        out["in_the_wrong_form"] += sum(n for entry, n in strange.items() if entry in everywhere)  # under another heading
        out["entries_gone"] += gone
        counted = left_out(got.get(heading, "")) - left_out(full.get(heading, ""))
        out["gone_without_a_count"] += max(0, gone - max(0, counted))
    gone = len(log_lines(projector, unfitted)) - len(log_lines(projector, body))
    counted = left_out(got.get(projector.LOG_HEADING, "")) - left_out(full.get(projector.LOG_HEADING, ""))
    out["log_lines_not_counted"] = abs(gone - counted)
    return dict(out)


BROKEN = ("over_budget", "headings_lost", "not_whole_or_not_in_place", "gone_without_a_count", "log_lines_not_counted")


# What it still holds

def held(projector, body: str, ledger) -> tuple[dict, dict]:
    """(what the session has, what ``body`` shows of it), by column."""
    sections, log = projector.split_sections(body)[1], log_lines(projector, body)
    lines = {}
    for line in log:
        lines.setdefault(line.partition(" ")[0], []).append(line)
    named = {heading: {entry.rpartition(" \u2014 ")[0] for entry in bullets(sections.get(heading, ""))}
             for heading in (projector.FILES_HEADING, projector.COMMANDS_HEADING)}
    blocked = "\n".join(bullets(sections.get(projector.BLOCKED_HEADING, "")))
    requests = {ref: f"{ref} user: {ledger.norm(text)}" for ref, text, _ in ledger.requests}
    said = [ref for ref in requests if any(line.startswith(f"{ref} user: ") for line in lines.get(ref, ()))]
    still = ledger.open_failures()
    in_log = {key: [ref for e in failures for ref in [e.ref] if any(" ERROR" in line for line in lines.get(ref, ()))]
              for key, failures in still.items()}
    of = {"user lines": len(requests), "whole": len(requests), "files": len(ledger.files), "commands": len(ledger.commands),
          "open failures": len(still), "other log lines": ledger.log_lines - len(requests) - sum(map(len, still.values()))}
    return of, {
        "user lines": len(said), "whole": sum(1 for ref in said if requests[ref] in lines[ref]),
        "files": sum(1 for path in ledger.files if f"- {path}" in named[projector.FILES_HEADING]),
        "commands": sum(1 for command in ledger.commands if f"- `{command}`" in named[projector.COMMANDS_HEADING]),
        "open failures": sum(1 for (tool, target), refs in in_log.items() if refs or f"] {tool} `{target}` \u2014 ERROR" in blocked),
        "other log lines": len(log) - len(said) - sum(map(len, in_log.values())), "chars": len(body)}


def measure(projector, proofs, msgs: list[dict], budget: int) -> tuple[dict, dict, dict]:
    """Five compactions in a row: (what the session has, what the last summary shows, what is broken in any)."""
    summary, broken = None, collections.Counter()
    cuts = proofs.consecutive_cuts(msgs, COMPACTIONS)
    for start, end in zip([0, *cuts], [*cuts, len(msgs)]):
        more = {"session_id": "s", **({"previous": summary} if summary else {})}
        unfitted = projector.project(msgs[start:end], budget_chars=BIG, **more)
        summary = projector.project(msgs[start:end], budget_chars=budget, **more)
        broken.update(entry_counts(projector, summary, unfitted), over_budget=int(len(summary) > budget))
    of, shown = held(projector, summary, proofs.Ledger(projector, msgs))
    faults = {name: broken[name] for name in BROKEN}
    return of, {**shown, "broken": sum(faults.values())}, faults


def run(args) -> int:
    root = Path(args.repo)
    sys.path[:0] = [str(root / "vcc"), str(root / "tests")]
    import projector
    import transcripts

    proofs = load("vcc_bench_proofs", BENCH / "proofs.py")
    versions = {"this checkout": projector}
    for number, checkout in enumerate(args.against or ()):
        folder = Path(checkout).expanduser().resolve()
        versions[folder.name[:24]] = load(f"vcc_projector_{number}", folder / "vcc" / "projector.py")
    failed = []
    print(f"After {COMPACTIONS} compactions in a row, each summary handed to the next:")
    for name, msgs in generated(transcripts).items():
        for budget in BUDGETS:
            print(f"\n{name}, {budget:,} chars".ljust(41) + "".join(f"{column:>16}" for column in COLUMNS))
            rows = {label: measure(version, proofs, msgs, budget) for label, version in versions.items()}
            for label, row in {"the session has": rows["this checkout"][0], **{k: r[1] for k, r in rows.items()}}.items():
                print(f"  {label:<38}" + "".join(f"{row.get(column, ''):>16}" for column in COLUMNS))
            failed += [f"{name}, {budget}: {kind} {n}" for kind, n in rows["this checkout"][2].items() if n]
    print("\nBroken in this checkout: " + ("nothing" if not failed else "\n  ".join(["", *failed])))
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=str(BENCH.parent))
    ap.add_argument("--against", action="append", metavar="CHECKOUT", help="another version to show next to this one")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
