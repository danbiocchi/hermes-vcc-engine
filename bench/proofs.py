"""Deterministic proofs that a vcc compaction invents nothing and loses nothing by reference.

1. Faithfulness of the log: every line of a session log cites a message ``[#N]``. The line is
   checked against that message's raw stored data: the role and tool must match, an exit status
   must equal the recorded exit code, and every excerpt fragment must occur verbatim in the
   message (after the same documented sanitising: control characters, chat markers, whitespace).
   Nothing in a projection can come from anywhere else.
2. The sections in front of the log, against the stored rows (``Ledger``, ``SectionChecker``):
   each Commands Run outcome is the stored exit codes of that command, in order; each Relevant
   Files verb follows from the tool and from whether the stored result failed, and no call on a
   listed file is missing; the Relevant Files count line adds up; each "fixed at [#N]" cites a
   successful result of the same call, after the failure. The expected values are read from the
   rows here, with no projector helper, so a mistake in the projector is not copied into its own
   proof. A result is read only when it is stored as a JSON object or as Hermes's terminal stub.
   Plain text is not read: the projector's guess from error words is not rebuilt, and an entry
   that rests on such a result is counted as not checkable.
3. Negative controls: an invented word spliced into a log line, and one planted error of each
   kind in each section (an outcome flipped, a repeat count changed, a verb removed or swapped, a
   "fixed at" moved to another row, and more). Each must be rejected by the check it targets, or a
   clean pass proves nothing.
4. Compactions in a row: each session projected in three consecutive parts, each summary handed
   to the next as ``previous``, then checked as above against the rows of the whole session and
   compared with one projection of the same turns. This is the projector alone: Hermes's
   redaction, its task snapshot and the sections it appends between compactions are not in it.
5. Under pressure: what the budget fit keeps at 6,000, 8,000 and 13,104 chars (the step of the
   fit reached, user lines and failed-result lines whole, shortened and dropped, headings lost).
   This counts the vcc body only; Hermes adds its own copy of the user turns after it.
6. Reference integrity: every ``[#N]`` in the real summaries stored in ``state.db`` is opened
   with Hermes's own ``session_search`` tool (on a snapshot copy of the database) and must
   come back as the original message.

``--synthetic`` runs 1 to 5 on generated transcripts and needs nothing but this repo. Without it,
1 to 5 run on the frozen bench corpus and 6 on every vcc summary in the database. ``--windows``
runs 2 and 5 on the frozen compaction windows of ``bench/certainty.py`` instead (``events.json`` in
its folder, ``VCC_CERTAINTY_DIR`` or ``~/.cache/hermes-vcc-engine/certainty``; or name a file), through the real
``compress()`` on a throwaway ``HERMES_HOME`` with the summary model call replaced by a function
that raises. Aggregate numbers and ``[#N]`` ids only are printed; no transcript text leaves this
machine.

    python3 bench/proofs.py --synthetic
    ~/.hermes/tools/python-*/bin/python3 -I bench/proofs.py
    ~/.hermes/tools/python-*/bin/python3 -I bench/proofs.py --windows

Exit code 1 when a log line is not verified, when a planted error is not rejected, and with
``--synthetic`` also when a kind of planted error found no entry to be planted in or when a
section entry or a log line of a generated session does not match its rows, in one projection or
in three in a row. These are the keys of ``checked_by_the_exit_code`` in the report. Everything
else is a report and not a check: the section counts on private data, the generated session with
two commands that are printed alike (a known defect, ``known_defects``), the comparison with one
projection and the numbers under pressure. ``--windows`` fails only when no window was projected.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sqlite3
import statistics
import sys
import tempfile
from pathlib import Path

LINE_USER = re.compile(r"^\[#(\d+)\] (user|assistant): (.*)$")
LINE_CALL = re.compile(r"^\[#(\d+)\] → (\S+?)(?:: `(.*)`)?$")
# A failed result with no output is written "... ERROR exit 1: " with an empty excerpt. The space
# is gone where the line ends a section or was read back from an earlier summary.
LINE_RESULT = re.compile(r"^\[#(\d+)\] ← (\S+) (exit -?\d+|ok|ERROR exit -?\d+|ERROR)(?::(?: (.*))?)?$")
REF = re.compile(r"\[#(\d+)\]")
# Hermes's one-line stub for a pruned terminal result, in every form up to v0.23.6: "1 line output",
# " | last: <last output line>" after a failed command, and the path of the archived original.
# The same pattern as vcc/projector.py:_TERMINAL_STUB_RE (a test compares the two): the command is at
# most 80 chars and matched lazily, so a last output line that ends in stub wording is not read as
# the command's own exit code.
TERMINAL_STUB = re.compile(
    r"\[terminal\] ran `.{0,80}?` -> exit (?!0, \d+ lines? output \| last: )(-?\d+), \d+ lines? output"
    r"(?: \| last: [^\n]*?)?(?: \u2014 full result: \S*cache/pruned/[A-Za-z0-9_.-]+)?",
    re.DOTALL,
)
TERMINAL_STUB_MAX = 2000
# Hermes's Skill Safety Rule after a pruned row, read past as the projector does (_SKILL_SAFETY_SEP there).
SKILL_SAFETY_SEP = "\n\n## Skill Safety Rule\n"


def _stub(text: str):
    """The match of Hermes's terminal stub in ``text``, without a Skill Safety Rule after it, or None."""
    if len(text) > TERMINAL_STUB_MAX:
        return None
    return TERMINAL_STUB.fullmatch((text.rpartition(SKILL_SAFETY_SEP)[0] or text).strip())


# Refs the projector itself writes start a log line or bullet. A [#N] anywhere else is quoted text
# (for example a summary pasted into the chat) and points wherever its author meant.
OWN_REF = re.compile(r"(?m)^(?:- )?\[#(\d+)\]")
ALNUM_RUN = re.compile(r"[A-Za-z0-9]{2,}")

# The wording of the sections in front of the log, written out here on purpose. The section checks
# call no projector helper for it. From the projector they take clean(), to print a call's target the
# way an entry prints it, content_text() and split_sections().
DASH = "\u2014"
SEP = f" {DASH} "
CUT_MARK = "… then "  # older runs of the command are not shown
NO_RESULT = "no result recorded"
MAX_OUTCOME_GROUPS = 4  # a cut is made only when a command has more groups of runs than this
SHOWN_CHARS = 160  # a call's target is printed in at most this many chars
SHELL_TOOLS = ("terminal", "shell", "bash", "run_command")
PROCESS_TOOLS = ("process_manage", "process")
BACKGROUND_STARTED = "Background process started"
SESSION_ID = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
TARGET_KEYS = ("command", "cmd", "path", "file_path", "pattern", "query", "url", "urls", "name",
               "action", "code", "questions", "question", "queries", "names", "prompt")
PATH_KEYS = ("path", "file_path", "filepath", "filename", "target_file", "file")
FILE_VERBS = {"read_file": "read", "write_file": "written", "patch": "patched", "edit_file": "edited",
              "search_files": "searched", "delete_file": "deleted"}
VERB_WORDS = {"written": "written (created or overwritten)", "patched": "modified (patched)",
              "edited": "modified (edited)"}
FAILED_WORDS = {"read": "read failed", "written": "write failed (not written)",
                "patched": "patch failed (not modified)", "edited": "edit failed (not modified)",
                "searched": "search failed", "deleted": "delete failed (not deleted)"}
WORD_VERBS = {word: verb for verb, word in VERB_WORDS.items()}
FAILED_VERBS = {word: verb for verb, word in FAILED_WORDS.items()}
STARTED = "started in the background"
OUTCOME_GROUP = re.compile(
    r"(no result recorded|ran \(no exit code\)|started in the background|killed"
    r"|(?:succeeded|failed)(?: \(exit (?:-?\d{1,18}|True|False)\))?)"
    r"(?: \(([1-9]\d{0,8}) times\))?"
)
FIX_ENTRY = re.compile(r"(\[(?:#|t)\d+\]) (\S+) `([^`]*)` \u2014 (.*) → fixed at (\[(?:#|t)\d+\])", re.DOTALL)
# A fix the projector knows from a previous summary's lists only, which name no message.
FIXED_LATER = re.compile(r"(\[(?:#|t)\d+\]) (\S+) `([^`]*)` \u2014 (.*) → fixed later \(message id not kept\)", re.DOTALL)
FILES_EVERY = ("Every file read or changed with a file tool in this part of the session (a failed "
               "attempt says so); terminal commands may have touched others.")
FILES_OMITTED = re.compile(r"Files read or changed with a file tool \((up to )?(\d{1,9}) older entries omitted\)\.")
# Every form of the count line of a list section (projector._left_out_note), and the one form up to 0.4.5.
LEFT_OUT = re.compile(
    r"… (?:Older entries left out(?: to fit the size limit)?: (\d{1,9})\."
    r"|Up to (\d{1,9}) older entries left out(?:\.|; a command below may have run before too\.))")
LINES_OMITTED = re.compile(r"… \d{1,9} more line\(s\) omitted; use session_search to read them\.")
SECTIONS_LEFT_OUT = "… Sections left out to fit the size limit:"
USER_LINE = re.compile(r"\[(?:#|t)\d+\] user: ")
FAILED_LINE = re.compile(r"\[(?:#|t)\d+\] ← \S+ ERROR")
BIG = 10**7  # a budget that never binds
GATE_BUDGETS = (6000, 23592)
PRESSURE_BUDGETS = (6000, 8000, 13104)  # the engine's minimum, and the median budget of the frozen real windows

# What a section entry is counted as.
VERIFIED = "verified"
MISMATCHED = "mismatched"
NOT_IN_FORM = "not_in_form"  # not an entry as the projector writes them under this heading
NOT_CHECKABLE = "not_checkable"  # rests on a result that is not stored as a JSON object or a terminal stub
SEVERAL = "stands_for_several_commands"  # two or more different commands are printed alike after the 160-char cut
OTHER_ARGS = "same_target_other_arguments"  # the fix is a call on the same target with other arguments
PRINTED_ALIKE = "fixed_by_another_command_printed_alike"  # the fix is a different call that is printed the same
# The section says an earlier compaction left entries out, and this entry was listed again after
# that: its older runs, or a verb, were in the entry that went. Not an error, and counted.
LEFT_OUT_EARLIER = "partly_in_an_entry_left_out_earlier"
SECTION_COUNTS = {
    "commands": (VERIFIED, MISMATCHED, NOT_IN_FORM, NOT_CHECKABLE, SEVERAL, LEFT_OUT_EARLIER),
    "files": (VERIFIED, MISMATCHED, NOT_CHECKABLE, LEFT_OUT_EARLIER),
    "files_note": (VERIFIED, MISMATCHED, NOT_IN_FORM),
    "fixes": (VERIFIED, MISMATCHED, PRINTED_ALIKE, NOT_IN_FORM, NOT_CHECKABLE, OTHER_ARGS),
}
ALARMS = (MISMATCHED, NOT_IN_FORM, PRINTED_ALIKE)  # an entry says what the rows do not, or is no entry of its heading



def _code_dir(repo: Path) -> Path:
    """Where the plugin's modules live: ``vcc/`` from 0.4.1, the checkout root before that."""
    return repo / "vcc" if (repo / "vcc" / "engine.py").is_file() else repo


def _setup(repo: Path, hermes_dir: Path, hermes: bool = True) -> bool:
    """Put the plugin on the path, and Hermes too when it is wanted and available.

    The faithfulness, negative-control and retention proofs need only ``projector``, so they
    run anywhere (CI included). Reference integrity needs Hermes's ``session_search`` and a
    real ``state.db``; the caller skips it when this returns False.
    """
    sys.path.insert(0, str(_code_dir(repo)))
    if not hermes or not (hermes_dir / "agent" / "context_compressor.py").is_file():
        return False
    sys.path.insert(0, str(hermes_dir))
    try:
        import hermes_bootstrap  # noqa: F401
    except ImportError:
        return False
    return True


def _values(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _values(v)] + [str(k) for k in obj]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in _values(v)]
    return [] if obj is None else [str(obj)]


class Checker:
    def __init__(self, projector):
        self.p = projector
        self.lines = 0
        self.verified = 0
        self.failures: list[str] = []

    def norm(self, text: str) -> str:
        return self.p.clean(text or "", 10**9)

    def _leaves_and_compositions(self, obj) -> list[str]:
        """Atomic string leaves of ``obj`` plus the projector's own ``_stringify`` of it and
        of each value: the exact composed forms (``", ".join`` of a list, ``key=value`` of a
        dict) that the projector can place in an excerpt."""
        out = _values(obj) + [self.p._stringify(obj)]
        if isinstance(obj, dict):
            out += [self.p._stringify(v) for v in obj.values()]
        return out

    def all_text(self, message: dict) -> str:
        """Everything the stored message contains, normalized the way clean() normalizes an
        excerpt. A fragment that occurs here came from this message and nowhere else."""
        parts = [self.p.content_text(message.get("content"))]
        raw = message.get("content")
        if isinstance(raw, str) and raw.lstrip().startswith("{"):
            try:
                parts += self._leaves_and_compositions(json.loads(raw))
            except ValueError:
                pass
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            parts.append(fn.get("name") or "")
            try:
                parts += self._leaves_and_compositions(json.loads(fn.get("arguments") or "{}"))
            except (ValueError, TypeError):
                pass
        return self.norm(" ".join(p for p in parts if p))

    def fragments_in(self, excerpt: str, source: str) -> bool:
        """Faithfulness test: every alphanumeric run (>= 2 chars) in the excerpt occurs verbatim
        in the cited message's own text. The projector only ever copies contiguous spans of a
        message and joins them with punctuation it inserts (``:``, ``-``, spaces, repetition),
        so a real excerpt's every word is in the message; a fabricated word would not be. Robust
        to the projector's own composition (list ``, ``-joins, ``detail + body`` duplication,
        ``…`` elision) without reconstructing it."""
        return all(run in source for run in ALNUM_RUN.findall(excerpt))

    def check_log(self, summary: str, messages_by_id: dict[int, dict], label: str) -> None:
        log = self.p.split_sections(summary)[1].get(self.p.LOG_HEADING, "")
        for line in log.splitlines():
            if not line.startswith("[#"):
                continue
            self.lines += 1
            kind, ok = self._check_line(line, messages_by_id)
            if ok:
                self.verified += 1
            elif len(self.failures) < 40:
                ref = (REF.match(line) or [None, "?"])[1] if REF.match(line) else "?"
                self.failures.append(f"{label} [#{ref}] {kind}")  # identifier only, never content

    def _check_line(self, line: str, by_id: dict[int, dict]) -> tuple[str, bool]:
        """Return (line-kind, verified). Verified means role/tool/exit-code match the cited
        message AND every excerpt fragment occurs in that message's own stored text."""
        m = LINE_USER.match(line)
        if m:
            msg = by_id.get(int(m.group(1)))
            if not msg or msg.get("role") != m.group(2):
                return m.group(2), False
            text = self.p.content_text(msg.get("content"))
            if m.group(2) == "assistant":
                text = self.p.strip_think(text)
            return m.group(2), self.fragments_in(m.group(3), self.norm(text))
        m = LINE_CALL.match(line)
        if m:
            msg = by_id.get(int(m.group(1)))
            if not msg or msg.get("role") != "assistant":
                return "call", False
            if not any((tc.get("function") or {}).get("name") == m.group(2) for tc in msg.get("tool_calls") or []):
                return "call", False
            return "call", m.group(3) is None or self.fragments_in(m.group(3), self.all_text(msg))
        m = LINE_RESULT.match(line)
        if m:
            msg = by_id.get(int(m.group(1)))
            if not msg or msg.get("role") != "tool":
                return "result", False
            raw = self.p.content_text(msg.get("content"))
            try:
                data = json.loads(raw) if raw.lstrip().startswith("{") else None
            except ValueError:
                data = None
            code = re.search(r"-?\d+", m.group(3))
            if code and isinstance(data, dict) and isinstance(data.get("exit_code"), int):
                if int(code.group(0)) != data["exit_code"]:
                    return "result", False
            # Hermes's pruned terminal stub carries the exit code in words; the status must agree.
            stub = _stub(raw)
            if stub and (int(code.group(0)) if code else 0) != int(stub.group(1)):
                return "result", False
            return "result", m.group(4) is None or self.fragments_in(m.group(4), self.all_text(msg))
        return "unparsed", False


# --------------------------------------------------------------------------------------
# The sections in front of the log, against the stored rows
# --------------------------------------------------------------------------------------


def _not_an_error(data: dict) -> bool:
    """Whether Hermes's terminal tool says the result's non-zero exit code is not an error
    (``exit_code_meaning``: grep with no match, diff with a difference, a false test)."""
    meaning = data.get("exit_code_meaning")
    return isinstance(meaning, str) and "not an error" in meaning


class _Answer:
    """A stored tool result, as far as the row itself says what happened.

    Hermes's tools answer with a JSON object and report a failure in it: a non-empty ``error``,
    ``success: false`` or a non-zero ``exit_code``, unless Hermes's ``exit_code_meaning`` says that
    code is "not an error" (a search with no match, say). A result that Hermes pruned is its one-line
    terminal stub, which holds the exit code. Any other text says nothing here (``known`` stays
    False), whatever words it contains."""

    def __init__(self, ref: str, index: int, text: str):
        self.ref, self.index = ref, index
        self.data: dict | None = None  # the result as a JSON object, when it is stored as one
        self.known = False  # the row says whether the call failed
        self.flagged = False  # a non-empty "error", or "success": false
        self.failed = False
        self.exit_code: int | None = None
        if text.lstrip().startswith("{"):
            try:
                parsed = json.loads(text)
            except (ValueError, RecursionError):
                return
            if not isinstance(parsed, dict):
                return
            self.data = parsed
            code = parsed.get("exit_code")
            if isinstance(code, bool):
                return  # not an exit code: nothing is derived from this row
            self.exit_code = code if isinstance(code, int) else None
            self.flagged = parsed.get("error") not in (None, "", False, [], {}) or parsed.get("success") is False
            self.failed = self.flagged or (self.exit_code not in (None, 0) and not _not_an_error(parsed))
            self.known = True
            return
        stub = _stub(text)
        if stub:
            self.exit_code = int(stub.group(1))
            self.failed = self.exit_code != 0
            self.known = True

    def session(self) -> str:
        """The background session a shell result puts its command in, or ""."""
        data = self.data
        if data is None or not self.known or self.failed:
            return ""
        sid = data.get("session_id")
        if not isinstance(sid, str) or not SESSION_ID.fullmatch(sid):
            return ""
        if data.get("output") == BACKGROUND_STARTED and self.exit_code == 0 and "pid" in data:
            return sid
        if data.get("exit_code") is None and data.get("status") == "yielded_to_background":
            return sid
        return ""

    def run(self) -> str | None:
        """How Commands Run words this result of a shell call, or None when the row does not say."""
        if not self.known:
            return None
        data = self.data or {}
        if self.session() and data.get("output") == BACKGROUND_STARTED and self.exit_code == 0:
            return STARTED
        if self.exit_code is None:
            return "failed" if self.failed else "ran (no exit code)"
        return f"{'failed' if self.failed else 'succeeded'} (exit {self.exit_code})"

    def process_end(self) -> str:
        """How a process result says its process ended, or "". Only an exit or a kill is an end."""
        data = self.data
        if data is None or not self.known or self.flagged:
            return ""
        if data.get("status") == "killed":
            return "killed"
        if data.get("status") not in ("exited", "already_exited") or self.exit_code is None:
            return ""
        if data.get("completion_reason") == "killed":
            return "killed"
        return "succeeded (exit 0)" if self.exit_code == 0 else f"failed (exit {self.exit_code})"


class _ToolCall:
    def __init__(self, ref: str, index: int, name: str, args: dict, target: str, whole: str, shown: str):
        self.ref, self.index, self.name, self.args = ref, index, name, args
        self.target = target  # as stored
        self.whole = whole  # cleaned as the projector cleans it (whitespace, control characters), not cut
        self.shown = shown  # as an entry prints it: cleaned and cut to 160 chars
        self.answer: _Answer | None = None


def _as_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ", ".join(_as_text(v) for v in value[:8])
    if isinstance(value, dict):
        return " ".join(f"{k}={_as_text(v)}" for k, v in list(value.items())[:6])
    return "" if value is None else str(value)


def _target(name: str, args: dict) -> str:
    """What a call is named by: its first argument from ``TARGET_KEYS``, in full."""
    target = ""
    for key in TARGET_KEYS:
        if args.get(key):
            target = _as_text(args[key])
            if key == "pattern" and args.get("path"):
                target = f"{target} in {_as_text(args['path'])}"
            break
    if not target:
        target = next((v for v in args.values() if isinstance(v, str) and v.strip()), "")
    if name in PROCESS_TOOLS:
        action, sid = args.get("action"), args.get("session_id")
        if isinstance(action, str) and action.strip() and type(sid) in (str, int) and str(sid).strip():
            target = f"{action} {sid}"
    return target


class Ledger:
    """What the stored rows of a transcript say, for the section checks.

    Built in message order. A result belongs to the latest call with its id that has no result
    yet: ids are reused within a session, so a map from id to call would pair them wrongly.

    ``cuts`` are the indexes where a new compaction starts, for a summary of compactions in a row.
    A background start is known only in its own compaction, as it is to the projector: an exit
    reported in a later one leaves the run as it was printed, "started in the background"."""

    def __init__(self, projector, messages, cuts=()):
        self.calls: dict[str, list[_ToolCall]] = {}  # ref of an assistant row -> its calls
        self.answers: dict[str, tuple[_ToolCall | None, _Answer]] = {}  # ref of a tool row -> (its call, the result)
        # command as printed -> its calls, and its runs in the order the results came (None: the row does not say)
        self.commands: dict[str, dict] = {}
        self.files: dict[str, dict[str, set[str]]] = {}  # path -> {action: {"ok", "failed", "unknown"}}
        self.ends: dict[str, tuple[_ToolCall, str]] = {}  # ref of a process result -> (the shell call it ends, how)
        self.last_row = 0
        cuts = set(cuts)
        background: dict[str, list] = {}  # session id -> [shell call, place among the command's runs, ended]
        waiting: dict[str, _ToolCall] = {}
        every: list[_ToolCall] = []
        for index, msg in enumerate(messages):
            if index in cuts:
                background = {}
            if not isinstance(msg, dict):
                continue
            row = msg.get("_row_id")
            has_row = isinstance(row, int) and not isinstance(row, bool) and row > 0
            ref = f"[#{row}]" if has_row else f"[t{index}]"
            if has_row:
                self.last_row = max(self.last_row, row)
            if msg.get("role") == "assistant":
                for tc in msg.get("tool_calls") or ():
                    call = self._call(projector, tc, ref, index)
                    if call is None:
                        continue
                    every.append(call)
                    self.calls.setdefault(ref, []).append(call)
                    if call.name in SHELL_TOOLS and call.shown:
                        self.commands.setdefault(call.shown, {"calls": [], "runs": []})["calls"].append(call)
                    if isinstance(tc.get("id"), str) and tc["id"]:
                        waiting[tc["id"]] = call
            elif msg.get("role") == "tool":
                tc_id = msg.get("tool_call_id")
                call = waiting.pop(tc_id, None) if isinstance(tc_id, str) else None
                answer = _Answer(ref, index, projector.content_text(msg.get("content")))
                self.answers[ref] = (call, answer)
                name = str((call.name if call else None) or msg.get("tool_name") or msg.get("name") or "tool")
                if call is not None:
                    call.answer = answer
                if answer.data is not None:  # files the result itself names
                    verb = FILE_VERBS.get(name)
                    for key in ("files_modified", "resolved_path"):
                        value = answer.data.get(key)
                        named = [value] if isinstance(value, str) else value[:20] if isinstance(value, list) else []
                        for path in named:
                            if isinstance(path, str) and path:
                                if not answer.known:
                                    self._file(path, verb or "touched", "unknown")
                                elif answer.failed:
                                    self._file(path, verb or name, "failed")
                                else:
                                    self._file(path, verb or "touched", "ok")
                if call is None:
                    continue
                if call.name in SHELL_TOOLS and call.shown:
                    runs = self.commands[call.shown]["runs"]
                    sid = answer.session()
                    if sid and sid not in background:
                        background[sid] = [call, len(runs), False]
                    runs.append(answer.run())
                elif call.name in PROCESS_TOOLS:
                    end = answer.process_end()
                    if end:
                        given = call.args.get("session_id")
                        given = str(given).strip() if type(given) in (str, int) else ""
                        process = background.get(given)
                        if process is not None and not process[2]:  # one process has one end: the first report
                            process[2] = True
                            self.commands[process[0].shown]["runs"][process[1]] = end
                            self.ends[ref] = (process[0], end)
        for call in every:
            answer = call.answer
            state = "unknown" if answer is None or not answer.known else "failed" if answer.failed else "ok"
            for key in PATH_KEYS:
                value = call.args.get(key)
                if isinstance(value, str) and value.strip() and len(value) < 512 and "\n" not in value:
                    self._file(value.strip(), FILE_VERBS.get(call.name, call.name), state)

    @staticmethod
    def _call(projector, tc, ref: str, index: int) -> _ToolCall | None:
        if not isinstance(tc, dict):
            return None
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            return None
        args = fn.get("arguments", fn.get("input"))
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.lstrip().startswith("{") else {}
            except (ValueError, RecursionError):
                args = {}
        if not isinstance(args, dict):
            args = {}
        target = _target(name, args)
        return _ToolCall(ref, index, name, args, target, projector.clean(target, BIG), projector.clean(target, SHOWN_CHARS))

    def _file(self, path: str, action: str, state: str) -> None:
        self.files.setdefault(path, {}).setdefault(action, set()).add(state)


def _read_outcome(text: str):
    """(older runs are not shown, [(run, times in a row)]) of a Commands Run outcome, or None."""
    cut = text.startswith(CUT_MARK)
    groups = []
    for part in (text[len(CUT_MARK):] if cut else text).split(", then "):
        match = OUTCOME_GROUP.fullmatch(part)
        if match is None:
            return None
        groups.append((match.group(1), int(match.group(2) or 1)))
    return cut, groups


def _write_outcome(cut: bool, groups) -> str:
    text = ", then ".join(f"{run} ({times} times)" if times > 1 else run for run, times in groups)
    return CUT_MARK + text if cut else text


def _collapse(groups) -> list[tuple[str, int]]:
    """Equal runs in a row as one group. "no result recorded" stands for no run."""
    out: list[tuple[str, int]] = []
    for run, times in groups:
        if run == NO_RESULT:
            continue
        if out and out[-1][0] == run:
            out[-1] = (run, out[-1][1] + times)
        else:
            out.append((run, times))
    return out


def _outcome_matches(cut: bool, groups, runs) -> bool:
    """Whether a printed outcome is the stored runs, in order.

    Without the mark of a cut it is all of them. With the mark it is the last groups of them: at
    least one older group is not shown, the first group shown is whole, and four or more groups are
    printed (a cut is made only above four)."""
    printed, stored = _collapse(groups), _collapse((run, 1) for run in runs)
    if not cut:
        return printed == stored
    return len(groups) >= MAX_OUTCOME_GROUPS and 0 < len(printed) < len(stored) and stored[-len(printed):] == printed


def _newest_runs(groups, runs) -> bool:
    """Whether a printed outcome is the newest of the stored runs and no more: older runs are missing."""
    printed, stored = _collapse(groups), _collapse((run, 1) for run in runs)
    if not printed or len(printed) > len(stored) or printed == stored:
        return False
    first = stored[-len(printed)]
    return stored[len(stored) - len(printed) + 1:] == printed[1:] and first[0] == printed[0][0] and first[1] >= printed[0][1]


def _read_verb(word: str) -> tuple[str, bool]:
    """(the action, it is the failed form) of one word of a Relevant Files entry."""
    if word in FAILED_VERBS:
        return FAILED_VERBS[word], True
    if word.endswith(" failed"):
        return word[: -len(" failed")], True
    return WORD_VERBS.get(word, word), False


def _entry_lines(body: str) -> list[str]:
    return [line for line in body.splitlines() if line.startswith("- ") and line[2:].strip()]


class _Entry:
    def __init__(self, line: str, verdicts: list[str], detail: dict | None = None):
        self.line, self.verdicts, self.detail = line, verdicts, detail or {}


class SectionChecker:
    """Counts the entries of Commands Run, Relevant Files and Errors & Fixes that match the stored rows."""

    def __init__(self, projector):
        self.p = projector
        self.counts = {name: dict.fromkeys(kinds, 0) for name, kinds in SECTION_COUNTS.items()}
        self.failures: list[str] = []

    def alarms(self, section: str | None = None) -> int:
        """Entries that say something the rows do not, or that are not entries of their heading."""
        return sum(self.counts[name].get(kind, 0) for name in ([section] if section else self.counts) for kind in ALARMS)

    def report(self) -> dict:
        out = {}
        for name, counts in self.counts.items():
            unread = sum(counts.get(kind, 0) for kind in (NOT_CHECKABLE, NOT_IN_FORM, SEVERAL))
            out[name] = {"entries": sum(counts.values()), "checked": sum(counts.values()) - unread, **counts}
        return out

    def check(self, summary: str, ledger: Ledger, label: str = "") -> dict[str, list[_Entry]]:
        sections = self.p.split_sections(summary)[1]
        files = sections.get(self.p.FILES_HEADING, "")
        found = {
            "commands": self._commands(sections.get(self.p.COMMANDS_HEADING, ""), ledger),
            "files": self._files(files, ledger),
            "files_note": self._files_note(files, ledger),
            "fixes": self._fixes(sections.get(self.p.FIXES_HEADING, ""), ledger),
        }
        for name, entries in found.items():
            for number, entry in enumerate(entries, 1):
                for verdict in entry.verdicts:
                    self.counts[name][verdict] += 1
                    if verdict in ALARMS and len(self.failures) < 40:
                        self.failures.append(f"{label} {name} entry {number}: {verdict}")  # a position, never content
        return found

    def _commands(self, body: str, ledger: Ledger) -> list[_Entry]:
        out = []
        left_out = any(LEFT_OUT.fullmatch(line.strip()) for line in body.splitlines())
        for line in _entry_lines(body):
            text = line[2:].strip()
            shown, sep, outcome = text[1:].partition("`" + SEP) if text.startswith("`") else ("", "", "")
            read = _read_outcome(outcome) if sep else None
            if read is None:
                out.append(_Entry(line, [NOT_IN_FORM]))
                continue
            cut, groups = read
            facts = ledger.commands.get(shown)
            if facts is None:
                verdict = MISMATCHED  # no shell call is printed this way
            elif len({call.whole for call in facts["calls"]}) > 1:
                verdict = SEVERAL  # they differ in the part the cut removes
            elif any(run is None for run in facts["runs"]):
                verdict = NOT_CHECKABLE
            elif _outcome_matches(cut, groups, facts["runs"]):
                verdict = VERIFIED
            elif left_out and not cut and _newest_runs(groups, facts["runs"]):
                verdict = LEFT_OUT_EARLIER  # left out of the section by an earlier compaction, then run again
            else:
                verdict = MISMATCHED
            out.append(_Entry(line, [verdict], {"head": f"`{shown}`{SEP}", "cut": cut, "groups": groups,
                                                "left_out": left_out}))
        return out

    def _files(self, body: str, ledger: Ledger) -> list[_Entry]:
        """Two ways: every verb printed has a call behind it in the form the row gives, and every
        call on the file shows in one form. A file shows the failed form of an action until the
        action succeeds on it, and never both."""
        out = []
        note = next((ln.strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("- ")), "")
        omitted = FILES_OMITTED.fullmatch(note)
        left_out = bool(omitted and omitted.group(1))  # "up to": an earlier compaction left entries out
        for line in _entry_lines(body):
            text = line[2:].strip()
            path, sep, verbs = text.rpartition(SEP)
            if not sep:
                path, verbs = text, ""
            words = [word.strip() for word in verbs.split(";") if word.strip()]
            shown: dict[str, set[bool]] = {}
            for word in words:
                action, failed = _read_verb(word)
                shown.setdefault(action, set()).add(failed)
            stored = ledger.files.get(path)
            if stored is None:
                out.append(_Entry(line, [MISMATCHED]))  # no call names this file
                continue
            pairs = {}
            for action in dict.fromkeys([*stored, *shown]):
                states, forms = stored.get(action, ()), shown.get(action, set())
                if states and not forms and left_out:
                    pairs[action] = LEFT_OUT_EARLIER  # the file was left out with this verb, then touched again
                elif not states or len(forms) != 1:
                    pairs[action] = MISMATCHED  # a verb with no call, a call with no verb, or both forms
                elif "ok" in states:
                    pairs[action] = VERIFIED if forms == {False} else MISMATCHED
                elif "unknown" in states:
                    pairs[action] = NOT_CHECKABLE
                else:
                    pairs[action] = VERIFIED if forms == {True} else MISMATCHED
            out.append(_Entry(line, list(pairs.values()), {"path": path, "words": words, "pairs": pairs,
                                                         "left_out": left_out}))
        return out

    def _files_note(self, body: str, ledger: Ledger) -> list[_Entry]:
        """The line under the heading: "Every file", or how many entries are not listed."""
        if not body.strip():
            return []
        line = next((ln for ln in body.splitlines() if ln.strip() and not ln.startswith("- ")), "")
        listed, touched = len(_entry_lines(body)), len(ledger.files)
        omitted = FILES_OMITTED.fullmatch(line.strip())
        if line.strip() == FILES_EVERY:
            verdict = VERIFIED if listed == touched else MISMATCHED
        elif omitted is None:
            verdict = NOT_IN_FORM
        elif omitted.group(1):  # "up to": a file that was left out and is touched again is listed again
            verdict = VERIFIED if listed <= touched <= listed + int(omitted.group(2)) else MISMATCHED
        else:
            verdict = VERIFIED if listed + int(omitted.group(2)) == touched else MISMATCHED
        return [_Entry(line, [verdict], {"omitted": omitted, "all_listed": listed == touched})]

    def _fixes(self, body: str, ledger: Ledger) -> list[_Entry]:
        """"<failed call> ... fixed at [#N]": the call failed, and row N is a later successful result
        of a call with the same tool, the same target in full and the same arguments. A call on the
        same target with other arguments (another patch to the same file) is counted on its own."""
        out = []
        for line in _entry_lines(body):
            match = FIX_ENTRY.fullmatch(line[2:].strip())
            later = FIXED_LATER.fullmatch(line[2:].strip()) if match is None else None
            if later is not None:
                out.append(self._fixed_later(line, later.groups()[:3], ledger))
                continue
            if match is None:
                out.append(_Entry(line, [NOT_IN_FORM]))
                continue
            where, tool, shown, _, fix_ref = match.groups()
            # The failure: a call in row ``where`` (a background failure is filed under its process call).
            failures = []  # (call, where its failure is stored, the row says so)
            for call in ledger.calls.get(where, ()):
                if call.name == tool and call.shown == shown:
                    answer = call.answer
                    if answer is None or not answer.known:
                        failures.append((call, call.index if answer is None else answer.index, None))
                    else:
                        failures.append((call, answer.index, answer.failed))
            detail = {"head": line[: line.rindex(fix_ref)], "tool": tool, "failures": [f for f in failures if f[2]]}
            if not detail["failures"]:
                verdict = NOT_CHECKABLE if any(f[2] is None for f in failures) else MISMATCHED
                out.append(_Entry(line, [verdict], detail))
                continue
            got = ledger.answers.get(fix_ref)
            fixer, answer = got if got else (None, None)
            end = ledger.ends.get(fix_ref)
            if end and end[1] == "succeeded (exit 0)":
                fixer = end[0]  # the exit 0 of the command's background run
            elif answer is not None and fixer is not None and not answer.known:
                out.append(_Entry(line, [NOT_CHECKABLE], detail))
                continue
            elif answer is None or fixer is None or answer.failed or answer.session():
                fixer = None  # not a result, a result with no call, a failure, or only a start
            verdict = MISMATCHED
            for call, index, _ in detail["failures"]:
                if fixer is None or answer.index <= index or fixer.name != call.name:
                    continue
                if fixer.whole != call.whole:
                    if fixer.shown == call.shown and verdict == MISMATCHED:
                        verdict = PRINTED_ALIKE
                    continue
                if fixer.args == call.args:
                    verdict = VERIFIED
                    break
                verdict = OTHER_ARGS
            out.append(_Entry(line, [verdict], detail))
        return out

    @staticmethod
    def _fixed_later(line: str, parts: tuple[str, str, str], ledger: Ledger) -> _Entry:
        """"<failed call> ... fixed later (message id not kept)": the call failed, and a later result of a
        call with the same tool, the same target in full and the same arguments succeeded."""
        where, tool, shown = parts
        failures = [(call, call.answer.index) for call in ledger.calls.get(where, ())
                    if call.name == tool and call.shown == shown and call.answer is not None
                    and call.answer.known and call.answer.failed]
        if not failures:
            return _Entry(line, [MISMATCHED], {"tool": tool})
        verdict = MISMATCHED
        for fixer, answer in ledger.answers.values():
            if fixer is None or not answer.known or answer.failed or answer.session():
                continue
            if any(fixer.name == call.name and fixer.whole == call.whole and fixer.args == call.args
                   and answer.index > index for call, index in failures):
                verdict = VERIFIED
                break
        return _Entry(line, [verdict], {"tool": tool})

# One planted error per kind and summary. Each must raise the count of its own check.


def _change_run(entry: _Entry, pick, change) -> str | None:
    groups = list(entry.detail["groups"])
    place = next((i for i, (run, times) in enumerate(groups) if pick(run, times)), None)
    if place is None:
        return None
    groups[place:place + 1] = change(*groups[place])
    return f"- {entry.detail['head']}{_write_outcome(entry.detail['cut'], groups)}" if groups else None


def _next_exit(run: str) -> str:
    return re.sub(r"-?\d+", lambda m: str(int(m.group(0)) + 1), run)


def _change_verb(entry: _Entry, ledger: Ledger, pick, change) -> str | None:
    """The entry with its first verb that the rows verify and ``pick(failed form, words)`` takes changed."""
    words, pairs = list(entry.detail.get("words", ())), entry.detail.get("pairs", {})
    for place, word in enumerate(words):
        action, failed = _read_verb(word)
        if pairs.get(action) == VERIFIED and pick(failed, words):
            words[place:place + 1] = change(action, word, ledger.files[entry.detail["path"]])
            return f"- {entry.detail['path']}{SEP}{'; '.join(words)}" if words else None
    return None


def _another_verb(action: str, word: str, stored: dict) -> list[str]:
    """A verb that no call on the file stands behind, in the place of ``word``."""
    for verb in ("deleted", "written", "patched", "read"):
        if verb not in stored:
            return [VERB_WORDS.get(verb, verb)]
    return [word]  # nothing to swap in: the line stays as it is and no plant is made


def _move_fix(entry: _Entry, ledger: Ledger, pick) -> str | None:
    """The entry with "fixed at" moved to the first row that ``pick(failed call, failure index, call, answer)`` takes."""
    call, index, _ = entry.detail["failures"][0]
    for ref, (other, answer) in ledger.answers.items():
        if pick(call, index, other, answer):
            return entry.detail["head"] + ref
    return None


def _good(answer: _Answer) -> bool:
    return answer.known and not answer.failed and not answer.session()


PLANTS = (
    ("commands", "a_failed_run_printed_as_succeeded", lambda e, led: _change_run(
        e, lambda run, n: run.startswith("failed (exit "), lambda run, n: [("succeeded (exit 0)", n)])),
    ("commands", "a_successful_run_printed_as_failed", lambda e, led: _change_run(
        e, lambda run, n: run == "succeeded (exit 0)", lambda run, n: [("failed (exit 1)", n)])),
    ("commands", "an_exit_code_changed", lambda e, led: _change_run(
        e, lambda run, n: run.startswith("failed (exit "), lambda run, n: [(_next_exit(run), n)])),
    ("commands", "a_repeat_count_changed", lambda e, led: _change_run(
        e, lambda run, n: n > 1, lambda run, n: [(run, n + 1)])),
    ("commands", "the_oldest_run_left_out", lambda e, led: None
        if e.detail["cut"] or e.detail["left_out"] or len(e.detail["groups"]) < 2 else f"- {e.detail['head']}{_write_outcome(False, e.detail['groups'][1:])}"),
    ("commands", "the_newest_run_left_out", lambda e, led: None if len(e.detail["groups"]) < 2
        else f"- {e.detail['head']}{_write_outcome(e.detail['cut'], e.detail['groups'][:-1])}"),
    ("commands", "the_mark_of_older_runs_removed", lambda e, led: None if not e.detail["cut"] or e.detail["left_out"]
        else f"- {e.detail['head']}{_write_outcome(False, e.detail['groups'])}"),
    ("commands", "a_mark_of_older_runs_added", lambda e, led: None if e.detail["cut"]
        else f"- {e.detail['head']}{_write_outcome(True, e.detail['groups'])}"),
    ("files", "a_verb_removed", lambda e, led: _change_verb(
        e, led, lambda failed, words: len(words) > 1 and not e.detail["left_out"], lambda action, word, stored: [])),
    ("files", "a_verb_swapped_for_another", lambda e, led: _change_verb(
        e, led, lambda failed, words: not failed, _another_verb)),
    ("files", "a_failed_attempt_printed_as_done", lambda e, led: _change_verb(
        e, led, lambda failed, words: failed, lambda action, word, stored: [VERB_WORDS.get(action, action)])),
    ("files", "a_done_action_printed_as_failed", lambda e, led: _change_verb(
        e, led, lambda failed, words: not failed,
        lambda action, word, stored: [FAILED_WORDS.get(action, f"{action} failed")])),
    ("files_note", "the_count_of_omitted_files_changed", lambda e, led: None
        if not e.detail["omitted"] or e.detail["omitted"].group(1)
        else e.line.replace(f"({e.detail['omitted'].group(2)} older", f"({int(e.detail['omitted'].group(2)) + 1} older")),
    ("files_note", "omitted_files_printed_as_every_file", lambda e, led: FILES_EVERY
        if e.detail["omitted"] and not e.detail["all_listed"] else None),
    ("fixes", "fixed_at_a_row_that_does_not_exist", lambda e, led: f"{e.detail['head']}[#{led.last_row + 7}]"),
    ("fixes", "fixed_at_the_failed_result_itself", lambda e, led: _move_fix(
        e, led, lambda call, index, other, answer: answer.index == index)),
    ("fixes", "fixed_at_a_result_of_another_tool", lambda e, led: _move_fix(
        e, led, lambda call, index, other, answer: other is not None and answer.index > index and _good(answer)
        and other.name != call.name and answer.ref not in led.ends)),
    ("fixes", "fixed_at_a_result_of_another_command", lambda e, led: _move_fix(
        e, led, lambda call, index, other, answer: other is not None and answer.index > index and _good(answer)
        and other.name == call.name and other.whole != call.whole)),
    ("fixes", "fixed_at_a_success_before_the_failure", lambda e, led: _move_fix(
        e, led, lambda call, index, other, answer: other is not None and answer.index < index and _good(answer)
        and other.name == call.name and other.target == call.target and other.args == call.args)),
)
PLANT_HEADINGS = {"commands": "COMMANDS_HEADING", "files": "FILES_HEADING", "files_note": "FILES_HEADING",
                  "fixes": "FIXES_HEADING"}


def _replace_line(summary: str, heading: str, old: str, new: str) -> str | None:
    """``summary`` with the first line ``old`` under ``heading`` replaced by ``new``."""
    lines = summary.split("\n")
    if heading not in lines:
        return None
    for i in range(lines.index(heading) + 1, len(lines)):
        if lines[i].startswith("## "):
            break
        if lines[i] == old:
            lines[i] = new
            return "\n".join(lines)
    return None


def plant_errors(projector, summary: str, ledger: Ledger, tally: dict) -> None:
    """Plant each kind of error once in ``summary``, in an entry the rows verify, and count the rejections.

    ``tally`` maps a kind to [planted, rejected]. A plant is rejected when the check of its own
    section counts more mismatched entries than it does on the summary as it was."""
    base = SectionChecker(projector)
    found = base.check(summary, ledger)
    for section, kind, make in PLANTS:
        counts = tally.setdefault(kind, [0, 0])
        for entry in found[section]:
            if VERIFIED not in entry.verdicts:
                continue
            new = make(entry, ledger)
            if new is None or new == entry.line:
                continue
            tampered = _replace_line(summary, getattr(projector, PLANT_HEADINGS[section]), entry.line, new)
            if tampered is None:
                continue
            probe = SectionChecker(projector)
            probe.check(tampered, ledger)
            counts[0] += 1
            counts[1] += int(probe.alarms(section) > base.alarms(section))
            break


# Compactions in a row, and what the budget fit keeps


def consecutive_cuts(ledger: Ledger, messages: list, parts: int = 3) -> list[int]:
    """Where ``consecutive_parts`` starts each part after the first."""
    bounds, at = [], 0
    for part in consecutive_parts(ledger, messages, parts)[:-1]:
        at += len(part)
        bounds.append(at)
    return bounds


def consecutive_parts(ledger: Ledger, messages: list, parts: int = 3) -> list[list]:
    """``messages`` in ``parts`` consecutive pieces, never cut between a call and its result."""
    unsafe = set()
    for calls in ledger.calls.values():
        for call in calls:
            if call.answer is not None:
                unsafe.update(range(call.index + 1, call.answer.index + 1))
    cuts = [0]
    for k in range(1, parts):
        at = max(len(messages) * k // parts, cuts[-1])
        while at < len(messages) and (at in unsafe or messages[at].get("role") == "tool"):
            at += 1
        cuts.append(at)
    cuts.append(len(messages))
    return [messages[a:b] for a, b in zip(cuts, cuts[1:]) if b > a]


def chained(projector, ledger: Ledger, messages: list, budget: int, sid: str) -> str:
    """Three projections in a row: each part of the session with the summary so far as ``previous``."""
    summary = None
    for part in consecutive_parts(ledger, messages):
        more = {"previous": summary} if summary else {}
        summary = projector.project(part, budget_chars=budget, session_id=sid, **more)
    return summary or ""


def _log_lines(projector, summary: str) -> list[str]:
    log = projector.split_sections(summary)[1].get(projector.LOG_HEADING, "")
    return [line.strip() for line in log.splitlines() if line.lstrip().startswith("[")]


def _list_headings(projector) -> tuple[str, ...]:
    return (projector.BLOCKED_HEADING, projector.FIXES_HEADING, projector.ERROR_NAMES_HEADING,
            projector.FILES_HEADING, projector.COMMANDS_HEADING)


def chained_against_one(projector, chain: str, one: str, tally: dict) -> None:
    """Where the summary of three projections in a row differs from one projection of the same turns."""
    a, b = projector.split_sections(one)[1], projector.split_sections(chain)[1]
    tally["sessions"] = tally.get("sessions", 0) + 1
    for key, differs in (
        ("goal_differs", a.get(projector.GOAL_HEADING) != b.get(projector.GOAL_HEADING)),
        ("section_list_differs", list(a) != list(b)),
        ("command_order_differs", [e.partition("`" + SEP)[0] for e in _entry_lines(a.get(projector.COMMANDS_HEADING, ""))]
            != [e.partition("`" + SEP)[0] for e in _entry_lines(b.get(projector.COMMANDS_HEADING, ""))]),
        ("file_order_differs", [e.rpartition(SEP)[0] for e in _entry_lines(a.get(projector.FILES_HEADING, ""))]
            != [e.rpartition(SEP)[0] for e in _entry_lines(b.get(projector.FILES_HEADING, ""))]),
    ):
        tally[key] = tally.get(key, 0) + int(differs)
    entries = tally.setdefault("entries_of_one_projection", {})
    for heading in _list_headings(projector):
        # A space at the end of a line (a failed result with no output) is lost in a merge: not a difference.
        mine = [entry.rstrip() for entry in _entry_lines(a.get(heading, ""))]
        theirs = {entry.rstrip() for entry in _entry_lines(b.get(heading, ""))}
        row = entries.setdefault(heading.removeprefix("## "), {"entries": 0, "not_in_the_chained_summary": 0})
        row["entries"] += len(mine)
        row["not_in_the_chained_summary"] += sum(1 for entry in mine if entry not in theirs)


def _cut_forms(projector):
    """``line -> {forms}``: what the budget fit of ``projector`` can cut a kept log line to (160 chars
    at step 2; in this release also 80, at step 2b, cut from the whole line too)."""
    lengths = [n for n in (getattr(projector, "_KEPT_SHORT", 160), getattr(projector, "_KEPT_SHORTER", 0)) if n]
    return lambda line: {projector.elide(line, n) for n in lengths}


def _fates(full: list[str], fitted: list[str], cut) -> list[str]:
    """For each line of the log with no budget, by position: whole, shortened or dropped in the fitted log.

    The fit only drops and shortens lines, so the fitted log is the other one with lines missing
    or cut, in the same order. ``cut(line)`` gives the forms a line can be cut to (``_cut_forms``)."""
    out = ["dropped"] * len(full)
    start = 0
    for line in fitted:
        for i in range(start, len(full)):
            short = len(line) < len(full[i]) and line in cut(full[i])
            if full[i] == line or short:
                out[i] = "shortened" if short else "whole"
                start = i + 1
                break
    return out


def _stated(projector, summary: str) -> tuple[int, int]:
    """(list entries, files) that a summary says its sections leave out."""
    sections = projector.split_sections(summary)[1]
    left = files = 0
    for heading in _list_headings(projector):
        for line in sections.get(heading, "").splitlines():
            note = LEFT_OUT.fullmatch(line.strip())
            omitted = FILES_OMITTED.fullmatch(line.strip())
            left += int(note.group(1) or note.group(2)) if note else 0
            files += int(omitted.group(2)) if omitted else 0
    return left, files


def fit_step(projector, fitted: str, unfitted: str, fates: list[str]) -> int:
    """How far the budget fit went for ``fitted``, read from its text, in the order of the fit of this release.

    0: it fitted as it was. 1: plain log lines dropped. 2: whole entries left out of the list
    sections, every user turn and failed result whole. 3: user turns or failed results cut (to 160
    chars, then 80), those of a previous summary's log included, which step 1 can cut before one of
    its failed results is dropped. 4: one of them dropped, or one of the newest Blocked entries left out. 5: the
    last resort, whole sections left out. (Up to 0.4.5 the fit cut and dropped those lines before it
    left out any list entry, so on a summary of 0.4.5 a 2 can come with lines cut.)"""
    if fitted == unfitted:
        return 0
    got, full = projector.split_sections(fitted)[1], projector.split_sections(unfitted)[1]
    log = got.get(projector.LOG_HEADING, "")
    if any(heading not in got for heading in full) or SECTIONS_LEFT_OUT in log:
        return 5
    if any(LINES_OMITTED.fullmatch(line.strip()) for line in log.splitlines()):
        return 4
    newest = getattr(getattr(projector, "Limits", None), "max_blocked", 12)
    blocked = projector.BLOCKED_HEADING
    printed, whole = (len(_entry_lines(part.get(blocked, ""))) for part in (got, full))
    if printed < min(whole, newest):
        return 4
    if "shortened" in fates:
        return 3
    stated, before = _stated(projector, fitted), _stated(projector, unfitted)
    if stated[0] > before[0] or stated[1] > before[1]:
        return 2
    return 1


def under_pressure(projector, turns, kwargs: dict, fitted: str | None = None) -> dict:
    """What one projection keeps of the same projection with no budget. Counts only.

    The fit protects user turns and failed results. Of the lines a previous summary brings, it
    protects the user turns only, so failed results from a previous summary are counted apart."""
    unfitted = projector.project(turns, **dict(kwargs, budget_chars=BIG))
    if fitted is None:
        fitted = projector.project(turns, **kwargs)
    full = _log_lines(projector, unfitted)
    fates = _fates(full, _log_lines(projector, fitted), _cut_forms(projector))
    inherited = 0  # the first lines of the log are the previous summary's
    if kwargs.get("previous") and not kwargs.get("older_turns"):
        alone = projector.project(turns, **dict(kwargs, budget_chars=BIG, previous=None))
        inherited = len(full) - len(_log_lines(projector, alone))
    row = {"step": fit_step(projector, fitted, unfitted, fates), "over_budget": int(len(fitted) > kwargs["budget_chars"]),
           "headings_lost": sum(1 for h in projector.split_sections(unfitted)[1]
                                if h not in projector.split_sections(fitted)[1])}
    rows = list(zip(full, fates))

    def count(pairs, pattern) -> dict:
        mine = [fate for line, fate in pairs if pattern.match(line)]
        return {"of": len(mine), **{state: mine.count(state) for state in ("whole", "shortened", "dropped")}}

    row["user_lines"] = count(rows, USER_LINE)
    row["failed_result_lines"] = count(rows[inherited:], FAILED_LINE)
    if inherited:
        row["user_lines_from_a_previous_summary"] = count(rows[:inherited], USER_LINE)
        row["failed_result_lines_from_a_previous_summary"] = count(rows[:inherited], FAILED_LINE)
    return row


def _add(total: dict, row: dict) -> None:
    for key, value in row.items():
        if isinstance(value, dict):
            _add(total.setdefault(key, {}), value)
        else:
            total[key] = total.get(key, 0) + value


def hermes_shaped_hint(projector, messages: list) -> str | None:
    """A focus string in the shape of Hermes's automatic hint: its header and the last three user turns."""
    turns = [" ".join(projector.content_text(m.get("content")).split()) for m in messages if m.get("role") == "user"]
    turns = [text for text in turns if text][-3:]
    return "Recent user focus:\n" + "\n".join(f"- {text}" for text in turns) if turns else None


def pressure_report(projector, corpus) -> dict:
    report: dict = {
        "note": "the vcc body only, against the same projection with no budget; Hermes appends its own "
                "copy of the user turns after the body. 'no_focus' is what the engine gives the projector "
                "for Hermes's automatic hint, 'hint_as_topic' is that hint used as a typed topic.",
        "sessions": len(corpus),
    }
    for budget in PRESSURE_BUDGETS:
        for name in ("no_focus", "hint_as_topic"):
            total: dict = {"fit_step_per_session": []}
            for sid, msgs in corpus:
                focus = hermes_shaped_hint(projector, msgs) if name == "hint_as_topic" else None
                row = under_pressure(projector, msgs, {"budget_chars": budget, "session_id": sid, "focus": focus})
                total["fit_step_per_session"].append(row.pop("step"))
                _add(total, row)
            report.setdefault(str(budget), {})[name] = total
    return report


def _has_sections(projector) -> str:
    """"" when this checkout's projector has what the section checks read, else what is missing."""
    names = ("COMMANDS_HEADING", "FILES_HEADING", "FIXES_HEADING", "BLOCKED_HEADING", "ERROR_NAMES_HEADING",
             "GOAL_HEADING", "LOG_HEADING", "split_sections", "clean", "content_text", "project")
    return ", ".join(name for name in names if not hasattr(projector, name))


def sections_part(projector, corpus, known_defects=()) -> tuple[dict, dict]:
    """Section checks, planted errors, compactions in a row and the pressure report on ``corpus``.

    Returns (the report, what the exit code goes by)."""
    single, chain_checker, chain_log = SectionChecker(projector), SectionChecker(projector), Checker(projector)
    plants: dict = {kind: [0, 0] for _, kind, _ in PLANTS}
    diff: dict = {}
    for number, (sid, msgs) in enumerate(corpus):
        ledger = Ledger(projector, msgs)
        in_parts = Ledger(projector, msgs, consecutive_cuts(ledger, msgs))  # what the summary of the parts can know
        by_id = {m["_row_id"]: m for m in msgs if isinstance(m.get("_row_id"), int)}
        for budget in GATE_BUDGETS:
            where = f"session {number} ({sid[:8]}) at {budget}"  # a position and an id prefix, no text
            one = projector.project(msgs, budget_chars=budget, session_id=sid)
            single.check(one, ledger, where)
            plant_errors(projector, one, ledger, plants)
            row = chained(projector, ledger, msgs, budget, sid)
            chain_checker.check(row, in_parts, "chained " + where)
            chain_log.check_log(row, by_id, "chained " + where)
            plant_errors(projector, row, in_parts, plants)
            chained_against_one(projector, row, one, diff.setdefault(str(budget), {}))
    report = {
        "sections": {
            "note": "each entry of Commands Run, Relevant Files and Errors & Fixes against the stored rows, "
                    f"one projection per session at {' and '.join(map(str, GATE_BUDGETS))} chars",
            **single.report(), "failures": single.failures},
        "planted_section_errors": {
            "note": "one error of each kind planted per summary in an entry the rows verify; "
                    "[planted, rejected by the check of its section]",
            **plants},
        "compactions_in_a_row": {
            "note": "the projector alone: each session in three consecutive parts, never cut between a call and "
                    "its result, each summary handed to the next as previous. Hermes's redaction, its task "
                    "snapshot and the sections it appends between compactions are not part of this.",
            "log_lines": chain_log.lines, "log_lines_verified": chain_log.verified,
            "sections": chain_checker.report(), "failures": chain_log.failures + chain_checker.failures,
            "against_one_projection_of_the_same_turns": diff},
        "pressure": pressure_report(projector, corpus),
    }
    if known_defects:
        known = SectionChecker(projector)
        for sid, msgs in known_defects:
            known.check(projector.project(msgs, budget_chars=GATE_BUDGETS[0], session_id=sid), Ledger(projector, msgs))
        report["known_defects"] = {
            "note": "report only: two different commands that are printed alike after the 160-char cut "
                    "(the first fails, the second passes)",
            **{name: row for name, row in known.report().items() if name in ("commands", "fixes")}}
    gate = {
        "section_alarms": single.alarms(),
        "chained_section_alarms": chain_checker.alarms(),
        "chained_log_lines_not_verified": chain_log.lines - chain_log.verified,
        "plants_missed": sum(planted - rejected for planted, rejected in plants.values()),
        "plant_kinds_never_planted": sum(1 for planted, _ in plants.values() if not planted),
    }
    return report, gate


# --------------------------------------------------------------------------------------
# Frozen real compaction windows (--windows): counts and positions only
# --------------------------------------------------------------------------------------


def _load_bench():
    """``bench/bench.py`` as a module: its throwaway ``HERMES_HOME`` is reused."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_bench_setup", Path(__file__).resolve().parent / "bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _squeeze(text: str) -> str:
    return " ".join(text.split())


def window_row(projector, turns: list, kwargs: dict, body: str, final: str,
               sections: SectionChecker, log: Checker, label: str) -> dict:
    """The counts for one compaction: ``body`` is what the projector gave for ``turns`` and ``kwargs``,
    ``final`` the summary message Hermes made of it.

    The pressure numbers are taken on ``body`` as it is. The section and log checks need the rows
    behind every entry, and a previous summary brings entries whose rows are not in the window, so
    they run on a projection of the same turns with no previous summary. Entries of ``body`` that
    come from the previous summary are counted as not checkable, never as failures."""
    row = under_pressure(projector, turns, kwargs, fitted=body)
    previous = kwargs.get("previous") or ""
    # A previous summary may be one the stock compressor wrote; only vcc's own is merged section by section.
    own = getattr(projector, "LOG_MARKER", "\0") in projector.split_sections(previous)[1].get(projector.LOG_HEADING, "")
    row = {"fit_step": {str(row.pop("step")): 1}, **row, "with_a_previous_summary": int(bool(previous)),
           "with_a_previous_vcc_summary": int(own)}
    real_user = kwargs.get("is_real_user") or (lambda _m: True)
    squeezed_body, squeezed_final = _squeeze(body), _squeeze(final)
    users = {"of": 0, "full_text_in_the_vcc_body": 0, "full_text_in_the_final_summary_message": 0}
    for msg in turns:
        if not isinstance(msg, dict) or msg.get("role") != "user" or not real_user(msg):
            continue
        raw = projector.content_text(msg.get("content"))
        shown = projector.clean(raw, 10**9)
        if not shown:
            continue
        users["of"] += 1
        users["full_text_in_the_vcc_body"] += int(shown in squeezed_body)
        users["full_text_in_the_final_summary_message"] += int(shown in squeezed_final or _squeeze(raw) in squeezed_final)
    row["user_turns"] = users
    ledger = Ledger(projector, turns)
    alone = projector.project(turns, **{k: v for k, v in kwargs.items() if k not in ("previous", "older_turns")})
    sections.check(alone, ledger, label)
    log.check_log(alone, {m["_row_id"]: m for m in turns if isinstance(m, dict) and isinstance(m.get("_row_id"), int)}, label)
    got = projector.split_sections(body)[1]
    row["entries_from_the_previous_summary_not_checkable"] = {
        "commands": sum(1 for e in _entry_lines(got.get(projector.COMMANDS_HEADING, ""))
                        if e[3:].partition("`" + SEP)[0] not in ledger.commands),
        "files": sum(1 for e in _entry_lines(got.get(projector.FILES_HEADING, ""))
                     if (e[2:].strip().rpartition(SEP)[0] or e[2:].strip()) not in ledger.files),
    }
    return row


def run_windows(args) -> int:
    bench = _load_bench()
    bench._setup(Path(args.repo), Path(args.hermes_dir))  # from here on Hermes runs on a throwaway home
    import agent.context_compressor as cc
    import engine as engine_mod
    import projector

    def no_model(*_a, **_k):
        raise AssertionError("bench/proofs.py makes no model call")

    cc.call_llm = no_model
    missing = _has_sections(projector)
    if missing:
        raise SystemExit(f"proofs: this checkout's projector has no {missing}")
    events = json.loads(Path(args.windows).read_text(encoding="utf-8"))
    sections, log = SectionChecker(projector), Checker(projector)
    total: dict = {}
    budgets, hints, done = [], 0, 0
    real_project = projector.project
    for number, event in enumerate(events):
        ctx = int(event["ctx"])
        eng = engine_mod.VccEngine(config={"context": {"vcc": {"fallback_to_llm": False}}}, config_context_length=ctx)
        eng.update_model(model="bench/local", context_length=ctx)
        eng._session_id = event["sid"]
        engaged = getattr(eng, "_vcc_engaged", None)
        if callable(engaged) and not engaged():
            raise SystemExit("proofs: the engine would hand the summary to a model instead of projecting; refusing to run")
        seen: list[tuple] = []
        given: list = []
        inner = eng._generate_summary

        def generate(turns, focus_topic=None, *a, _inner=inner, _given=given, **k):
            _given.append(focus_topic)
            return _inner(turns, focus_topic, *a, **k)

        def project(turns, _seen=seen, **kwargs):
            body = real_project(turns, **kwargs)
            _seen.append((list(turns), kwargs, body))
            return body

        eng._generate_summary = generate
        projector.project = project
        try:
            out = eng.compress(copy.deepcopy(event["convo"]), force=True)
        finally:
            projector.project = real_project
        if eng._vcc_fallbacks or len(seen) != 1:
            continue  # nothing was projected for this window
        turns, kwargs, body = seen[0]
        final = next((projector.content_text(m.get("content")) for m in out
                      if isinstance(m, dict) and projector.LOG_MARKER in projector.content_text(m.get("content"))), "")
        done += 1
        budgets.append(int(kwargs["budget_chars"]))
        hints += int(any(isinstance(h, str) and h.startswith("Recent user focus:") for h in given))
        _add(total, window_row(projector, turns, kwargs, body, final, sections, log, f"window {number}"))
    steps = total.pop("fit_step", {})
    report = {
        "note": "frozen real compaction windows through compress(); counts and positions only",
        "windows": len(events), "windows_projected": done, "windows_with_hermes_focus_hint": hints,
        "budget_chars": {"median": int(statistics.median(budgets)) if budgets else None,
                         "min": min(budgets, default=None), "max": max(budgets, default=None)},
        "as_run": {
            "note": "the vcc body the engine got, against the same projection with no budget",
            "fit_step_reached": {step: steps.get(step, 0) for step in "012345"},
            "windows_past_step_1": sum(n for step, n in steps.items() if int(step) > 1),
            **total},
        "sections_without_the_previous_summary": {
            "note": "the same turns projected with no previous summary, each entry against the rows of the window",
            **sections.report(), "failures": sections.failures},
        "log_without_the_previous_summary": {"log_lines": log.lines, "verified": log.verified, "failures": log.failures},
    }
    print(json.dumps(report, indent=1))
    return 0 if done else 1


def _retention(projector, corpus, budget: int) -> dict:
    """What share of a region's hard facts survive directly into the summary.

    Factory's compression evals found the artifact trail (which files were touched) the
    weakest dimension of every compressor they measured, so it is reported separately here.
    A fact counts as retained only if it appears verbatim in the summary text.
    """
    kinds = ("files_modified", "commands_run", "error_tokens", "user_requests")
    found = {k: 0 for k in kinds}
    total = {k: 0 for k in kinds}
    error_token = re.compile(r"\b([A-Z][A-Za-z]*Error|[A-Z][A-Za-z]*Exception|E\d{3,4}|ENOSPC|EACCES)\b")
    for sid, msgs in corpus:
        summary = projector.project(msgs, budget_chars=budget, session_id=sid)
        facts = {k: set() for k in kinds}
        for m in msgs:
            if m.get("role") == "user":
                text = projector.content_text(m.get("content")).strip()
                words = [w for w in re.findall(r"[A-Za-z0-9]{5,}", text)][:4]
                if words:
                    facts["user_requests"].add(tuple(words))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (ValueError, TypeError):
                    continue
                if not isinstance(args, dict):
                    continue
                if fn.get("name") in ("patch", "write_file", "edit_file") and isinstance(args.get("path"), str):
                    facts["files_modified"].add(args["path"])
                if fn.get("name") == "terminal" and isinstance(args.get("command"), str):
                    facts["commands_run"].add(args["command"])
            if m.get("role") == "tool":
                # Only errors from calls that actually FAILED: those are what the engine
                # promises to surface (Blocked / Errors & Fixes). An error name quoted inside
                # a successful command's log is not a failure of this run.
                body = projector.content_text(m.get("content"))
                failed = False
                if body.lstrip().startswith("{"):
                    try:
                        data = json.loads(body)
                        code = data.get("exit_code")
                        failed = (isinstance(code, int) and code != 0 and not _not_an_error(data)) \
                            or bool(data.get("error")) or data.get("success") is False
                    except ValueError:
                        failed = False
                if failed:
                    for tok in error_token.findall(body):
                        facts["error_tokens"].add(tok)
        for kind, items in facts.items():
            for item in items:
                total[kind] += 1
                if kind == "user_requests":
                    hit = sum(1 for w in item if w in summary) >= max(1, len(item) // 2)
                elif kind == "commands_run":
                    hit = item[:24] in summary  # commands may be elided mid-string
                else:
                    hit = item in summary
                found[kind] += int(hit)
    return {k: {"facts": total[k], "retained_in_summary": found[k],
                "rate": round(found[k] / total[k], 3) if total[k] else None} for k in kinds}


def _snapshot(db_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = out_dir / "state-snapshot.db"
    if snap.exists():
        snap.unlink()
    src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    dst = sqlite3.connect(snap)
    src.backup(dst)
    src.close()
    dst.close()
    os.chmod(snap, 0o600)
    return snap


def run(args) -> int:
    # --synthetic never uses Hermes, so it is not imported there: its bootstrap prepares a whole
    # runtime under HERMES_HOME when that is a fresh folder, as it is under the tests.
    have_hermes = _setup(Path(args.repo), Path(args.hermes_dir), hermes=not args.synthetic)
    import projector

    checker = Checker(projector)

    # 1a. Faithfulness on the corpus (fresh projections of every session).
    if args.synthetic or not Path(args.corpus).is_file():
        sys.path.insert(0, str(Path(args.repo) / "tests"))
        import transcripts as t

        synthetic = True
        corpus = [("synthetic-fix", t.fix_the_build())]
        corpus += [(f"synthetic-{seed}", t.long_session(120, output_chars=1500, seed=seed)) for seed in range(4)]
        if hasattr(t, "home_project_session"):  # after the first five, whose row ids bench/bench.py also builds
            corpus.append(("synthetic-home", t.home_project_session()))
        if hasattr(t, "inherited_cut_session"):  # a cut entry that reaches the summary of the parts through merges
            corpus.append(("synthetic-cut", t.inherited_cut_session()))
        known_defects = [("synthetic-alike", t.lookalike_commands())] if hasattr(t, "lookalike_commands") else []
    else:
        synthetic, known_defects = False, []
        corpus = json.loads(Path(args.corpus).read_text())
    for sid, msgs in corpus:
        by_id = {m["_row_id"]: m for m in msgs if isinstance(m.get("_row_id"), int)}
        for budget in (6000, 23592):
            summary = projector.project(msgs, budget_chars=budget, session_id=sid)
            checker.check_log(summary, by_id, f"corpus:{sid[:8]}")
    corpus_lines, corpus_ok = checker.lines, checker.verified

    # 1b. Negative control: the checker must REJECT a planted fabrication, or a clean pass
    # proves nothing. Splice an invented word into one verifiable log line per session.
    planted = caught = 0
    for sid, msgs in corpus:
        by_id = {m["_row_id"]: m for m in msgs if isinstance(m.get("_row_id"), int)}
        log = projector.split_sections(projector.project(msgs, budget_chars=23592, session_id=sid))[1]
        for raw_line in log.get(projector.LOG_HEADING, "").splitlines():
            if not (LINE_USER.match(raw_line) or LINE_CALL.match(raw_line) or LINE_RESULT.match(raw_line)):
                continue
            tampered = raw_line + " ZXQVWFABRICATED"  # an invented word in no message
            probe = Checker(projector)
            probe.check_log(f"{projector.LOG_HEADING}\n{tampered}", by_id, "control")
            planted += 1
            caught += int(probe.verified == 0)
            break

    base_report = {
        "faithfulness_corpus": {"log_lines": corpus_lines, "verified": corpus_ok,
                                "note": "each line checked to quote its cited message's stored text"},
        "negative_control": {"sessions_with_planted_fabrication": planted, "rejected_by_checker": caught,
                             "note": "an invented word spliced into a log line is rejected by the same check"},
        "retention": _retention(projector, corpus, 23592),
    }
    base_ok = (corpus_ok == corpus_lines and planted > 0 and caught == planted)

    # 1c. The sections in front of the log, planted errors in them, compactions in a row, pressure.
    missing = _has_sections(projector)
    if missing:
        base_report["sections"] = {"skipped": f"this checkout's projector has no {missing}"}
    else:
        part, gate = sections_part(projector, corpus, known_defects)
        base_report.update(part)
        base_report["checked_by_the_exit_code"] = gate if synthetic else {
            key: gate[key] for key in ("plants_missed",)}
        # On generated sessions every count is a check. On private data only a missed plant is:
        # what the sections of real sessions say is reported, with positions and no text.
        base_ok = base_ok and not any(base_report["checked_by_the_exit_code"].values())

    # 2. Reference integrity against the real summaries in state.db. Needs one; skipped
    # (with the rest still enforced) when running standalone, e.g. in CI.
    if args.synthetic or not have_hermes or not Path(args.state_db).is_file():
        base_report["mode"] = "standalone: reference integrity needs real summaries in a state.db"
        base_report["failures"] = checker.failures
        print(json.dumps(base_report, indent=1))
        return 0 if base_ok else 1

    snap = _snapshot(Path(args.state_db), Path(args.workdir))
    db = sqlite3.connect(snap)
    db.row_factory = sqlite3.Row
    summaries = db.execute("SELECT id, session_id, content FROM messages "
                           "WHERE content LIKE '%vcc projection: deterministic%' ORDER BY id").fetchall()

    from hermes_state import SessionDB
    from tools.session_search_tool import session_search

    sdb = SessionDB(snap, read_only=True)
    refs_total = refs_ok = 0
    for row in summaries:
        rows = db.execute("SELECT id, role, content, tool_calls, tool_call_id, tool_name FROM messages "
                          "WHERE session_id = ?", (row["session_id"],)).fetchall()
        by_id = {}
        for r in rows:
            m = {"role": r["role"], "content": r["content"], "_row_id": r["id"]}
            if r["tool_calls"]:
                try:
                    m["tool_calls"] = json.loads(r["tool_calls"])
                except ValueError:
                    pass
            by_id[r["id"]] = m
        for ref in sorted(set(int(x) for x in OWN_REF.findall(row["content"]))):
            refs_total += 1
            out = json.loads(session_search(db=sdb, session_id=row["session_id"], around_message_id=ref, window=0))
            found = [m for m in out.get("messages", []) if m.get("id") == ref]
            original = (by_id.get(ref) or {}).get("content") or ""
            if found:
                got = found[0].get("content") or ""
                if got == original or (found[0].get("content_truncated") and original.startswith(got.rstrip("…"))) \
                        or projector.clean(got, 10**9) == projector.clean(original, 10**9):
                    refs_ok += 1
    sdb.close()
    db.close()
    # The snapshot is a complete copy of the user's conversation database. Do not leave it
    # lying around; proofs.py recreates it on demand.
    snap.unlink(missing_ok=True)

    report = dict(base_report)
    report["reference_integrity"] = {
        "summaries_in_db": len(summaries), "references": refs_total,
        "resolved_to_original_message": refs_ok,
        "note": "every [#N] opened with Hermes's own session_search on a db snapshot"}
    report["failures"] = checker.failures
    print(json.dumps(report, indent=1))
    Path(args.workdir, "proofs.json").write_text(json.dumps(report, indent=1))
    return 0 if (base_ok and refs_ok == refs_total) else 1


def main() -> int:
    # Before the chdir below: Hermes's bootstrap can restart the script, and finds it through sys.argv[0].
    sys.argv[0] = str(Path(__file__).resolve())
    here = Path(__file__).resolve().parent.parent
    cache = Path.home() / ".cache" / "hermes-vcc-engine"
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--state-db", default="~/.hermes/state.db")
    ap.add_argument("--hermes-dir", default="~/.hermes/hermes-agent")
    ap.add_argument("--repo", default=str(here))
    ap.add_argument("--corpus", default=str(cache / "corpus.json"))
    ap.add_argument("--workdir", default=str(cache / "proofs"))
    ap.add_argument("--synthetic", action="store_true",
                    help="use generated transcripts and skip the state.db checks (CI)")
    # The folder bench/certainty.py freezes its windows into, by the same rule (bench/focus.py too).
    frozen = Path(os.environ.get("VCC_CERTAINTY_DIR", str(cache / "certainty"))) / "events.json"
    ap.add_argument("--windows", nargs="?", const=str(frozen),
                    help="run the section checks and the pressure numbers on frozen real compaction windows "
                         "instead (private data; default: events.json in the folder bench/certainty.py "
                         "freezes into, VCC_CERTAINTY_DIR or ~/.cache/hermes-vcc-engine/certainty)")
    args = ap.parse_args()
    if args.windows and args.synthetic:
        ap.error("--windows reads frozen real windows; it does not go with --synthetic")
    for name in ("state_db", "hermes_dir", "repo", "corpus", "workdir", "windows"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    os.chdir(tempfile.gettempdir())
    return run_windows(args) if args.windows else run(args)


if __name__ == "__main__":
    sys.exit(main())
