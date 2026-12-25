"""Deterministic proofs that a vcc compaction invents nothing and loses nothing by reference.

1. Every statement of a summary, against the stored rows (``Ledger``, ``Checker``). What the rows
   say is read here a second time, from Hermes's own formats (tool results, one-line stubs, notices
   of background processes, calls through ``tool_call``), so a mistake in the projector is not
   copied into its own proof. From the projector come only ``clean`` (whitespace, control characters,
   the length cut), ``content_text``, ``strip_think`` and ``split_sections``.
   * log: each line cites a message ``[#N]``. Role, tool, target and status must be that message's,
     each piece of a user or assistant line must stand in it, in order, and so must every word of
     an excerpt. With the count of omitted lines, no message is missing;
   * Goal and task: the first and the latest request, and the note that later requests exist;
   * Commands Run: the outcomes of each command, in order; Relevant Files: each verb;
   * Blocked: the failure is in the cited row and no later run of the same call succeeded;
   * Errors & Fixes: "fixed at [#N]" is the first success of the same call after the failure;
   * Error Names Seen: the name stands in the cited row;
   * counts: printed and left-out entries of each list add up to what the rows have, so an open
     failure that is neither listed nor counted is an error.
   A result that does not say how the call ended (plain text of a tool) is not guessed at: what rests
   on it is counted as not checkable.
2. Planted errors: one of each kind of ``PLANTS`` per summary (a refused command listed as
   succeeded, a failure "fixed" by another tool, a failure left out, an invented word, and more).
   Each must be rejected by the check of its section, or a clean pass proves nothing.
3. Compactions in a row: each session in three consecutive parts, each summary handed to the next as
   ``previous``, checked as above against the rows of the whole session and compared with one
   projection. This is the projector alone, without Hermes's redaction and the sections it appends.
4. Reference integrity: every ``[#N]`` in the real summaries stored in ``state.db`` is opened with
   Hermes's own ``session_search`` tool (on a snapshot copy) and must come back as that message.

``--synthetic`` runs 1 to 3 on generated sessions and needs nothing but this repo (``--seeds N`` for
more random ones). Without it, 1 to 3 run on the frozen bench corpus and 4 on every vcc summary in the
database. ``--windows`` runs 1 on the frozen compaction windows of ``bench/certainty.py``
(``events.json`` in its folder, or name a file) through the real ``compress()`` on a throwaway
``HERMES_HOME`` with the summary model call replaced by a function that raises, and counts what the
size limit cost. Only counts and ``[#N]`` ids are printed; no transcript text leaves this machine.

    python3 bench/proofs.py --synthetic
    ~/.hermes/tools/python-*/bin/python3 -I bench/proofs.py
    ~/.hermes/tools/python-*/bin/python3 -I bench/proofs.py --windows

Exit code 1 when a planted error is not rejected or a log line is not verified, and with
``--synthetic`` also when a kind of error found no place to be planted in or any other statement does
not match its rows (``checked_by_the_exit_code`` in the report). ``--windows`` fails only when no window was projected.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import random
import re
import string
import sqlite3
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

BIG = 10**7  # a budget that never binds
GATE_BUDGETS = (6000, 23592)

# --------------------------------------------------------------------------------------
# What Hermes stores (v0.21.7 to v1.0.8)
# --------------------------------------------------------------------------------------

SHELL_TOOLS = ("terminal", "shell", "bash", "run_command")
PROCESS_TOOLS = ("process_manage", "process")
FILE_VERBS = {"read_file": "read", "write_file": "written", "patch": "patched", "edit_file": "edited",
              "search_files": "searched", "delete_file": "deleted"}
PATH_KEYS = ("path", "file_path", "filepath", "filename", "target_file", "file")
SESSION_ID = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
# context_compressor_prune.terminal_stub: a pruned terminal result, in every form since v0.21.7. The command
# has at most 80 chars and is matched lazily, so a last output line that ends in stub wording is not read as
# the command's own exit code. The same pattern as vcc/projector.py:_TERMINAL_STUB_RE (a test compares them).
_POINTER = r' \u2014 full result: (?:\S*|(?:~/|/|[A-Za-z]:/)[^\r\n"]*/)cache/pruned/[A-Za-z0-9_.-]+'
TERMINAL_STUB = re.compile(
    r"\[terminal\] ran `.{0,80}?` -> exit (?!0, \d+ lines? output \| last: )(-?\d+|\?), \d+ lines? output"
    r"(?: \| last: [^\n]*?)?(?:" + _POINTER + ")?",
    re.DOTALL,
)
TERMINAL_STUB_MAX = 2000
SKILL_SAFETY_SEP = "\n\n## Skill Safety Rule\n"  # Hermes's note after a pruned row
# context_compressor._summarize_refused_tool_result, and (v1.0.7) the stub of a command that did not run
REFUSED_STUB = re.compile(r"\[[\w.-]+\](?: `[^\n]*`)? (?:BLOCKED, not run|awaiting the user's approval, not run)"
                          r"|\[terminal\] did not run `")
# The other stubs are "[tool] arguments (N chars result)", with " FAILED: <error>" behind it after a failure.
# These tools' stubs never have the words, and where Hermes wraps the result as untrusted text it does not see
# the error either. A search that worked has its number of matches.
SIZE_STUB = re.compile(r"\[[\w.-]+\] .*(?:\([\d,]+ (?:chars|chars result|lines output)\)|-> \? matches(?: \(truncated\))?)", re.DOTALL)
SILENT_TOOLS = ("search_files", "execute_code", "skill_view", "delegate_task", "tool_call")
UNTRUSTED_TOOLS = ("web_", "browser_", "mcp_")
UNREAD_NOTE = " \u2014 the full output was demoted unread"  # what follows is an excerpt of the output
ARCHIVED = re.compile(_POINTER)
ANSWER_STUB = "[clarify] user responded: "
# stubs that keep nothing of the result, its outcome included
# stubs that say it themselves, whatever words their arguments have
FAILED_SKILL_STUB = re.compile(r"\[(?:skill_manage|skills_list|skill_view)\][^\n]* FAILED(?:: [^\n]*)? \([\d,]+ chars\)")
WORKED_STUB = re.compile(r"\[search_files\] [^\n]* -> (?:at least )?\d[\d,]* matches(?: \(truncated\))?"
                         r"|\[write_file\] wrote to [^\n]* \([\d,?]+ lines\)")
FAILED_PROCESS_STUB = re.compile(r"\[process\] \S+ session=\S+ FAILED: exit code (-?\d+)")
EMPTY_STUBS = re.compile(r"\[\S+ output demoted at compaction \u2014 |\[Duplicate tool output|\[Tool output archived\]")
# agent/tool_executor.py, turn_tool_validation.py, replay_cleanup.py: the result Hermes writes for a call
# that was never started, and for one that may have run; after v1.1.1 their stubs say it too
NEVER_RAN = re.compile(r"\[Tool execution (?:cancelled|skipped) \u2014 [^\n]*? was (?:skipped|not started)"
                       r"|Tool '[^'\n]*' does not exist|Skipped: (?:another|other) tool call in this "
                       r"|\[[\w.-]+\](?: `[^\n]*`)? (?:(?:CANCELLED|FAILED|INTERRUPTED|TIMED OUT), )?not run(?: \u2014 |\Z)")
MAY_HAVE_RUN = re.compile(r"Error executing tool '|\[Tool execution (?:cancelled|interrupted) \u2014 |\[Orphan recovery: "
                          r"|\[[\w.-]+\](?: `[^\n]*`)? (?:[^`\n,]{1,40}, )?(?:did not complete|effect unknown; check before repeating)")
# tools/terminal_hints.annotate_masked_success: exit 0 of a pipe or fallback while the output shows a failure
MASKED_HINTS = ("exit_code 0 here is the status of ", "The test runner reported failed files despite ")
# completion_notices/rendering.format_process_notification, one process; and the older web app's wording
NOTICE = re.compile(r"\[IMPORTANT: Background process (\S+) (completed(?: normally)?|exited|terminated by [^\n]*?|marked lost [^\n]*?) "
                    r"\(exit(?: code |_code=)(-?\d+)(?:, SIGTERM)?\)\.\n(?:(?!Command: )[^\n]*\n)?Command: ")
NOTICE_START = "[IMPORTANT: Background process "
FOOTER = re.compile(r"\n\n\[INTERNAL NOTIFICATION [^\n]*\]$")  # behind each row of the gateway's
FRAME = re.compile(r"\[[^\n\]]*\]\s*")  # a line that an app puts in front, such as the folder of the chat
# tui_gateway/chat_settings, gateway/run_agent, agent/shell_hooks and the watch patterns of process_registry:
# what else Hermes stores under the user's role that is not a request
ONE_LINERS = ("[System: The active model for this chat has changed to ", "[System: The user has cleared the personality overlay. ",
              "[Note: model was just switched from ", "[Note: the session model override was cleared; ",
              "[Note: the one-turn model override has ended. ", "[IMPORTANT: Watch-pattern ", "[IMPORTANT: Watch patterns disabled ")
PERSONA = "[System: The user has changed the assistant's personality. "
HOOK = "[IMPORTANT: Shell hook wake. Output "
ASIDES = (*ONE_LINERS, PERSONA, HOOK)
HOOK_BLOCK = re.compile(re.escape(HOOK) + r"(\S+?)\. .*?\n\[IMPORTANT: End of shell hook output \1\.\]", re.DOTALL)
REPORTS = (NOTICE_START, "[Background process ", "[ASYNC DELEGATION ")
NEXT_REPORT = re.compile(r"\n\n(?=" + "|".join(map(re.escape, REPORTS)) + ")")
# ... ProcessNotificationBatch.render: several that ended together are one row
BATCH = re.compile(r"\[IMPORTANT: \d+ background (?:processes|subagent delegations) completed\.[^\n]*\]\n\n")
# gateway/run_notifications.py: the ends of one session's processes as a list, without their commands
LIST = re.compile(r"\[IMPORTANT: \d+ background processes completed[^\n\]]*\n")
LISTED = re.compile(r"^- (\S+): exit_code=(-?\d+), reason=(\S+)$", re.MULTILINE)
UNFINISHED_REQUEST = re.compile(r"\s*(?:\[STILL IN PROGRESS[^\]]*\]\s*)+")

STARTED, KILLED = "started in the background", "killed"
NOT_RUN, REFUSED = "not run", "not run (refused)"
UNFINISHED = "did not finish (effect unknown)"
MASKED = "likely failed (exit 0 of a pipe or fallback)"
NOT_KEPT = "outcome not kept"
OK, BAD, OPEN = "ok", "bad", "open"  # OPEN: the result says that the call has not ended, or not how


def _not_an_error(data: dict) -> bool:
    """Whether Hermes says that a non-zero exit code is no error (grep with no match, a false test)."""
    meaning = data.get("exit_code_meaning")
    return isinstance(meaning, str) and "not an error" in meaning


def _stub(text: str):
    """The match of Hermes's terminal stub in ``text``, without a Skill Safety Rule after it, or None."""
    if len(text) > TERMINAL_STUB_MAX:
        return None
    return TERMINAL_STUB.fullmatch((text.rpartition(SKILL_SAFETY_SEP)[0] or text).strip())


def _object(text: str) -> dict | None:
    """The JSON object ``text`` starts with. What follows it is a note of Hermes's own."""
    text = text.lstrip()
    if not text.startswith("{"):
        return None
    try:
        data = json.JSONDecoder().raw_decode(text)[0]
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _inside_envelope(text: str) -> str:
    """The tool's own text inside the envelope Hermes puts around web, browser and MCP results."""
    if not text.startswith("<untrusted_tool_result "):
        return text
    text = text.partition(">\n")[2]
    text = text.rpartition("\n</untrusted_tool_result>")[0] or text
    return text.partition("\n\n")[2] if text.startswith("The following content was retrieved from an external") else text


class Answer:
    """One stored tool result, as far as the row itself says what happened.

    ``verdict`` is OK, BAD, OPEN or None (the row does not say; nothing is derived from it), ``run`` how
    Commands Run words it, and ``status`` how its log line does."""

    def __init__(self, ref: str, index: int, text: str, tool: str = "", args: dict | None = None):
        self.ref, self.index, self.tool, self.args, self.text = ref, index, tool, args or {}, text
        self.data: dict | None = None
        self.exit_code: int | None = None
        self.verdict: str | None = None
        self.run: str | None = None
        self.flagged = False
        self.one_line = False  # a stub "exit 0, 1 line output": up to v0.23.2 also what is left of a background start
        text = _inside_envelope(text)
        if text.startswith("<persisted-output>\n"):  # too large to keep: the preview may have the scalar fields
            fields = text.partition("<tool-result-metadata>\n")[2].partition("\n</tool-result-metadata>")[0]
            self.data = _object(fields)
            if self.data is None:
                self.verdict = OPEN
        else:
            self.data = _object(text)
        if self.data is not None:
            self._read_object(self.data)
        elif self.verdict is None:
            self._read_text(text)

    def _set(self, verdict: str, run: str) -> None:
        self.verdict, self.run = verdict, run

    def _read_object(self, data: dict) -> None:
        code = data.get("exit_code")
        if isinstance(code, bool):
            return  # no exit code: nothing is derived from this row
        self.exit_code = code if isinstance(code, int) else None
        rows, job = data.get("results"), data.get("job")
        self.flagged = (data.get("error") not in (None, "", False, [], {}) or data.get("success") is False
                        or bool(isinstance(rows, list) and rows and all(isinstance(r, dict) and r.get("error") for r in rows))
                        or (isinstance(job, dict) and job.get("execution_success") is False))
        exited = "" if self.exit_code is None else f" (exit {self.exit_code})"
        told = {124: "[Command timed out after ", 130: "[Command interrupted]"}.get(self.exit_code)
        last = str(data.get("output") or "").rstrip().rpartition("\n")[2]
        stopped = self.tool in SHELL_TOOLS and told and (
            last.startswith(told) and last.endswith("]") or str(data.get("error") or "").startswith("Command timed out after "))
        if (self.flagged or self.tool in SHELL_TOOLS) and (
                data.get("status") in ("blocked", "pending_approval") or data.get("executed") is False):
            self._set(BAD, REFUSED)
        elif stopped:  # by Hermes: the code is not the command's
            self._set(BAD, UNFINISHED)
        elif self.flagged or (self.exit_code and not _not_an_error(data)):
            self._set(BAD, f"failed{exited}")
        elif self.exit_code == 0 and str(data.get("hint") or "").startswith(MASKED_HINTS):
            self._set(BAD, MASKED)
        else:
            self._set(OK, f"succeeded{exited}" if exited else "ran (no exit code)")

    def _read_text(self, text: str) -> None:
        text = text.strip()
        if text.startswith("["):
            text = text.partition(UNREAD_NOTE)[0]
        stub = _stub(text)
        if stub and stub.group(1) == "?":
            self._set(OPEN, NOT_KEPT)
        elif stub:
            self.exit_code = int(stub.group(1))
            self.one_line = bool(re.search(r"-> exit 0, 1 lines? output", stub.group()))
            self._set(BAD if self.exit_code else OK, f"{'failed' if self.exit_code else 'succeeded'} (exit {self.exit_code})")
            told = {124: r"\[Command timed out after [\d.]+s\]$", 130: r"\[Command interrupted\]$"}.get(self.exit_code)
            if told and self.tool in SHELL_TOOLS and re.search(told, text):
                self.run = UNFINISHED
        elif NEVER_RAN.match(text):
            self._set(BAD, NOT_RUN)
        elif MAY_HAVE_RUN.match(text):
            self._set(BAD, UNFINISHED)
        elif REFUSED_STUB.match(text):
            self._set(BAD, REFUSED)
        elif FAILED_SKILL_STUB.fullmatch(text):
            self._set(BAD, "failed")
        elif WORKED_STUB.fullmatch(ARCHIVED.sub("", text)):
            self._set(OK, "ran (no exit code)")
        elif self.tool in PROCESS_TOOLS and FAILED_PROCESS_STUB.fullmatch(text):
            self.exit_code = int(FAILED_PROCESS_STUB.fullmatch(text).group(1))
            self._set(BAD, _exit_words(self.exit_code))
            self.data = {"status": "exited"}
        elif EMPTY_STUBS.match(text) or (SIZE_STUB.fullmatch(ARCHIVED.sub("", text)) and (
                self.tool in SILENT_TOOLS or self.tool.startswith(UNTRUSTED_TOOLS))):
            self._set(OPEN, NOT_KEPT)

    @property
    def status(self) -> str | None:
        if self.verdict is None or (self.verdict == OPEN and self.run is None):
            return None
        code = f"exit {self.exit_code}" if self.exit_code is not None else ""
        if self.verdict == BAD:
            return f"ERROR {code}".strip()
        return NOT_KEPT if self.run == NOT_KEPT else code or "ok"

    def session(self) -> str:
        """The background process a shell result says its command now runs in, or ""."""
        data = self.data or {}
        sid = data.get("session_id")
        if self.verdict != OK or not isinstance(sid, str) or not SESSION_ID.fullmatch(sid):
            return ""
        if data.get("output") == "Background process started" and self.exit_code == 0 and "pid" in data:
            return sid
        return sid if self.exit_code is None and data.get("status") == "yielded_to_background" else ""

    def process_end(self) -> str:
        """How a process result says that its process ended, or "". Only an exit or a kill is an end."""
        data = self.data or {}
        if self.verdict is None or self.flagged:
            return ""
        if data.get("status") == "killed":
            return KILLED
        if data.get("status") not in ("exited", "already_exited") or self.exit_code is None:
            return ""
        return KILLED if data.get("completion_reason") == "killed" else _exit_words(self.exit_code)

    def answers(self) -> str:
        """What the user answered to a clarify call, each answer with its question. Hermes's stub of a long
        result has the answers, cut to 199 chars, and the call has the questions."""
        stub = self.text.strip()
        if stub.startswith(ANSWER_STUB):
            said = ARCHIVED.sub("", stub.removeprefix(ANSWER_STUB)).strip()
            try:
                said = _as_text(json.loads(said))
            except ValueError:
                said = said.strip('["]')
            asked = self.args.get("questions")
            asked = "; ".join(_as_text(q.get("question")) for q in asked) if isinstance(asked, list) else _as_text(self.args.get("question"))
            return f"{said} (answer to: {asked})"
        data = self.data or {}
        rows = data.get("responses") if isinstance(data.get("responses"), list) else [data]
        return "; ".join(f"{_as_text(r['user_response'])} (answer to: {_as_text(r.get('question'))})"
                         for r in rows if isinstance(r, dict) and r.get("user_response"))


def _effect(answer: Answer) -> str:
    """Whether a file call did what it was for: OK, BAD, "unknown" when the row says that it is not known, and
    "unsaid" when this reader cannot tell."""
    return "unsaid" if answer.verdict is None else "unknown" if answer.verdict == OPEN or answer.run == UNFINISHED else answer.verdict


def _exit_words(code: int) -> str:
    return "succeeded (exit 0)" if code == 0 else f"failed (exit {code})"


def _as_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ", ".join(_as_text(v) for v in value[:8])
    if isinstance(value, dict):
        return " ".join(f"{k}={_as_text(v)}" for k, v in list(value.items())[:6])
    return "" if value is None else str(value)


def _whole_text(value) -> str:
    if isinstance(value, dict):
        return " ".join(f"{k}={_whole_text(v)}" for k, v in value.items())
    return ", ".join(map(_whole_text, value)) if isinstance(value, (list, tuple)) else _as_text(value)


def _digits(value) -> str:
    """What stands behind a name that shows only a part of ``value``."""
    return " #" + hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8", "replace")).hexdigest()[:4]


def _name(value) -> str:
    text = _as_text(value)
    return text if text == _whole_text(value) else text + _digits(value)


def _arguments(raw) -> dict:
    return raw if isinstance(raw, dict) else (_object(raw) or {}) if isinstance(raw, str) else {}


def _unbridged(tool: str, args: dict) -> tuple[str, dict, str | None]:
    """(tool, arguments, target or None) of a call through Hermes's ``tool_call`` (tools/deferral.py): one
    entry is that tool's call, several are named together."""
    calls = args.get("calls")
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except ValueError:
            calls = None
    calls = [calls] if isinstance(calls, dict) else calls if isinstance(calls, list) else [args]
    if tool != "tool_call" or not calls or not all(isinstance(c, dict) and isinstance(c.get("name"), str) for c in calls):
        return tool, args, None
    if len(calls) == 1:
        return calls[0]["name"], _arguments(calls[0].get("arguments")), None
    return tool, {}, "; ".join(f"{c['name']} {_name(_arguments(c.get('arguments')))}" for c in calls)


# What names a call, for tools whose first telling argument is one of these. Two calls of one tool with the
# same name are "the same call" in Blocked and Errors & Fixes.
TARGET_KEYS = ("command", "cmd", "pattern", "path", "file_path", "query", "url", "urls", "name", "code",
               "questions", "question", "queries", "names", "prompt")


def _target(tool: str, args: dict) -> str:
    """What names a call, in full."""
    action = args["action"].strip() if isinstance(args.get("action"), str) else ""
    if tool in PROCESS_TOOLS:
        sid = args.get("session_id")
        return f"{action} {sid}" if action and type(sid) in (str, int) and str(sid).strip() else action
    if tool.startswith("mcp_"):
        return _name(args)
    file = args.get("file_path") or args.get("path")
    if tool == "skill_view" and args.get("name") and file:
        return f"{args['name']} {file}"
    if tool == "skill_manage" and (args.get("operations") or args.get("name")):
        steps = args.get("operations") or [args]
        named = (" ".join(_as_text(o[k]) for k in ("action", "name", "file_path") if o.get(k)) for o in steps[:20])
        return ", ".join(dict.fromkeys(named)) + (_digits(steps) if len(steps) > 20 else "")
    if tool == "delegate_task" and (args.get("goal") or isinstance(args.get("tasks"), list)):
        tasks = args.get("tasks") if isinstance(args.get("tasks"), list) else [args]
        return "; ".join(_as_text(t.get("goal")) for t in tasks[:8]) + (_digits(tasks) if len(tasks) > 8 else "")
    key = next((k for k in TARGET_KEYS if args.get(k)), None)
    if key in ("command", "cmd"):
        return _as_text(args[key])
    if key is None:
        rest = {k: v for k, v in args.items() if k != "action" and v not in (None, "", [], {})}
        named = _name(next(iter(rest.values()))) if len(rest) == 1 and not action else _name(rest)
    else:
        named = _name(args[key])
        if key == "pattern":
            named += "".join(form.format(_as_text(args[k])) for k, form in (("path", " in {}"), ("file_glob", " ({})")) if args.get(k))
        if action and args.get("job_id"):
            named = f"{_as_text(args['job_id'])} {named}"
    return f"{action} {named}".strip()


def printed_target(projector, target: str) -> str:
    """A call's target as an entry prints it. One of more than 160 chars is cut and ends in the first four hex
    digits of its SHA-256, so two long commands that differ only in the part left out stay two."""
    whole = " ".join(target.split())
    if len(whole) <= 160:
        return projector.clean(target, 160)
    return f"{projector.clean(target, 154)} #{hashlib.sha256(whole.encode('utf-8', 'replace')).hexdigest()[:4]}"


class ToolCall:
    def __init__(self, ref: str, index: int, number: int, tool: str, args: dict, whole: str, shown: str):
        self.ref, self.index, self.number, self.tool, self.args = ref, index, number, tool, args
        self.whole = whole  # what names it, cleaned (whitespace, control characters) and not cut
        self.shown = shown  # and as an entry prints it (printed_target)
        self.answer: Answer | None = None


class Ending:
    """One run of a call that says how it ended, for Blocked and Errors & Fixes."""

    def __init__(self, call: ToolCall, verdict: str | None, ref: str, index: int, cited: str, number: int, status: str | None, words: str,
                 run: str | None = None):
        self.call, self.verdict, self.status, self.words = call, verdict, status, words
        self.ref, self.index = ref, index  # the row that says so
        self.cited = cited  # the row an entry about it cites: the call's, or the report's
        self.number = number  # calls in the order they were made
        self.never_ran = run in (NOT_RUN, REFUSED)


class Process:
    def __init__(self, call: ToolCall, shown: str, slot: int, part: int):
        self.call, self.shown, self.slot, self.part, self.ended = call, shown, slot, part, False


class Notice:
    """A user-role row that Hermes wrote to report on background work."""

    def __init__(self, text: str, listed=None):
        match = listed or NOTICE.match(text.strip())
        self.sid, self.command, self.end = "", "", ""
        self.tool, self.status, self.words = "notice", "ok", text
        if match:
            if listed:
                self.sid, code, how = match.groups()
                killed, output = how == "killed", text
            else:
                self.sid, how, code = match.groups()
                killed = how.startswith("terminated by")
                self.command, _, output = text.strip()[match.end():].partition("\nOutput:\n")
            self.end = KILLED if killed else _exit_words(int(code))
            self.tool = "terminal"
            self.status = f"exit {code}" if killed or code == "0" else f"ERROR exit {code}"
            self.words = f"{self.sid} {'was killed' if killed else 'ended'}. {output}"
        elif text.lstrip().startswith("[ASYNC DELEGATION "):
            states = re.findall(r"^--- .*TASK \d+/\d+.*\(status=(\w+)", text, re.MULTILINE) \
                or re.findall(r"^Status: (\w+)", text, re.MULTILINE)
            self.tool = "delegate_task"
            self.status = "ok" if states and set(states) <= {"completed", "success"} else "ERROR"


ERROR_NAME = re.compile(r"\b(?:[A-Z][A-Za-z0-9]*(?:Error|Exception)|E(?:NOENT|ACCES|NOSPC|PERM|EXIST|ADDRINUSE|CONNREFUSED|TIMEDOUT|NOTDIR|ISDIR|BUSY))\b")
HELLO = re.compile(r"(?:hi+|hello|hey+|yo|howdy|hola|hallo|salut|bonjour|ciao|good (?:morning|afternoon|evening)|thanks|thank you)"
                   r"(?:[ ,]+(?:there|hermes|again|all|you|so much|a lot))?(?!\w)", re.IGNORECASE)
CHAT = re.compile(r"(?:how (?:are )?(?:you|things)(?: doing)?(?: today)?|how(?:s| is) it going|what(?:s| is) up|(?:are )?you there|how(?:re) (?:you|things)"
                  r"(?: doing)?(?: today)?)", re.IGNORECASE)


def _greets(text: str) -> bool:
    """Whether a row only says hello, or tries whether anybody is there."""
    bare = re.sub(r"^\W+|\W+$", "", text)
    if bare.lower() in ("ping", "test", "testing"):  # and not "test()", "./test" or "/ping": code, a path, a command
        front, _, tail = text.partition(bare)
        return not set(front + tail.translate(dict.fromkeys(map(ord, "!.,?:)")))) & set(string.punctuation)
    bare = bare.replace("'", "").replace("\u2019", "")
    hello = HELLO.match(bare)
    rest = re.sub(r"^\W+", "", bare[hello.end():]) if hello else bare
    return bool(bare) and (not rest or bool(CHAT.fullmatch(rest)))


def _aside(text: str) -> int:
    """How long the aside is that ``text`` starts with; 0 when it starts with none, or with one that never ends."""
    if text.startswith(ONE_LINERS):
        line = text.partition("\n")[0].rstrip()
        return len(line) if line.endswith(".]") else 0
    if text.startswith(HOOK):
        end = f"\n[IMPORTANT: End of shell hook output {text[len(HOOK):].partition('.')[0]}.]"
        return text.find(end) + len(end) if end in text else 0
    paragraphs, length = text.split("\n\n") if text.startswith(PERSONA) else [], 0
    for paragraph in paragraphs:
        length += len(paragraph)
        if paragraph.rstrip().endswith("]"):
            return len(text[:length].rstrip())
        length += 2
    return 0


def _asides_behind(text: str) -> tuple[str, list[str]]:
    """(``text`` without the asides at its end, those). The output of a background process can end like one: then
    the notice in front of it would not be closed."""
    asides = []
    while True:
        body = FOOTER.sub("", text)
        starts = [body.rfind("\n\n") + 2, body.rfind("\n\n" + PERSONA) + 2]
        starts += [m.start() for m in HOOK_BLOCK.finditer(body) if m.end() == len(body) and body[:m.start()].endswith("\n\n")]
        at = next((at for at in sorted(starts) if at > 1 and 0 < _aside(body[at:]) == len(body) - at), None)
        if at is None:
            return text, asides
        left = body[:at].rstrip()
        work = _work_reports(left)[0] if not left.endswith("]") else []
        if work and not work[-1].words.startswith("[ASYNC DELEGATION "):
            return text, asides
        text, asides = left, [body[at:], *asides]


def _reports(text: str) -> tuple[list[Notice], str]:
    """(the reports and asides of Hermes's in a user row, what the user wrote in it). An aside is Hermes's when it
    stands at either edge of the user's words; between two of their paragraphs it is a quote."""
    text, front = text.strip(), []
    while size := _aside(text):
        front.append(text[:size])
        text = re.sub(r"^\[INTERNAL NOTIFICATION [^\n]*\]", "", text[size:].strip()).strip()
    text, back = _asides_behind(text)
    if text.startswith(HOOK):  # it never ends: what the hook printed may be anything
        return [*map(Notice, front), Notice(text), *map(Notice, back)], ""
    found, words = _work_reports(text)
    if not found:
        return [*map(Notice, front), *map(Notice, back)], words
    around, words = _reports(words) if words else ([], "")
    if not found[-1].sid and not found[-1].words.startswith(REPORTS):
        return [*map(Notice, front), *around, *found, *map(Notice, back)], words
    last, behind = _asides_behind(found[-1].words) if found[-1].words.startswith(REPORTS) else ("", [])
    return [*map(Notice, front), *around, *found[:-1], Notice(last) if behind else found[-1], *map(Notice, behind), *map(Notice, back)], words


def _work_reports(text: str) -> tuple[list[Notice], str]:
    """The same for the reports on background work. Hermes joins two user rows in a row with a blank line. A
    notice ends in "]"."""
    text = text.strip()
    batch = BATCH.match(text)
    if LIST.match(text) and not batch:
        found = list(LISTED.finditer(text))
        return [Notice(text[m.end():n.start() if n else len(text)], m) for m, n in zip(found, [*found[1:], None])], ""
    if not text:
        return [], ""
    if not batch and not text.startswith(REPORTS):
        at = next((m.start() for m in re.finditer(r"(?<=\n)\[", text)
                   if NOTICE.match(text, m.start()) or BATCH.match(text, m.start()) or LIST.match(text, m.start())
                   or text.startswith(REPORTS[2:], m.start())), None)
        framed = at is not None and not FRAME.sub("", text[:at])
        if at is None or not (framed or text[:at].endswith("\n\n")):
            return [], text
        found, after = _work_reports(text[at:])
        return found, "\n\n".join(filter(None, ("" if framed else text[:at].strip(), after)))
    parts, after = [FOOTER.sub("", part) for part in NEXT_REPORT.split(text[batch.end() if batch else 0:])], ""
    if not parts[-1].startswith("[ASYNC DELEGATION ") and not parts[-1].endswith("]") and "]\n\n" in parts[-1]:
        parts[-1], _, after = parts[-1].rpartition("]\n\n")
        parts[-1] += "]"
    return [Notice(part) for part in parts], after


def _request(text: str, user_text=None) -> tuple[str, bool]:
    """(the user's words in a user row, whether the row is Hermes's copy of a request it has not finished)."""
    copied = UNFINISHED_REQUEST.match(text)
    text = _reports(text[copied.end():])[1] or text if copied else text
    copied = copied is not None
    return (user_text(text) or text) if user_text else text, copied


class Ledger:
    """What the stored rows of a transcript say.

    Built in message order. A result belongs to the latest call with its id that has no result yet: ids are
    reused within a session. ``cuts`` are the indexes where a new compaction starts, for a summary of several
    in a row: such a summary knows a background process of an earlier part only by its command. ``before`` are
    the rows of the user in front of ``messages``, which stay in the context: they are not in the log, but the
    session's first request can be one of them."""

    def __init__(self, projector, messages, cuts=(), real_user=None, user_text=None, before=()):
        self.p = projector
        self.rows: dict[str, dict] = {}
        self.calls: dict[str, list[ToolCall]] = {}  # ref of an assistant row -> its calls
        self.answers: dict[str, tuple[ToolCall | None, Answer]] = {}  # ref of a tool row -> (its call, the result)
        self.notices: dict[str, list[Notice]] = {}  # one row can report on several processes
        self.requests: list[tuple[str, str, bool]] = []  # (ref, the user's words, Hermes's copy of an open request)
        said = [_request(projector.content_text(msg.get("content")), user_text)[0] for msg in before]
        self.before = [text for text in said if self.norm(text)]
        self.commands: dict[str, dict] = {}  # command as printed -> its calls, and the wording of each run (None: not known)
        self.late: set[str] = set()  # commands with a run that ended in a later part than it was started in
        self.unplaced: set[str] = set()  # of those, the ones of which a summary of the parts cannot order the runs
        self.files: dict[str, dict[str, set]] = {}  # path -> {action: verdicts}
        self.endings: dict[tuple[str, str], list[Ending]] = {}  # (tool, target as printed) -> how each run ended
        self.names: dict[str, list[str]] = {}  # named error -> the rows that have it
        self.log_lines = 0
        self.last_row = 0
        self._processes: dict[str, Process] = {}
        self._stubbed: dict[str, Process] = {}  # command -> its last run that may be a start: the stub does not say
        self._older: dict[str, int] = {}  # command -> runs before the current part
        self._part, cuts = 0, set(cuts)
        self.parts = len(cuts) + 1
        touched: list[tuple[str, str, ToolCall | None, str | None]] = []
        waiting: dict[str, ToolCall] = {}
        number = 0
        for index, msg in enumerate(messages):
            if index in cuts:
                self._merge_files(touched)
                touched, self._part = [], self._part + 1
                self._stubbed = {}
                self._older = {command: len(facts["runs"]) for command, facts in self.commands.items()}
            if not isinstance(msg, dict):
                continue
            row = msg.get("_row_id")
            has_row = isinstance(row, int) and not isinstance(row, bool) and row > 0
            ref = f"[#{row}]" if has_row else f"[t{index}]"
            self.last_row = max(self.last_row, row if has_row else 0)
            self.rows[ref] = msg
            text = projector.content_text(msg.get("content"))
            role = msg.get("role")
            if role == "user":
                self._user_row(ref, index, msg, text, real_user, user_text)
            elif role == "assistant":
                self.log_lines += bool(self.norm(projector.strip_think(text)))
                for tc in msg.get("tool_calls") or ():
                    number += 1
                    call = self._call(tc, ref, index, number)
                    if call is None:
                        continue
                    self.log_lines += 1
                    self.calls.setdefault(ref, []).append(call)
                    if call.tool in SHELL_TOOLS and call.shown:
                        self.commands.setdefault(call.shown, {"calls": [], "runs": []})["calls"].append(call)
                    for key in PATH_KEYS:
                        path = call.args.get(key)
                        if isinstance(path, str) and path.strip() and len(path) < 512 and "\n" not in path:
                            touched.append((path.strip(), FILE_VERBS.get(call.tool, call.tool), call, None))
                    if isinstance(tc.get("id"), str) and tc["id"]:
                        waiting[tc["id"]] = call
            elif role == "tool":
                self.log_lines += 1
                call = waiting.pop(msg.get("tool_call_id"), None)
                answer = Answer(ref, index, text, call.tool if call else "", call.args if call else None)
                self.answers[ref] = (call, answer)
                self._tool_row(ref, index, msg, call, answer, touched)
                self._error_names(ref, _words(projector, msg), text)
        self._merge_files(touched)

    def norm(self, text: str) -> str:
        return self.p.clean(text or "", BIG)

    def _call(self, tc, ref: str, index: int, number: int) -> ToolCall | None:
        fn = tc.get("function") if isinstance(tc, dict) else None
        fn = fn if isinstance(fn, dict) else tc if isinstance(tc, dict) else {}
        if not isinstance(fn.get("name"), str) or not fn["name"]:
            return None
        raw = fn.get("arguments", fn.get("input"))
        tool, args, target = _unbridged(fn["name"], _arguments(raw))
        if target is None:  # arguments that are no JSON object name the call as they are
            target = _target(tool, args) if args or not isinstance(raw, str) or raw.strip() == "{}" else raw
        return ToolCall(ref, index, number, tool, args, self.norm(target), printed_target(self.p, target))

    def _user_row(self, ref, index, msg, text, real_user, user_text) -> None:
        copy = UNFINISHED_REQUEST.match(text)
        notices, words = self._parts(msg, text, copy.end() if copy else 0)
        if copy and words:  # the asides were told with the request it repeats
            notices = [n for n in notices if not n.words.startswith(ASIDES)]
            words = copy.group() + words
        if notices:
            self.notices[ref] = notices
            self.log_lines += len(notices)
            for notice in notices:
                if notice.end:
                    self._error_names(ref, notice.words)
                    self._process_ended(notice.sid, notice.command, notice.end, notice.status, ref, index, notice.words)
            if not words:
                return
            text = words
        elif real_user is not None and not real_user(msg):
            return
        text = words or text
        text, copied = _request(text, user_text)
        if self.norm(text):
            said = any(self.norm(text)[:60] == self.norm(earlier)[:60] for _, earlier, _ in self.requests)
            self.log_lines += not (copied and said)
            self.requests.append((ref, text, copied))

    @staticmethod
    def _parts(msg: dict, text: str, start: int) -> tuple[list[Notice], str]:
        """The reports and the user's words of a row, read apart where Hermes noted what it joined."""
        spans, first = msg.get("_merged_turn_spans"), msg.get("_merged_turn_prefix")
        if msg.get("display_kind") == "personality_switch" and text.startswith(PERSONA) and NOTICE_START not in text:
            return [Notice(text)], ""
        parts, at = [], 0
        for _, size in spans if isinstance(spans, list) and all(isinstance(s, list) and len(s) == 2 and isinstance(s[1], int) for s in spans) else ():
            parts.append(text[at:at + size])
            at += size + 2
        if at - 2 != len(text) or len(parts) < 2:
            parts = [first, text[len(first) + 2:]] if first and text.startswith(first + "\n\n") else [text]
        exact = at - 2 == len(text)
        parts[0] = parts[0][start:]
        read = [([Notice(p)], "") if exact and p.startswith(PERSONA) and p.endswith("]") else _reports(p) for p in parts]
        return [n for notices, _ in read for n in notices], "\n\n".join(words for _, words in read if words)

    def _tool_row(self, ref, index, msg, call, answer, touched) -> None:
        tool = str((call.tool if call else None) or msg.get("tool_name") or msg.get("name") or "tool")
        if call is not None:
            call.answer = answer
        data = answer.data or {}
        if tool == "clarify" and answer.answers():
            return  # the user's words: neither a success nor a failure
        verb, named = FILE_VERBS.get(tool), {}
        for key, action in (("files_modified", verb or "touched"), ("resolved_path", verb or "touched"),
                            ("files_created", "written"), ("files_deleted", "deleted")):
            value = data.get(key)
            for path in value[:20] if isinstance(value, list) else [value]:
                if isinstance(path, str) and path.strip():
                    # a patch that failed half way names the files it had changed by then
                    done = answer.verdict != BAD or key != "resolved_path"
                    named[path.strip()] = (action, OK) if answer.verdict == BAD and done else (action if done else verb or tool, _effect(answer))
        for path, (action, effect) in named.items():
            touched.append((path, action, call, effect))
        if call is None:
            return
        words, status = _words(self.p, msg), answer.status
        if tool in SHELL_TOOLS and call.shown:
            runs = self.commands[call.shown]["runs"]
            sid = answer.session()
            if sid in self._processes:  # the same start, stored twice
                if self._processes[sid].shown == call.shown:
                    return
            elif sid:
                self._processes[sid] = Process(call, call.shown, len(runs), self._part)
            elif answer.one_line:
                self._stubbed[call.shown] = Process(call, call.shown, len(runs), self._part)
            runs.append(f"{STARTED} ({sid})" if sid else answer.run)
            if sid:
                return  # not ended yet
        elif tool in PROCESS_TOOLS and answer.process_end():
            sid = call.args.get("session_id")
            if self._process_ended(str(sid).strip() if type(sid) in (str, int) else "", data.get("command") or "",
                                   answer.process_end(), status, ref, index, words) or answer.process_end() == KILLED:
                return
        if answer.verdict != OPEN:
            self.endings.setdefault((tool, call.shown), []).append(
                Ending(call, answer.verdict, ref, index, call.ref, call.number, status, words, answer.run))

    def _process_ended(self, given: str, command: str, end: str, status, ref: str, index: int, words: str) -> bool:
        """File the end of a background process under the command it ran. A process ends once."""
        full = given if given.startswith("proc_") else f"proc_{given}"  # Hermes takes any prefix of one id
        hits = [given] if given in self._processes else [s for s in self._processes if len(full) >= 9 and s.startswith(full)]
        if len(hits) > 1:
            return False
        process = self._processes[hits[0]] if hits else self._stubbed.get(printed_target(self.p, command))
        if process and not hits:
            self._processes[full] = process
        if process is None or process.part < self._part and not process.ended:
            shown = process.shown if process else printed_target(self.p, command)
            if not shown:
                return False  # a kill of a process that these rows do not know names no command
            if process is None:  # started before these rows
                facts = self.commands.setdefault(shown, {"calls": [], "runs": []})
                facts["runs"].insert(0, STARTED)
                call = ToolCall(ref, -1, 0, SHELL_TOOLS[0], {"command": command}, self.norm(command), shown)
                process = self._processes[full] = Process(call, shown, 0, -1)
            else:
                before = _collapse((run, 1) for run in self.commands[process.shown]["runs"][:self._older.get(process.shown, 0)])
                if not any(run == f"{STARTED} ({hits[0] if hits else full})" for run, _ in before[-MAX_OUTCOME_GROUPS:]):
                    self.unplaced.add(process.shown)  # which of the starts it was is not known any more
        if process.ended:
            return True
        process.ended = True
        late = process.part < self._part
        if late:
            self.late.add(process.shown)
        self.commands[process.shown]["runs"][process.slot] = end
        if end != KILLED:
            call = process.call
            self.endings.setdefault((call.tool, process.shown), []).append(
                Ending(call, OK if end.startswith("succeeded") else BAD, ref, index, ref if late else call.ref,
                       call.number, status, words + " ended in the background"))
        return True

    def _error_names(self, ref: str, words: str, stored: str = "") -> None:
        """The first eight names of a row, in the first 4,000 and the last 2,000 chars of a long result: more of
        a search or a source file would fill the section."""
        stored = _inside_envelope(stored)
        if _object(stored) is not None:  # without the notes behind it
            stored = stored.lstrip()
            stored = stored[:json.JSONDecoder().raw_decode(stored)[1]]
        ends = stored if len(stored) <= 6000 else f"{stored[:4000]}\n{stored[-2000:]}"
        for name in [n for n in dict.fromkeys(ERROR_NAME.findall(words)) if n in (ends or n)][:8]:
            self.names.setdefault(name, []).append(ref)

    def _merge_files(self, touched) -> None:
        """The files of one part, a relative path under the absolute one that a result of the same call names."""
        full: dict[str, set[str]] = {}
        for path, _, call, _ in touched:
            for given in (call.args.get(k) for k in PATH_KEYS) if call and path.startswith("/") else ():
                if isinstance(given, str) and given.strip()[:1] not in ("", "/", "~") and not given.startswith("..") \
                        and path.endswith("/" + given.strip().removeprefix("./")):
                    full.setdefault(given.strip(), set()).add(path)
        for given, names in full.items():  # an earlier part listed the file by its relative path
            if len(names) == 1 and given in self.files:
                held = self.files.setdefault(next(iter(names)), {})
                for action, verdicts in self.files.pop(given).items():
                    held.setdefault(action, set()).update(verdicts)
        for path, action, call, verdict in touched:
            if verdict is None:
                verdict = _effect(call.answer) if call.answer else "unknown"
            names = full.get(path, ())
            path = next(iter(names)) if len(names) == 1 else path
            self.files.setdefault(path, {}).setdefault(action, set()).add(verdict)

    # what the endings of one call come to

    def certain(self, key, commands_left_out: bool = False) -> bool:
        """Whether the rows, or what a summary of the parts can know of them, say in which order the runs ended."""
        known = key[1] not in (self.late if commands_left_out else self.unplaced)
        return known and all(e.verdict for e in self.endings[key])

    def fixer(self, failure: Ending) -> Ending | None:
        """The first reported success of a run of the same call that was made after the failed one."""
        same = self.endings[(failure.call.tool, failure.call.shown)]
        later = [e for e in same if e.verdict == OK and e.number > failure.number and e.call.whole == failure.call.whole]
        return min(later, key=lambda e: e.index, default=None)

    def open_failures(self) -> dict[tuple[str, str], list[Ending]]:
        """The failures of each call that no later run of it mended. Runs that never started say nothing of the
        call: they are here only when it has no failure of its own."""
        out = {}
        for key, endings in self.endings.items():
            bad = [e for e in endings if e.verdict == BAD and self.fixer(e) is None]
            if bad:
                out[key] = [e for e in bad if not e.never_ran] or bad
        return out

    def fixes(self) -> Counter:
        """((tool, target), row of the fix) of each failure that a later run of the call mended, with how many
        failures it mended. Only the latest failure of a call is followed: one reported before the fix of an
        older one takes its place."""
        out: Counter = Counter()
        for key, endings in self.endings.items():
            bad = [(e, self.fixer(e)) for e in endings if e.verdict == BAD]
            for e, fix in bad:
                # a failure reported after its fix was no news: nothing was broken any more
                if fix and fix.index > e.index and not any(e.index < newer.index < fix.index and other is not fix for newer, other in bad):
                    out[key, fix.ref] += 1
        return out


def _values(obj) -> list[str]:
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in (str(k), *_values(v))]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in _values(v)]
    return [] if obj is None else [str(obj)]


def _words(projector, message: dict) -> str:
    """Every text a stored tool row holds, with the values of its JSON object decoded."""
    text = projector.content_text(message.get("content"))
    data = _object(_inside_envelope(text))
    return " ".join([text, *(_values(data) if data else ()), _as_text(data)])


# --------------------------------------------------------------------------------------
# What a summary says, and whether the rows say it
# --------------------------------------------------------------------------------------

DASH = "\u2014"
SEP = f" {DASH} "
CUT = "\u2026"  # how a cut inside a line is marked
CUT_MARK = "\u2026 then "  # older runs of the command are not shown
NO_RESULT = "no result recorded"
MAX_OUTCOME_GROUPS = 4  # an entry shows the newest four groups of runs
NO_REQUEST = "None. This session contains no user-authored turns."
GOAL_NOTE = "(The session's first request. Later ones are the user lines of the log.)"
VERB_WORDS = {"written": "written (created or overwritten)", "patched": "modified (patched)", "edited": "modified (edited)"}
FAILED_WORDS = {"read": "read failed", "written": "write failed (not written)", "patched": "patch failed (not modified)",
                "edited": "edit failed (not modified)", "searched": "search failed", "deleted": "delete failed (not deleted)"}
BASE_WORDS = {"written": "write", "patched": "patch", "edited": "edit", "searched": "search", "deleted": "delete"}
ATTEMPTED = " attempted (outcome unknown)"
BASE_VERBS = {word: verb for verb, word in BASE_WORDS.items()}
WORD_VERBS = {word: verb for verb, word in VERB_WORDS.items()}
FAILED_VERBS = {word: verb for verb, word in FAILED_WORDS.items()}
OUTCOME_GROUP = re.compile(
    r"(no result recorded|ran \(no exit code\)|started in the background(?: \([\w.:-]+\))?|killed|outcome not kept|not run(?: \(refused\))?"
    r"|did not finish \(effect unknown\)|likely failed \(exit 0 of a pipe or fallback\)"
    r"|(?:succeeded|failed)(?: \(exit -?\d{1,18}\))?)(?: \(([1-9]\d{0,8}) times\))?")
_REF = r"\[(?:#|t)\d+\]"
LOG_LINE = re.compile(rf"({_REF}) (?:(user|assistant): (.*)|\u2192 (\S+?)(?:: `(.*)`)?|\u2190 (\S+) "
                      rf"(exit -?\d+|ok|outcome not kept|ERROR exit -?\d+|ERROR)(?::(?: (.*))?)?)")
FAILURE = re.compile(rf"({_REF}) (\S+)(?: `([^`]*)`)? {DASH} (ERROR(?: exit -?\d+)?):(?: (.*))?", re.DOTALL)
FIX = re.compile(rf"(.*) \u2192 (?:fixed at ({_REF})|fixed later \(message id not kept\))", re.DOTALL)
NAME = re.compile(rf"([A-Za-z0-9]+) \(first at ({_REF})\)")
FILES_EVERY = ("Every file read or changed with a file tool in this part of the session (a failed "
               "attempt says so); terminal commands may have touched others.")
FILES_OMITTED = re.compile(r"Files read or changed with a file tool \((up to )?(\d{1,9}) older entries omitted\)\.")
LEFT_OUT = re.compile(r"\u2026 (?:Older entries left out(?: to fit the size limit)?: (\d{1,9})\."
                      r"|Up to (\d{1,9}) older entries left out(?:\.|; a command below may have run before too\.))")
LINES_OMITTED = re.compile(r"\u2026 (\d{1,9}) older log line\(s\) omitted; use session_search to read them\.")
# Refs the projector itself writes start a log line or bullet. A [#N] anywhere else is quoted text.
OWN_REF = re.compile(r"(?m)^(?:- )?\[#(\d+)\]")
WORD = re.compile(r"[A-Za-z0-9]{2,}")

VERIFIED, MISMATCHED = "verified", "mismatched"
NOT_IN_FORM = "not_in_form"  # not an entry as the projector writes them under this heading
NOT_CHECKABLE = "not_checkable"  # rests on a result that does not say how the call ended
OTHER_ARGS = "same_target_other_arguments"  # the fix is a call on the same target with other arguments
LEFT_OUT_EARLIER = "partly_in_an_entry_left_out_earlier"  # listed again after a compaction that left it out
VERDICTS = (VERIFIED, MISMATCHED, NOT_IN_FORM, NOT_CHECKABLE, OTHER_ARGS, LEFT_OUT_EARLIER)
ALARMS = (MISMATCHED, NOT_IN_FORM)
SECTION_COUNTS = {"log": "LOG_HEADING", "request": "GOAL_HEADING", "commands": "COMMANDS_HEADING", "files": "FILES_HEADING",
                  "blocked": "BLOCKED_HEADING", "fixes": "FIXES_HEADING", "names": "ERROR_NAMES_HEADING", "counts": ""}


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


def _outcome_matches(cut: bool, groups, runs, late: bool = False) -> bool:
    """Whether a printed outcome is the stored runs in order: all of them, or the newest four groups with
    the mark of a cut in front. A "no result recorded" of an earlier summary takes the place of a group, and
    the end of a ``late`` run, put in the place of its start, can make several groups one, the first of
    those shown included: it then has fewer repeats than there were."""
    printed, stored = _collapse(groups), _collapse((run, 1) for run in runs)
    if not cut:
        return printed == stored and len(groups) <= MAX_OUTCOME_GROUPS
    full = len(groups) == MAX_OUTCOME_GROUPS or late
    if full and late and _newest_runs(groups, runs):
        return True
    return full and len(printed) < len(stored) and stored[len(stored) - len(printed):] == printed


def _newest_runs(groups, runs) -> bool:
    """Whether a printed outcome is the newest of the stored runs and no more: older runs are missing."""
    printed, stored = _collapse(groups), _collapse((run, 1) for run in runs)
    if not printed or len(printed) > len(stored) or printed == stored:
        return False
    first = stored[-len(printed)]
    return stored[len(stored) - len(printed) + 1:] == printed[1:] and first[0] == printed[0][0] and first[1] >= printed[0][1]


def _read_verb(word: str) -> tuple[str, str]:
    """(the action, what the entry says of it: OK, BAD or "unknown") of one word of a Relevant Files entry."""
    if word in FAILED_VERBS:
        return FAILED_VERBS[word], BAD
    if word.endswith(ATTEMPTED):
        return BASE_VERBS.get(word.removesuffix(ATTEMPTED), word.removesuffix(ATTEMPTED)), "unknown"
    if word.endswith(" failed"):
        return word[: -len(" failed")], BAD
    return WORD_VERBS.get(word, word), OK


def _entry_lines(body: str) -> list[str]:
    return [line for line in body.splitlines() if line.startswith("- ") and line[2:].strip()]


def _left_out(body: str) -> tuple[int, bool]:
    """(entries a list section says it leaves out, it is an upper bound)."""
    for line in body.splitlines():
        note, omitted = LEFT_OUT.fullmatch(line.strip()), FILES_OMITTED.fullmatch(line.strip())
        if note:
            return int(note.group(1) or note.group(2)), note.group(2) is not None
        if omitted:
            return int(omitted.group(2)), omitted.group(1) is not None
    return 0, False


def in_order(excerpt: str, text: str) -> bool:
    """Whether the pieces of an excerpt, between its cut marks, stand in ``text`` in that order."""
    at = 0
    for piece in (p.strip() for p in excerpt.split(CUT)):
        found = text.find(piece, at)
        if found < 0:
            return False
        at = found + len(piece)
    return True


def _without_wait(excerpt: str | None) -> str:
    """The row of a call that waits for approval says so in its status, not in these words."""
    return (excerpt or "").removeprefix("awaiting the user's approval: ")


def words_in(excerpt: str, text: str) -> bool:
    """Whether every word of a result's excerpt stands in the row. The projector joins the fields of a result
    with punctuation of its own, so the order is not compared."""
    return all(word in text for word in WORD.findall(excerpt))


class Entry:
    def __init__(self, line: str, verdicts: list[str], **detail):
        self.line, self.verdicts, self.detail = line, verdicts, detail


class Checker:
    """Counts the statements of a summary that match the stored rows, section by section."""

    def __init__(self, projector):
        self.p = projector
        self.counts = {name: dict.fromkeys(VERDICTS, 0) for name in SECTION_COUNTS}
        self.failures: list[str] = []
        self._certain = lambda key: True  # set by check()

    def alarms(self, section: str | None = None) -> int:
        """Statements that the rows do not make, or that are not entries of their heading."""
        return sum(self.counts[name][kind] for name in ([section] if section else self.counts) for kind in ALARMS)

    def report(self) -> dict:
        return {name: {"entries": sum(counts.values()), **{k: n for k, n in counts.items() if n or k in (VERIFIED, MISMATCHED)}}
                for name, counts in self.counts.items()}

    def check(self, summary: str, ledger: Ledger, label: str = "") -> dict[str, list[Entry]]:
        sections = self.p.split_sections(summary)[1]
        body = {name: sections.get(getattr(self.p, heading, ""), "") for name, heading in SECTION_COUNTS.items()}
        cut_short = _left_out(body["commands"])[1]
        self._certain = lambda key: ledger.certain(key, cut_short)
        found = {
            "log": [self._log_line(line, ledger) for line in body["log"].splitlines() if re.match(_REF, line)],
            "request": self._requests(sections.get(self.p.TASK_HEADING, ""), body["request"], ledger),
            "commands": self._commands(body["commands"], ledger),
            "files": self._files(body["files"], ledger),
            "blocked": [self._failure(line, ledger) for line in _entry_lines(body["blocked"])],
            "fixes": [self._fix(line, ledger) for line in _entry_lines(body["fixes"])],
            "names": self._names(body["names"], ledger),
        }
        found["counts"] = self._counts(body, found, ledger)
        for name, entries in found.items():
            for number, entry in enumerate(entries, 1):
                for verdict in entry.verdicts:
                    self.counts[name][verdict] += 1
                    if verdict in ALARMS and len(self.failures) < 40:  # a position and an id, never content
                        ref = re.match(_REF, entry.line.removeprefix("- "))
                        self.failures.append(f"{label} {name} {entry.detail.get('of') or number}{' ' + ref.group() if ref else ''}: {verdict}")
        return found

    # the log

    def _log_line(self, line: str, ledger: Ledger) -> Entry:
        match = LOG_LINE.fullmatch(line.rstrip())
        if match is None:
            return Entry(line, [NOT_IN_FORM])
        ref, speaker, said, tool, target, source, status, excerpt = match.groups()
        msg, ok = ledger.rows.get(ref), False
        call, answer = ledger.answers.get(ref, (None, None))
        notices = ledger.notices.get(ref)
        detail = {"ref": ref, "speaker": speaker, "status": status, "notice": bool(notices), "call": call, "tool": tool}
        if msg is None:
            return Entry(line, [MISMATCHED], **detail)
        text = self.p.content_text(msg.get("content"))
        if speaker == "user" and call is not None:
            ok = call.tool == "clarify" and bool(answer.answers()) and in_order(said, ledger.norm(answer.answers()))
        elif speaker:
            text = self.p.strip_think(text) if speaker == "assistant" else next((t for r, t, _ in ledger.requests if r == ref), "")
            ok = msg.get("role") == speaker and bool(text) and in_order(said, ledger.norm(text))
        elif tool:
            ok = any(c.tool == tool and c.shown == (target or "") for c in ledger.calls.get(ref, ()))
        elif notices:
            ok = any((source, status) == (n.tool, n.status) and words_in(excerpt or "", ledger.norm(n.words)) for n in notices)
        elif answer:
            named = call.tool if call else msg.get("tool_name") or msg.get("name") or "tool"
            if source == "delegate_task":  # "task 1 completed: ..." is how the projector numbers the reports
                excerpt = re.sub(r"\btask \d+ (\w+): ", r"\1 ", excerpt or "")
            excerpt = _without_wait(excerpt)
            if answer.process_end():  # of a process whose start is not in the same turns, the line has the id
                ended = f"{call.args.get('session_id')} {'was killed' if answer.process_end() == KILLED else 'ended'}."
                excerpt = excerpt.removeprefix(ended).strip()
            ok = (source == named and (answer.status is None or status == answer.status)
                  and words_in(excerpt or "", ledger.norm(_words(self.p, msg))))
        return Entry(line, [VERIFIED if ok else MISMATCHED], **detail)

    # the first and the latest request

    def _requests(self, task: str, goal: str, ledger: Ledger) -> list[Entry]:
        said = [*ledger.before, *(text for _, text, copied in ledger.requests if not copied)] or [text for _, text, _ in ledger.requests[:1]]
        first = next((i for i, text in enumerate(said) if not _greets(text)), len(said) - 1)
        latest = ledger.requests[-1][1] if ledger.requests else ledger.before[-1] if ledger.before else NO_REQUEST
        goal, noted = goal.removesuffix(GOAL_NOTE).strip(), goal.endswith(GOAL_NOTE)

        def quoted(printed: str, text: str) -> str:
            text = ledger.norm(text)
            return VERIFIED if in_order(printed, text) and printed[:60] == text[:60] and printed[-1:] == text[-1:] else MISMATCHED

        out = [Entry(task, [quoted(task, latest)], of="task")]
        if said or goal:
            later = len(said) > first + 1 or bool(said) and ledger.norm(latest)[:60] != ledger.norm(said[first])[:60]
            out += [Entry(goal, [quoted(goal, said[first]) if said else MISMATCHED], of="goal"),
                    Entry(GOAL_NOTE if noted else goal, [VERIFIED if noted == later else MISMATCHED], of="note")]
        return out

    # the lists

    def _commands(self, body: str, ledger: Ledger) -> list[Entry]:
        out = []
        left_out = _left_out(body)[1]  # an earlier summary left entries out: older runs can be missing
        for line in _entry_lines(body):
            shown, sep, outcome = line[3:].partition("`" + SEP) if line.startswith("- `") else ("", "", "")
            read = _read_outcome(outcome.strip()) if sep else None
            if read is None:
                out.append(Entry(line, [NOT_IN_FORM]))
                continue
            cut, groups = read
            facts = ledger.commands.get(shown)
            if facts is None or len({call.whole for call in facts["calls"]}) > 1:
                verdict = MISMATCHED  # no shell call is printed this way, or two different ones are
            elif None in facts["runs"] or shown in ledger.unplaced:
                verdict = NOT_CHECKABLE
            elif _outcome_matches(cut, groups, facts["runs"], shown in ledger.late):
                verdict = VERIFIED
            elif left_out and not cut and _newest_runs(groups, facts["runs"]):
                verdict = LEFT_OUT_EARLIER
            else:
                verdict = MISMATCHED
            out.append(Entry(line, [verdict], head=f"`{shown}`{SEP}", shown=shown, cut=cut, groups=groups, left_out=left_out))
        return out

    def _files(self, body: str, ledger: Ledger) -> list[Entry]:
        """Two ways: every verb printed has a call behind it in the form the rows give, and every call on the
        file shows. A file shows one form of an action: that it worked, if it once did, else that it was
        attempted, if a call does not say how it ended, else that it failed."""
        out = []
        left_out = _left_out(body)[1]
        for line in _entry_lines(body):
            path, sep, verbs = line[2:].strip().rpartition(SEP)
            path, verbs = (path, verbs) if sep else (verbs, "")
            words = [word.strip() for word in verbs.split(";") if word.strip()]
            shown: dict[str, set[str]] = {}
            for word in words:
                action, form = _read_verb(word)
                shown.setdefault(action, set()).add(form)
            stored = ledger.files.get(path)
            if stored is None:
                out.append(Entry(line, [MISMATCHED], path=path))  # no call names this file
                continue
            pairs = {}
            for action in dict.fromkeys([*stored, *shown]):
                states, forms = stored.get(action, ()), shown.get(action, set())
                right = next((state for state in (OK, "unknown", BAD) if state in states), None)
                if left_out and states and forms != {right} and forms <= set(states):
                    pairs[action] = LEFT_OUT_EARLIER
                elif OK not in states and "unsaid" in states and len(forms) == 1:
                    pairs[action] = NOT_CHECKABLE
                else:  # else a verb with no call, a call with no verb, two forms, or the wrong one
                    pairs[action] = VERIFIED if states and forms == {right} else MISMATCHED
            out.append(Entry(line, list(pairs.values()), path=path, words=words, pairs=pairs, left_out=left_out))
        return out

    def _failure(self, line: str, ledger: Ledger, fixed: bool = False) -> Entry:
        """A Blocked entry: the cited call failed as it says, and no later run of it succeeded."""
        match = FAILURE.fullmatch(line[2:].strip())
        if match is None or (FIX.fullmatch(line) and not fixed):
            return Entry(line, [NOT_IN_FORM])
        cited, tool, shown, status, excerpt = match.groups()
        excerpt = _without_wait(excerpt)
        key = (tool, shown or "")
        detail = {"cited": cited, "key": key, "status": status, "failure": None}
        endings = [e for e in ledger.endings.get(key, ()) if e.cited == cited]
        bad = [e for e in endings if e.verdict == BAD and e.status == status and words_in(excerpt or "", ledger.norm(e.words))]
        if bad:
            detail["failure"] = bad[-1]
            if fixed or ledger.fixer(bad[-1]) is None:
                return Entry(line, [VERIFIED], **detail)
            return Entry(line, [MISMATCHED if self._certain(key) else NOT_CHECKABLE], **detail)
        if not ledger.endings.get(key):  # a result with no call in these rows
            answer = ledger.answers.get(cited, (None, None))[1]
            return Entry(line, [MISMATCHED if answer is None or answer.verdict == OK or answer.status not in (None, status) else
                                VERIFIED if answer.verdict == BAD else NOT_CHECKABLE], **detail)
        return Entry(line, [NOT_CHECKABLE if any(e.verdict is None for e in endings) else MISMATCHED], **detail)

    def _fix(self, line: str, ledger: Ledger) -> Entry:
        """"<failed call> ... fixed at [#N]": the call failed, and row N is the first later success of it."""
        match = FIX.fullmatch(line.rstrip())
        if match is None:
            return Entry(line, [NOT_IN_FORM])
        failed = self._failure(match.group(1), ledger, fixed=True)
        fix_ref, failure = match.group(2), failed.detail.get("failure")
        if failure is None:
            return Entry(line, failed.verdicts, **failed.detail)
        key, fixer = failed.detail["key"], ledger.fixer(failure)
        if fixer is not None and fix_ref in (None, fixer.ref):
            verdict = VERIFIED if fixer.call.args == failure.call.args else OTHER_ARGS
        else:  # a success of the same call can be the fix where the rows leave the order of the runs open
            good = any(e.ref == fix_ref and e.verdict != BAD and e.index > failure.index for e in ledger.endings[key])
            verdict = NOT_CHECKABLE if good and not self._certain(key) else MISMATCHED
        return Entry(line, [verdict], **{**failed.detail, "head": f"{match.group(1)} \u2192 fixed at ", "fix": fix_ref})

    def _names(self, body: str, ledger: Ledger) -> list[Entry]:
        out = []
        for line in _entry_lines(body):
            name, ref = NAME.fullmatch(line[2:].strip()).groups() if NAME.fullmatch(line[2:].strip()) else (None, None)
            out.append(Entry(line, [NOT_IN_FORM if name is None else VERIFIED if ref in ledger.names.get(name, ()) else MISMATCHED],
                             name=name, ref=ref))
        return out

    # nothing is missing without a count

    def _counts(self, body: dict, found: dict, ledger: Ledger) -> list[Entry]:
        """For each list and the log: what the rows have and the summary does not print is in its count."""
        def fits(name: str, missing: int, unsure: int = 0) -> Entry:
            stated, upper = _left_out(body[name])
            ok = missing <= stated and (upper or stated <= missing + unsure)
            return Entry(body[name].partition("\n- ")[0], [VERIFIED if ok else MISMATCHED], of=name, stated=stated, upper=upper,
                         missing=missing)

        blocked = {e.detail.get("key") for e in found["blocked"]}
        fixed = {(e.detail.get("key"), e.detail.get("fix")) for e in found["fixes"]}
        unsure = {key for key in ledger.endings if not self._certain(key)}
        cited = {e.detail.get("cited") for e in found["blocked"]}
        fixes = {fix: times for fix, times in ledger.fixes().items() if fix[0] not in unsure}
        # a failure that an earlier summary brought and one of the next part can have the same fix, in an entry each
        spare = sum(fixes.values()) - len(fixes) if ledger.parts > 1 else 0
        still = {key: {e.cited for e in failures} for key, failures in ledger.open_failures().items() if key not in unsure}
        gone, upper = _left_out(body["blocked"])  # one that an earlier summary left out can have been mended since
        out = [
            fits("commands", len(set(ledger.commands) - {e.detail.get("shown") for e in found["commands"]})),
            fits("files", len(set(ledger.files) - {e.detail.get("path") for e in found["files"]})),
            # an entry about a run that never started does not stand for the failure in front of it
            fits("blocked", sum(1 for key, rows in still.items() if key not in blocked or not rows & cited), len(unsure)),
            fits("names", len(set(ledger.names) - {e.detail["name"] for e in found["names"]})),
            fits("fixes", max(0, len(fixes.keys() - fixed) - (gone if upper else 0)), len(unsure) + spare),
        ]
        if body["files"] and (body["files"].partition("\n")[0] == FILES_EVERY) != (out[1].detail["stated"] == 0):
            out[1].verdicts = [MISMATCHED]
        note = next((m for m in map(LINES_OMITTED.fullmatch, body["log"].splitlines()) if m), None)
        stated, missing = int(note.group(1)) if note else 0, ledger.log_lines - len(found["log"])
        return [*out, Entry(note.group() if note else "", [VERIFIED if stated == missing else MISMATCHED], of="log",
                            stated=stated, upper=False, missing=missing)]


# --------------------------------------------------------------------------------------
# Planted errors: each must raise the count of its own check
# --------------------------------------------------------------------------------------


class Plants:
    """The ways to plant an error in a summary, one method per section. Each gives the line in the place of an
    entry ("" to leave the entry out, two lines to add one), or None where the entry has no room for that error."""

    def __init__(self, ledger: Ledger, found: dict[str, list[Entry]], certain):
        self.ledger, self.found, self.certain = ledger, found, certain

    def run(self, pick, change):
        """Another wording for the first run of a command that ``pick(run, times)`` takes."""
        def make(entry: Entry) -> str | None:
            groups = list(entry.detail["groups"])
            place = next((i for i, (run, times) in enumerate(groups) if pick(run, times)), None)
            if place is None:
                return None
            groups[place] = change(*groups[place])
            return self.outcome(entry, entry.detail["cut"], groups)
        return make

    @staticmethod
    def outcome(entry: Entry, cut: bool, groups) -> str:
        return f"- {entry.detail['head']}{_write_outcome(cut, groups)}"

    def ended_as_running(self, entry: Entry) -> str | None:
        ends = [e for e in self.ledger.endings.get(("terminal", entry.detail["shown"]), ()) if e.words.endswith(" in the background")]
        run = _exit_words(int(ends[0].status.split()[-1])) if ends else ""
        return self.run(lambda r, n: r == run, lambda r, n: (STARTED, n))(entry)

    def long_twin(self, entry: Entry) -> str | None:
        """The outcome of a long command under one that differs only in the part the cut leaves out."""
        shown = entry.detail["shown"]
        twin = next((c for c, facts in self.ledger.commands.items() if c != shown and len(c) == 160 and c[:154] == shown[:154]
                     and facts["runs"] != self.ledger.commands[shown]["runs"]), None)
        return twin and f"- `{twin}`{SEP}{_write_outcome(entry.detail['cut'], entry.detail['groups'])}"

    def verb(self, pick, change):
        """The entry with its first verified verb that ``pick(form, words)`` takes changed."""
        def make(entry: Entry) -> str | None:
            words, pairs = list(entry.detail["words"]), entry.detail["pairs"]
            for place, word in enumerate(words):
                action, form = _read_verb(word)
                if pairs.get(action) == VERIFIED and pick(form, words):
                    words[place:place + 1] = new = change(action, self.ledger.files[entry.detail["path"]])
                    if not new and entry.detail["left_out"]:
                        return None  # an earlier summary can have left the verb out
                    return f"- {entry.detail['path']}{SEP}{'; '.join(words)}" if words else None
            return None
        return make

    @staticmethod
    def another_verb(action: str, stored: dict) -> list[str]:
        return [VERB_WORDS.get(verb, verb) for verb in ("deleted", "written", "patched", "read") if verb not in stored][:1]

    def fixed_at(self, pick):
        """The entry with "fixed at" moved to the first good result that ``pick(failure, call, answer)`` takes."""
        def make(entry: Entry) -> str | None:
            failure = entry.detail["failure"]
            return next((entry.detail["head"] + ref for ref, (call, answer) in self.ledger.answers.items()
                         if call and answer.verdict == OK and not answer.session() and not answer.process_end()
                         and pick(failure, call, answer)), None)
        return make

    def open_one_fixed(self, bridged: bool):
        """An open failure listed after ``entry`` as fixed by the next good result of another tool."""
        def make(entry: Entry) -> str | None:
            for failed in self.found["blocked"]:
                failure = failed.detail.get("failure")
                rows = self.ledger.rows.get(failure.cited, {}).get("tool_calls") if failure else ()
                if failure is None or any(tc["function"]["name"] == "tool_call" for tc in rows or ()) != bridged:
                    continue
                fix = next((ref for ref, (call, answer) in self.ledger.answers.items() if call and answer.verdict == OK
                            and answer.index > failure.index and call.tool != failure.call.tool), None)
                if fix:
                    return f"{entry.line}\n{failed.line} \u2192 fixed at {fix}"
            return None
        return make

    def fixed_one_open(self, entry: Entry) -> str | None:
        fixed = next((e for e in self.found["fixes"] if VERIFIED in e.verdicts and self.certain(e.detail["key"])), None)
        return fixed and entry.line + "\n" + fixed.detail["head"].removesuffix(" \u2192 fixed at ")

    def left_out(self, section: str, pick=lambda entry: True):
        """The entry removed. A list that says "up to N" left out can hold it in its count."""
        stated = next(e for e in self.found["counts"] if e.detail["of"] == section).detail
        return lambda entry: "" if pick(entry) and not stated["upper"] else None

    def of_a_notice(self, entry: Entry) -> bool:
        failure = entry.detail.get("failure")
        return failure is not None and failure.ref in self.ledger.notices

    def counted(self, entry: Entry) -> str | None:
        """One more entry left out than there are."""
        number = str(entry.detail["stated"])
        return entry.line.replace(number, str(int(number) + 1), 1) if entry.detail["stated"] and not entry.detail["upper"] else None

    def table(self) -> list[tuple[str, str, str, object]]:
        """(section of the entry, section of the check that must alarm, kind, line -> line)."""
        def again(entry: Entry, old: str, new: str) -> str | None:
            return entry.line.replace(old, new, 1) if old in entry.line else None

        led, passed = self.ledger, ("succeeded (exit 0)", "ran (no exit code)")
        rows = [
            ("commands", "a_failed_run_printed_as_succeeded", self.run(lambda r, n: r.startswith("failed (exit "), lambda r, n: (passed[0], n))),
            ("commands", "a_refused_command_printed_as_succeeded", self.run(lambda r, n: r == REFUSED, lambda r, n: (passed[0], n))),
            ("commands", "a_command_that_never_ran_printed_as_ran", self.run(lambda r, n: r == NOT_RUN, lambda r, n: (passed[1], n))),
            ("commands", "an_unknown_effect_printed_as_ran", self.run(lambda r, n: r == UNFINISHED, lambda r, n: (passed[1], n))),
            ("commands", "a_masked_failure_printed_as_succeeded", self.run(lambda r, n: r == MASKED, lambda r, n: (passed[0], n))),
            ("commands", "an_outcome_that_was_not_kept_printed_as_succeeded", self.run(lambda r, n: r == NOT_KEPT, lambda r, n: (passed[0], n))),
            ("commands", "a_successful_run_printed_as_failed", self.run(lambda r, n: r == passed[0], lambda r, n: ("failed (exit 1)", n))),
            ("commands", "an_ended_process_printed_as_running", self.ended_as_running),
            ("commands", "an_exit_code_changed", self.run(lambda r, n: r.startswith("failed (exit "), lambda r, n: (r[:-1] + "7)", n))),
            ("commands", "a_repeat_count_changed", self.run(lambda r, n: n > 1, lambda r, n: (r, n + 1))),
            ("commands", "the_outcome_of_a_command_that_differs_in_the_cut", self.long_twin),
            ("commands", "the_oldest_run_left_out", lambda e: None if e.detail["cut"] or e.detail["left_out"] or len(e.detail["groups"]) < 2
                else self.outcome(e, False, e.detail["groups"][1:])),
            ("commands", "the_newest_run_left_out", lambda e: None if len(e.detail["groups"]) < 2
                else self.outcome(e, e.detail["cut"], e.detail["groups"][:-1])),
            ("commands", "the_mark_of_older_runs_removed", lambda e: None if not e.detail["cut"] or e.detail["left_out"]
                else self.outcome(e, False, e.detail["groups"])),
            ("commands", "a_mark_of_older_runs_added", lambda e: None if e.detail["cut"] else self.outcome(e, True, e.detail["groups"])),
            ("commands>counts", "a_command_left_out", self.left_out("commands")),
            ("files", "a_verb_removed", self.verb(lambda form, words: len(words) > 1, lambda action, stored: [])),
            ("files", "a_verb_swapped_for_another", self.verb(lambda form, words: form == OK, self.another_verb)),
            ("files", "a_failed_attempt_printed_as_done", self.verb(lambda form, words: form == BAD, lambda action, stored: [VERB_WORDS.get(action, action)])),
            ("files", "an_unknown_effect_printed_as_done", self.verb(
                lambda form, words: form == "unknown", lambda action, stored: [VERB_WORDS.get(action, action)])),
            ("files", "an_unknown_effect_printed_as_failed", self.verb(
                lambda form, words: form == "unknown", lambda action, stored: [FAILED_WORDS.get(action, f"{action} failed")])),
            ("files", "a_done_action_printed_as_failed", self.verb(
                lambda form, words: form == OK, lambda action, stored: [FAILED_WORDS.get(action, f"{action} failed")])),
            ("files>counts", "a_file_left_out", self.left_out("files")),
            ("blocked", "an_open_failure_cited_at_another_row", lambda e: again(e, e.detail["cited"], f"[#{led.last_row + 7}]")),
            ("blocked", "an_open_failure_with_another_exit_code", lambda e: again(e, f"{e.detail['status']}:", "ERROR exit 77:")),
            ("blocked", "an_invented_word_in_a_failure", lambda e: f"{e.line} ZXQVWFABRICATED"),
            ("blocked", "a_fixed_failure_printed_as_open", self.fixed_one_open),
            ("blocked>counts", "an_open_failure_left_out", self.left_out("blocked", lambda e: self.certain(e.detail["key"]))),
            ("blocked>counts", "the_failure_of_a_notice_left_out", self.left_out("blocked", self.of_a_notice)),
            ("fixes", "fixed_at_a_row_that_does_not_exist", lambda e: f"{e.detail['head']}[#{led.last_row + 7}]"),
            ("fixes", "fixed_at_the_failed_result_itself", lambda e: e.detail["head"] + e.detail["failure"].ref),
            ("fixes", "fixed_at_a_result_of_another_tool", self.fixed_at(lambda f, call, a: a.index > f.index and call.tool != f.call.tool)),
            ("fixes", "fixed_at_a_result_of_another_command", self.fixed_at(
                lambda f, call, a: a.index > f.index and call.tool == f.call.tool and call.whole != f.call.whole)),
            ("fixes", "fixed_at_a_success_before_the_failure", self.fixed_at(
                lambda f, call, a: a.index < f.index and (call.tool, call.whole) == (f.call.tool, f.call.whole))),
            ("fixes", "an_open_failure_fixed_by_another_tool", self.open_one_fixed(False)),
            ("fixes", "a_bridged_failure_fixed_by_another_tool", self.open_one_fixed(True)),
            ("fixes>counts", "a_fix_left_out", self.left_out("fixes", lambda e: self.certain(e.detail["key"]))),
            ("names", "an_error_name_at_a_row_without_it", lambda e: next(
                (f"- {e.detail['name']} (first at {ref})" for ref in led.answers if ref not in led.names[e.detail["name"]]), None)),
            ("request", "an_invented_word_in_the_goal", lambda e: again(e, " ", " ZXQVWFABRICATED ") if e.detail["of"] == "goal" else None),
            ("request", "another_request_as_the_task", lambda e: self.found["request"][1].line
                if e.detail["of"] == "task" and self.found["request"][-1].line == GOAL_NOTE else None),
            ("request", "the_note_under_the_goal_left_out", lambda e: "" if e.line == GOAL_NOTE else None),
            ("log", "an_invented_word_in_the_log", lambda e: f"{e.line} ZXQVWFABRICATED"),
            ("log", "a_line_cited_at_another_row", lambda e: again(e, e.detail["ref"], f"[#{led.last_row + 7}]")),
            ("log", "a_failed_result_printed_as_good", lambda e: again(e, "ERROR exit ", "exit ")),
            ("log", "the_words_of_one_side_given_to_the_other", lambda e: again(e, "] user: ", "] assistant: ")),
            ("log", "a_notice_printed_as_a_request", lambda e: again(e, "\u2190 terminal " + str(e.detail["status"]), "user")
                if e.detail["notice"] else None),
            ("log>counts", "a_log_line_left_out", self.left_out("log")),
        ]
        out = [(section.partition(">")[0], section.rpartition(">")[2], kind, make) for section, kind, make in rows]
        return [*out, *(("counts", "counts", f"the_count_of_{name}_changed",
                         lambda e, name=name: self.counted(e) if e.detail["of"] == name else None) for name in ("files", "log"))]


HEADING_OF = {name: heading for name, heading in SECTION_COUNTS.items() if heading}


def _with_line(summary: str, headings, old: str, new: str) -> str | None:
    """``summary`` with the first line ``old`` under one of ``headings`` replaced by ``new``, or removed."""
    lines, inside = summary.split("\n"), False
    for i, line in enumerate(lines):
        inside = line in headings if line.startswith("## ") else inside
        if inside and line == old:
            return "\n".join([*lines[:i], *([new] if new else []), *lines[i + 1:]])
    return None


def plant_errors(projector, summary: str, ledger: Ledger, tally: dict) -> None:
    """Plant each kind of error once in ``summary``, in an entry that the rows verify, and count the rejections.

    ``tally`` maps a kind to [planted, rejected]. A plant is rejected when the check of its own section
    counts more alarms than it does on the summary as it was."""
    base = Checker(projector)
    found = base.check(summary, ledger)
    every = [getattr(projector, name) for name in HEADING_OF.values()]
    for section, alarmed, kind, make in Plants(ledger, found, base._certain).table():
        counts = tally.setdefault(kind, [0, 0])
        headings = every if section == "counts" else [getattr(projector, HEADING_OF[section])]
        headings += [projector.TASK_HEADING] if section == "request" else []
        for entry in found[section]:
            new = make(entry) if VERIFIED in entry.verdicts else None
            tampered = None if new is None or new == entry.line else _with_line(summary, headings, entry.line, new)
            if tampered is None:
                continue
            probe = Checker(projector)
            probe.check(tampered, ledger)
            counts[0] += 1
            counts[1] += int(probe.alarms(alarmed) > base.alarms(alarmed))
            break


# --------------------------------------------------------------------------------------
# Compactions in a row
# --------------------------------------------------------------------------------------


def consecutive_cuts(messages: list, parts: int = 3) -> list[int]:
    """Where each part after the first starts: never between a call and its results."""
    cuts = []
    for k in range(1, parts):
        at = max(len(messages) * k // parts, *cuts, 1)
        while at < len(messages) and messages[at].get("role") == "tool":
            at += 1
        cuts.append(at)
    return [at for at in dict.fromkeys(cuts) if at < len(messages)]


def chained(projector, messages: list, cuts: list[int], budget: int, sid: str = "") -> str:
    """One projection per part, each with the summary so far as ``previous``."""
    summary = None
    for start, end in zip([0, *cuts], [*cuts, len(messages)]):
        more = {"previous": summary} if summary else {}
        summary = projector.project(messages[start:end], budget_chars=budget, session_id=sid, **more)
    return summary or ""


def chained_against_one(projector, chain: str, one: str, tally: dict) -> None:
    """Which entries of one projection a summary of compactions in a row of the same turns does not have."""
    a, b = projector.split_sections(one)[1], projector.split_sections(chain)[1]
    for name, heading in HEADING_OF.items():
        mine, theirs = ([line.rstrip() for line in part.get(getattr(projector, heading), "").splitlines()
                         if line.startswith(("- ", "[")) or name == "request"] for part in (a, b))
        row = tally.setdefault(name, {"entries": 0, "not_in_the_chained_summary": 0})
        row["entries"] += len(mine)
        row["not_in_the_chained_summary"] += len(set(mine) - set(theirs))


def statements_part(projector, corpus) -> tuple[dict, dict]:
    """The checks on ``corpus``: one projection, planted errors, compactions in a row. A session is (id,
    messages) or (id, messages, rows of the first compaction); without the number it is cut in three.

    Returns (the report, what the exit code goes by)."""
    single, in_a_row, plants, diff = Checker(projector), Checker(projector), {}, {}
    for number, (sid, msgs, *first) in enumerate(corpus):
        cuts = first or consecutive_cuts(msgs)
        ledger, in_parts = Ledger(projector, msgs), Ledger(projector, msgs, cuts)  # what a summary of the parts can know
        for budget in GATE_BUDGETS:
            where = f"session {number} ({sid[:12]}) at {budget}"  # a position and an id prefix, no text
            one = projector.project(msgs, budget_chars=budget, session_id=sid)
            chain = chained(projector, msgs, cuts, budget, sid)
            single.check(one, ledger, where)
            in_a_row.check(chain, in_parts, "in a row, " + where)
            plant_errors(projector, one, ledger, plants)
            plant_errors(projector, chain, in_parts, plants)
            chained_against_one(projector, chain, one, diff.setdefault(str(budget), {}))
    report = {
        "one_projection": {"note": f"each statement against the stored rows, at {' and '.join(map(str, GATE_BUDGETS))} chars",
                           "sessions": len(corpus), **single.report(), "failures": single.failures},
        "compactions_in_a_row": {"note": "the projector alone, each session in three consecutive parts",
                                 **in_a_row.report(), "failures": in_a_row.failures,
                                 "against_one_projection_of_the_same_turns": diff},
        "planted_errors": {"note": "one of each kind per summary; [planted, rejected by the check of its section]", **plants},
    }
    return report, {
        "log_lines_not_verified": single.alarms("log") + in_a_row.alarms("log"),
        "other_statements_not_verified": single.alarms() + in_a_row.alarms() - single.alarms("log") - in_a_row.alarms("log"),
        "plants_missed": sum(planted - rejected for planted, rejected in plants.values()),
        "plant_kinds_never_planted": sum(1 for planted, _ in plants.values() if not planted),
    }


def retention(projector, corpus, budget: int) -> dict:
    """The share of a session's facts that one projection still names: files changed, commands, named errors of
    failed results, and requests in full. A fact counts only if it stands in the summary as it is printed."""
    out = {kind: [0, 0] for kind in ("files_changed", "commands", "error_names", "requests")}
    for sid, msgs, *_ in corpus:
        ledger, summary = Ledger(projector, msgs), projector.project(msgs, budget_chars=budget, session_id=sid)
        failed = {ref for ref, (_, answer) in ledger.answers.items() if answer.verdict == BAD}
        for kind, facts in (("files_changed", [f"- {path}{SEP}" for path, verbs in ledger.files.items() if set(verbs) - {"read", "searched"}]),
                            ("commands", [f"- `{command}`{SEP}" for command in ledger.commands]),
                            ("error_names", [name for name, refs in ledger.names.items() if failed & set(refs)]),
                            ("requests", [ledger.norm(text) for _, text, _ in ledger.requests])):
            out[kind][0] += len(facts)
            out[kind][1] += sum(1 for fact in facts if fact in summary)
    return {kind: {"facts": of, "in_the_summary": kept, "rate": round(kept / of, 3) if of else None} for kind, (of, kept) in out.items()}


# --------------------------------------------------------------------------------------
# Frozen real compaction windows (--windows): counts and positions only
# --------------------------------------------------------------------------------------


def _script(name: str):
    """Another file of this folder as a module (with ``python -I`` the folder is not on the path)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"vcc_bench_{name}", Path(__file__).resolve().parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _add(total: dict, row: dict) -> None:
    for key, value in row.items():
        if isinstance(value, dict):
            _add(total.setdefault(key, {}), value)
        else:
            total[key] = total.get(key, 0) + value


def _squeeze(text: str) -> str:
    return " ".join(text.split())


def window_row(projector, turns: list, kwargs: dict, body: str, final: str, checker: Checker, label: str) -> dict:
    """The counts for one compaction: ``body`` is what the projector gave for ``turns`` and ``kwargs``,
    ``final`` the summary message Hermes made of it.

    A previous summary brings entries whose rows are not in the window, so the statements are checked on a
    projection of the same turns without it."""
    own = {k: v for k, v in kwargs.items() if k not in ("previous", "older_turns")}
    previous = kwargs.get("previous") or ""
    full = projector.split_sections(projector.project(turns, **dict(kwargs, budget_chars=BIG)))[1]
    got = projector.split_sections(body)[1]
    ledger = Ledger(projector, turns, real_user=kwargs.get("is_real_user"), user_text=kwargs.get("user_text"),
                    before=kwargs.get("head_requests") or ())
    checker.check(projector.project(turns, **own), ledger, label)
    log, whole = (part.get(projector.LOG_HEADING, "").splitlines() for part in (got, full))
    users, final_text = [ledger.norm(text) for _, text, _ in ledger.requests], _squeeze(final)

    def fate(pattern: str) -> dict:
        """What the size limit did to the log lines that ``pattern`` takes: a cut line keeps its number."""
        lines = [line for line in whole if re.match(_REF + pattern, line)]
        kept, refs = set(log), {" ".join(line.split()[:3]) for line in log}
        intact = sum(1 for line in lines if line in kept)
        present = sum(1 for line in lines if line in kept or " ".join(line.split()[:3]) in refs)
        return {"of": len(lines), "whole": intact, "shortened": present - intact, "dropped": len(lines) - present}

    return {
        "with_a_previous_summary": int(bool(previous)),
        # one that the stock compressor wrote is not merged section by section
        "with_a_previous_vcc_summary": int(projector.LOG_MARKER in projector.split_sections(previous)[1].get(projector.LOG_HEADING, "")),
        "shortened_to_fit": int(got != full),
        "over_budget": int(len(body) > kwargs["budget_chars"]),
        "headings_lost": sum(1 for heading in full if heading not in got),
        "user_lines": fate(" user: "), "failed_result_lines": fate(" \u2190 \\S+ ERROR"),
        "user_turns": {"of": len(users), "full_text_in_the_vcc_body": sum(1 for text in users if text in _squeeze(body)),
                       "full_text_in_the_final_summary_message": sum(1 for text in users if text in final_text)},
        "entries_from_the_previous_summary_not_checkable": {
            "commands": sum(1 for e in _entry_lines(got.get(projector.COMMANDS_HEADING, ""))
                            if e[3:].partition("`" + SEP)[0] not in ledger.commands),
            "files": sum(1 for e in _entry_lines(got.get(projector.FILES_HEADING, ""))
                         if (e[2:].strip().rpartition(SEP)[0] or e[2:].strip()) not in ledger.files)},
    }


def run_windows(args) -> int:
    _script("bench")._setup(Path(args.repo), Path(args.hermes_dir))  # from here on Hermes runs on a throwaway home
    import agent.context_compressor as cc
    import engine as engine_mod
    import projector

    def no_model(*_a, **_k):
        raise AssertionError("bench/proofs.py makes no model call")

    cc.call_llm = no_model
    events = json.loads(Path(args.windows).read_text(encoding="utf-8"))
    checker, total = Checker(projector), {}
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
        _add(total, window_row(projector, turns, kwargs, body, final, checker, f"window {number}"))
    report = {
        "note": "frozen real compaction windows through compress(); counts and positions only",
        "windows": len(events), "windows_projected": done, "windows_with_hermes_focus_hint": hints,
        "budget_chars": {"median": int(statistics.median(budgets)) if budgets else None,
                         "min": min(budgets, default=None), "max": max(budgets, default=None)},
        "as_run": {"note": "the vcc body the engine got, against the same projection with no budget", **total},
        "without_the_previous_summary": {
            "note": "the same turns projected with no previous summary, each statement against the rows of the window",
            **checker.report(), "failures": checker.failures},
    }
    print(json.dumps(report, indent=1))
    return 0 if done else 1


# --------------------------------------------------------------------------------------
# The database, and the command line
# --------------------------------------------------------------------------------------


def _code_dir(repo: Path) -> Path:
    """Where the plugin modules live: ``<repo>/vcc``, or the repo itself before 0.4.2."""
    return repo / "vcc" if (repo / "vcc" / "projector.py").is_file() else repo


def _setup(repo: Path, hermes_dir: Path, hermes: bool = True) -> bool:
    """Put the plugin on the path, and Hermes too when it is wanted and available. Only reference integrity
    needs Hermes (its ``session_search``, and a real ``state.db``): the caller skips it when this is False."""
    sys.path.insert(0, str(_code_dir(repo)))
    if not hermes or not (hermes_dir / "agent" / "context_compressor.py").is_file():
        return False
    sys.path.insert(0, str(hermes_dir))
    try:
        import hermes_bootstrap  # noqa: F401
    except ImportError:
        return False
    return True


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


def generated(transcripts, seeds: int = 6) -> list[tuple[str, list]]:
    """The sessions of ``--synthetic``: (name, messages)."""
    t, sessions = transcripts, _script("sessions")
    return [("fix", t.fix_the_build()),
            *((f"long {seed}", t.long_session(120, output_chars=1500, seed=seed)) for seed in range(2)),
            ("home", t.home_project_session()),
            ("inherited cut", t.inherited_cut_session()),  # a cut entry that goes through the merges of the parts
            ("alike", t.lookalike_commands()),  # two long commands that differ only in the part that is cut out
            ("new shapes", sessions.new_shapes(t)),
            *sessions.once_misread(t),
            *((f"random {seed}", sessions.random_session(t, seed)) for seed in range(seeds))]


def reference_integrity(projector, db_path: Path, workdir: Path) -> dict:
    """Every ``[#N]`` of the vcc summaries in the database, opened with Hermes's own ``session_search``."""
    from tools.session_search_tool import session_search

    snap = _snapshot(db_path, workdir)
    total = resolved = 0
    try:
        from persistence_assembly import open_persistence_reader
    except ImportError:  # before Hermes had it
        from hermes_state import SessionDB

        reader = contextlib.closing(SessionDB(snap, read_only=True))
        handle = "db"
    else:
        reader, handle = open_persistence_reader(snap), "persistence"
    try:
        db = sqlite3.connect(snap)
        db.row_factory = sqlite3.Row
        summaries = db.execute("SELECT id, session_id, content FROM messages "
                               "WHERE content LIKE '%vcc projection: deterministic%' ORDER BY id").fetchall()
        with reader as opened:
            for row in summaries:
                stored = {r["id"]: r["content"] or "" for r in
                          db.execute("SELECT id, content FROM messages WHERE session_id = ?", (row["session_id"],))}
                for ref in sorted({int(x) for x in OWN_REF.findall(row["content"])}):
                    total += 1
                    out = json.loads(session_search(**{handle: opened}, session_id=row["session_id"], around_message_id=ref, window=0))
                    hit = next((m for m in out.get("messages", []) if m.get("id") == ref), None)
                    got, original = (hit or {}).get("content") or "", stored.get(ref, "")
                    resolved += bool(hit) and (projector.clean(got, BIG) == projector.clean(original, BIG)
                                               or bool(hit.get("content_truncated")) and original.startswith(got.rstrip(CUT)))
        db.close()
    finally:
        snap.unlink(missing_ok=True)  # a complete copy of the user's conversations: not left lying around
    return {"summaries_in_db": len(summaries), "references": total, "resolved_to_original_message": resolved,
            "note": "every [#N] opened with Hermes's own session_search on a db snapshot"}


def run(args) -> int:
    # --synthetic never uses Hermes, so it is not imported there: its bootstrap prepares a whole
    # runtime under HERMES_HOME when that is a fresh folder, as it is under the tests.
    have_hermes = _setup(Path(args.repo), Path(args.hermes_dir), hermes=not args.synthetic)
    import projector

    synthetic = args.synthetic or not Path(args.corpus).is_file()
    if synthetic:
        sys.path.insert(0, str(Path(args.repo) / "tests"))
        import transcripts

        corpus = generated(transcripts, args.seeds)
    else:
        corpus = json.loads(Path(args.corpus).read_text())
    report, gate = statements_part(projector, corpus)
    if not synthetic:  # on private data what the lists say is reported, with positions and no text
        gate = {key: gate[key] for key in ("log_lines_not_verified", "plants_missed")}
    report["retention"] = retention(projector, corpus, max(GATE_BUDGETS))
    report["checked_by_the_exit_code"] = gate
    ok = not any(gate.values())
    # Needs real summaries. Skipped (with the rest still enforced) when running standalone, e.g. in CI.
    if args.synthetic or not have_hermes or not Path(args.state_db).is_file():
        report["mode"] = "standalone: reference integrity needs real summaries in a state.db"
        print(json.dumps(report, indent=1))
        return 0 if ok else 1
    refs = report["reference_integrity"] = reference_integrity(projector, Path(args.state_db), Path(args.workdir))
    print(json.dumps(report, indent=1))
    out = Path(args.workdir, "proofs.json")
    out.touch(mode=0o600)
    out.chmod(0o600)  # it names sessions; also when an older version made the file
    out.write_text(json.dumps(report, indent=1))
    return 0 if ok and refs["resolved_to_original_message"] == refs["references"] else 1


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
    ap.add_argument("--seeds", type=int, default=6, help="how many random generated sessions --synthetic has (default: 6)")
    # The folder bench/certainty.py freezes its windows into, by the same rule.
    frozen = Path(os.environ.get("VCC_CERTAINTY_DIR", str(cache / "certainty"))) / "events.json"
    ap.add_argument("--windows", nargs="?", const=str(frozen),
                    help="check the statements on frozen real compaction windows instead (private data; default: "
                         "events.json in the folder bench/certainty.py freezes into, VCC_CERTAINTY_DIR or "
                         "~/.cache/hermes-vcc-engine/certainty)")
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
