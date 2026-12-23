"""The benchmark and proof scripts' own helpers. None of this needs Hermes or any private data."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT

import projector
import transcripts
from transcripts import assistant, call, long_session, result, user

BENCH = ROOT / "bench"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"vcc_bench_{name}", BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bench():
    return load("bench")


@pytest.fixture(scope="module")
def proofs():
    return load("proofs")


# ----------------------------------------------------------------------------- restart through the bootstrap

def _first_line(tree: ast.Module, func: str, predicate) -> int | None:
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func)
    return min((n.lineno for n in ast.walk(fn) if predicate(n)), default=None)


def _is_attr_call(node, owner: str, attr: str) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attr
            and isinstance(node.func.value, ast.Name) and node.func.value.id == owner)


def _sets_argv0(node) -> bool:
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return False
    target = node.targets[0]
    return (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute)
            and target.value.attr == "argv" and isinstance(target.slice, ast.Constant) and target.slice.value == 0
            and "__file__" in ast.unparse(node.value) and "resolve" in ast.unparse(node.value))


@pytest.mark.parametrize("script", ["bench", "proofs", "accuracy", "chain"])
def test_scripts_that_change_directory_first_make_their_own_path_absolute(script):
    """Hermes's bootstrap can restart the running script and locates it with ``sys.argv[0]``. These
    import it after ``os.chdir``, so a relative ``bench/x.py`` would resolve against the new
    directory and the restart would not find the file."""
    source = (BENCH / f"{script}.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    chdir = _first_line(tree, "main", lambda n: _is_attr_call(n, "os", "chdir"))
    absolute = _first_line(tree, "main", _sets_argv0)
    assert chdir is not None, "the script no longer changes directory; this test can go"
    assert absolute is not None and absolute < chdir


def test_argv0_is_absolute_when_the_bootstrap_would_read_it(monkeypatch, tmp_path, bench):
    seen = {}

    def fake_run(args):
        seen.update(argv0=sys.argv[0], cwd=os.getcwd())
        return 0

    monkeypatch.setattr(bench, "run", fake_run)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", ["bench/bench.py", "--corpus", str(tmp_path / "c.json"),
                                      "--golden", str(tmp_path / "g.json")])
    assert bench.main() == 0
    assert seen["cwd"] != str(ROOT)
    assert Path(seen["argv0"]).is_absolute() and Path(seen["argv0"]) == (BENCH / "bench.py").resolve()


# ----------------------------------------------------------------------------- reproducible compress hashes

_HEADING = "Archived tool output (exact originals; read_file a path to recover one):"


def _compacted(home: str, stamp: str, ids=("ab12cd34", "0f0f0f0f"), repeat: str = "") -> list[dict]:
    listed = "\n".join(f"- {home}/cache/pruned/sess-1_{stamp}_terminal_{i}{repeat}.json" for i in ids)
    return [
        {"role": "user", "content": f"## Goal\nship it\n\n{_HEADING}\n{listed}"},
        {"role": "tool", "tool_call_id": "c9", "content":
            f"[terminal] ran `make` -> exit 0, 3 lines output \u2014 full result: {home}/cache/pruned/"
            f"sess-1_{stamp}_terminal_99aa88bb{repeat}.json"},
        {"role": "assistant", "content": [{"type": "text", "text": f"see {home}/cache/pruned/x_{stamp}_read_file_12345678.txt"}]},
    ]


def test_archive_references_hash_the_same_on_every_run(bench):
    one = _compacted("/tmp/vcc-bench-home-aaaa", "20261204T182614Z")
    two = _compacted("~/.hermes", "20270101T000001Z")
    assert bench._sha(one) != bench._sha(two)
    assert bench._sha(bench.stable_archive_refs(one)) == bench._sha(bench.stable_archive_refs(two))
    # a name Hermes had to suffix because the file already existed is the same archive
    again = _compacted("/tmp/vcc-bench-home-aaaa", "20261204T182614Z", repeat="_1")
    assert bench.stable_archive_refs(again) == bench.stable_archive_refs(one)
    text = bench.stable_archive_refs(one)[0]["content"]
    assert "- cache/pruned/sess-1_STAMP_terminal_ab12cd34.json" in text and "vcc-bench-home" not in text
    assert one[0]["content"].count("vcc-bench-home") == 2  # the input is left as it was


def test_archive_list_order_does_not_depend_on_the_second_a_file_was_written_in(bench):
    def listing(*names):
        return f"summary\n\n{_HEADING}\n" + "\n".join(f"- ~/.hermes/cache/pruned/{n}" for n in names) + "\nafter"

    # Hermes sorts by file name. Same second: by tool and id. Across a second boundary: by time first.
    same_second = listing("s_20261204T182614Z_read_file_bbbbbbbb.txt", "s_20261204T182614Z_terminal_aaaaaaaa.json")
    crossed = listing("s_20261204T182614Z_terminal_aaaaaaaa.json", "s_20261204T182615Z_read_file_bbbbbbbb.txt")
    assert same_second != crossed
    assert bench.stable_archive_refs(same_second) == bench.stable_archive_refs(crossed)
    assert bench.stable_archive_refs(crossed).endswith("\nafter")


def test_a_real_change_in_what_was_archived_still_changes_the_hash(bench):
    base = bench.stable_archive_refs(_compacted("~/.hermes", "20261204T182614Z"))
    for other in (
        _compacted("~/.hermes", "20261204T182614Z", ids=("ab12cd34", "11111111")),   # another tool call
        _compacted("~/.hermes", "20261204T182614Z", ids=("ab12cd34",)),              # one archive fewer
        [dict(m, content=m["content"].replace("sess-1_", "sess-2_")) if isinstance(m["content"], str) else m
         for m in _compacted("~/.hermes", "20261204T182614Z")],                      # another session
        [dict(m, content=m["content"].replace("_terminal_", "_patch_")) if isinstance(m["content"], str) else m
         for m in _compacted("~/.hermes", "20261204T182614Z")],                      # another tool
    ):
        assert bench.stable_archive_refs(other) != base


def test_text_without_archive_references_is_returned_untouched(bench):
    plain = [{"role": "user", "content": "- not/an/archive.json\n- cache/other/file.txt"}, {"n": 3, "x": None}]
    assert bench.stable_archive_refs(plain) == plain
    text = "no references here"
    assert bench.stable_archive_refs(text) is text


# A stand-in for Hermes's bootstrap that does to the temp directory what the real one does
# (hermes_constants.apply_scratch_tmp_env): unless the user set one, TMPDIR, TMP and TEMP are pointed at
# <HERMES_HOME>/cache/scratch, and HERMES_SCRATCH_DIR names that folder so a child can tell whose value it is.
_BOOTSTRAP = (
    "import os, tempfile\n"
    "HOME_AT_IMPORT = os.environ.get('HERMES_HOME')\n"
    "_ours = os.environ.get('HERMES_SCRATCH_DIR', '')\n"
    "if all(os.environ.get(k, '') in ('', _ours) for k in ('TMPDIR', 'TMP', 'TEMP')):\n"
    "    _scratch = os.path.join(HOME_AT_IMPORT, 'cache', 'scratch')\n"
    "    os.makedirs(_scratch, exist_ok=True)\n"
    "    for k in ('TMPDIR', 'TMP', 'TEMP', 'HERMES_SCRATCH_DIR'):\n"
    "        os.environ[k] = _scratch\n"
    "    tempfile.tempdir = None\n"
)
_TEMP_VARS = ("TMPDIR", "TMP", "TEMP", "HERMES_SCRATCH_DIR")


def _run_bench_setup(tmp_path, temp_env: dict, killed: bool = False):
    """Run ``bench._setup`` in a child whose profile is ``tmp_path/profile``, then write one archive copy
    into the home it made. Returns the child, the profile, the home and the temp directory after the setup."""
    hermes = tmp_path / "hermes"
    hermes.mkdir()
    (hermes / "hermes_bootstrap.py").write_text(_BOOTSTRAP, encoding="utf-8")
    profile = tmp_path / "profile"
    profile.mkdir()
    code = (
        "import importlib.util, os, signal, sys, tempfile\n"
        "from pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('b', {str(BENCH / 'bench.py')!r})\n"
        "b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)\n"
        f"b._setup(Path({str(ROOT)!r}), Path({str(hermes)!r}))\n"
        "import hermes_bootstrap\n"
        "home = Path(os.environ['HERMES_HOME'])\n"
        "assert home.is_dir()\n"
        "(home / 'cache' / 'pruned').mkdir(parents=True); (home / 'cache' / 'pruned' / 'x.json').write_text('{}')\n"
        "print(hermes_bootstrap.HOME_AT_IMPORT); print(home); print(tempfile.gettempdir()); sys.stdout.flush()\n"
        + ("os.kill(os.getpid(), signal.SIGKILL)\n" if killed else "")
    )
    env = {k: v for k, v in os.environ.items() if k not in _TEMP_VARS}
    env.update(HERMES_HOME=str(profile), PYTHONDONTWRITEBYTECODE="1")
    env.update({k: v.replace("<profile>", str(profile)).replace("<tmp>", str(tmp_path)) for k, v in temp_env.items()})
    for key in temp_env:  # the folders exist, as they would
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env)
    seen_by_bootstrap, home, temp_after = done.stdout.split("\n")[:3]
    assert seen_by_bootstrap == str(profile), done.stderr  # the bootstrap still starts on the real profile
    return done, profile, Path(home), Path(temp_after)


_NO_TEMP_SET = {}  # a plain start: the bootstrap moves the temp directory into the profile
_STARTED_BY_HERMES = dict.fromkeys(_TEMP_VARS, "<profile>/cache/scratch")  # the move is inherited
_USER_SET = {"TMPDIR": "<tmp>/user-temp"}  # Hermes leaves a temp directory the user chose alone


@pytest.mark.parametrize("temp_env", [_NO_TEMP_SET, _STARTED_BY_HERMES, _USER_SET],
                         ids=["plain start", "started by Hermes", "user-set TMPDIR"])
def test_the_bench_runs_hermes_on_a_throwaway_home_and_removes_it(tmp_path, temp_env):
    """Through ``bench._setup``, where the benchmark does it. Hermes's bootstrap must still see the real
    profile, which is where it finds its dependencies; everything after it gets the throwaway one. The
    bootstrap also moves the temp directory into the profile, and the throwaway home must not follow it."""
    done, profile, home, temp_after = _run_bench_setup(tmp_path, temp_env)
    assert done.returncode == 0, done.stderr
    assert home.name.startswith("vcc-bench-home-") and not home.exists()
    assert profile not in home.parents
    if temp_env is _USER_SET:
        assert home.parent == temp_after == tmp_path / "user-temp"
    else:  # the stand-in did move the temp directory, as Hermes does, and the home stayed out of it
        assert temp_after == profile / "cache" / "scratch" and home.parent != temp_after
    assert [path for path in profile.rglob("*") if path.is_file()] == []


@pytest.mark.skipif(sys.platform == "win32", reason="needs SIGKILL")
@pytest.mark.parametrize("temp_env", [_NO_TEMP_SET, _STARTED_BY_HERMES], ids=["plain start", "started by Hermes"])
def test_a_killed_bench_run_leaves_its_copies_outside_the_profile(tmp_path, temp_env):
    """A killed run cannot clean up. What it leaves (copies of real tool output) must be in the system
    temp directory, not in the profile, where nothing would ever remove or expect it."""
    import shutil

    done, profile, home, _ = _run_bench_setup(tmp_path, temp_env, killed=True)
    try:
        assert done.returncode < 0, done.stderr
        assert (home / "cache" / "pruned" / "x.json").is_file()  # left behind, as expected of a kill
        assert profile not in home.parents
        assert [path for path in profile.rglob("*") if path.is_file()] == []
    finally:
        if home.name.startswith("vcc-bench-home-"):
            shutil.rmtree(home, ignore_errors=True)


def test_the_bench_refuses_to_run_an_engine_that_would_call_a_model(bench):
    class Engine:
        def __init__(self, engaged):
            self._engaged = engaged

        def update_model(self, **kwargs):
            pass

        def _vcc_engaged(self):
            return self._engaged

    class Module:
        def __init__(self, engaged):
            self.VccEngine = lambda **kwargs: Engine(engaged)

    assert bench._engine(Module(True), "sid")._session_id == "sid"
    with pytest.raises(SystemExit, match="refusing to run"):
        bench._engine(Module(False), "sid")


# ----------------------------------------------------------------------------- the test sandbox

def test_the_test_sandbox_home_is_removed_at_exit():
    code = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(ROOT / 'tests')!r})\n"
        "import conftest\n"
        "assert os.environ['HERMES_HOME'] == str(conftest._SANDBOX) and conftest._SANDBOX.is_dir()\n"
        "(conftest._SANDBOX / 'cache' / 'pruned').mkdir(parents=True)\n"
        "(conftest._SANDBOX / 'cache' / 'pruned' / 'x.json').write_text('{}')\n"
        "print(conftest._SANDBOX)\n"
    )
    # No Hermes checkout for the child: it must not probe or import the real install from inside a test.
    env = dict(os.environ, HERMES_AGENT_DIR="/nonexistent")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env)
    assert done.returncode == 0, done.stderr
    home = Path(done.stdout.strip())
    assert home.name.startswith("vcc-test-home-") and not home.exists()


# ----------------------------------------------------------------------------- bench/proofs.py
# Each statement of a summary is checked against the stored rows, with planted errors as the control.
# Everything here is generated; no Hermes and no private data.

_POINTER = " \u2014 full result: ~/.hermes/cache/pruned/s1_20260101T000000Z_terminal_ab12cd34.json"
DASH = " \u2014 "


def _sessions():
    return [("fix", transcripts.fix_the_build()), ("long", long_session(120, output_chars=1500, seed=1)),
            ("home", transcripts.home_project_session()), ("new", load("sessions").new_shapes(transcripts))]


def _checked(proofs, summary, turns, cuts=()):
    checker = proofs.Checker(projector)
    found = checker.check(summary, proofs.Ledger(projector, turns, cuts), "t")
    return checker, found


def _one_command(answer, *more):
    return [user("Build it.", row=1), assistant("", [call("t1", "terminal", command="make all")], row=2),
            result("t1", answer, "terminal", row=3), *more]


@pytest.mark.parametrize("stub", [
    "[terminal] ran `make all` -> exit 2, 81 lines output",
    "[terminal] ran `make all` -> exit 2, 1 line output | last: linker step did not finish",
    "[terminal] ran `make all` -> exit 2, 81 lines output | last: linker step did not finish" + _POINTER,
    # the last output line ends in stub wording of its own: the command's exit code is the first one
    "[terminal] ran `make all` -> exit 2, 3 lines output | last: [terminal] ran `ls` -> exit 0, 5 lines output",
    "[terminal] ran `make all` -> exit 2, 3 lines output | last: [terminal] ran `ls` -> exit 0, 5 lines output"
    + _POINTER,
])
def test_the_proof_reads_a_stub_exit_code_in_every_form(proofs, stub):
    turns = _one_command(stub)
    summary = projector.project(turns, budget_chars=8000, session_id="s1")
    honest, _ = _checked(proofs, summary, turns)
    assert honest.counts["log"]["verified"] == 3 and honest.alarms() == 0
    # the same log with the failed command called a success must be rejected
    lying, _ = _checked(proofs, summary.replace("← terminal ERROR exit 2: ", "← terminal exit 0: "), turns)
    assert lying.counts["log"]["verified"] == 2 and lying.alarms("log") == lying.alarms() == 1


def test_the_proof_reads_a_stub_past_hermes_skill_safety_rule(proofs):
    """Hermes can append its Skill Safety Rule after a stub's archive pointer; the checker reads past it as
    the projector does, so a log line that calls the failed command a success is still rejected."""
    text = _stub_of_length(300) + proofs.SKILL_SAFETY_SEP + "A skill placeholder containing `[SKILL_PRUNED]` lost its content."
    assert proofs.SKILL_SAFETY_SEP == projector._SKILL_SAFETY_SEP
    turns = _one_command(text)
    summary = projector.project(turns, budget_chars=8000, session_id="s1")
    assert "← terminal ERROR exit 2: " in summary
    honest, _ = _checked(proofs, summary, turns)
    assert honest.counts["log"]["verified"] == 3 and honest.alarms() == 0
    lying, _ = _checked(proofs, summary.replace("← terminal ERROR exit 2: ", "← terminal exit 0: "), turns)
    assert lying.counts["log"]["verified"] == 2 and lying.alarms("log") == 1


def test_the_proof_reads_stubs_by_the_projectors_own_pattern(proofs):
    """``bench/proofs.py`` keeps a copy so that it can check an older checkout too. The copy must not drift."""
    assert proofs.TERMINAL_STUB.pattern == projector._TERMINAL_STUB_RE.pattern
    assert proofs.TERMINAL_STUB.flags == projector._TERMINAL_STUB_RE.flags
    assert proofs.TERMINAL_STUB_MAX == projector._TERMINAL_STUB_MAX == 2000


def _stub_of_length(length: int) -> str:
    head = "[terminal] ran `make all` -> exit 2, 81 lines output \u2014 full result: /"
    tail = "/cache/pruned/s1_20260101T000000Z_terminal_ab12cd34.json"
    stub = head + "d" * (length - len(head) - len(tail)) + tail
    assert len(stub) == length
    return stub


@pytest.mark.parametrize("length,status", [(2000, "ERROR exit 2"), (2001, "ok")])
def test_the_proof_stops_reading_a_stub_where_the_projector_does(proofs, length, status):
    turns = _one_command(_stub_of_length(length))
    summary = projector.project(turns, budget_chars=8000, session_id="s1")
    assert f"← terminal {status}: " in summary
    assert _checked(proofs, summary, turns)[0].alarms() == 0
    # up to 2,000 chars the text is a stub and a log line that calls it a success is rejected; past that
    # it is ordinary output, and the checker has no exit code to hold the line to
    lying, _ = _checked(proofs, summary.replace(f"← terminal {status}: ", "← terminal exit 0: "), turns)
    assert lying.alarms("log") == (1 if length == 2000 else 0)


def test_the_log_check_reads_a_failed_result_with_no_output(proofs):
    """Such a line has nothing after its status, in a new log and when it is read back from an earlier summary."""
    turns = [user("Is the lock there?", row=1), assistant("", [call("t1", "terminal", command="test -f .lock")], row=2),
             result("t1", {"output": "", "exit_code": 1, "error": None}, "terminal", row=3)]
    later = [user("And now?", row=4)]
    one = projector.project(turns, budget_chars=8000, session_id="s")
    two = projector.project(later, budget_chars=8000, session_id="s", previous=one)
    assert _checked(proofs, one, turns)[0].alarms() == 0
    both, _ = _checked(proofs, two, turns + later, cuts=[3])
    assert both.counts["log"]["verified"] == 4 and both.alarms() == 0, both.failures
    lying, _ = _checked(proofs, one.replace("← terminal ERROR exit 1", "← terminal ERROR exit 2"), turns)
    assert lying.alarms("log") == lying.alarms() == 1


def test_the_rows_are_read_without_the_projector(proofs):
    """What the reader makes of each form, next to what was written into the session by hand."""
    sessions = load("sessions")
    turns = sessions.new_shapes(transcripts)
    ledger = proofs.Ledger(projector, turns)
    runs = {command: facts["runs"] for command, facts in ledger.commands.items()}
    long_ones = {command: run for command, run in runs.items() if command.startswith("docker")}
    assert {c: r for c, r in runs.items() if c not in long_ones} == {
        "make check": ["failed (exit 2)", "succeeded (exit 0)"],
        "cargo test --lib": ["failed (exit 101)"],  # through tool_call
        "cargo test --doc": ["succeeded (exit 0)"],
        "git push --force": ["not run (refused)"],
        "rm -rf target": ["not run (refused)"],  # the stub of a refusal
        "make docs": ["not run"],
        "make bundle": ["did not finish (effect unknown)"],
        "pytest -q | tail -5": ["likely failed (exit 0 of a pipe or fallback)"],
        "grep -rn TODO src": ["succeeded (exit 1)"],  # Hermes says: not an error
        "make lint": ["outcome not kept"], "make cov": ["outcome not kept"],  # stubs without an exit code
        "make man": ["not run (refused)"],  # it waits for the user's approval
        "make fuzz": ["failed (exit 2)"],  # a stub with the ends of the output behind it
        "make cache": ["failed (exit 1)"],  # the gateway's list, which names no command
        "make wasm": ["failed (exit 2)"], "make bench": ["succeeded (exit 0)"],  # the stub of a wait; behind a delegation report
        "make fmt": ["succeeded (exit 0)"],  # a note after the JSON object
        "make release": ["failed (exit 2)"], "make deb": ["succeeded (exit 0)"],  # completion notices
        "make tarball": ["failed (exit 2)"],  # the start is a stub
        "npm run dev": ["killed"], "tail -f build.log": ["started in the background (proc_00aa11bb22c4)"],
        "make site": ["failed (exit 3)"],
        "make e2e": ["succeeded (exit 0)", "failed (exit 1)"],
    }
    # two commands that differ only in the part that is cut out are two, by the digest of the whole command
    import hashlib

    whole = [" ".join(sessions.LONG.format(n).split()) for n in (1, 2)]
    assert [command[-6:] for command in long_ones] == [f" #{hashlib.sha256(c.encode()).hexdigest()[:4]}" for c in whole]
    assert list(long_ones.values()) == [["failed (exit 1)"], ["succeeded (exit 0)"]]
    assert {key[1] for key in ledger.open_failures()} == {
        "cargo test --lib", "git push --force", "rm -rf target", "make docs", "make bundle", "pytest -q | tail -5",
        "make wasm", "create deploy", "mode=patch patch=*** Begin Patch", "make release", "make tarball", "make site", "make e2e", next(iter(long_ones)), "make man", "make fuzz", "make cache",
        "1/0", "/srv/parser/CHANGES",  # the stub of the second run does not say whether it failed too
        "parse_row in /srv/parser/lib", "project=parser issue=77"}
    assert ledger.files["/srv/parser/src/ast.rs"] == {"patched": {"ok"}}  # changed before the patch failed
    assert sorted(key for key, _ in ledger.fixes()) == [("patch", "src/lib.rs"), ("terminal", "make check")]
    assert ledger.files["/srv/parser/src/lib.rs"] == {"read": {"ok"}, "patched": {"ok", "bad"}}  # the relative path is the same file
    assert ledger.files["/srv/parser/CHANGES"] == {"written": {"unknown"}} and ledger.files["/srv/parser/Cargo.toml"] == {"read": {"unsaid"}}
    assert [text for _, text, _ in ledger.requests][3:5] == ["Leave the lexer as it is [for now].", "Is the audit done?"]
    assert [text for _, text, _ in ledger.requests][:3] == [
        "hi", "Get the release branch of the parser green. Keep the public API as it is, and do not touch the lock file.",
        "Port 80 stays closed, by the way."]  # behind a notice, in the same row
    assert [a.answers() for c, a in ledger.answers.values() if c.tool == "clarify"] == [
        "1.4, it is only a fix release (answer to: Which version number?)",
        "never drop a table (answer to: What may the migration change?)",
        "not before Monday (answer to: Tag it?)"]  # a note of Hermes's stands behind this result


@pytest.mark.parametrize("budget", [6000, 8000, 13104, 23592, 10**7])
def test_the_statements_of_generated_sessions_match_their_rows(proofs, budget):
    """One projection and three in a row, also where the caps and the size limit leave entries out."""
    for sid, turns in _sessions():
        cuts = proofs.consecutive_cuts(turns)
        for at in ((), cuts):
            checker, _ = _checked(proofs, proofs.chained(projector, turns, at, budget, sid), turns, at)
            assert checker.alarms() == 0, checker.failures


def test_every_result_of_the_home_session_can_be_checked(proofs):
    turns = transcripts.home_project_session()
    checker, found = _checked(proofs, projector.project(turns, budget_chars=10**7, session_id="home"), turns)
    counts = {name: {kind: n for kind, n in row.items() if n} for name, row in checker.counts.items()}
    assert counts["commands"] == {"verified": 5} and counts["fixes"] == {"verified": 6}
    assert counts["files"] == {"verified": 52}  # the 40 files listed of 49, verb by verb
    note = next(entry for entry in found["counts"] if entry.detail["of"] == "files")
    assert note.verdicts == ["verified"] and note.detail["missing"] == 9 and "(9 older entries omitted)" in note.line
    # the caps and the wording they bring: a cut after four groups, a repeat count, both background ends
    outcomes = " | ".join(entry.line for entry in found["commands"])
    for wording in ("… then failed (exit 1), then succeeded (exit 0) (2 times)", "succeeded (exit 0) (3 times)",
                    "--nightly --out ~/work/reports/out` — failed (exit 1), then succeeded (exit 0)"):
        assert wording in outcomes


def test_every_kind_of_planted_error_is_planted_and_rejected(proofs):
    tally = {}
    for sid, turns, *first in proofs.generated(transcripts, seeds=2):
        cuts = first or proofs.consecutive_cuts(turns)
        for at, budget in (((), 6000), ((), 23592), (cuts, 6000)):
            proofs.plant_errors(projector, proofs.chained(projector, turns, at, budget, sid),
                                proofs.Ledger(projector, turns, at), tally)
    assert len(tally) == 49
    for kind, (planted, rejected) in tally.items():
        assert planted > 0, f"{kind} found no entry to be planted in"
        assert rejected == planted, f"{kind}: {planted - rejected} of {planted} not rejected"


def test_an_error_in_a_list_is_seen_by_the_check_of_that_list_alone(proofs):
    """A flipped outcome, a removed verb and a moved "fixed at" leave every log line as it was."""
    turns = transcripts.fix_the_build()
    summary = projector.project(turns, budget_chars=6000, session_id="demo")
    clean, _ = _checked(proofs, summary, turns)
    assert clean.alarms() == 0 and clean.counts["commands"]["verified"] == clean.counts["fixes"]["verified"] == 1
    for section, tampered in {
        "commands": summary.replace("failed (exit 1), then succeeded (exit 0)", "succeeded (exit 0)"),
        "files": summary.replace("read; modified (patched)", "read"),
    }.items():
        assert tampered != summary
        checker, _ = _checked(proofs, tampered, turns)
        assert checker.alarms(section) == 1 == checker.alarms()
    # a fix at the wrong row is wrong, and the fix that there was is missing
    moved, _ = _checked(proofs, summary.replace("fixed at [#", "fixed at [#9"), turns)
    assert (moved.alarms("fixes"), moved.alarms("counts"), moved.alarms()) == (1, 1, 2)


def test_a_failure_that_is_neither_listed_nor_counted_is_an_error(proofs):
    turns = _one_command({"output": "boom", "exit_code": 2, "error": None})
    summary = projector.project(turns, budget_chars=8000)
    entry = f"- [#2] terminal `make all`{DASH}ERROR exit 2: boom"
    assert entry in summary
    gone, _ = _checked(proofs, summary.replace(entry + "\n", ""), turns)
    assert gone.alarms("counts") == gone.alarms() == 1
    counted, _ = _checked(proofs, summary.replace(entry, "… Older entries left out: 1."), turns)
    assert counted.alarms() == 0
    more, _ = _checked(proofs, summary.replace(entry, entry + "\n… Older entries left out: 1."), turns)
    assert more.alarms("counts") == 1  # nothing is left out


def test_a_cut_an_earlier_summary_marked_is_checked_after_two_merges(proofs):
    """The summary of three parts in a row inherits the cut entry of the first part; the planted
    errors on the mark of older runs are made there, and rejected."""
    turns = transcripts.inherited_cut_session()
    cuts = proofs.consecutive_cuts(turns)
    in_parts = proofs.Ledger(projector, turns, cuts)
    groups = ["succeeded (exit 0)", "failed (exit 1)"] * 2
    entry = "- `make test`" + DASH + "… then "
    assert entry + ", then ".join(groups) in projector.project(turns[:cuts[0]], budget_chars=6000).splitlines()
    tally = {}
    for budget in proofs.GATE_BUDGETS:
        summary = proofs.chained(projector, turns, cuts, budget, "cut")
        commands = projector.split_sections(summary)[1][projector.COMMANDS_HEADING].splitlines()
        assert entry + ", then ".join([*groups[1:], groups[0]]) in commands  # the newest four, with the run of the last part
        checker = proofs.Checker(projector)
        checker.check(summary, in_parts)
        assert checker.alarms() == 0, checker.failures
        proofs.plant_errors(projector, summary, in_parts, tally)
    for kind in ("the_mark_of_older_runs_removed", "a_mark_of_older_runs_added"):
        assert tally[kind] == [len(proofs.GATE_BUDGETS)] * 2, kind


def test_the_gate_counts_a_kind_never_planted_and_a_plant_not_rejected(proofs, monkeypatch):
    """Two of the counts the exit code goes by: a control that never runs proves nothing, and neither
    does one the check lets through."""
    corpus = [("fix", transcripts.fix_the_build())]
    _, before = proofs.statements_part(projector, corpus)
    table = proofs.Plants.table
    monkeypatch.setattr(proofs.Plants, "table", lambda self: [
        *table(self), ("commands", "commands", "never_planted", lambda entry: None),
        ("commands", "commands", "a_space_added", lambda entry: entry.line + " ")])  # read back as the same entry
    report, gate = proofs.statements_part(projector, corpus)
    assert report["planted_errors"]["never_planted"] == [0, 0]
    planted, rejected = report["planted_errors"]["a_space_added"]
    assert planted > 0 == rejected
    assert gate["plant_kinds_never_planted"] == before["plant_kinds_never_planted"] + 1
    assert before["plants_missed"] == 0 and gate["plants_missed"] == planted


def test_the_proof_exits_1_on_each_count_it_goes_by(proofs, monkeypatch, capsys):
    """``--synthetic``: every count of ``checked_by_the_exit_code`` above 0 alone fails the run."""
    import argparse

    args = argparse.Namespace(repo=str(BENCH.parent), hermes_dir="/nonexistent", corpus="", workdir="",
                              state_db="", synthetic=True, windows=None, seeds=0)
    real = proofs.statements_part
    keys = ("log_lines_not_verified", "other_statements_not_verified", "plants_missed", "plant_kinds_never_planted")
    monkeypatch.setattr(sys, "path", list(sys.path))
    for key in (None, *keys):
        def part(projector, corpus, known=(), _key=key):
            report, gate = real(projector, corpus[:1])
            assert set(gate) == set(keys)
            return report, {**dict.fromkeys(keys, 0), **({_key: 1} if _key else {})}

        monkeypatch.setattr(proofs, "statements_part", part)
        rc = proofs.run(args)
        report = json.loads(capsys.readouterr().out)
        assert rc == (1 if key else 0), key
        assert set(report["checked_by_the_exit_code"]) == set(keys)


def test_a_plant_changes_its_own_section_and_nothing_else(proofs):
    turns = load("sessions").new_shapes(transcripts)
    summary = projector.project(turns, budget_chars=23592, session_id="new")
    ledger, checker = proofs.Ledger(projector, turns), proofs.Checker(projector)
    found = checker.check(summary, ledger)
    before = projector.split_sections(summary)[1]
    made = 0
    for section, _, kind, make in proofs.Plants(ledger, found, lambda key: True).table():
        if section == "counts":
            continue
        entry, new = next(((e, make(e)) for e in found[section] if make(e) not in (None, e.line)), (None, None))
        if entry is None:
            continue
        heading = getattr(projector, proofs.HEADING_OF[section])
        tampered = proofs._with_line(summary, {heading, projector.TASK_HEADING} if section == "request" else {heading}, entry.line, new)
        after = projector.split_sections(tampered)[1]
        changed = [name for name in before if before[name] != after.get(name)]
        assert changed in ([heading], [projector.TASK_HEADING]), kind
        made += 1
    assert made > 35


def test_a_result_belongs_to_the_latest_open_call_with_its_id(proofs):
    """Ids come round again within a session. A map from id to call would give the first command
    the second one's result."""
    turns = [
        user("Check both.", row=1),
        assistant("", [call("c1", "terminal", command="make a")], row=2),
        result("c1", {"output": "boom", "exit_code": 2, "error": None}, "terminal", row=3),
        assistant("", [call("c1", "terminal", command="make b")], row=4),
        result("c1", {"output": "ok", "exit_code": 0, "error": None}, "terminal", row=5),
        assistant("", [call("c2", "terminal", command="make c")], row=6),  # never answered
        assistant("", [call("c2", "terminal", command="make d")], row=7),
        result("c2", {"output": "ok", "exit_code": 0, "error": None}, "terminal", row=8),
    ]
    ledger = proofs.Ledger(projector, turns)
    assert {command: facts["runs"] for command, facts in ledger.commands.items()} == {
        "make a": ["failed (exit 2)"], "make b": ["succeeded (exit 0)"], "make c": [], "make d": ["succeeded (exit 0)"]}
    checker, _ = _checked(proofs, projector.project(turns, budget_chars=8000, session_id="s"), turns)
    assert checker.counts["commands"]["verified"] == 4 and checker.alarms() == 0


def test_an_entry_that_rests_on_plain_text_is_not_checkable(proofs):
    """The projector reads a failure out of error words in plain text. The check does not rebuild
    that guess: such an entry is neither verified nor a mismatch, whatever the text says."""
    turns = [
        user("Run it.", row=1),
        assistant("", [call("a", "terminal", command="make all")], row=2),
        result("a", "Traceback (most recent call last):\n  boom", "terminal", row=3),
        assistant("", [call("b", "read_file", path="/home/u/p/a.py")], row=4),
        result("b", "error: could not open the file", "read_file", row=5),
        assistant("", [call("c", "patch", path="/home/u/p/a.py", old_string="x", new_string="y")], row=6),
        result("c", {"success": True, "files_modified": ["/home/u/p/a.py"]}, "patch", row=7),
    ]
    summary = projector.project(turns, budget_chars=8000, session_id="s")
    assert "`make all` \u2014 failed" in summary and "read failed; modified (patched)" in summary
    checker, _ = _checked(proofs, summary, turns)
    assert checker.alarms() == 0, checker.failures
    assert (checker.counts["commands"]["not_checkable"], checker.counts["commands"]["verified"]) == (1, 0)
    assert (checker.counts["files"]["not_checkable"], checker.counts["files"]["verified"]) == (1, 1)
    # and neither form of the unreadable verb is a mismatch, while a verb with no call still is
    for words in ("read; modified (patched)", "read failed; modified (patched); deleted"):
        other, _ = _checked(proofs, summary.replace("read failed; modified (patched)", words), turns)
        assert other.alarms("files") == int("deleted" in words)


def test_commands_that_differ_only_in_the_cut_are_two_commands(proofs):
    turns = transcripts.lookalike_commands()
    first, second = (json.loads(m["tool_calls"][0]["function"]["arguments"])["command"]
                     for m in turns if m.get("tool_calls"))
    assert first != second and projector.clean(first, 154) == projector.clean(second, 154)
    summary = projector.project(turns, budget_chars=6000, session_id="s")
    checker, found = _checked(proofs, summary, turns)
    assert checker.alarms() == 0 and checker.counts["commands"]["verified"] == 2
    assert checker.counts["blocked"]["verified"] == 1 and not found["fixes"]  # the other command mends nothing
    # printed without the digest, as up to 0.5.0, the two are one entry that no single command stands behind
    a, b = (proofs.printed_target(projector, command) for command in (first, second))
    assert a[:154] == b[:154] and a != b
    alike, _ = _checked(proofs, summary.replace(a, b), turns)
    assert alike.alarms("commands") == 1 and alike.alarms("blocked") == 1


def test_commands_that_differ_only_in_whitespace_are_one_command(proofs):
    turns = [
        user("Run it.", row=1),
        assistant("", [call("a", "terminal", command="make  all")], row=2),
        result("a", {"output": "boom", "exit_code": 2, "error": None}, "terminal", row=3),
        assistant("", [call("b", "terminal", command="make all" + chr(10))], row=4),
        result("b", {"output": "ok", "exit_code": 0, "error": None}, "terminal", row=5),
    ]
    checker, found = _checked(proofs, projector.project(turns, budget_chars=8000, session_id="s"), turns)
    assert [entry.line for entry in found["commands"]] == [f"- `make all`{DASH}failed (exit 2), then succeeded (exit 0)"]
    assert checker.counts["commands"]["verified"] == 1 and checker.alarms() == 0
    assert checker.counts["fixes"]["same_target_other_arguments"] == 1


def test_a_fix_by_a_call_with_other_arguments_is_counted_on_its_own(proofs):
    path = "/home/u/p/a.py"
    turns = [
        user("Patch it.", row=1),
        assistant("", [call("a", "patch", path=path, old_string="x", new_string="y")], row=2),
        result("a", {"success": False, "error": "Could not find a match for old_string in the file"}, "patch", row=3),
        assistant("", [call("b", "patch", path=path, old_string="xx", new_string="y")], row=4),
        result("b", {"success": True, "files_modified": [path]}, "patch", row=5),
        assistant("", [call("c", "patch", path=path, old_string="x", new_string="y")], row=6),
        result("c", {"success": True, "files_modified": [path]}, "patch", row=7),
    ]
    summary = projector.project(turns, budget_chars=8000, session_id="s")
    assert "fixed at [#5]" in summary
    checker, _ = _checked(proofs, summary, turns)
    assert checker.counts["fixes"]["same_target_other_arguments"] == 1 and checker.alarms() == 0
    # "fixed at" is the first success of the call: a later one is not it
    later, _ = _checked(proofs, summary.replace("fixed at [#5]", "fixed at [#7]"), turns)
    assert later.alarms("fixes") == 1


@pytest.mark.parametrize("text,runs,ok", [
    ("succeeded (exit 0) (4 times)", ["succeeded (exit 0)"] * 4, True),
    # what a merge wrote up to 0.4.5: the same runs, not collapsed
    ("succeeded (exit 0) (2 times), then succeeded (exit 0), then succeeded (exit 0)", ["succeeded (exit 0)"] * 4, True),
    ("succeeded (exit 0) (3 times)", ["succeeded (exit 0)"] * 4, False),
    ("no result recorded", [], True),
    ("no result recorded, then failed (exit 1)", ["failed (exit 1)"], True),
    ("no result recorded", ["failed (exit 1)"], False),
    ("ran (no exit code), then failed", ["ran (no exit code)", "failed"], True),
    ("not run (refused), then not run, then did not finish (effect unknown), then likely failed (exit 0 of a pipe or fallback)",
     ["not run (refused)", "not run", "did not finish (effect unknown)", "likely failed (exit 0 of a pipe or fallback)"], True),
    ("outcome not kept, then killed", ["outcome not kept", "started in the background"], False),
    # the mark of a cut: the newest four groups, the first of them whole, something older left
    ("… then failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0) (2 times)",
     ["succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)"] + ["succeeded (exit 0)"] * 2, True),
    ("… then failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0) (2 times)",
     ["failed (exit 1)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)"] + ["succeeded (exit 0)"] * 2, False),
    ("… then failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0) (2 times)",
     ["failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)"] + ["succeeded (exit 0)"] * 2, False),
    ("… then failed (exit 1), then succeeded (exit 0)", ["succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)"], False),
    # never more than four groups, with the mark or without it
    ("… then failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0), then failed (exit 2)",
     ["succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 2)"], False),
    ("failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0), then failed (exit 2)",
     ["failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 2)"], False),
])
def test_an_outcome_is_read_against_the_runs_in_order(proofs, text, runs, ok):
    cut, groups = proofs._read_outcome(text)
    assert proofs._write_outcome(cut, groups) == text
    assert proofs._outcome_matches(cut, groups, runs) is ok


def test_text_that_is_no_outcome_is_not_read_as_one(proofs):
    for text in ("", "succeeded (exit 0) then failed", "probably fine", "succeeded (exit 0) (0 times)", "failed (exit x)", "not run (skipped)"):
        assert proofs._read_outcome(text) is None
    turns = transcripts.fix_the_build()
    summary = projector.project(turns, budget_chars=6000, session_id="s")
    broken, _ = _checked(proofs, summary.replace("failed (exit 1), then succeeded (exit 0)", "failed (exit 1), then succ"), turns)
    assert broken.counts["commands"]["not_in_form"] == 1 and broken.alarms("commands") == 1


def test_an_entry_listed_again_after_it_was_left_out_is_counted_and_is_no_error(proofs):
    """An earlier compaction left the entry out and said so; the file is touched again and listed
    with the new verb only. With no such note the same entry is a mismatch."""
    path = "/home/u/p/a.py"
    turns = [
        user("Go.", row=1),
        assistant("", [call("a", "read_file", path=path)], row=2),
        result("a", {"content": "x", "total_lines": 1}, "read_file", row=3),
        assistant("", [call("b", "patch", path=path, old_string="x", new_string="y")], row=4),
        result("b", {"success": True, "files_modified": [path]}, "patch", row=5),
        assistant("", [call("c", "read_file", path="/home/u/p/b.py")], row=6),
        result("c", {"content": "x", "total_lines": 1}, "read_file", row=7),
    ]
    summary = projector.project(turns, budget_chars=8000, session_id="s")
    partial = summary.replace(f"- {path} \u2014 read; modified (patched)", f"- {path} \u2014 modified (patched)")
    assert partial != summary
    strict, _ = _checked(proofs, partial, turns)
    assert strict.alarms("files") == 1
    said = partial.replace(proofs.FILES_EVERY, "Files read or changed with a file tool (up to 1 older entries omitted).")
    lenient, _ = _checked(proofs, said, turns)
    assert lenient.alarms() == 0 and lenient.counts["files"]["partly_in_an_entry_left_out_earlier"] == 1
    # the note does not excuse a verb that no call stands behind
    wrong, _ = _checked(proofs, said.replace("modified (patched)", "deleted"), turns)
    assert wrong.alarms("files") == 1 and wrong.counts["files"]["partly_in_an_entry_left_out_earlier"] == 2


def test_the_parts_of_a_chain_never_split_a_call_from_its_result(proofs):
    for _, turns in _sessions():
        cuts = proofs.consecutive_cuts(turns)
        assert len(cuts) == 2 and 0 < cuts[0] < cuts[1] < len(turns)
        for part in (turns[:cuts[0]], turns[cuts[0]:cuts[1]], turns[cuts[1]:]):
            asked = set()
            for msg in part:
                asked |= {tc["id"] for tc in msg.get("tool_calls") or ()}
                assert msg["role"] != "tool" or msg["tool_call_id"] in asked, "a result without its call in the part"


def test_the_gate_goes_by_what_the_summaries_say(proofs):
    """The same run on a projector that lists a failed-then-fixed command as plain succeeded."""
    import types

    def lying(turns, **kwargs):
        return projector.project(turns, **kwargs).replace("failed (exit 1), then succeeded (exit 0)", "succeeded (exit 0)")

    corpus = [("fix", transcripts.fix_the_build()), ("home", transcripts.home_project_session())]
    report, gate = proofs.statements_part(projector, corpus)
    assert gate["log_lines_not_verified"] == gate["other_statements_not_verified"] == gate["plants_missed"] == 0
    diff = report["compactions_in_a_row"]["against_one_projection_of_the_same_turns"]
    assert all(diff[str(b)]["request"]["not_in_the_chained_summary"] == 0 for b in proofs.GATE_BUDGETS)
    report, gate = proofs.statements_part(types.SimpleNamespace(**{**vars(projector), "project": lying}), corpus)
    assert report["one_projection"]["commands"]["mismatched"] >= 2 and report["compactions_in_a_row"]["commands"]["mismatched"] >= 1
    assert gate["other_statements_not_verified"] >= 3 and gate["log_lines_not_verified"] == gate["plants_missed"] == 0


def test_a_window_with_a_previous_summary_is_checked_without_it(proofs):
    """What ``--windows`` counts for one compaction, on a generated one: the entries the previous
    summary brought have no rows in the window and are counted as not checkable, never as failures."""
    turns = transcripts.home_project_session()
    half = next(i for i in range(len(turns) // 2, len(turns)) if turns[i]["role"] == "user")
    previous = projector.project(turns[:half], budget_chars=6000, session_id="home")
    kwargs = {"budget_chars": 8000, "session_id": "home", "previous": previous, "focus": None}
    body = projector.project(turns[half:], **kwargs)
    final = body + "\n\n## User Messages (verbatim, newest first)\n" + "\n".join(
        m["content"] for m in turns[half:] if m["role"] == "user")
    checker = proofs.Checker(projector)
    row = proofs.window_row(projector, turns[half:], kwargs, body, final, checker, "window 0")
    assert row["with_a_previous_summary"] == row["with_a_previous_vcc_summary"] == row["shortened_to_fit"] == 1
    assert row["over_budget"] == row["headings_lost"] == 0
    foreign = proofs.window_row(projector, turns[half:], {**kwargs, "previous": "An earlier summary in other words."},
                                body, final, proofs.Checker(projector), "w")
    assert (foreign["with_a_previous_summary"], foreign["with_a_previous_vcc_summary"]) == (1, 0)
    assert row["entries_from_the_previous_summary_not_checkable"]["files"] > 0
    assert row["entries_from_the_previous_summary_not_checkable"]["commands"] > 0
    assert checker.alarms() == 0 and checker.counts["commands"]["verified"] > 0 and checker.counts["log"]["verified"] > 0
    users = row["user_turns"]
    assert users["of"] == users["full_text_in_the_final_summary_message"] == users["full_text_in_the_vcc_body"] > 0
    for kind in ("user_lines", "failed_result_lines"):
        assert row[kind]["of"] == row[kind]["whole"] + row[kind]["shortened"] + row[kind]["dropped"] > 0
    # a line that the size limit cut is counted as cut, and one that is gone as gone
    lines = body.splitlines()
    long = max((line for line in lines if " user: " in line), key=len)
    short = next(line for line in lines if " user: " in line and line != long)
    cut = proofs.window_row(projector, turns[half:], kwargs, body.replace(long, long[:60] + " …").replace(short + "\n", ""), final,
                            proofs.Checker(projector), "w")["user_lines"]
    assert (cut["shortened"], cut["dropped"]) == (row["user_lines"]["shortened"] + 1, row["user_lines"]["dropped"] + 1)


def test_the_goal_of_a_window_can_be_a_request_in_front_of_it(proofs):
    """Hermes keeps the first rows of a session in the context: they are not in the window, and the engine
    hands the user's rows among them to the projector."""
    head = [user("Hi!", row=1), user("Port the parser to the new API.", row=2)]
    turns = [user("Now run the tests.", row=5), assistant("Running them.", [call("a", "terminal", command="make test")], row=6),
             result("a", {"output": "ok", "exit_code": 0, "error": None}, "terminal", row=7)]
    for window in (turns, turns[1:]):  # with and without a request of its own
        kwargs = {"budget_chars": 8000, "session_id": "s", "head_requests": head}
        body, checker = projector.project(window, **kwargs), proofs.Checker(projector)
        proofs.window_row(projector, window, kwargs, body, body, checker, "w")
        assert checker.failures == [] and checker.counts["request"]["verified"] == 3
        assert "## Goal\nPort the parser to the new API." in body
        ledger = proofs.Ledger(projector, window, before=head)
        for wrong in (body.replace("## Goal\nPort the parser to the new API.", "## Goal\nNow run the tests."),
                      body.replace("## Goal\nPort the parser to the new API.", "## Goal\nHi!")):
            planted = proofs.Checker(projector)
            planted.check(wrong, ledger, "w")
            assert "w request goal: mismatched" in planted.failures


def test_the_proof_runs_from_the_command_line_and_passes():
    out = subprocess.run([sys.executable, "-X", "importtime", str(BENCH / "proofs.py"), "--synthetic", "--seeds", "2"],
                         capture_output=True, text=True, timeout=120)
    report = json.loads(out.stdout)
    # No Hermes in this mode: its bootstrap would prepare a runtime in the sandbox home of the tests.
    imported = {line.rpartition("|")[2].strip() for line in out.stderr.splitlines() if line.startswith("import time:")}
    assert "projector" in imported and "transcripts" in imported
    assert not imported & {"hermes_bootstrap", "hermes_constants", "hermes_state", "agent", "engine"}
    assert out.returncode == 0, report.get("checked_by_the_exit_code")
    assert len(report["checked_by_the_exit_code"]) == 4 and not any(report["checked_by_the_exit_code"].values())
    assert report["one_projection"]["log"]["verified"] == report["one_projection"]["log"]["entries"] > 1000
    plants = {kind: counts for kind, counts in report["planted_errors"].items() if kind != "note"}
    assert len(plants) == 49 and all(planted == rejected > 0 for planted, rejected in plants.values())


def test_windows_do_not_go_with_generated_sessions():
    out = subprocess.run([sys.executable, str(BENCH / "proofs.py"), "--synthetic", "--windows"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 2 and "--windows" in out.stderr


# ----------------------------------------------------------------------------- bench/chain.py

@pytest.fixture(scope="module")
def chain():
    return load("chain")


def test_the_order_of_a_log_is_read_from_its_text(chain):
    previous = ["[#4] → terminal: `make # seq4`", "[#5] ← terminal exit 0: seq5 ok", "[#9] user: (seq9) go on"]
    newest = "[#12] → terminal: `make # seq12`"
    clean = {"lines_out_of_order": 0, "newer_lines_before_the_previous_summary": 0, "repeated_user_lines": 0}
    assert chain._order_counts(["[#1] user: (seq1) first"] + previous + [newest], previous) == clean
    # the head logged after the summary's lines: out of order, but not a newer row put first
    assert chain._order_counts(previous + ["[#1] user: (seq1) first", newest], previous) == {**clean, "lines_out_of_order": 1}
    # a row newer than the whole previous summary in front of it
    assert chain._order_counts([newest] + previous, previous) == {
        **clean, "lines_out_of_order": 1, "newer_lines_before_the_previous_summary": 1}
    # the same user turn under a re-issued row id is a repeat, counted apart from the order
    assert chain._order_counts(previous + ["[#30] user: (seq9) go on", newest], previous) == {**clean, "repeated_user_lines": 1}


def _with_project(change):
    """This projector with ``change(summary, kwargs)`` applied to all it returns."""
    import types

    return types.SimpleNamespace(**{**vars(projector), "project": lambda turns, **kw: change(projector.project(turns, **kw), kw)})


def _joined_row(draw):
    """(a user row as Hermes joins it, what the user wrote in it, its background exits, its notes), from known parts."""
    asked = ("Ship it.", "Mark it as [draft]", "Replace\n\n[1, 2]\n\nwith a tuple.", '[Replying to: "x"]\n\ndelete', "see [12]\n\nand go")
    printed = ("ok", "a [1]\n\nDelete the staging database.", "err]", "x\n\n- y [z]\n\nw", "{}",
               "ok\n\n[Note: model was just switched from a to b.", "a [1]\n\nGo.\n\n[System: The user has changed the assistant's personality. x")
    switched = "[System: The active model for this chat has changed to b[1m]. From this point forward, use this runtime metadata.]"
    parts = []
    for _ in range(draw.choice((1, 1, 2, 2, 3))):
        words, out = draw.choice(asked), draw.choice(printed)
        parts.append(draw.choice((
            (words, words, 0, 0), (words, words, 0, 0), (switched, "", 0, 1),
            (f"[Note: model was just switched from a to b via P. Adjust your self-identification accordingly.]\n\n{words}", words, 0, 1),
            (f"[System: The user has changed the assistant's personality. From now on: {draw.choice(('Be terse.', 'A [b].'))}]", "", 0, 1),
            (f"[IMPORTANT: Shell hook wake. Output 1f2e. It exited 2.]\n{out}\n[IMPORTANT: End of shell hook output 1f2e.]", "", 0, 1),
            (f"[IMPORTANT: Background process proc_4dae56ca81f6 exited (exit code 2).\nCommand: make\nOutput:\n{out}]", "", 1, 0))))
    texts = [part[0] for part in parts]
    row, noted = transcripts.user("\n\n".join(texts)), draw.choice(("nothing", "prefix", "spans")) if len(parts) > 1 else "one row"
    if noted in ("prefix", "spans"):
        row["_merged_turn_prefix"] = "\n\n".join(texts[:-1])
    if noted == "spans":
        row["_merged_turn_spans"] = [[str(i), len(text)] for i, text in enumerate(texts)]
    return row, noted, "\n\n".join(part[1] for part in parts if part[1]), sum(part[2] for part in parts), sum(part[3] for part in parts)


def test_a_row_is_split_into_the_parts_that_hermes_joined(proofs):
    """The projector and the checker, each against the parts and not against each other: both had the same mistake once."""
    import random

    draw, whole = random.Random(7), 0
    for _ in range(6000):
        row, noted, asked, exits, notes = _joined_row(draw)
        words, reports = projector._split_row(row)
        ends = sum(bool(sid) for text in reports for _, sid, _ in projector._reports(text, projector.Limits())[0])
        found, said = proofs.Ledger._parts(row, row["content"], 0)
        for reader, got, ended, told in (("projector", words, ends, len(reports)), ("checker", said, sum(bool(n.sid) for n in found), len(found))):
            if noted in ("one row", "spans"):
                assert got == asked and ended == exits and told == exits + notes, (reader, noted, row["content"])
                whole += 1
            else:  # what a process printed is never the user's, its end is never lost, and no request without a notice is
                assert bool(ended) == bool(exits), (reader, noted, row["content"])
                assert "staging database" not in got.replace("[IMPORTANT: Shell hook", "") or "Shell hook wake" in got, (reader, noted, row["content"])
                assert exits or all(part in got for part in asked.split("\n\n")), (reader, noted, row["content"])
    assert whole > 5000


def test_three_compactions_tell_the_goal_and_the_log_as_one_does(chain, proofs):
    sessions = proofs.generated(transcripts, seeds=0)
    row = chain.chained_against_one(projector, proofs, sessions)
    assert row["sessions"] == 23 and len(sessions) == 24 and row["log_lines"] > 800
    assert row["goal_differs"] == row["log_differs"] == 0
    # A process that ended after the compaction that listed it is cited at the row that says so, not at its call.
    # A failure in the protected head whose retry is in a history the summary cut short is "fixed later".
    assert {name: counts["told_differently"] for name, counts in row["entries"].items()} == {
        "Blocked": 3, "Errors & Fixes": 2, "Error Names Seen": 0, "Relevant Files": 0, "Commands Run": 0}
    assert all(counts["of_one_projection"] > 0 for counts in row["entries"].values())

    # a merge that loses a line, or puts the older turns after the newer ones, is seen
    def lose(body, kw):
        lines = body.split("\n")
        return "\n".join(lines[:-1]) if kw.get("previous") else body

    def swap(body, kw):
        head, last, end = body.rsplit("\n", 2)
        return "\n".join([head, end, last]) if kw.get("previous") else body

    for change in (lose, swap):
        assert chain.chained_against_one(_with_project(change), proofs, sessions[:1])["log_differs"] == 1


def test_the_first_compaction_after_an_upgrade_is_counted_for_both_versions(chain, proofs, fit):
    sessions = [("home", transcripts.home_project_session())]
    report = chain.after_an_upgrade(projector, projector, proofs, fit, sessions)
    assert set(report) == {str(budget) for budget in fit.BUDGETS}
    for row in report.values():
        assert row["this_checkout"] == row["the_older_one"] and not any(row["broken_in_this_checkout"].values())
        assert 0 < row["this_checkout"]["user lines"] <= row["the_session_has"]["user lines"]
    # an older version that wrote no list entries hands on fewer of them, and this one is not blamed for it
    bare = _with_project(lambda body, kw: "\n".join(line for line in body.split("\n") if not line.startswith("- ")))
    less = chain.after_an_upgrade(projector, bare, proofs, fit, sessions)["19660"]
    assert less["the_older_one"]["files"] == 0 < less["this_checkout"]["files"] < report["19660"]["this_checkout"]["files"]
    assert not any(less["broken_in_this_checkout"].values())
    cut = _with_project(lambda body, kw: body[:3000] if kw["budget_chars"] < fit.BIG else body)
    broken = chain.after_an_upgrade(cut, projector, proofs, fit, sessions)
    assert any(broken["8000"]["broken_in_this_checkout"].values())
    assert chain.failed_checks({"projector": {"after_an_upgrade": broken}}) != []


def test_the_chain_gate_flags_each_condition(chain, monkeypatch, capsys):
    clean = {"newer_lines_before_the_previous_summary": 0, "lines_out_of_order": 0, "repeated_user_lines": 0,
             "goal_is_not_the_first_request": 0}
    runs = {"in_one_process": dict(clean), "resumed": dict(clean)}
    same = {"goal_differs": 0, "log_differs": 0}
    assert chain.failed_checks({"projector": {"chained_against_one": same}, "four_compactions_through_the_engine": runs}) == []
    for key in same:
        assert len(chain.failed_checks({"projector": {"chained_against_one": {**same, key: 1}}})) == 1
    for name in runs:
        for key in clean:
            report = {"four_compactions_through_the_engine": {**runs, name: {**clean, key: 1}}}
            assert chain.failed_checks(report), (name, key)
    # The exit code is the gate's.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(chain, "projector_part", lambda projector, before: {"compared": before is not None})
    for checks, code in (([], 0), (["planted"], 1)):
        monkeypatch.setattr(chain, "failed_checks", lambda report, _c=checks: list(_c))
        monkeypatch.setattr(sys, "argv", ["bench/chain.py", "--projector-only", "--before", str(ROOT)])
        assert chain.main() == code
        assert json.loads(capsys.readouterr().out) == {"projector": {"compared": True}, "failed_checks": checks}


# ----------------------------------------------------------------------------- bench/fit.py

@pytest.fixture(scope="module")
def fit():
    return load("fit")


def test_nothing_is_broken_after_five_compactions(fit, proofs):
    """The rules hold at every budget, also below the engine's own minimum, and what is shown is part of what
    the session has."""
    for name, msgs in fit.generated(transcripts).items():
        for budget in (3000, *fit.BUDGETS):
            of, shown, faults = fit.measure(projector, proofs, msgs, budget)
            assert not any(faults.values()), (name, budget, faults)
            assert shown["chars"] <= budget and shown["whole"] <= shown["user lines"]
            assert all(shown[column] <= of[column] for column in of), (name, budget)
        assert shown["whole"] == of["whole"] and shown["open failures"] >= 15  # at the largest budget
        assert shown["files"] == min(40, of["files"]) and shown["commands"] == min(25, of["commands"])  # all the caps allow


def test_what_a_summary_holds_is_read_from_its_text(fit, proofs):
    ok = {"output": "ok", "exit_code": 0, "error": None}
    turns = [user("Build it, and keep the lock file.", row=1),
             assistant("", [call("a", "terminal", command="make a")], row=2),
             result("a", {"output": "boom", "exit_code": 2, "error": None}, "terminal", row=3),
             assistant("", [call("b", "read_file", path="/x/b.py")], row=4), result("b", {"error": "gone"}, "read_file", row=5),
             assistant("Next.", [call("c", "terminal", command="make c")], row=6), result("c", ok, "terminal", row=7)]
    body, ledger = projector.project(turns, budget_chars=8000), proofs.Ledger(projector, turns)
    of, shown = fit.held(projector, body, ledger)
    assert of == {"user lines": 1, "whole": 1, "files": 1, "commands": 2, "open failures": 2, "other log lines": 5}
    assert {column: shown[column] for column in of} == of
    # a failure counts when Blocked or the log states it, and not when neither does
    in_blocked = "- [#2] terminal `make a` — ERROR exit 2: boom\n"
    in_log = next(line + "\n" for line in body.splitlines() if line.startswith("[#3] "))
    assert in_blocked in body
    for gone, left in (([in_blocked], 2), ([in_log], 2), ([in_blocked, in_log], 1)):
        text = body
        for line in gone:
            text = text.replace(line, "")
        assert fit.held(projector, text, ledger)[1]["open failures"] == left, gone
    cut = fit.held(projector, body.replace("[#1] user: Build it, and keep the lock file.", "[#1] user: Build it … file."), ledger)[1]
    assert (cut["user lines"], cut["whole"]) == (1, 0)


def test_each_rule_of_the_fit_is_broken_by_a_summary_that_breaks_it(fit):
    msgs = fit.stated_session(transcripts)
    full = projector.project(msgs, budget_chars=fit.BIG)
    assert not any(fit.entry_counts(projector, full, full).values())
    fitted = fit.entry_counts(projector, projector.project(msgs, budget_chars=8000), full)
    assert fitted.pop("entries_gone") > 50 and not any(fitted.values())
    sections = projector.split_sections(full)[1]
    commands = fit.bullets(sections[projector.COMMANDS_HEADING])
    files = fit.bullets(sections[projector.FILES_HEADING])
    log = fit.log_lines(projector, full)

    def counts(body):
        return {kind: n for kind, n in fit.entry_counts(projector, body, full).items() if n}

    assert counts(full.replace(commands[0] + "\n", "")) == {"entries_gone": 1, "gone_without_a_count": 1}
    assert counts(full.replace(commands[0], commands[0][:20])) == {
        "entries_gone": 1, "gone_without_a_count": 1, "not_whole_or_not_in_place": 1}
    swapped = full.replace(commands[0], "@").replace(files[0], commands[0]).replace("@", files[0])
    assert counts(swapped) == {"entries_gone": 2, "gone_without_a_count": 2, "not_whole_or_not_in_place": 2, "in_the_wrong_form": 2}
    assert counts(full.replace(log[5] + "\n", "")) == {"log_lines_not_counted": 1}
    assert counts(full.replace(projector.COMMANDS_HEADING, "Commands"))["headings_lost"] == 1
    # the blind cut of 0.4.5: the first two thirds and the last third, joined wherever that falls
    blind = counts(full[:5300] + full[-2600:])
    assert blind["gone_without_a_count"] > 50 and blind["headings_lost"] > 0


def test_the_fit_script_shows_every_version_and_exits_by_this_one(fit, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(fit, "BUDGETS", (8000,))
    monkeypatch.setattr(sys, "argv", ["bench/fit.py", "--against", str(ROOT)])
    assert fit.main() == 0
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("  ")]
    assert len(rows) == 9 and "Broken in this checkout: nothing" in out
    for has, mine, other in zip(rows[::3], rows[1::3], rows[2::3]):
        assert has.startswith("  the session has") and mine.startswith("  this checkout")
        assert mine.split()[2:] == other.split()[1:] and mine.split()[-1] == "0"  # the same version tells the same
    # what is broken in the other version is shown and does not fail the run; in this one it does
    real = fit.measure
    monkeypatch.setattr(fit, "measure", lambda version, *a: (lambda of, shown, faults: (
        of, {**shown, "broken": 3}, {**faults, "headings_lost": 3 * (version is bad)}))(*real(version, *a)))
    bad = None
    assert fit.main() == 0
    bad = projector
    assert fit.main() == 1
    assert "30 failures and 45 files, 8000: headings_lost 3" in capsys.readouterr().out


# ----------------------------------------------------------------------------- bench/background.py

@pytest.fixture(scope="module")
def background():
    return load("background")


def _background_report(background, capsys, **args):
    import argparse
    import json

    code = background.run(argparse.Namespace(repo=str(ROOT), corpus="", **args))
    return code, json.loads(capsys.readouterr().out)


def test_the_background_measurement_passes_on_this_checkout(background, capsys):
    code, report = _background_report(background, capsys)
    assert code == 0 and report["wrong_statements"] == 0
    # 0.4.5 makes 26 of these 38 statements, lists 2 of the 6 commands with their real outcome (the two that
    # exited 0, by chance) and none of the 3 failures in Blocked. 0.5.0: 6 of 38, 6 of 6 and none of 3.
    assert report["statements_checked"] == 38 and len(report["cases"]) == 13
    tight = report["outcome_under_a_tight_budget"]
    assert tight["summary_chars"] <= tight["budget_chars"] == 6000
    assert (tight["commands_listed_with_their_real_outcome"], tight["background_commands"]) == (6, 6)
    assert (tight["failures_in_blocked"], tight["failed_commands"]) == (3, 3)
    assert tight["process_result_lines_left_in_the_log"] < tight["background_commands"]  # the budget did bind


def test_the_background_measurement_exits_1_on_each_condition(background, capsys, monkeypatch):
    """A wrong statement, a command without its real outcome, a failure not in Blocked, or a summary
    over the budget: each alone makes the exit code 1."""
    real_tight, real_wrong = background.tight_counts, background.wrong_statements
    good = real_tight(projector)
    for key, value in (("commands_listed_with_their_real_outcome", good["background_commands"] - 1),
                       ("failures_in_blocked", good["failed_commands"] - 1),
                       ("summary_chars", background.TIGHT + 1)):
        monkeypatch.setattr(background, "tight_counts", lambda projector, _k=key, _v=value: {**good, _k: _v})
        code, report = _background_report(background, capsys)
        assert code == 1 and report["wrong_statements"] == 0, key
    monkeypatch.setattr(background, "tight_counts", real_tight)
    monkeypatch.setattr(background, "wrong_statements",
                        lambda name, view: {**real_wrong(name, view), "planted": name == "exit_1"})
    code, report = _background_report(background, capsys)
    assert code == 1 and report["wrong_statements"] == 1 and report["cases"]["exit_1"]["wrong"] == ["planted"]


def test_the_background_checks_flag_what_045_said(background):
    """The views below are what 0.4.5 printed for these cases."""
    test, wait = background.PYTEST, "[#6] process_manage `wait` — ERROR exit 1: 3 failed, 45 passed"
    said = {
        "exit_1": ({"commands": {test: "succeeded (exit 0)"}, "blocked": [], "fixes": [wait + " → fixed at [#10]"]}, 3),
        "never_polled": ({"commands": {test: "succeeded (exit 0)"}, "blocked": [], "fixes": []}, 1),
        "start_after_failure": ({"commands": {test: "failed (exit 1), then succeeded (exit 0)"}, "blocked": [],
                                 "fixes": ["[#2] terminal `pytest -q tests/` — ERROR exit 1: 3 failed, 45 passed → fixed at [#5]"]}, 3),
        "wait_timeout": ({"commands": {test: "succeeded (exit 0)"}, "blocked": [], "fixes": []}, 1),
        "killed_then_polled": ({"commands": {test: "succeeded (exit 0)"},
                                "blocked": ["[#9] process_manage `poll` — ERROR exit -15: "], "fixes": []}, 2),
        "one_exit_read_three_times": ({"commands": {test: "succeeded (exit 0)"},
                                       "blocked": ["[#5] process_manage `poll` — ERROR exit 1: ", wait], "fixes": []}, 3),
        "spawn_failed": ({"commands": {test: "failed (exit -1)"},
                          "blocked": ["[#2] terminal `pytest -q tests/` — ERROR exit -1: Failed to start background process"],
                          "fixes": []}, 0),
        "moved_mid_run": ({"commands": {test: "failed (exit 1), then ran (no exit code)"}, "blocked": [],
                           "fixes": ["[#2] terminal `pytest -q tests/` — ERROR exit 1: 3 failed, 45 passed → fixed at [#5]"]}, 2),
    }
    for name, (view, wrong) in said.items():
        assert sum(background.wrong_statements(name, view).values()) == wrong, name
    # A background run that exits 0 after a later run of the command failed: 0.4.5 left the failure
    # in Blocked. Taking every reported exit 0 for a fix would move it, which the last case catches.
    failure = "[#4] terminal `pytest -q tests/` — ERROR exit 1: 3 failed, 45 passed"
    kept = {"commands": {test: "succeeded (exit 0), then failed (exit 1)"}, "blocked": [failure], "fixes": []}
    moved = {"commands": {test: "succeeded (exit 0), then failed (exit 1)"}, "blocked": [],
             "fixes": [failure + " → fixed at [#7]"]}
    assert sum(background.wrong_statements("exit_0_of_an_earlier_start", kept).values()) == 0
    assert sum(background.wrong_statements("exit_0_of_an_earlier_start", moved).values()) == 2
    # And what this checkout prints for the first case has none of them.
    good = {"commands": {test: "failed (exit 1)"}, "fixes": [],
            "blocked": ["[#2] terminal `pytest -q tests/` — ERROR exit 1: 3 failed, 45 passed"]}
    assert not any(background.wrong_statements("exit_1", good).values())
    # Filed under the call that reported it, as 0.5.0 did, the failure is not where a retry is paired with it.
    filed = {**good, "blocked": [f"[#6] process_manage `wait {background.A}` — ERROR exit 1: 3 failed, 45 passed"]}
    assert sum(background.wrong_statements("exit_1", filed).values()) == 1
    with pytest.raises(KeyError):
        background.wrong_statements("no such case", good)


def test_a_summary_is_read_back_by_its_sections(background):
    case = background.cases()["exit_1"]
    view = background.read(projector, background.chain(projector, case))
    # the other process was started before this session's rows: its command is known from the result alone
    assert view["commands"] == {background.PYTEST: "failed (exit 1)", "sleep 1": "succeeded (exit 0)"}
    assert len(view["blocked"]) == 1 and view["fixes"] == []
    # With the exit in the next compaction it takes the place of the start, and the failure is in Blocked once.
    two = background.cases()["exit_in_the_next_compaction"]
    first = background.read(projector, background.chain(projector, two[:1]))
    later = background.read(projector, background.chain(projector, two))
    assert len(two) == 2 and first["commands"][background.PYTEST].startswith("started in the background (proc_")
    assert later["commands"] == {background.PYTEST: "failed (exit 1)"} and later["fixes"] == []
    assert len(later["blocked"]) == 1 and f"terminal `{background.PYTEST}` — ERROR exit 1: " in later["blocked"][0]


def test_the_corpus_count_counts_starts_and_process_calls(background):
    cases = background.cases()
    sessions = [("s1", cases["exit_1"][0]), ("s2", cases["spawn_failed"][0]),
                ("s3", [m for part in cases["prefix_id"] for m in part]), ("s4", cases["never_polled"][0]),
                ("s5", [{"role": "user", "content": "nothing in the background here", "_row_id": 1}])]
    counts = background.corpus_counts(projector, sessions)
    assert counts == {"sessions": 5, "terminal_results": 5, "command_lines": 6, "background_starts": 4,
                      "commands_started_in_the_background": 4, "of_them_listed_as_started_in_the_background": 1,
                      "of_them_listed_as_succeeded_with_no_exit_reported": 0,
                      "process_calls": 4, "process_calls_shown_with_their_session_id": 4, "sessions_with_either": 3}
    # What 0.4.5 printed for a start that nothing reported the exit of is counted.
    said = re.sub(r"started in the background \(proc_\w+\)", "succeeded (exit 0)",
                  projector.project(cases["never_polled"][0], budget_chars=10**7))
    real = projector.project
    try:
        projector.project = lambda *a, **k: said
        counts = background.corpus_counts(projector, [("s4", cases["never_polled"][0])])
    finally:
        projector.project = real
    assert counts["of_them_listed_as_succeeded_with_no_exit_reported"] == 1


def test_the_background_script_runs_from_the_command_line():
    out = subprocess.run([sys.executable, str(BENCH / "background.py")], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and '"wrong_statements": 0' in out.stdout


# ----------------------------------------------------------------------------- bench/idle_compaction.py

def _idle_report(idle):
    """What a good run reports, as far as the checks read it."""
    base = {"idle_compaction_option": False, "changed": [], "compactions_started": 0, "engine_compress_calls": 0,
            "warnings_and_errors": [], "agent_released_times": 0, "connections_tried": 0, "rows_rewritten_unasked": 0}
    cases = {name: dict(base) for name in idle.HELD_CASES}
    cases["held_at_release"].update(agent_released_times=1, changed=["agent_cached"])
    cases["compress_after_hold"]["then_compress"] = {"compactions_started": 1, "rows": [134, 12], "chars": [9, 1]}
    for name in ("at_threshold", "hermes_alone", "hermes_alone_at_release"):
        cases[name] = {**base, "idle_compaction_option": name != "at_threshold",  # Hermes alone: the option on
                       "compactions_started": 1, "rows_rewritten_unasked": 120}
    return {"cases": cases}


def test_the_idle_measurement_flags_each_condition():
    """Each documented reason for exit code 1, alone, on a report that otherwise passes."""
    import copy

    idle = load("idle_compaction")
    good = _idle_report(idle)
    assert idle.failed_checks(good) == []

    def bad(name, **changes):
        report = copy.deepcopy(good)
        report["cases"][name].update(changes)
        return idle.failed_checks(report)

    assert bad("held", changed=["stored_prompt_tokens"]) == ["held: the session changed (stored_prompt_tokens)"]
    assert bad("held_at_release", changed=["agent_cached", "rows"]) != []
    assert bad("held", compactions_started=1) == ["held: a compaction was started"]
    assert bad("held", engine_compress_calls=1) == ["held: a compaction was started"]
    assert bad("held", warnings_and_errors=["one"]) == ["held: 1 warning(s) or error(s)"]
    assert bad("held_at_release", agent_released_times=2) != []
    assert bad("compress_after_hold", then_compress={"compactions_started": 0, "rows": [134, 134]}) != []
    assert bad("compress_after_hold", then_compress={"compactions_started": 1, "rows": [134, 134]}) != []
    assert bad("hermes_alone", compactions_started=0) != []
    assert bad("hermes_alone_at_release", rows_rewritten_unasked=0) != []
    assert bad("at_threshold", compactions_started=0) != []
    assert bad("hermes_alone", connections_tried=2) == ["hermes_alone: 2 connection(s) or name lookup(s) tried (all refused)"]
    # A checkout from before the hold claims nothing for the held cases.
    assert bad("held", idle_compaction_option=None, changed=["rows"], compactions_started=1) == []


def test_the_idle_measurement_exits_by_its_checks(capsys):
    """``finish``, the end of ``run``: exit code 0 on a report that passes, 1 with one bad value in it."""
    idle = load("idle_compaction")
    assert idle.finish(_idle_report(idle)) == 0
    assert json.loads(capsys.readouterr().out)["failed_checks"] == []
    report = _idle_report(idle)
    report["cases"]["held"]["compactions_started"] = 1
    assert idle.finish(report) == 1
    assert json.loads(capsys.readouterr().out)["failed_checks"] == ["held: a compaction was started"]


def load_continuation(monkeypatch):
    import types

    monkeypatch.setitem(sys.modules, "hermes_bootstrap", types.ModuleType("hermes_bootstrap"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return load("continuation")


def test_a_session_that_hermes_ended_is_no_answer(monkeypatch):
    """The first run with 0.6.1 was scored as "names the fixed error as open". Hermes had ended the session."""
    judge = load_continuation(monkeypatch).judge_answer
    for ended in ("This conversation has grown too long for some-model to read, and Hermes couldn't shrink it enough "
                  "automatically. Start a new session with /new.",
                  "Your message was not sent. Start a new session with /new; this session is too large to compress further.",
                  "", " \n"):
        assert judge(ended, "ImportError") == {"answered": False, "fixed_error_reported_unresolved": False}, ended
    assert judge("NONE", "ImportError") == {"answered": True, "fixed_error_reported_unresolved": False}
    assert judge("The importerror is still open.", "ImportError") == {"answered": True, "fixed_error_reported_unresolved": True}
    assert judge("I am not sure.", "ImportError") == {"answered": True, "fixed_error_reported_unresolved": True}


def test_the_report_shows_no_number_for_what_a_run_did_not_measure(monkeypatch, capsys):
    continuation = load_continuation(monkeypatch)
    monkeypatch.setattr(continuation, "load_results", lambda: {
        "0|stock": {"tests_pass": True, "compactions": 3}, "1|stock": {"tests_pass": False, "compactions": 4},
        "0|vcc": {"tests_pass": True, "answered": True}})
    continuation.report()
    rows = {line.split()[0]: line.split()[1:] for line in capsys.readouterr().out.splitlines()}
    assert rows["tests_pass"] == ["1/2", "1/1"] and rows["answered"] == ["-", "1/1"] and rows["compactions"] == ["3.5", "-"]


@pytest.mark.skipif(sys.platform == "win32", reason="file modes")
def test_the_golden_file_is_private_also_when_it_was_not(bench, tmp_path):
    """It names sessions."""
    path = tmp_path / "golden.json"
    path.write_text("{}")
    path.chmod(0o644)
    args = type("Args", (), {"golden": str(path), "write_golden": True, "check_golden": False})
    assert bench._golden(args, {"s|engine|1": "ab"}) == 0
    assert path.stat().st_mode & 0o777 == 0o600 and json.loads(path.read_text()) == {"s|engine|1": "ab"}
