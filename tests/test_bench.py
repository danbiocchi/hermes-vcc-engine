"""The benchmark and proof scripts' own helpers. None of this needs Hermes or any private data."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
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


@pytest.mark.parametrize("script", ["bench", "proofs", "accuracy", "focus", "chain", "fit"])
def test_scripts_that_change_directory_first_make_their_own_path_absolute(script):
    """Hermes's bootstrap can restart the running script and locates it with ``sys.argv[0]``. These
    six import it after ``os.chdir``, so a relative ``bench/x.py`` would resolve against the new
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


# ----------------------------------------------------------------------------- proofs.py reads today's stubs

_POINTER = " \u2014 full result: ~/.hermes/cache/pruned/s1_20260101T000000Z_terminal_ab12cd34.json"


@pytest.mark.parametrize("stub", [
    "[terminal] ran `make all` -> exit 2, 81 lines output",
    "[terminal] ran `make all` -> exit 2, 1 line output | last: linker step did not finish",
    "[terminal] ran `make all` -> exit 2, 81 lines output | last: linker step did not finish" + _POINTER,
    # the last output line ends in stub wording of its own: the command's exit code is the first one
    "[terminal] ran `make all` -> exit 2, 3 lines output | last: [terminal] ran `ls` -> exit 0, 5 lines output",
    "[terminal] ran `make all` -> exit 2, 3 lines output | last: [terminal] ran `ls` -> exit 0, 5 lines output"
    + _POINTER,
])
def test_the_faithfulness_check_reads_a_stub_exit_code_in_every_form(proofs, stub):
    turns = [user("Build it.", row=1), assistant("", [call("t1", "terminal", command="make all")], row=2),
             result("t1", stub, "terminal", row=3)]
    by_id = {m["_row_id"]: m for m in turns}
    summary = projector.project(turns, budget_chars=8000, session_id="s1")
    honest = proofs.Checker(projector)
    honest.check_log(summary, by_id, "t")
    assert honest.lines == 3 and honest.verified == 3
    # the same log with the failed command called a success must be rejected
    lying = proofs.Checker(projector)
    lying.check_log(summary.replace("← terminal ERROR exit 2: ", "← terminal exit 0: "), by_id, "t")
    assert lying.lines == 3 and lying.verified == 2


def test_the_faithfulness_check_reads_a_stub_past_hermes_skill_safety_rule(proofs):
    """Hermes can append its Skill Safety Rule after a stub's archive pointer; the checker reads past it as
    the projector does, so a log line that calls the failed command a success is still rejected."""
    text = _stub_of_length(300) + proofs.SKILL_SAFETY_SEP + "A skill placeholder containing `[SKILL_PRUNED]` lost its content."
    assert proofs.SKILL_SAFETY_SEP == projector._SKILL_SAFETY_SEP
    turns = [user("Build it.", row=1), assistant("", [call("t1", "terminal", command="make all")], row=2),
             result("t1", text, "terminal", row=3)]
    by_id = {m["_row_id"]: m for m in turns}
    summary = projector.project(turns, budget_chars=8000, session_id="s1")
    assert "\u2190 terminal ERROR exit 2: " in summary
    honest = proofs.Checker(projector)
    honest.check_log(summary, by_id, "t")
    assert honest.lines == 3 and honest.verified == 3
    lying = proofs.Checker(projector)
    lying.check_log(summary.replace("\u2190 terminal ERROR exit 2: ", "\u2190 terminal exit 0: "), by_id, "t")
    assert lying.lines == 3 and lying.verified == 2


def test_the_faithfulness_check_reads_stubs_by_the_projectors_own_pattern(proofs):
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
def test_the_faithfulness_check_stops_reading_a_stub_where_the_projector_does(proofs, length, status):
    turns = [user("Build it.", row=1), assistant("", [call("t1", "terminal", command="make all")], row=2),
             result("t1", _stub_of_length(length), "terminal", row=3)]
    by_id = {m["_row_id"]: m for m in turns}
    summary = projector.project(turns, budget_chars=8000, session_id="s1")
    assert f"\u2190 terminal {status}: " in summary
    honest = proofs.Checker(projector)
    honest.check_log(summary, by_id, "t")
    assert honest.lines == 3 and honest.verified == 3
    # up to 2,000 chars the text is a stub and a log line that calls it a success is rejected; past that
    # it is ordinary output, and the checker has no exit code to hold the line to
    lying = proofs.Checker(projector)
    lying.check_log(summary.replace(f"\u2190 terminal {status}: ", "\u2190 terminal exit 0: "), by_id, "t")
    assert lying.lines == 3 and lying.verified == (2 if length == 2000 else 3)


# ----------------------------------------------------------------------------- bench/proofs.py section checks
# The sections in front of the log are checked against the stored rows, with planted errors as the
# control. Everything here is generated; no Hermes and no private data.

def _sessions():
    return [("fix", transcripts.fix_the_build()), ("long", long_session(120, output_chars=1500, seed=1)),
            ("home", transcripts.home_project_session())]


def _checked(proofs, summary, turns):
    checker = proofs.SectionChecker(projector)
    found = checker.check(summary, proofs.Ledger(projector, turns), "t")
    return checker, found


@pytest.mark.parametrize("line", [
    "[#3] ← terminal ERROR exit 1: ",  # as written in the middle of a log
    "[#3] ← terminal ERROR exit 1:",   # as the last line of a section, or read back from an earlier summary
])
def test_the_log_check_reads_a_failed_result_with_no_output(proofs, line):
    turns = [user("Is the lock there?", row=1), assistant("", [call("t1", "terminal", command="test -f .lock")], row=2),
             result("t1", {"output": "", "exit_code": 1, "error": None}, "terminal", row=3)]
    by_id = {m["_row_id"]: m for m in turns}
    assert proofs.LINE_RESULT.match(line)
    one = projector.project(turns, budget_chars=8000, session_id="s")
    two = projector.project([user("And now?", row=4)], budget_chars=8000, session_id="s", previous=one)
    for summary, lines in ((one, 3), (two, 4)):
        honest = proofs.Checker(projector)
        honest.check_log(summary, {**by_id, 4: {"role": "user", "content": "And now?"}}, "t")
        assert (honest.lines, honest.verified, honest.failures) == (lines, lines, [])
    lying = proofs.Checker(projector)
    lying.check_log(one.replace("ERROR exit 1:", "ERROR exit 2:"), by_id, "t")
    assert lying.verified == lying.lines - 1


def test_the_three_errors_the_log_check_accepts_are_rejected_by_the_section_checks(proofs):
    """A flipped outcome, a removed verb and a moved "fixed at" leave every log line as it was."""
    turns = transcripts.fix_the_build()
    by_id = {m["_row_id"]: m for m in turns}
    summary = projector.project(turns, budget_chars=6000, session_id="demo")
    clean, _ = _checked(proofs, summary, turns)
    assert clean.alarms() == 0
    assert clean.report()["commands"]["verified"] == clean.report()["fixes"]["verified"] == 1
    plants = {
        "commands": summary.replace("failed (exit 1), then succeeded (exit 0)", "succeeded (exit 0)"),
        "files": summary.replace("read; modified (patched)", "read"),
        "fixes": summary.replace("fixed at [#", "fixed at [#9"),
    }
    for section, tampered in plants.items():
        assert tampered != summary
        log = proofs.Checker(projector)
        log.check_log(tampered, by_id, "t")
        assert log.verified == log.lines, "the log check now sees this plant; the docs say it does not"
        checker, _ = _checked(proofs, tampered, turns)
        assert checker.alarms(section) == 1 and checker.alarms() == 1


@pytest.mark.parametrize("budget", [6000, 8000, 13104, 23592, 10**7])
def test_sections_of_generated_sessions_match_their_rows(proofs, budget):
    """One projection and three in a row, also where the caps and the budget fit leave entries out."""
    for sid, turns in _sessions():
        ledger = proofs.Ledger(projector, turns)
        for summary in (projector.project(turns, budget_chars=budget, session_id=sid),
                        proofs.chained(projector, ledger, turns, budget, sid)):
            checker = proofs.SectionChecker(projector)
            checker.check(summary, ledger, sid)
            assert checker.alarms() == 0, checker.failures
            log = proofs.Checker(projector)
            log.check_log(summary, {m["_row_id"]: m for m in turns}, sid)
            assert log.verified == log.lines, log.failures


def test_every_result_of_the_home_session_can_be_checked(proofs):
    turns = transcripts.home_project_session()
    checker, found = _checked(proofs, projector.project(turns, budget_chars=10**7, session_id="home"), turns)
    report = checker.report()
    assert report["commands"] == {**dict.fromkeys(proofs.SECTION_COUNTS["commands"], 0),
                                  "entries": 5, "checked": 5, "verified": 5}
    assert report["files"]["entries"] == report["files"]["verified"] == 52  # the 40 files listed of 49, verb by verb
    assert report["files_note"]["verified"] == 1 and "(9 older entries omitted)" in found["files_note"][0].line
    assert report["fixes"]["entries"] == report["fixes"]["verified"] == 5
    # the caps and the wording they bring: a cut after four groups, a repeat count, both background ends
    outcomes = " | ".join(entry.line for entry in found["commands"])
    for wording in ("… then failed (exit 1), then succeeded (exit 0) (2 times)", "succeeded (exit 0) (3 times)",
                    "--nightly --out ~/work/reports/out` — failed (exit 1), then succeeded (exit 0)"):
        assert wording in outcomes


def test_every_kind_of_planted_error_is_planted_and_rejected(proofs):
    tally = {}
    for sid, turns in _sessions():
        ledger = proofs.Ledger(projector, turns)
        for summary in (projector.project(turns, budget_chars=6000, session_id=sid),
                        projector.project(turns, budget_chars=23592, session_id=sid),
                        proofs.chained(projector, ledger, turns, 6000, sid)):
            proofs.plant_errors(projector, summary, ledger, tally)
    assert set(tally) == {kind for _, kind, _ in proofs.PLANTS} and len(tally) == 19
    for kind, (planted, rejected) in tally.items():
        assert planted > 0, f"{kind} found no entry to be planted in"
        assert rejected == planted, f"{kind}: {planted - rejected} of {planted} not rejected"
    assert {section for section, _, _ in proofs.PLANTS} == set(proofs.SECTION_COUNTS)


def test_a_cut_an_earlier_summary_marked_is_checked_after_two_merges(proofs):
    """The summary of three parts in a row inherits the cut entry of the first part; the planted
    errors on the mark of older runs are made there, and rejected."""
    turns = transcripts.inherited_cut_session()
    ledger = proofs.Ledger(projector, turns)
    in_parts = proofs.Ledger(projector, turns, proofs.consecutive_cuts(ledger, turns))
    first = proofs.consecutive_parts(ledger, turns)[0]
    entry = "- `make test` — … then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0), then failed (exit 1)"
    assert entry in projector.project(first, budget_chars=6000).splitlines()
    tally = {}
    for budget in proofs.GATE_BUDGETS:
        summary = proofs.chained(projector, ledger, turns, budget, "cut")
        commands = projector.split_sections(summary)[1][projector.COMMANDS_HEADING].splitlines()
        assert entry + ", then succeeded (exit 0)" in commands  # the run of the last part after the inherited groups
        checker = proofs.SectionChecker(projector)
        checker.check(summary, in_parts)
        assert checker.alarms() == 0, checker.failures
        proofs.plant_errors(projector, summary, in_parts, tally)
    for kind in ("the_mark_of_older_runs_removed", "a_mark_of_older_runs_added"):
        assert tally[kind] == [len(proofs.GATE_BUDGETS)] * 2, kind


def test_the_gate_counts_a_kind_never_planted_and_a_plant_not_rejected(proofs, monkeypatch):
    """Two of the counts the exit code goes by: a control that never runs proves nothing, and neither
    does one the check lets through."""
    corpus = [("fix", transcripts.fix_the_build()), ("home", transcripts.home_project_session())]
    _, gate = proofs.sections_part(projector, corpus)
    assert gate["plants_missed"] == gate["plant_kinds_never_planted"] == 0
    monkeypatch.setattr(proofs, "PLANTS", proofs.PLANTS + (
        ("commands", "never_planted", lambda entry, ledger: None),
        ("commands", "a_space_added", lambda entry, ledger: entry.line + " ")))  # read back as the same entry
    report, gate = proofs.sections_part(projector, corpus)
    assert report["planted_section_errors"]["never_planted"] == [0, 0]
    planted, rejected = report["planted_section_errors"]["a_space_added"]
    assert planted > 0 == rejected
    assert gate["plant_kinds_never_planted"] == 1 and gate["plants_missed"] == planted


def test_the_proof_exits_1_on_each_count_it_goes_by(proofs, monkeypatch, capsys):
    """``--synthetic``: every count of ``checked_by_the_exit_code`` above 0 alone fails the run."""
    import argparse

    args = argparse.Namespace(repo=str(BENCH.parent), hermes_dir="/nonexistent", corpus="", workdir="",
                              state_db="", synthetic=True, windows=None)
    real = proofs.sections_part
    keys = ("section_alarms", "chained_section_alarms", "chained_log_lines_not_verified", "plants_missed",
            "plant_kinds_never_planted")
    for key in (None, *keys):
        def part(projector, corpus, known=(), _key=key):
            report, gate = real(projector, corpus[:1], known)
            return report, {**dict.fromkeys(keys, 0), **({_key: 1} if _key else {})}

        monkeypatch.setattr(proofs, "sections_part", part)
        rc = proofs.run(args)
        report = json.loads(capsys.readouterr().out)
        assert rc == (1 if key else 0), key
        assert set(report["checked_by_the_exit_code"]) == set(keys)


def test_a_plant_changes_one_line_of_its_own_section(proofs):
    turns = transcripts.home_project_session()
    summary = projector.project(turns, budget_chars=23592, session_id="home")
    ledger = proofs.Ledger(projector, turns)
    found = proofs.SectionChecker(projector).check(summary, ledger)
    for section, kind, make in proofs.PLANTS:
        made = [(entry, make(entry, ledger)) for entry in found[section] if proofs.VERIFIED in entry.verdicts]
        entry, new = next((entry, new) for entry, new in made if new and new != entry.line)
        heading = getattr(projector, proofs.PLANT_HEADINGS[section])
        tampered = proofs._replace_line(summary, heading, entry.line, new)
        before, after = summary.split("\n"), tampered.split("\n")
        changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        assert len(before) == len(after) and len(changed) == 1, kind
        assert before.index(heading) < changed[0] and not any(l.startswith("## ") for l in before[before.index(heading) + 1:changed[0]])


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
    assert checker.report()["commands"]["verified"] == 4 and checker.alarms() == 0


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
    report = checker.report()
    assert (report["commands"]["not_checkable"], report["commands"]["checked"]) == (1, 0)
    assert (report["files"]["not_checkable"], report["files"]["verified"], report["files"]["mismatched"]) == (1, 1, 0)
    # and neither form of the unreadable verb is a mismatch, while a verb with no call still is
    for words in ("read; modified (patched)", "read failed; modified (patched); deleted"):
        other, _ = _checked(proofs, summary.replace("read failed; modified (patched)", words), turns)
        assert other.alarms("files") == int("deleted" in words)


def test_commands_printed_alike_are_counted_on_their_own(proofs):
    turns = transcripts.lookalike_commands()
    first, second = (json.loads(m["tool_calls"][0]["function"]["arguments"])["command"]
                     for m in turns if m.get("tool_calls"))
    assert first != second and projector.clean(first, 160) == projector.clean(second, 160)
    summary = projector.project(turns, budget_chars=6000, session_id="s")
    checker, _ = _checked(proofs, summary, turns)
    report = checker.report()
    # one entry for two commands, and the failed one "fixed" by the other: reported, see docs/BACKLOG.md item 23
    assert report["commands"]["stands_for_several_commands"] == report["commands"]["entries"] == 1
    assert report["fixes"]["fixed_by_another_command_printed_alike"] == report["fixes"]["entries"] == 1
    assert checker.alarms("fixes") == 1 and checker.alarms("commands") == 0
    log = proofs.Checker(projector)
    log.check_log(summary, {m["_row_id"]: m for m in turns}, "t")
    assert log.verified == log.lines  # the log check alone sees nothing


def test_commands_that_differ_only_in_whitespace_are_one_command(proofs):
    """The projector cleans whitespace before it prints or compares a command. Only a difference
    in the part the 160-char cut removes makes one entry stand for several commands."""
    turns = [
        user("Run it.", row=1),
        assistant("", [call("a", "terminal", command="make  all")], row=2),
        result("a", {"output": "boom", "exit_code": 2, "error": None}, "terminal", row=3),
        assistant("", [call("b", "terminal", command="make all" + chr(10))], row=4),
        result("b", {"output": "ok", "exit_code": 0, "error": None}, "terminal", row=5),
    ]
    checker, found = _checked(proofs, projector.project(turns, budget_chars=8000, session_id="s"), turns)
    report = checker.report()
    assert [entry.line for entry in found["commands"]] == ["- `make all` " + proofs.DASH + " failed (exit 2), then succeeded (exit 0)"]
    assert report["commands"]["verified"] == 1 and report["commands"]["stands_for_several_commands"] == 0
    assert report["fixes"]["same_target_other_arguments"] == report["fixes"]["entries"] == 1 and checker.alarms() == 0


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
    assert checker.report()["fixes"]["same_target_other_arguments"] == 1 and checker.alarms() == 0
    same, _ = _checked(proofs, summary.replace("fixed at [#5]", "fixed at [#7]"), turns)
    assert same.report()["fixes"]["verified"] == 1


@pytest.mark.parametrize("text,runs,ok", [
    ("succeeded (exit 0) (4 times)", ["succeeded (exit 0)"] * 4, True),
    # what a merge wrote up to 0.4.5: the same runs, not collapsed
    ("succeeded (exit 0) (2 times), then succeeded (exit 0), then succeeded (exit 0)", ["succeeded (exit 0)"] * 4, True),
    ("succeeded (exit 0) (3 times)", ["succeeded (exit 0)"] * 4, False),
    ("no result recorded", [], True),
    ("no result recorded, then failed (exit 1)", ["failed (exit 1)"], True),
    ("no result recorded", ["failed (exit 1)"], False),
    ("ran (no exit code), then failed", ["ran (no exit code)", "failed"], True),
    # the mark of a cut: the last groups, the first of them whole, four or more printed, something older left
    ("… then failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0) (2 times)",
     ["succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)"] + ["succeeded (exit 0)"] * 2, True),
    ("… then failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0) (2 times)",
     ["failed (exit 1)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)"] + ["succeeded (exit 0)"] * 2, False),
    ("… then failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0) (2 times)",
     ["failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)"] + ["succeeded (exit 0)"] * 2, False),
    ("… then failed (exit 1), then succeeded (exit 0)", ["succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)"], False),
    # more than four groups with the mark: what a merge keeps of an earlier summary
    ("… then failed (exit 1), then succeeded (exit 0), then failed (exit 1), then succeeded (exit 0), then failed (exit 2)",
     ["succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 1)", "succeeded (exit 0)", "failed (exit 2)"], True),
])
def test_an_outcome_is_read_against_the_runs_in_order(proofs, text, runs, ok):
    cut, groups = proofs._read_outcome(text)
    assert proofs._write_outcome(cut, groups) == text
    assert proofs._outcome_matches(cut, groups, runs) is ok


def test_text_that_is_no_outcome_is_not_read_as_one(proofs):
    for text in ("", "succeeded (exit 0) then failed", "probably fine", "succeeded (exit 0) (0 times)", "failed (exit x)"):
        assert proofs._read_outcome(text) is None
    turns = transcripts.fix_the_build()
    summary = projector.project(turns, budget_chars=6000, session_id="s")
    broken = summary.replace("failed (exit 1), then succeeded (exit 0)", "failed (exit 1), then succ")
    checker, _ = _checked(proofs, broken, turns)
    assert checker.report()["commands"]["not_in_form"] == 1 and checker.alarms("commands") == 1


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
    assert lenient.alarms() == 0 and lenient.report()["files"]["partly_in_an_entry_left_out_earlier"] == 1
    # the note does not excuse a verb that no call stands behind
    wrong, _ = _checked(proofs, said.replace("modified (patched)", "deleted"), turns)
    assert wrong.alarms("files") == 1 and wrong.report()["files"]["partly_in_an_entry_left_out_earlier"] == 2


def test_the_parts_of_a_chain_never_split_a_call_from_its_result(proofs):
    for _, turns in _sessions():
        ledger = proofs.Ledger(projector, turns)
        parts = proofs.consecutive_parts(ledger, turns)
        assert len(parts) == 3 and [m for part in parts for m in part] == turns
        for part in parts:
            waiting = {}
            for msg in part:
                for tc in msg.get("tool_calls") or ():
                    waiting[tc["id"]] = msg
                if msg["role"] == "tool":
                    assert waiting.pop(msg["tool_call_id"], None) is not None, "a result without its call in the part"
            answered = {id(c) for calls in ledger.calls.values() for c in calls if c.answer is not None}
            assert all(not any(id(c) in answered and c.ref == f"[#{m['_row_id']}]"
                               for calls in ledger.calls.values() for c in calls) for m in waiting.values())


class _FitSpy:
    """How far the fit went for one projection, from the helpers it called: the truth the report is held to."""

    def __init__(self):
        self.real = {name: getattr(projector, name)
                     for name in ("_render", "_shorten_kept", "_trim_entries", "_spare_inherited")}
        self.renders, self.shortened, self.blocked_offered = [], False, False

    def __enter__(self):
        real = self.real

        def render(proj, session_id, limits, lines, cut=None):
            text = real["_render"](proj, session_id, limits, lines, cut)
            self.renders.append((len(text), bool(cut)))
            return text

        def shorten(*args, **kwargs):
            self.shortened = True
            return real["_shorten_kept"](*args, **kwargs)

        def trim(proj, limits, overflow, start=None, keep_blocked=0):
            self.blocked_offered |= keep_blocked == 0  # step 2c: Blocked's newest entries can go
            return real["_trim_entries"](proj, limits, overflow, start, keep_blocked)

        def spare(lines, failed, overflow):  # step 1: lines of a previous summary cut before one is dropped
            out = real["_spare_inherited"](lines, failed, overflow)
            self.shortened |= any(a.text != b.text for a, b in zip(lines, out[0]))
            return out

        projector._render, projector._shorten_kept, projector._trim_entries = render, shorten, trim
        projector._spare_inherited = spare
        return self

    def __exit__(self, *exc):
        for name, value in self.real.items():
            setattr(projector, name, value)

    def step(self, budget: int) -> int:
        size, cut = self.renders[-1]
        if size > budget:
            return 5
        if self.blocked_offered:
            return 4
        if self.shortened:
            return 3
        return 2 if cut else min(1, len(self.renders) - 1)


def test_the_step_of_the_fit_is_read_from_the_text_alone(proofs):
    seen = set()
    for sid, turns in _sessions():
        half = len(turns) // 2
        while turns[half]["role"] == "tool":
            half += 1
        previous = projector.project(turns[:half], budget_chars=9000, session_id=sid)
        for budget in (1500, 3000, 4000, 5000, 6000, 7000, 8000, 10000, 13104, 23592, 10**6):
            for part, kwargs in ((turns, {}), (turns[half:], {"previous": previous})):
                kwargs = {"budget_chars": budget, "session_id": sid, **kwargs}
                with _FitSpy() as spy:
                    fitted = projector.project(part, **kwargs)
                    truth = spy.step(budget)
                row = proofs.under_pressure(projector, part, kwargs, fitted=fitted)
                assert row["step"] == truth, (sid, budget, "previous" in kwargs)
                assert row["over_budget"] == 0
                seen.add(truth)
    assert seen == {0, 1, 2, 3, 4, 5}


def test_lines_are_followed_by_position_into_the_fitted_log(proofs):
    long = "[#5] user: " + "word " * 80
    short = long[:106].rstrip() + " … " + long[-51:].lstrip()
    assert short == projector.elide(long, 160)
    cut = proofs._cut_forms(projector)
    full = ["[#1] user: a", "[#2] ← terminal ERROR exit 1: boom", "[#3] user: a", long, "[#9] user: z"]
    assert proofs._fates(full, ["[#1] user: a", short, "[#9] user: z"], cut) == ["whole", "dropped", "dropped", "shortened", "whole"]
    assert proofs._fates(full, [], cut) == ["dropped"] * 5
    # Step 2b cuts a line to 80 chars, from the whole line too.
    shorter = projector.elide(long, 80)
    assert proofs._fates(full, [shorter, "[#9] user: z"], cut) == ["dropped", "dropped", "dropped", "shortened", "whole"]
    # Any other cut is not one the fit makes.
    assert proofs._fates(full, [projector.elide(long, 120)], cut) == ["dropped"] * 5


def test_the_pressure_report_counts_what_the_fit_kept(proofs):
    corpus = [(sid, turns) for sid, turns in _sessions()]
    report = proofs.pressure_report(projector, corpus)
    for budget in map(str, proofs.PRESSURE_BUDGETS):
        for row in report[budget].values():
            assert len(row["fit_step_per_session"]) == 3 and row["over_budget"] == row["headings_lost"] == 0
            for kind in ("user_lines", "failed_result_lines"):
                assert row[kind]["of"] == row[kind]["whole"] + row[kind]["shortened"] + row[kind]["dropped"] > 0
    tight, loose = report["6000"]["no_focus"], report["13104"]["no_focus"]
    assert max(tight["fit_step_per_session"]) == 2 > max(loose["fit_step_per_session"])
    # The list sections made room: every user turn and failed result is whole at 6,000 chars. On the
    # same three sessions 0.4.5 kept 14 of the 19 user lines and 4 of the 17 failed results whole.
    for row in (tight, loose):
        for kind in ("user_lines", "failed_result_lines"):
            assert row[kind]["whole"] == row[kind]["of"]


def test_the_gate_goes_by_what_the_sections_say(proofs):
    """The same run on a projector that lists a failed-then-fixed command as plain succeeded."""
    import types

    def lying(turns, **kwargs):
        return projector.project(turns, **kwargs).replace("failed (exit 1), then succeeded (exit 0)", "succeeded (exit 0)")

    corpus = [("fix", transcripts.fix_the_build()), ("home", transcripts.home_project_session())]
    report, gate = proofs.sections_part(projector, corpus, [("alike", transcripts.lookalike_commands())])
    assert not any(gate.values()), gate
    assert report["known_defects"]["commands"]["stands_for_several_commands"] == 1
    diff = report["compactions_in_a_row"]["against_one_projection_of_the_same_turns"]
    assert all(diff[str(b)]["goal_differs"] == diff[str(b)]["section_list_differs"] == 0 for b in proofs.GATE_BUDGETS)
    fake = types.SimpleNamespace(**{**vars(projector), "project": lying})
    _, gate = proofs.sections_part(fake, corpus)
    assert gate["section_alarms"] >= 2 and gate["chained_section_alarms"] >= 1 and gate["plants_missed"] == 0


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
    sections, log = proofs.SectionChecker(projector), proofs.Checker(projector)
    row = proofs.window_row(projector, turns[half:], kwargs, body, final, sections, log, "window 0")
    assert row["with_a_previous_summary"] == row["with_a_previous_vcc_summary"] == 1 and row["fit_step"] == {"2": 1}
    foreign = proofs.window_row(projector, turns[half:], {**kwargs, "previous": "An earlier summary in other words."},
                                body, final, proofs.SectionChecker(projector), proofs.Checker(projector), "w")
    assert (foreign["with_a_previous_summary"], foreign["with_a_previous_vcc_summary"]) == (1, 0)
    assert row["entries_from_the_previous_summary_not_checkable"]["files"] > 0
    assert row["entries_from_the_previous_summary_not_checkable"]["commands"] > 0
    assert sections.alarms() == 0 and sections.report()["commands"]["verified"] > 0
    assert log.lines == log.verified > 0
    users = row["user_turns"]  # the list sections made room: each user turn is whole in the body too
    assert users["of"] == users["full_text_in_the_final_summary_message"] == users["full_text_in_the_vcc_body"] > 0
    assert row["user_lines_from_a_previous_summary"]["of"] > 0
    assert all(label.startswith("window 0 ") for label in sections.failures + log.failures)


def test_the_proof_runs_from_the_command_line_and_passes():
    out = subprocess.run([sys.executable, "-X", "importtime", str(BENCH / "proofs.py"), "--synthetic"],
                         capture_output=True, text=True, timeout=120)
    report = json.loads(out.stdout)
    # No Hermes in this mode: its bootstrap would prepare a runtime in the sandbox home of the tests.
    imported = {line.rpartition("|")[2].strip() for line in out.stderr.splitlines() if line.startswith("import time:")}
    assert "projector" in imported and "transcripts" in imported
    assert not imported & {"hermes_bootstrap", "hermes_constants", "hermes_state", "agent", "engine"}
    assert out.returncode == 0, report.get("checked_by_the_exit_code")
    assert not any(report["checked_by_the_exit_code"].values()) and len(report["checked_by_the_exit_code"]) == 5
    assert report["faithfulness_corpus"]["verified"] == report["faithfulness_corpus"]["log_lines"] > 1000
    plants = {kind: counts for kind, counts in report["planted_section_errors"].items() if kind != "note"}
    assert len(plants) == 19 and all(planted == rejected > 0 for planted, rejected in plants.values())
    assert report["known_defects"]["fixes"]["fixed_by_another_command_printed_alike"] == 1


def test_windows_do_not_go_with_generated_sessions():
    out = subprocess.run([sys.executable, str(BENCH / "proofs.py"), "--synthetic", "--windows"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 2 and "--windows" in out.stderr


# ----------------------------------------------------------------------------- bench/focus.py line counting

@pytest.fixture(scope="module")
def focus():
    return load("focus")


def _shorten(line: str) -> str:
    return projector.elide(line, 160)


def test_log_lines_are_followed_by_position_not_by_text(focus):
    """Two identical user lines, the older one dropped: a set of line texts would count both as kept."""
    same = "[#1] user: continue"
    long_line = "[#3] ← terminal ERROR exit 1: " + "x" * 400
    full = [same, "[#2] → terminal: `make`", long_line, same.replace("#1", "#4"), same, "[#6] assistant: done"]
    fitted = ["… 3 older log line(s) omitted; use session_search to read them.", _shorten(long_line), same]
    assert _shorten(long_line) != long_line
    assert focus.fates(full, fitted, _shorten) == ["gone", "gone", "short", "gone", "whole", "gone"]
    assert sum(line in set(fitted) for line in full) == 2  # what counting by text would report as whole


def test_a_fitted_log_is_read_back_in_order(focus):
    turns = [user("Build it.", row=1)]
    for i in range(40):
        turns += [assistant("", [call(f"c{i}", "terminal", command=f"make step{i}")], row=10 + 2 * i),
                  result(f"c{i}", {"output": "y" * 300, "exit_code": int(i % 7 == 3), "error": None}, "terminal",
                         row=11 + 2 * i)]
    turns.append(user("and the rest", row=200))
    full = focus.log_lines(projector, projector.project(turns, budget_chars=10**9))
    kinds = focus.classify(full, 0)
    assert len(full) == 82 and kinds.count("user") == 2 and kinds.count("failed") == 6

    def fate_at(budget):
        fitted = focus.log_lines(projector, projector.project(turns, budget_chars=budget))
        fate = focus.fates(full, fitted, focus.cut_forms(projector))
        assert fate.count("whole") + fate.count("short") == len(fitted)  # every fitted line found its place
        return fate

    # room for some of the log: user turns and failed results stay whole, the oldest other lines go first
    roomy = fate_at(6000)
    assert all(state == "whole" for kind, state in zip(kinds, roomy) if kind in ("user", "failed"))
    other = [state for kind, state in zip(kinds, roomy) if kind == "other"]
    assert 0 < other.count("whole") < len(other) and other == sorted(other, key=lambda state: state != "gone")
    # tighter: every other line is gone, the lists made room, and the failed results are cut, oldest
    # first, only as many as needed
    tight = fate_at(4000)
    failed = [state for kind, state in zip(kinds, tight) if kind == "failed"]
    assert "short" in failed and "whole" in failed and failed == sorted(failed, key=lambda state: state != "short")
    assert [state for kind, state in zip(kinds, tight) if kind == "user"] == ["whole"] * 2
    assert all(state == "gone" for kind, state in zip(kinds, tight) if kind == "other")
    assert [state for kind, state in zip(kinds, fate_at(5000)) if kind == "failed"] == ["whole"] * 6
    # tighter still: every failed result is cut
    assert [state for kind, state in zip(kinds, fate_at(3000)) if kind == "failed"] == ["short"] * 6


def test_lines_from_an_earlier_summary_are_classed_as_the_projector_reads_them(focus):
    full = ["[#1] user: first request", "[#2] ← terminal ERROR exit 1: boom", "[#3] assistant: the user: said hi",
            "[#9] user: second request", "[#10] ← terminal ERROR exit 2: bang", "[t7] user: no row id",
            "[#11] assistant: quoting [#1] user: first request"]
    # inherited lines: a user line is one that starts with "[ref] user: ", and a failed result is not kept
    assert focus.classify(full, 3) == ["user_inherited", "other", "other", "user", "failed", "user", "other"]
    proj = projector._Projection()
    projector._merge_previous(projector.LOG_HEADING + "\n" + projector.LOG_MARKER + ")\n" + "\n".join(full[:3]),
                              proj, projector.Limits(), 10**6)
    assert [line.kind for line in proj.lines] == ["user", "note", "note"]  # the projector's own reading


def test_the_report_adds_up_and_flags_a_window_that_got_worse(focus):
    def counts(**values):
        base = {f"{kind}_{state}": 0 for kind in ("user", "user_inherited", "failed", "other")
                for state in ("whole", "short", "gone")}
        return {**base, "whole_line_chars": 0, "log_chars_kept": 0, "over_budget": 0, **values}

    before = counts(user_whole=1, user_gone=2, user_inherited_short=1, failed_whole=2, other_whole=5)
    after = counts(user_whole=3, user_inherited_whole=1, failed_whole=1, failed_gone=1, other_gone=5)
    rows = [{"auto_hint": True, "previous": True, "lines": 11, "log_chars": 900,
             "variants": {"hint_as_topic": before, "hint_without_header": before, "engine": after,
                          "no_focus": after}}]
    report = focus.totals(rows)
    assert report["hint_as_topic"]["user_lines"] == {"of": 4, "whole": 1, "shortened": 1, "dropped": 2}
    assert report["engine"]["user_lines"] == {"of": 4, "whole": 4, "shortened": 0, "dropped": 0}
    assert report["engine"]["user_lines_from_an_earlier_summary"] == {"of": 1, "whole": 1}
    assert report["hint_as_topic"]["all_lines_whole"] == 8 and report["engine"]["all_lines_whole"] == 5
    assert report["engine"]["windows_with_a_user_or_failed_line_shortened_or_dropped"] == 1
    verdict = focus.regressions(rows)
    assert verdict["windows_better"] == {"user_whole": 1, "user_present": 1, "failed_whole": 0, "failed_present": 0}
    assert verdict["windows_worse"] == {"user_whole": 0, "user_present": 0, "failed_whole": 1, "failed_present": 1}


def test_the_comparison_with_an_older_checkout_flags_each_kind_of_loss(focus):
    """``--before``: a window fails when it has fewer user lines or failed results, whole or present,
    than the older checkout wrote at the same budget, a Blocked entry the older output printed whole
    is only counted while another section prints entries, or the output is over the budget."""
    turns = [user("Build it.", row=1)]
    for i in range(30):
        code = int(i % 5 == 2)
        turns += [assistant("", [call(f"c{i}", "terminal", command=f"make step{i}")], row=10 + 2 * i),
                  result(f"c{i}", {"output": "y" * 300, "exit_code": code, "error": None}, "terminal", row=11 + 2 * i)]
    turns.append(user("and the rest", row=200))
    kwargs = {"budget_chars": 5000, "focus": None}
    same = focus.against_before(projector, projector, {"turns": turns, "kwargs": kwargs, "hint": None,
                                                       "body": projector.project(turns, **kwargs)})
    assert not focus._fails(same) and same["user"]["before"] == same["user"]["after"] == {"whole": 2, "present": 2}
    assert same["failed"]["before"]["present"] == same["failed"]["after"]["present"] == 6
    assert same["blocked"]["printed_whole_before"] == 6 and same["over_budget"] == 0
    # The same call with a summary that lost a user line, a failed result and a Blocked entry.
    body = projector.project(turns, **kwargs)
    user_line = next(line for line in body.splitlines() if line.startswith("[#1] user: "))
    failed_line = next(line for line in body.splitlines() if "← terminal ERROR exit 1" in line)
    blocked = projector._bullets(projector.split_sections(body)[1][projector.BLOCKED_HEADING])
    worse = body.replace(user_line + "\n", "").replace(failed_line + "\n", "").replace(
        "- " + blocked[0] + "\n", "… Older entries left out to fit the size limit: 1.\n")
    row = focus.against_before(projector, projector, {"turns": turns, "kwargs": kwargs, "hint": None, "body": worse})
    assert focus._fails(row)
    assert row["user"]["after"] == {"whole": 1, "present": 1} and row["failed"]["after"]["present"] == 5
    assert row["blocked"]["left_out_while_other_sections_print"] == 1
    report = focus.before_totals([same, row])
    assert [w["window"] for w in report["failing_windows"]] == [1]
    assert report["windows_worse"]["user_whole"] == report["windows_worse"]["failed_present"] == 1
    assert report["user_lines_whole"] == {"before": 4, "after": 3}
    assert report["blocked"]["left_out_while_other_sections_print"] == 1
    # Over the budget alone fails too.
    assert focus._fails({**same, "over_budget": 1})

    def one_loss(turns, kwargs, edit):
        body = projector.project(turns, **kwargs)
        changed = edit(body)
        assert changed != body
        return focus.against_before(projector, projector, {"turns": turns, "kwargs": kwargs, "hint": None, "body": changed})

    def lost(row):
        return {kind: {how: n for how, n in row[kind]["lines_lost"].items() if n} for kind in focus.KINDS
                if any(row[kind]["lines_lost"].values())}

    # Each loss alone fails the window. A user line over 160 chars, cut to the form the fit cuts it to:
    long_turns = [user("Build it, and " + "keep the old flags as they are " * 8, row=1), *turns[1:]]
    def cut_user(body):
        line = next(line for line in body.splitlines() if line.startswith("[#1] user: "))
        assert len(line) > 160
        return body.replace(line, projector.elide(line, projector._KEPT_SHORT))
    row = one_loss(long_turns, kwargs, cut_user)
    assert lost(row) == {"user": {"cut": 1}} and focus._fails(row) and not row["blocked"]["left_out_while_other_sections_print"]
    # One failed result dropped:
    row = one_loss(turns, kwargs, lambda body: body.replace(failed_line + "\n", ""))
    assert lost(row) == {"failed": {"dropped": 1}} and focus._fails(row)
    # One Blocked entry only counted while Commands Run still prints:
    row = one_loss(turns, kwargs, lambda body: body.replace(
        "- " + blocked[0] + "\n", "… Older entries left out to fit the size limit: 1.\n"))
    assert lost(row) == {} and row["blocked"]["left_out_while_other_sections_print"] == 1 and focus._fails(row)
    assert projector._bullets(projector.split_sections(body)[1][projector.COMMANDS_HEADING])
    # One failed result a previous summary printed, dropped:
    earlier = [user("Start.", row=300), assistant("", [call("p1", "terminal", command="make old")], row=301),
               result("p1", {"output": "old failure", "exit_code": 1, "error": None}, "terminal", row=302)]
    previous = projector.project(earlier, budget_chars=10**7, session_id="s")
    later = {"budget_chars": 10**6, "focus": None, "previous": previous, "session_id": "s"}
    inherited = next(line for line in focus.log_lines(projector, previous) if "ERROR" in line)
    row = one_loss(turns, later, lambda body: body.replace(inherited + "\n", "", 1))
    assert lost(row) == {"failed_inherited": {"dropped": 1}} and focus._fails(row)

    # A failed line of these turns whose text repeats a line of the previous log (refs by position, no
    # message ids) is a failed result of these turns: the inherited lines are told by position.
    def no_ids(messages):
        return [{k: v for k, v in m.items() if k != "_row_id"} for m in messages]
    def build(call_id):
        return no_ids([user("Run the build."), assistant("", [call(call_id, "terminal", command="make build")]),
                       result(call_id, {"output": "boom", "exit_code": 1, "error": None}, "terminal")])
    first, again = build("a1"), build("b1")
    previous = projector.project(first, budget_chars=10**7, session_id="s")
    later = {"budget_chars": 10**6, "focus": None, "previous": previous, "session_id": "s"}
    body = projector.project(again, **later)
    assert focus.log_lines(projector, body).count("[t2] ← terminal ERROR exit 1: boom") == 2
    row = focus.against_before(projector, projector, {"turns": again, "kwargs": later, "hint": None, "body": body})
    assert row["failed"]["after"] == row["failed_inherited"]["after"] == {"whole": 1, "present": 1}
    assert not focus._fails(row)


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


def test_chained_projections_match_one_projection_in_the_measurement(chain):
    report = chain.projector_part(projector)
    against = report["chained_against_single"]
    assert against["sessions"] == 5 and against["command_entries"] == 37
    assert against["goal_differs"] == against["log_out_of_order"] == against["command_entries_not_identical"] == 0
    assert against["command_entry_chars_chained"] == against["command_entry_chars_single"]
    assert report["one_command_run_six_times"]["chained_equals_single"]
    flaky = report["one_flaky_command_over_eight_passes"]
    assert flaky["chained"]["groups"] == 17 and not flaky["chained"]["marked_as_cut"]  # nothing dropped by default
    assert flaky["chained_with_cap_inherited_outcomes"] == flaky["single"] == {"groups": 4, "chars": 118, "marked_as_cut": True}
    assert report["relevant_files"] == {"files_touched": 55, "listed": 40, "says_every_file": False, "stated_omitted": 15}
    note = report["omitted_note"]
    assert note["understated_by"] == 0 and note["really_omitted"] > 300
    assert note["stated_after_each_pass"][-1] == note["really_omitted"]


def test_the_merge_comparison_adds_up(chain):
    previous = projector.project(long_session(60, 600, seed=1), budget_chars=6000)
    turns = long_session(20, 300, seed=2)
    row = chain.compare_merge(projector, projector, turns, {"previous": previous, "budget_chars": 6000})
    assert row["previous_summaries_with_an_omitted_note"] == 1
    assert row["omitted_lines_stated"]["before"] == row["omitted_lines_stated"]["after"] > 0
    assert row["note_smaller_than_the_one_before_it"] == {"before": 0, "after": 0}
    assert row["command_entries"] > 0 and row["command_entries_changed"] == 0 and row["summaries_over_budget"] == 0
    total: dict = {}
    chain._add(total, row)
    chain._add(total, row)
    assert total["command_entries"] == 2 * row["command_entries"]
    assert total["log_lines_kept"]["after"] == 2 * row["log_lines_kept"]["after"]
    assert chain.failed_checks({"merge_on_real_windows": {"summaries_over_budget": 1}}) != []


def test_the_chain_gate_flags_each_condition(chain, monkeypatch, capsys):
    clean = {"newer_lines_before_the_previous_summary": 0, "lines_out_of_order": 0, "goal_is_not_the_first_request": 0}
    runs = {"in_one_process": dict(clean), "resumed": dict(clean)}
    assert chain.failed_checks({"merge_on_real_windows": {"summaries_over_budget": 0},
                                "four_compactions_through_the_engine": runs}) == []
    for name, key, flagged in (("in_one_process", "newer_lines_before_the_previous_summary", True),
                               ("resumed", "newer_lines_before_the_previous_summary", True),
                               ("in_one_process", "lines_out_of_order", True),
                               ("in_one_process", "goal_is_not_the_first_request", True),
                               ("resumed", "lines_out_of_order", False),       # a restart keeps the old order
                               ("resumed", "goal_is_not_the_first_request", False)):
        report = {"four_compactions_through_the_engine": {**runs, name: {**clean, key: 1}}}
        assert bool(chain.failed_checks(report)) is flagged, (name, key)
    # The exit code is the gate's.
    for checks, code in (([], 0), (["planted"], 1)):
        monkeypatch.setattr(chain, "failed_checks", lambda report, _c=checks: list(_c))
        monkeypatch.setattr(sys, "argv", ["bench/chain.py", "--projector-only"])
        monkeypatch.chdir(os.getcwd())
        assert chain.main() == code
        assert json.loads(capsys.readouterr().out)["failed_checks"] == checks


def test_real_windows_need_a_checkout_to_compare_with(chain, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["bench/chain.py", "--events", "events.json"])
    with pytest.raises(SystemExit):
        chain.main()


def test_the_generated_chains_are_compared_line_by_line_with_an_older_checkout(chain, monkeypatch, capsys):
    """``--before`` in part 1: each version's own chain, every user line and failed result followed by
    its message id. Against itself nothing is worse; a projector that drops the user lines of the
    turns it is given, or shortens their failed results, once it has to fit a budget, is caught."""
    import re
    import types

    import transcripts as t

    budgets, parts = (6000, 12000), (2, 3)
    same = chain.chains_against_before(projector, projector, t, budgets, parts)
    assert same["summaries_worse"] == same["summaries_over_budget"] == 0 and same["worse_in"] == {}
    assert same["later_summaries"] > same["chains"] > 50
    assert not any(value for key, value in same.items() if key.endswith(("_dropped", "_shortened", "_kept_more")))
    assert same["worse_on_the_same_input"] == same["worse_only_through_the_chain"] == 0

    def worse(drop: str):
        written: list[str] = []  # by identity: its first summary has the same text as the older version's

        def project(turns, older_turns=0, **kwargs):  # told which turns are older, as the real one is
            if older_turns:
                kwargs["older_turns"] = older_turns
            body = projector.project(turns, **kwargs)
            if kwargs["budget_chars"] >= chain.BIG:  # what the version would print with room to spare
                return body
            if drop == "chain":  # the user lines dropped only on a previous summary of its own
                mine = any(kwargs.get("previous") is text for text in written)
                written.append(body := project_with(turns, kwargs, "user") if mine else body)
                return body
            if drop in ("blocked", "blocked_gone"):  # its oldest entry counted, or gone with no count
                head, sep, rest = body.partition(projector.BLOCKED_HEADING + "\n")
                intro, _, entries = rest.partition("\n")
                if sep and entries.startswith("- [#"):
                    entries = entries.split("\n", 1)[1]
                    if drop == "blocked_gone":
                        return f"{head}{sep}{intro}\n{entries}"
                    return f"{head}{sep}{intro}\n… Older entries left out to fit the size limit: 1.\n{entries}"
                return body
            return project_with(turns, kwargs, drop)

        def project_with(turns, kwargs, drop):
            body = projector.project(turns, **kwargs)
            ids = {f"[#{m['_row_id']}]" for m in turns if "_row_id" in m}
            out = []
            for line in body.split("\n"):
                ref = line.split(" ", 1)[0]
                if ref in ids and drop == "user" and " user: " in line:
                    continue
                if ref in ids and drop == "failed" and " ERROR" in line:
                    line = line[:-3] if len(line) > 40 else line
                if ref in ids and drop == "reread" and " ← terminal ERROR" in line:
                    continue  # and the ref nowhere else either: Blocked entries are cut below
                out.append(line)
            text = "\n".join(out)
            if drop == "reread":
                text = re.sub(r"^- \[#\d+\] terminal .*\n", "", text, flags=re.M)
            return text
        return types.SimpleNamespace(**{**vars(projector), "project": project})

    dropped = chain.chains_against_before(worse("user"), projector, t, budgets, parts)
    assert dropped["summaries_worse"] > 0 and dropped["current_user_dropped"] > 0
    # It drops them whatever its previous summary is, so most are as bad on the input of the older version's chain.
    assert dropped["worse_on_the_same_input"] > dropped["worse_only_through_the_chain"]
    assert dropped["worse_on_the_same_input"] + dropped["worse_only_through_the_chain"] == dropped["summaries_worse"]
    through = chain.chains_against_before(worse("chain"), projector, t, budgets, parts)
    assert through["worse_only_through_the_chain"] == through["summaries_worse"] > 0
    assert through["worse_on_the_same_input"] == 0 and chain.failed_checks({"projector": {"chains_against_before": through}}) != []
    shortened = chain.chains_against_before(worse("failed"), projector, t, budgets, parts)
    assert shortened["current_failed_shortened"] > 0 and shortened["current_user_dropped"] == 0
    assert shortened["summaries_worse"] > 0 and chain.failed_checks({"projector": {"chains_against_before": shortened}}) != []
    # Each Blocked stand-in on chains of two parts, so that an altered summary is not merged again.
    counted = chain.chains_against_before(worse("blocked"), projector, t, budgets, (2,))
    assert counted["blocked_counted_while_another_list_prints"] > 0 and counted["summaries_worse"] > 0
    assert counted["blocked_gone_without_a_count"] == 0
    assert counted["current_user_dropped"] == counted["current_failed_dropped"] == 0
    uncounted = chain.chains_against_before(worse("blocked_gone"), projector, t, budgets, (2,))
    assert uncounted["blocked_gone_without_a_count"] > 0 and uncounted["summaries_worse"] > 0
    assert chain.failed_checks({"projector": {"chains_against_before": uncounted}}) != []
    # A failed result the newer version reads otherwise is dropped only where its id is nowhere in the summary.
    real_ref_lines = chain._ref_lines
    try:  # the newer version reads no result as failed: every one is followed by its id alone
        chain._ref_lines = lambda mod, body: {k: v for k, v in real_ref_lines(mod, body).items()
                                              if mod is projector or k[1] == "user"}
        gone = chain.chains_against_before(worse("reread"), projector, t, budgets, parts)
        kept = chain.chains_against_before(types.SimpleNamespace(**vars(projector)), projector, t, budgets, parts)
    finally:
        chain._ref_lines = real_ref_lines
    assert gone["failed_no_longer_read_as_failed"] > 0 and gone["current_failed_dropped"] > 0
    assert gone["summaries_worse"] > 0
    assert kept["failed_no_longer_read_as_failed"] > 0 and kept["current_failed_dropped"] == kept["summaries_worse"] == 0
    assert chain.failed_checks({"projector": {"chains_against_before": dropped}}) != []
    assert chain.failed_checks({"projector": {"chains_against_before": counted}}) != []
    assert chain.failed_checks({"projector": {"chains_against_before": {**same, "summaries_over_budget": 1}}}) != []
    assert chain.failed_checks({"projector": {"chains_against_before": same}}) == []

    # One projection per budget: against itself nothing is lost; the stand-ins are caught.
    alone = chain.single_against_before(projector, projector, t, budgets=range(3000, 9001, 1500))
    assert alone["projections"] == 45 and not any(
        n for row in alone.values() if isinstance(row, dict) for key, n in row.items() if key != "kept_more")
    assert chain.failed_checks({"projector": {"single_against_before": alone}}) == []
    lost = chain.single_against_before(worse("user"), projector, t, budgets=range(3000, 9001, 1500))
    assert lost["session_id_of_0_chars"]["user_dropped"] > 0
    assert chain.failed_checks({"projector": {"single_against_before": lost}}) != []
    cut = chain.single_against_before(worse("failed"), projector, t, budgets=range(3000, 9001, 1500))
    assert sum(row["failed_shortened"] for row in cut.values() if isinstance(row, dict)) > 0
    assert chain.failed_checks({"projector": {"single_against_before": cut}}) != []
    clean = dict.fromkeys(("user_dropped", "user_shortened", "failed_dropped", "failed_shortened", "kept_more"), 0)
    assert chain.failed_checks({"projector": {"single_against_before": {"projections": 1, "session_id_of_0_chars": clean}}}) == []
    for key in ("user_dropped", "user_shortened", "failed_dropped", "failed_shortened"):
        row = {**clean, key: 1}
        assert chain.failed_checks({"projector": {"single_against_before": {"projections": 1, "session_id_of_0_chars": row}}}), key

    # The same input for both versions: against itself nothing is worse; each writer's loss fails the check.
    few = [item for item in chain.chain_sessions(t) if item[0] in ("fix", "quoted_user", "mixed-generated-2")]
    alike = chain.same_input_against_before(projector, projector, t, budgets=(6000, 9000), sessions=few)
    for writer in ("written_by_the_older_checkout", "written_by_this_checkout"):
        row = alike[writer]
        assert row["projections"] > 0 and row["summaries_worse"] == row["summaries_over_budget"] == 0
        assert chain.failed_checks({"projector": {"same_input_against_before": {writer: row}}}) == []
        for key in ("summaries_worse", "summaries_over_budget"):
            assert chain.failed_checks({"projector": {"same_input_against_before": {writer: {**row, key: 1}}}}), key
    drops = chain.same_input_against_before(worse("user"), projector, t, budgets=(6000, 9000), sessions=few)
    assert all(row["summaries_worse"] > 0 and row["current_user_dropped"] > 0 for row in drops.values())

    # From the command line: --before alone runs part 1 against that checkout, with no Hermes.
    monkeypatch.setattr(chain, "single_against_before", lambda new, old, t: {"projections": 0})
    monkeypatch.setattr(chain, "same_input_against_before", lambda new, old, t: {})
    monkeypatch.setattr(chain, "chains_against_before", lambda new, old, t: {"summaries_worse": 0, "checked": old.__name__})
    monkeypatch.setattr(sys, "argv", ["bench/chain.py", "--projector-only", "--before", str(Path(projector.__file__).parent.parent)])
    monkeypatch.chdir(os.getcwd())
    assert chain.main() == 0
    assert json.loads(capsys.readouterr().out)["projector"]["chains_against_before"]["checked"] == "vcc_projector_before"


# ----------------------------------------------------------------------------- bench/fit.py

@pytest.fixture(scope="module")
def fit():
    return load("fit")


@pytest.fixture(scope="module")
def fit_report(fit):
    real = projector._render
    report = {"projector": fit.projector_part(projector)}
    assert projector._render is real  # the measurement puts the render back
    return report


def test_an_entry_is_read_by_the_form_of_its_heading(fit):
    blocked = "[#12] terminal `make test` — ERROR exit 2: boom"
    cases = {
        projector.BLOCKED_HEADING: ([blocked, "[t3] mystery — ERROR: no call for this result"],
                                    ["`make test` — failed (exit 2)", blocked + " → fixed at [#40]", "/repo/a.py — read"]),
        projector.FIXES_HEADING: ([blocked + " → fixed at [#40]"], [blocked, "ImportError (first at [#3])"]),
        projector.ERROR_NAMES_HEADING: (["ImportError (first at [#3])", "ENOENT (first at [t9])"],
                                        ["`make` — succeeded (exit 0)", "ImportError (first at )", blocked]),
        projector.FILES_HEADING: (["/repo/a.py — read; modified (patched)", "/repo/a.py (read, patched)", "`odd` name.txt — read"],
                                  ["`make test` — failed (exit 2)", "`make` — … then succeeded (exit 0) (3 times)", blocked,
                                   "`make` — started in the background", "`make` — killed"]),
        projector.COMMANDS_HEADING: (["`make test` — failed (exit 2)", "`ls` — no result recorded",
                                      "`make` — started in the background (2 times), then killed"],
                                     ["/repo/a.py — read", blocked]),
    }
    for heading, (good, bad) in cases.items():
        assert all(fit.in_form(projector, heading, entry) for entry in good), heading
        assert not any(fit.in_form(projector, heading, entry) for entry in bad), heading


def test_a_blind_cut_is_counted_for_what_it_states(fit):
    """A summary as 0.4.5 left it: the Commands Run heading cut away, so its entries sit under
    Relevant Files, one bullet joined from two, and nothing said about what went."""
    turns = [user("go"), *[row for i in range(6) for row in [
        assistant("", [call(f"w{i}", "write_file", path=f"/repo/f{i}.py", content="x")]),
        result(f"w{i}", {"success": True}, "write_file"), *_terminal(f"t{i}", f"make step{i}", 1)]]]
    unfitted = projector.project(turns, budget_chars=10**7)
    assert fit.entry_counts(projector, unfitted, unfitted) == {
        "headings_lost": 0, "entries_printed": 18, "whole_and_in_place": 18, "not_whole_or_not_in_place": 0,
        "in_the_wrong_form": 0, "entries_gone": 0, "gone_without_a_count": 0,
        "entries_by_section": {"Blocked": 6, "Errors & Fixes": 0, "Error Names Seen": 0, "Relevant Files": 6, "Commands Run": 6}}
    cut = ("written (created or overwritten)\n- /repo/f5.py — written (created or overwritten)\n\n"
           + projector.COMMANDS_HEADING + "\n- `make step0` — fai")
    damaged = unfitted.replace(cut, "wri … ")
    assert damaged != unfitted
    counts = fit.entry_counts(projector, damaged, unfitted)
    assert counts["headings_lost"] == 1 and counts["entries_printed"] == 16
    assert counts["in_the_wrong_form"] == 5  # five whole commands read as files (the joined bullet starts like a path)
    assert counts["whole_and_in_place"] == 10 and counts["not_whole_or_not_in_place"] == 6
    assert counts["entries_gone"] == 8 and counts["gone_without_a_count"] == 8
    # The same loss as whole entries with their counts: nothing is in the wrong place and nothing is unstated.
    trimmed = projector.project(turns, budget_chars=1500)
    counts = fit.entry_counts(projector, trimmed, unfitted)
    assert counts["entries_gone"] > 0 and counts["gone_without_a_count"] == 0
    assert counts["headings_lost"] == counts["in_the_wrong_form"] == counts["not_whole_or_not_in_place"] == 0
    assert fit.stated(projector, trimmed) == counts["entries_gone"] and fit.stated(projector, unfitted) == 0


def test_what_a_cap_leaves_out_has_to_be_counted(fit):
    """30 distinct commands: Commands Run prints 25. Against the projection with no caps, the 5 others
    are counted on its count line; a summary without that line (as up to 0.4.5) has 5 gone without a count."""
    turns = [user("go")] + [row for i in range(30) for row in _terminal(f"t{i}", f"make step{i}", 0)]
    unfitted = projector.project(turns, budget_chars=10**7)
    every = projector.project(turns, **fit.uncapped(projector, {}))
    assert len(projector._bullets(projector.split_sections(every)[1][projector.COMMANDS_HEADING])) == 30
    assert fit.entry_counts(projector, unfitted, unfitted, every)["gone_without_a_count"] == 0
    silent = unfitted.replace("… Older entries left out: 5.\n", "")
    assert silent != unfitted
    assert fit.entry_counts(projector, silent, unfitted, every)["gone_without_a_count"] == 5
    assert fit.entry_counts(projector, silent, unfitted)["gone_without_a_count"] == 0  # without it, a cap is not seen
    for budget in range(2000, len(unfitted), 211):
        fitted = projector.project(turns, budget_chars=budget)
        assert fit.entry_counts(projector, fitted, unfitted, every)["gone_without_a_count"] == 0, budget


def test_failed_results_of_a_previous_summary_are_counted_whole_and_present(fit):
    """Failed results the previous summary printed: whole as the unfitted merge has them, present in any
    form, and not counted at all without a previous summary or with older turns in front."""
    first = [user("run them")] + [row for i in range(4) for row in _terminal(f"a{i}", f"make step{i}", 1)]
    for i, msg in enumerate(first):
        msg["_row_id"] = 100 + i
    previous = projector.project(first, budget_chars=10**7, session_id="s")
    later = [user("and now the docs", row=900)] + [row for i in range(30) for row in _terminal(f"b{i}", f"ls dir{i}", 0)]
    kwargs = {"session_id": "s", "previous": previous}
    unfitted = projector.project(later, budget_chars=10**7, **kwargs)
    assert fit.failed_results_inherited(projector, projector.project, later, kwargs, unfitted, unfitted) == {
        "of": 4, "whole": 4, "present": 4}
    lines = fit._log_lines(projector, unfitted)
    failed = [line for line in lines if fit._FAILED_LINE.match(line)]
    assert len(failed[0]) > 160
    shortened = unfitted.replace(failed[0], projector.elide(failed[0], 160)).replace(failed[1] + "\n", "")
    assert fit.failed_results_inherited(projector, projector.project, later, kwargs, shortened, unfitted) == {
        "of": 4, "whole": 2, "present": 3}
    # By position: the same line printed again further down does not stand in for the one dropped.
    lines = fit._log_lines(projector, shortened)
    twice = shortened.replace(failed[2] + "\n", "").replace(lines[-1], lines[-1] + "\n" + failed[2])
    assert fit.failed_results_inherited(projector, projector.project, later, kwargs, twice, unfitted) == {
        "of": 4, "whole": 1, "present": 2}
    assert fit.failed_results_inherited(projector, projector.project, later, {"session_id": "s"}, unfitted, unfitted)["of"] == 0
    assert fit.failed_results_inherited(projector, projector.project, later, {**kwargs, "older_turns": 1},
                                        unfitted, unfitted)["of"] == 0


def _terminal(call_id, command, exit_code):
    return [assistant("", [call(call_id, "terminal", command=command)]),
            result(call_id, {"output": "Traceback (most recent call last):\nboom " * 20, "exit_code": exit_code, "error": None}, "terminal")]


def test_the_watch_tells_when_the_last_resort_was_reached_and_puts_the_render_back(fit):
    real = projector._render
    watch = fit.Watch(projector)
    try:
        turns = fit.stated_session(sys.modules["transcripts"])
        assert watch.project(turns, budget_chars=10**7)[1] is False
        assert watch.project(turns, budget_chars=6000)[1] is False    # whole entries were enough
        assert watch.project(turns, budget_chars=900)[1] is True      # the fixed parts alone are over 900 chars
        assert watch.project([user("hi")], budget_chars=2000)[1] is False
    finally:
        watch.close()
    assert projector._render is real


def test_the_fit_measurement_passes_on_this_checkout(fit, fit_report):
    report = fit_report
    assert fit.failed_checks(report) == []
    one = report["projector"]["one_session"]
    # 0.4.5: 24 printed and 10 whole at 6,000 with two headings lost; 42 and 22 at 8,000 with one lost.
    # The 30 failed results are lines that must stay: the lists make room for them, Blocked last.
    assert [(one[b]["entries_printed"], one[b]["whole_and_in_place"], one[b]["headings_lost"]) for b in ("6000", "8000", "13104")] == [
        (7, 7, 0), (12, 12, 0), (12, 12, 0)]
    assert one["6000"]["entries_by_section"] == {"Blocked": 7, "Errors & Fixes": 0, "Error Names Seen": 0,
                                                 "Relevant Files": 0, "Commands Run": 0}
    budgets = [b for b in one if b.isdigit()]
    assert budgets == ["6000", "8000", "13104", "20000", "25000", "30000"]
    assert all(one[b]["gone_without_a_count"] == 0 and one[b]["chars"] <= int(b) for b in budgets)
    # The 30 failed-result lines of the log: none dropped; whole as the budget allows.
    assert [tuple(one[b]["failed_result_lines"][k] for k in ("whole", "shortened", "dropped")) for b in budgets] == [
        (0, 30, 0), (0, 30, 0), (8, 22, 0), (27, 3, 0), (30, 0, 0), (30, 0, 0)]
    assert [one[b]["entries_by_section"]["Blocked"] for b in budgets] == [7, 12, 12, 12, 23, 30]
    assert one["blocked_entries"] == 30 and one["blocked_prints_every_entry_from"] == 27400
    sweep = report["projector"]["budget_sweep"]
    assert sweep["budgets"] == 189 and sweep["log_heading_or_marker_lost_at"] == 0
    assert sweep["highest_budget_that_reaches_it"] == 2800 and sweep["highest_budget_that_loses_a_heading"] == 2600
    for row in report["projector"]["compactions_in_a_row"].values():
        assert row["compactions"] == 30 and row["last_resort_reached"] == 0 and row["in_the_wrong_form"] == 0
        assert row["gone_without_a_count"] == 0 and row["not_whole_or_not_in_place"] == 0


def test_a_later_summary_is_followed_line_by_line_against_the_older_checkouts_own_chain(fit):
    """``--before`` in part 2: each version's own later summary at the same budget, every user line and
    failed result followed by message ref. A line the older one printed is lost when this one drops it,
    or cuts it where the older one printed it whole; a failed result this checkout no longer reads as
    one counts only when its ref is nowhere in the summary."""
    turns = [user("Build it. " + "with every flag as it was " * 10, row=1),
             assistant("", [call("c1", "terminal", command="make")], row=2),
             result("c1", {"output": "boom", "exit_code": 1, "error": None}, "terminal", row=3)]
    body = projector.project(turns, budget_chars=10**6)
    same = fit.against_own_chain(projector, projector, body, body, body, body)
    assert same == {"summaries": 1, "summaries_worse": 0, "user_dropped": 0, "user_shortened": 0,
                    "failed_dropped": 0, "failed_shortened": 0}
    user_line = next(ln for ln in body.splitlines() if ln.startswith("[#1] user: "))
    failed_line = next(ln for ln in body.splitlines() if ln.startswith("[#3] "))
    cut = body.replace(user_line, projector.elide(user_line, 160))
    assert fit.against_own_chain(projector, projector, cut, body, body, body)["user_shortened"] == 1
    assert fit.against_own_chain(projector, projector, body, body, cut, body)["summaries_worse"] == 0  # the older one cut it
    gone = "\n".join(line for line in body.split("\n") if line != failed_line)
    assert gone != body
    row = fit.against_own_chain(projector, projector, gone, body, body, body)
    assert row["failed_dropped"] == 1 and row["summaries_worse"] == 1
    assert fit.failed_checks({"real_windows": {"each_window_alone": {}, "one_engine_per_session": {
        "context_1": {"first_compactions": {}, "later_compactions": {"against_the_older_checkouts_own_chain": row}}}}})


def test_the_fit_checks_flag_what_a_blind_cut_did(fit, fit_report):
    report = fit_report
    bad = lambda path, value: _with(report, path, value)  # noqa: E731
    assert fit.failed_checks(bad(("projector", "one_session", "6000", "headings_lost"), 2)) != []
    assert fit.failed_checks(bad(("projector", "one_session", "8000", "not_whole_or_not_in_place"), 1)) != []
    assert fit.failed_checks(bad(("projector", "one_session", "13104", "chars"), 13105)) != []
    assert fit.failed_checks(bad(("projector", "budget_sweep", "highest_budget_that_reaches_it"), 6000)) != []
    assert fit.failed_checks(bad(("projector", "budget_sweep", "highest_budget_that_reaches_it"), 5900)) == []
    assert fit.failed_checks(bad(("projector", "budget_sweep", "log_heading_or_marker_lost_at"), 1)) != []
    assert fit.failed_checks(bad(("projector", "compactions_in_a_row", "5000", "in_the_wrong_form"), 1)) != []
    assert fit.failed_checks(bad(("projector", "compactions_in_a_row", "6000", "last_resort_reached"), 1)) != []
    assert fit.failed_checks(bad(("projector", "compactions_in_a_row", "5000", "last_resort_reached"), 1)) == []  # under the floor
    clean = {"summaries_over_budget": 0, "in_the_wrong_form": 0, "not_whole_or_not_in_place": 0}
    real = {"each_window_alone": clean, "one_engine_per_session": {
        "sessions": 1, "context_65536": {"first_compactions": clean, "later_compactions": {**clean, "in_the_wrong_form": 3}}}}
    assert fit.failed_checks({**report, "real_windows": real}) != []
    assert fit.failed_checks({"real_windows": real}) != []  # part 2 is checked with or without part 1
    real["one_engine_per_session"]["context_65536"]["later_compactions"] = clean
    assert fit.failed_checks({**report, "real_windows": real}) == []


def _with(report: dict, path: tuple, value) -> dict:
    import copy

    changed = copy.deepcopy(report)
    node = changed
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return changed


def test_the_fit_script_exits_by_its_checks(fit, fit_report, monkeypatch, capsys):
    monkeypatch.chdir(os.getcwd())
    monkeypatch.setattr(sys, "argv", ["bench/fit.py"])
    for part, code in ((fit_report["projector"], 0),
                       (_with(fit_report, ("projector", "one_session", "6000", "headings_lost"), 1)["projector"], 1)):
        monkeypatch.setattr(fit, "projector_part", lambda projector, _p=part: _p)
        assert fit.main() == code
        assert bool(json.loads(capsys.readouterr().out)["failed_checks"]) is bool(code)


def test_comparing_with_an_older_checkout_needs_the_windows(fit, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["bench/fit.py", "--before", "older"])
    with pytest.raises(SystemExit):
        fit.main()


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
    # Up to 0.4.5: 22 of these 33 statements were made, 2 of the 6 commands had their real outcome
    # (the two that exited 0, by chance) and none of the 3 failures was in Blocked.
    assert report["statements_checked"] == 33 and len(report["cases"]) == 12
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
                                       "blocked": ["[#5] process_manage `poll` — ERROR exit 1: ", wait], "fixes": []}, 2),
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
            "blocked": [f"[#6] process_manage `wait {background.A}` — ERROR exit 1: 3 failed, 45 passed"]}
    assert not any(background.wrong_statements("exit_1", good).values())
    with pytest.raises(KeyError):
        background.wrong_statements("no such case", good)


def test_a_summary_is_read_back_by_its_sections(background):
    case = background.cases()["exit_1"]
    view = background.read(projector, background.chain(projector, case))
    assert view["commands"] == {background.PYTEST: "failed (exit 1)"}
    assert len(view["blocked"]) == 1 and view["fixes"] == []
    # With the exit in the next compaction, the start keeps its wording and the failure is in Blocked once.
    two = background.cases()["exit_in_the_next_compaction"]
    later = background.read(projector, background.chain(projector, two))
    assert len(two) == 2 and later["commands"] == {background.PYTEST: "started in the background"}
    assert len(later["blocked"]) == 1 and background.A in later["blocked"][0] and later["fixes"] == []


def test_the_corpus_count_counts_starts_and_process_calls(background):
    cases = background.cases()
    sessions = [("s1", cases["exit_1"][0]), ("s2", cases["spawn_failed"][0]),
                ("s3", [m for part in cases["prefix_id"] for m in part]), ("s4", cases["never_polled"][0]),
                ("s5", [{"role": "user", "content": "nothing in the background here", "_row_id": 1}])]
    counts = background.corpus_counts(projector, sessions)
    assert counts == {"sessions": 5, "terminal_results": 5, "command_lines": 5, "background_starts": 4,
                      "commands_started_in_the_background": 4, "of_them_listed_as_started_in_the_background": 1,
                      "of_them_listed_as_succeeded_with_no_exit_reported": 0,
                      "process_calls": 4, "process_calls_shown_with_their_session_id": 4, "sessions_with_either": 3}
    # What 0.4.5 printed for a start that nothing reported the exit of is counted.
    said = projector.project(cases["never_polled"][0], budget_chars=10**7).replace("started in the background",
                                                                                   "succeeded (exit 0)")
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
