"""anchors.build() must equal Hermes's _build_anchor_index() byte for byte, always."""

from __future__ import annotations

import random
import re

import pytest

from conftest import requires_hermes
from transcripts import fix_the_build, long_session

pytestmark = requires_hermes


@pytest.fixture()
def cc():
    import agent.context_compressor as module

    return module


@pytest.fixture(autouse=True)
def _fresh_footer():
    import anchors

    anchors._FOOTER = None
    yield
    anchors._FOOTER = None


def same(cc, turns):
    import anchors

    return anchors.build(turns, cc) == cc._build_anchor_index(turns)


_BITS = [
    "src/app.py", "./a/b.json", "docs/README.md", "x.py", "a/b.tsx", "c/d.sh.", "e/f.yml,", "fix/login", "feat/ui-x",
    "ent/thing", "salvage/old", "prefix/fix/x", "ValueError: boom", "Exception", "ENOSPC", "EACCES x", "SIGKILL",
    "Traceback (most recent call last)", "KeyError", "#1234", "#12", "#123456", "@someone", "@teknium", "@ab",
    "https://example.com/a/very/long/path", "http://short.io/abcdefghij)", "deadbeefcafe", "0123456789abcdef01",
    "DEADBEEF01", "xdeadbeef012", "é", "中文", "🙂", "\u2028", "\r\n", "\n", " ", ".", ",", ";", ":", "_", "-",
    # Dense path runs: Hermes v1.0.6 scans the files pattern with its own walker (agent/anchors.py:11-27, 55),
    # so the random lists must also compare that walker with re.finditer, which anchors.build uses.
    "a/b/c.py", "/x.y/z.json", "//a.py", "a/.py", "./.x/y.md", "a/b.c/d", "a-b/c_d.tsx", "/", "../up/x.toml",
]


def test_verify_passes_against_this_hermes(cc):
    import anchors

    assert anchors.verify(cc) is True


def test_the_constants_are_found_where_this_hermes_keeps_them(cc, monkeypatch):
    """Hermes v1.0.6 (commit dab8eca86f) moved the patterns, the noise set and the budget from
    ``agent.context_compressor`` to ``agent.anchors``. Reading them from ``cc`` alone raised an
    AttributeError there, so the self-check failed and the fast path was off in every process. A module
    that carries its own three constants (every older Hermes) is still read as is, and a Hermes with
    them in neither place turns the fast path off instead of failing a compaction."""
    import sys
    import types

    import anchors

    rules = anchors._anchor_module(cc)
    for name in ("_ANCHOR_PATTERNS", "_ANCHOR_NOISE", "_LEAN_ANCHOR_BUDGET_CHARS"):
        assert hasattr(rules, name), name
    assert rules is (cc if hasattr(cc, "_ANCHOR_NOISE") else sys.modules["agent.anchors"])

    # A namespace with its own constants: only its two patterns run and its own noise set drops "#1234".
    own_patterns = [entry for entry in rules._ANCHOR_PATTERNS if entry[0] in ("PRs/issues", "branches")]
    own = types.SimpleNamespace(
        _ANCHOR_PATTERNS=own_patterns, _ANCHOR_NOISE=frozenset({"#1234"}), _LEAN_ANCHOR_BUDGET_CHARS=7_000,
        _LEAN_ANCHOR_HEADING=cc._LEAN_ANCHOR_HEADING, _build_anchor_index=cc._build_anchor_index)
    assert len(own_patterns) == 2
    assert anchors._anchor_module(own) is own
    index = anchors.build([{"content": "#1234 and #5678 in src/a.py on fix/abc-def"}], own)
    assert "PRs/issues: #5678\nbranches: fix/abc-def\n" in index
    assert "#1234" not in index and "src/a.py" not in index

    # Neither place: no constants on cc and agent.anchors cannot be imported.
    bare = types.SimpleNamespace(_LEAN_ANCHOR_HEADING=cc._LEAN_ANCHOR_HEADING,
                                 _build_anchor_index=cc._build_anchor_index)
    monkeypatch.setitem(sys.modules, "agent.anchors", None)
    assert anchors._anchor_module(bare) is bare
    assert anchors.verify(bare) is False


def test_identical_on_fixtures_and_transcripts(cc):
    import anchors

    assert same(cc, anchors._fixture())
    assert same(cc, [])
    assert same(cc, [{"content": None}, {"content": ""}])
    assert same(cc, fix_the_build())
    for seed in range(3):
        assert same(cc, long_session(150, output_chars=2000, seed=seed))


def test_identical_on_random_turn_lists(cc):
    rng = random.Random(5)
    for _ in range(3000):
        turns = [{"content": "".join(rng.choice(_BITS) for _ in range(rng.randint(0, 40)))}
                 for _ in range(rng.randint(1, 8))]
        assert same(cc, turns), turns


def test_identical_on_sparse_dense_and_huge_text(cc):
    rng = random.Random(8)
    filler = "plain log line with nothing special in it\n" * 2000
    sparse = filler + "error in src/main.py: ValueError: nope\n" + filler + "see https://example.com/issue/77 #4321\n"
    dense = "\n".join(" ".join(rng.choice(_BITS) for _ in range(6)) for _ in range(5000))
    huge = "\n".join(" ".join(rng.choice(_BITS + ["word"] * 30) for _ in range(12)) for _ in range(40_000))
    for text in (sparse, dense, huge, "no newline src/x.py fix/abc deadbeefcafe", "trailing\n", "\n\nsrc/a.py\n\n"):
        assert same(cc, [{"content": text}])


def test_identical_with_crlf_unicode_and_lone_surrogates(cc):
    text = "a\r\nsrc/x.py\r\n\ud800deadbeefcafe0\udfff\r\néé fix/abc-def\r\n" * 50
    assert same(cc, [{"content": text}, {"content": "中文 ValueError: x\r\n"}])


def test_unknown_pattern_is_scanned_in_full(cc, monkeypatch):
    import anchors

    rules = anchors._anchor_module(cc)  # the module whose global Hermes's builder iterates
    extra = ("tickets", re.compile(r"JIRA-\d+"), 10)
    monkeypatch.setattr(rules, "_ANCHOR_PATTERNS", [*rules._ANCHOR_PATTERNS, extra])
    assert same(cc, [{"content": "fix JIRA-12 in src/a.py\nJIRA-12 again, JIRA-9"}])


def test_changed_pattern_falls_back_to_a_full_scan(cc, monkeypatch):
    import anchors

    rules = anchors._anchor_module(cc)
    patched = [(label, re.compile(pat.pattern + "|zzz-anchor") if label == "files" else pat, cap)
               for label, pat, cap in rules._ANCHOR_PATTERNS]
    monkeypatch.setattr(rules, "_ANCHOR_PATTERNS", patched)
    assert same(cc, [{"content": "zzz-anchor here\nsrc/a.py there"}])


def test_verify_catches_a_broken_prefilter(cc, monkeypatch):
    import anchors

    files_src = next(p.pattern for label, p, _ in anchors._anchor_module(cc)._ANCHOR_PATTERNS if label == "files")
    monkeypatch.setitem(anchors._PREFILTERS, files_src, ("literals", (".nothing",), "/"))
    assert anchors.verify(cc) is False


def test_a_slash_skill_body_stays_out_like_in_hermes(cc):
    import anchors

    turns = anchors._skill_turns()
    if hasattr(cc, "_typed_user_text"):
        assert "example_path.py" not in cc._build_anchor_index(turns)  # the fixture exercises the filter
    assert same(cc, turns)
    assert same(cc, [*turns, *fix_the_build()])


def test_verify_catches_a_build_that_reads_raw_user_text(cc, monkeypatch):
    import anchors

    if not hasattr(cc, "_typed_user_text"):
        pytest.skip("this Hermes reads user turns as is")
    monkeypatch.setattr(anchors, "_region_text", lambda turns, _cc: "\n".join(
        c for c in (m.get("content") for m in turns) if isinstance(c, str) and c))
    assert anchors.verify(cc) is False


def test_prefilters_only_cover_patterns_hermes_has(cc):
    import anchors

    assert set(anchors._PREFILTERS) <= {p.pattern for _, p, _ in anchors._anchor_module(cc)._ANCHOR_PATTERNS}


def test_a_pattern_hermes_compiles_with_other_flags_is_scanned_in_full(cc, monkeypatch):
    """Found in review: the prefilters were found by a pattern's source alone, and every one of them is
    case-sensitive. A Hermes pattern with the same source and re.IGNORECASE would have lost the matches
    on the lines a prefilter skips (an uppercase hash, an uppercase URL, a lowercase error name)."""
    import anchors

    rules = anchors._anchor_module(cc)
    patterns = [(label, re.compile(p.pattern, p.flags | re.IGNORECASE), cap) for label, p, cap in rules._ANCHOR_PATTERNS]
    monkeypatch.setattr(rules, "_ANCHOR_PATTERNS", patterns)
    lines = ["commit DEADBEEF01 landed", "see HTTPS://EXAMPLE.COM/some/long/path", "valueerror: boom"]
    turns = [{"role": "tool", "content": "\n".join(lines + ["plain text line"] * 20)}]
    index = cc._build_anchor_index(turns)
    assert "DEADBEEF01" in index and "HTTPS://EXAMPLE.COM" in index and "valueerror" in index
    assert same(cc, turns)


def test_skill_scaffold_is_read_from_where_hermes_defines_it(cc, monkeypatch):
    import sys
    import types

    import anchors

    scaffold = anchors._skill_scaffold()
    if hasattr(cc, "_typed_user_text"):
        # Without the scaffold the self-check runs with no /skill row and can no longer see a builder
        # that reads user turns raw.
        assert scaffold is not None
        assert anchors._skill_turns()[0]["content"].startswith(scaffold[0])
        assert len(anchors._skill_turns()) == 3
    new_home = types.ModuleType("session_rules.turns")
    new_home._SKILL_INVOCATION_PREFIX, new_home._SINGLE_SKILL_MARKER = "[NEW PREFIX ", "new marker]"
    old_home = types.ModuleType("agent.skill_commands")
    old_home._SKILL_INVOCATION_PREFIX, old_home._SINGLE_SKILL_MARKER = "[OLD PREFIX ", "old marker]"
    monkeypatch.setitem(sys.modules, "session_rules.turns", new_home)
    monkeypatch.setitem(sys.modules, "agent.skill_commands", old_home)
    assert anchors._skill_scaffold() == ("[NEW PREFIX ", "new marker]")
    # a Hermes that no longer re-exports them from the old module, and one that only has the old module
    monkeypatch.setitem(sys.modules, "agent.skill_commands", types.ModuleType("agent.skill_commands"))
    assert anchors._skill_scaffold() == ("[NEW PREFIX ", "new marker]")
    monkeypatch.setitem(sys.modules, "session_rules.turns", types.ModuleType("session_rules.turns"))
    monkeypatch.setitem(sys.modules, "agent.skill_commands", old_home)
    assert anchors._skill_scaffold() == ("[OLD PREFIX ", "old marker]")
    assert anchors._skill_turns()[0]["content"].startswith('[OLD PREFIX "anchor-probe" skill. old marker]')
    monkeypatch.setitem(sys.modules, "agent.skill_commands", types.ModuleType("agent.skill_commands"))
    assert anchors._skill_scaffold() is None and len(anchors._skill_turns()) == 2
