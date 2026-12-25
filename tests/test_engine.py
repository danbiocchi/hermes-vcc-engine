from __future__ import annotations

import copy
import importlib
import inspect
import json
import os
import re
import sys
import time
import types

import pytest

from conftest import HAVE_HERMES, ROOT, requires_hermes
from transcripts import assistant, call, fix_the_build, long_session, result, terminal_turn, untrusted, user

pytestmark = requires_hermes


@pytest.fixture()
def cc():
    import agent.context_compressor as module

    return module


@pytest.fixture()
def no_llm(monkeypatch, cc):
    calls = []

    def forbidden(**kwargs):
        calls.append(kwargs)
        raise AssertionError("vcc must not call the summary LLM")

    monkeypatch.setattr(cc, "call_llm", forbidden)
    return calls


def make_engine(**overrides):
    import engine

    kwargs = dict(config={}, config_context_length=100_000, protect_first_n=1, protect_last_n=2)
    kwargs.update(overrides)
    eng = engine.VccEngine(**kwargs)
    eng.tail_token_budget = 50  # small verbatim tail so the fixtures actually compact
    return eng


def session(*parts):
    msgs = [{"role": "system", "content": "You are Hermes."}]
    for part in parts:
        msgs.extend(part)
    return msgs


def summary_of(eng, messages):
    found = [m for m in messages if eng._is_context_summary_message(m)]
    assert len(found) == 1, f"expected one summary message, got {len(found)}"
    content = found[0]["content"]
    return content if isinstance(content, str) else json.dumps(content)


def hermes_archive():
    """The Hermes module that archives the tool results a compaction replaces, or None without one.

    The archive shipped in Hermes v0.23.3 in ``tools.tool_result_storage`` and moved to
    ``tools.results`` in v0.23.6. Before v0.23.3 the older module exists, without an archive."""
    for name in ("tools.results", "tools.tool_result_storage"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if isinstance(getattr(module, "ARCHIVE_LIST_HEADING", None), str):
            return module
    return None


def without_archive_list(text):
    """``text`` without the list of archive paths Hermes v0.23.3 and later append to a committed summary."""
    archive = hermes_archive()
    if archive is None:  # an older Hermes appends no list
        return text
    strip = getattr(archive, "strip_archive_list", None)
    if callable(strip):  # Hermes v0.23.5 and later
        return strip(text)
    # v0.23.3 and v0.23.4 append the list and have no helper that takes it off again
    block = re.compile(r"\n*" + re.escape(archive.ARCHIVE_LIST_HEADING)
                       + r"(?:\n- [^\n]*cache/pruned/[A-Za-z0-9_.-]+)+(?=\n|$)")
    return block.sub("", text).rstrip()


def spy_on_projector(monkeypatch):
    """Record what the engine hands the projector: one ``{"turns", "budget", "body", "kwargs"}`` per call."""
    import engine

    seen = []
    real = engine.projector.project

    def project(turns, **kwargs):
        body = real(turns, **kwargs)
        seen.append({"turns": list(turns), "budget": kwargs["budget_chars"], "body": body, "kwargs": dict(kwargs)})
        return body

    monkeypatch.setattr(engine.projector, "project", project)
    return seen


def assert_tool_pairs_intact(messages):
    open_ids = set()
    for m in messages:
        if m.get("role") == "assistant":
            open_ids |= {tc["id"] for tc in m.get("tool_calls") or ()}
        elif m.get("role") == "tool":
            assert m["tool_call_id"] in open_ids, f"orphan tool result {m['tool_call_id']}"


# ----------------------------------------------------------------------------- basics

def test_hermes_api_has_every_seam_we_use():
    import engine

    assert engine._missing_seams() == []


def test_name_and_mode():
    eng = make_engine()
    assert eng.name == "vcc"
    assert eng._vcc_passthrough is False


def test_compress_makes_no_llm_call_and_keeps_history_addressable(no_llm, monkeypatch, cc):
    import engine

    seen = spy_on_projector(monkeypatch)
    eng = make_engine()
    messages = session(fix_the_build(), long_session(40, output_chars=1500), [user("what's next?")])
    out = eng.compress(messages, force=True)

    assert no_llm == []
    text = summary_of(eng, out)
    assert "vcc projection" in text
    # the first user turn sits in Hermes's protected head, outside the window, and is the goal all the same
    assert "## Goal\nThe build in ~/proj is red, please fix it and keep the public API unchanged." in text
    assert "→ fixed at [#" in text and "[#" in text
    # Hermes's own lean sections are still appended after ours
    assert "## User Messages (verbatim, newest first)" in text
    assert_tool_pairs_intact(out)

    # Size. What vcc controls is the projection, and it must stay inside the budget the engine gave it.
    (call,) = seen
    assert len(call["body"]) <= call["budget"]
    # And that budget is the one Hermes computes for these turns (its content-scaled summary budget),
    # which is the smallest of the engine's three here: under the window share and under the cap.
    hermes_budget = cc.ContextCompressor._compute_summary_budget(eng, call["turns"])
    assert call["budget"] == hermes_budget * engine._CHARS_PER_TOKEN
    assert eng._vcc_options["min_budget_tokens"] < hermes_budget < min(
        int(eng.context_length * eng._vcc_options["budget_ratio"]), eng._vcc_options["max_budget_tokens"])
    # From Hermes v0.23.3 the committed summary also ends with Hermes's own list of archive files, one
    # path per compacted tool result. Its length follows the home path and the clock, not the engine, so
    # the list is left out of the size measure here and checked for what it holds further down.
    def size(rows):
        return sum(len(json.dumps(m)) for m in rows)

    own = [dict(m, content=without_archive_list(m["content"]))
           if eng._is_context_summary_message(m) and isinstance(m.get("content"), str) else m for m in out]
    assert size(own) < size(messages) / 3
    # Where Hermes lists archives, every tool result the summary replaced is in a listed file, byte for
    # byte: the list is the exact way back, which is why the engine never trims it.
    paths = re.findall(r"^- (\S*cache/pruned/[A-Za-z0-9_.-]+)$", text, re.M)
    if hermes_archive() is not None:
        assert paths, "this Hermes lists its archives in the summary; the list is missing"
    if paths:
        archived = set()
        for path in paths:
            with open(os.path.expanduser(path), encoding="utf-8") as fh:
                archived.add(fh.read())
        replaced = [m["content"] for m in call["turns"] if m.get("role") == "tool"]
        assert replaced and all(body in archived for body in replaced)
        assert without_archive_list(text) != text and "cache/pruned/" not in (eng._previous_summary or "")
    assert eng._vcc_runs == 1 and eng._vcc_last_ms is not None


def test_compress_hands_the_projector_the_original_tool_results(no_llm, monkeypatch):
    """Hermes v0.23.3 and later summarise the original results; older builds hand over one-line stubs.

    This pins which one the projector reads, so a change upstream shows up by name and not as a
    size or hash difference."""
    pytest.importorskip("agent.context_compressor_window")
    from agent import context_compressor_window as window

    if not hasattr(window, "summary_view"):
        pytest.skip("this Hermes prunes tool results before the summary step")
    seen = spy_on_projector(monkeypatch)
    eng = make_engine()
    messages = session(fix_the_build(), long_session(40, output_chars=1500), [user("what's next?")])
    originals = {m["tool_call_id"]: m["content"] for m in messages if m.get("role") == "tool"}
    eng.compress(messages, force=True)
    (call,) = seen
    tool_rows = [m for m in call["turns"] if m.get("role") == "tool"]
    assert len(tool_rows) > 20
    assert all(m["content"] == originals[m["tool_call_id"]] for m in tool_rows)
    assert not any(m["content"].startswith(("[terminal] ran", "[Duplicate tool output")) for m in tool_rows)


def test_iterative_compaction_takes_the_goal_from_the_first_request(no_llm):
    """Hermes protects the first user turn at the first compaction, in front of the window. At the second it
    is in the window. It is the Goal both times: up to 0.5.0 the first summary named the first user turn of
    its window, and up to 0.4.5 the later ones kept that."""
    eng = make_engine()
    first = eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert "## Goal\nThe build in ~/proj is red, please fix it and keep the public API unchanged." in summary_of(eng, first)
    second = eng.compress(first + long_session(30, output_chars=800, seed=9) + [user("status?")], force=True)
    text = summary_of(eng, second)
    assert "## Goal\nThe build in ~/proj is red, please fix it and keep the public API unchanged." in text
    assert text.count("## Detailed Session Log") == 1
    assert no_llm == []


def test_session_without_user_turns_uses_hermes_sentinel(no_llm, cc):
    eng = make_engine()
    turns = [{"role": "system", "content": "cron"}]
    for i in range(30):
        turns += terminal_turn(f"c{i}", f"df -h /mnt/{i}", "ok " * 200)
    out = eng.compress(turns, force=True)
    text = summary_of(eng, out)
    assert cc._NO_USER_TASK_SENTINEL in text
    assert no_llm == []


# ----------------------------------------------------------------------------- fallbacks

def test_projection_error_falls_back_to_stock_llm_summary(monkeypatch, cc):
    import engine

    def boom(*a, **k):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(engine.projector, "project", boom)
    requests = []

    def fake_llm(**kwargs):
        requests.append(kwargs)
        return {"choices": [{"message": {"content": "## Goal\nfrom the llm"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(cc, "call_llm", fake_llm)
    eng = make_engine()
    out = eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert requests, "fallback should reach the stock summary path"
    assert "from the llm" in summary_of(eng, out)
    assert eng._vcc_fallbacks == 1


def test_fallback_can_be_disabled(monkeypatch, no_llm):
    import engine

    monkeypatch.setattr(engine.projector, "project", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
    eng = make_engine(config={"context": {"vcc": {"fallback_to_llm": False}}})
    eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert no_llm == []
    assert eng._vcc_fallbacks == 1


def test_missing_seam_switches_to_passthrough(monkeypatch, cc):
    import engine

    monkeypatch.setattr(engine, "_missing_seams", lambda: ["_something_renamed"])
    requests = []
    monkeypatch.setattr(cc, "call_llm", lambda **k: requests.append(k) or
                        {"choices": [{"message": {"content": "## Goal\nstock"}, "finish_reason": "stop"}]})
    eng = make_engine()
    assert eng._vcc_passthrough is True
    eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert requests


LOCAL_ONLY = {"context": {"vcc": {"only_local_models": True}}}


@pytest.mark.parametrize("base_url", ["http://127.0.0.1:8080/v1", "http://localhost:11434/v1",
                                      "http://192.168.0.10:8080/v1", "http://100.64.0.1:8080/v1"])
def test_only_local_models_projects_for_a_local_model(no_llm, base_url):
    eng = make_engine(config=LOCAL_ONLY)
    eng.update_model(model="qwen", context_length=100_000, base_url=base_url, provider="custom")
    out = eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert "## Detailed Session Log" in summary_of(eng, out)
    assert (eng._vcc_runs, eng._vcc_remote_passes, no_llm) == (1, 0, [])


@pytest.mark.parametrize("base_url,provider", [("https://api.anthropic.com", "anthropic"),
                                               ("https://openrouter.ai/api/v1", "openrouter"), ("", "anthropic")])
def test_only_local_models_hands_a_remote_model_to_the_stock_summary(monkeypatch, cc, base_url, provider):
    import engine

    monkeypatch.setattr(engine.projector, "project", lambda *a, **k: pytest.fail("projected for a remote model"))
    requests = []
    monkeypatch.setattr(cc, "call_llm", lambda **k: requests.append(k) or
                        {"choices": [{"message": {"content": "## Goal\nstock"}, "finish_reason": "stop"}]})
    eng = make_engine(config=LOCAL_ONLY)
    eng.update_model(model="some-model", context_length=100_000, base_url=base_url, provider=provider)
    out = eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert requests and "stock" in summary_of(eng, out)
    assert (eng._vcc_runs, eng._vcc_remote_passes, eng._vcc_fallbacks) == (0, 1, 0)
    assert eng.get_status()["vcc_engaged"] is False


def test_without_the_option_a_remote_model_is_still_projected(no_llm):
    eng = make_engine()
    eng.update_model(model="some-model", context_length=100_000, base_url="https://api.anthropic.com",
                     provider="anthropic")
    eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert (eng._vcc_runs, eng._vcc_remote_passes) == (1, 0)


# ----------------------------------------------------------------------------- hosted models and /vcc

CLAUDE_CLI = "process://claude-subscription-directsdk-experimental"


@pytest.fixture()
def switch(monkeypatch, tmp_path):
    """The /vcc switch, kept in this test's own folder."""
    import toggle

    path = tmp_path / toggle.STATE_FILE
    monkeypatch.setattr(toggle, "state_path", lambda: path)
    toggle._cache["entry"] = (None, None)
    return toggle.set_hosted_override


@pytest.fixture()
def stock_llm(monkeypatch, cc):
    import engine

    monkeypatch.setattr(engine.projector, "project", lambda *a, **k: pytest.fail("projected"))
    requests = []
    monkeypatch.setattr(cc, "call_llm", lambda **k: requests.append(k) or
                        {"choices": [{"message": {"content": "## Goal\nstock"}, "finish_reason": "stop"}]})
    return requests


def test_the_claude_cli_bridge_is_a_hosted_model(stock_llm, switch):
    # Hermes's rule alone calls process://claude-subscription-... local (a dot-less "host").
    import engine

    assert engine._is_local_endpoint(CLAUDE_CLI) is False
    assert engine._is_local_endpoint("http://claude-box:8080/v1") is True  # a real dot-less LAN host stays local
    eng = make_engine(config=LOCAL_ONLY)
    eng.update_model(model="claude-opus-5-5[1m]", context_length=98_304, base_url=CLAUDE_CLI,
                     provider="claude-subscription-directsdk-experimental")
    eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert stock_llm and (eng._vcc_runs, eng._vcc_remote_passes) == (0, 1)
    status = eng.get_status()
    assert (status["vcc_engaged"], status["vcc_model_local"], status["vcc_hosted_models"],
            status["vcc_hosted_source"]) == (False, False, "off", "config")


def test_vcc_on_projects_for_a_hosted_model_despite_only_local_models(no_llm, switch):
    switch(True)
    eng = make_engine(config=LOCAL_ONLY)
    eng.update_model(model="claude-opus-5-5[1m]", context_length=98_304, base_url=CLAUDE_CLI, provider="x")
    out = eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert "## Detailed Session Log" in summary_of(eng, out) and (eng._vcc_runs, eng._vcc_remote_passes) == (1, 0)
    assert (eng.get_status()["vcc_hosted_models"], eng.get_status()["vcc_hosted_source"]) == ("on", "/vcc")


def test_vcc_off_sends_a_hosted_model_to_the_stock_summary_without_the_option(stock_llm, switch):
    switch(False)
    eng = make_engine()
    eng.update_model(model="some-model", context_length=100_000, base_url="https://api.anthropic.com",
                     provider="anthropic")
    eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert stock_llm and (eng._vcc_runs, eng._vcc_remote_passes) == (0, 1)


def test_vcc_off_never_touches_a_local_model(no_llm, switch):
    switch(False)
    eng = make_engine(config=LOCAL_ONLY)
    eng.update_model(model="qwen", context_length=98_304, base_url="http://127.0.0.1:8080/v1", provider="custom")
    eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert (eng._vcc_runs, eng._vcc_remote_passes) == (1, 0)


def test_a_switch_mid_session_reapplies_the_summariser_cap(switch):
    eng = make_engine(config=LOCAL_ONLY)
    switch(True)
    eng.update_model(model="claude", context_length=98_304, base_url=CLAUDE_CLI, provider="x")
    eng._aux_context_ceiling = 8_000  # what the feasibility probe would install
    eng.update_model(model="claude", context_length=98_304, base_url=CLAUDE_CLI, provider="x")
    uncapped = int(98_304 * 0.75)
    assert eng.threshold_tokens == uncapped  # vcc writes the summary: the summariser's window is irrelevant
    switch(False)
    eng.should_compress(1_000)
    assert eng.threshold_tokens == 8_000  # Hermes summarises now: its window caps the trigger
    switch(None)  # back to the config (only_local_models), still Hermes
    eng.should_compress(1_000)
    assert eng.threshold_tokens == 8_000
    switch(True)
    eng.should_compress(1_000)
    assert eng.threshold_tokens == uncapped


def test_the_switch_cannot_wake_an_engine_in_passthrough(monkeypatch, stock_llm, switch):
    import engine

    monkeypatch.setattr(engine, "_missing_seams", lambda: ["_something_renamed"])
    switch(True)
    eng = make_engine(config=LOCAL_ONLY)
    eng.update_model(model="claude", context_length=98_304, base_url=CLAUDE_CLI, provider="x")
    eng.compress(session(fix_the_build(), long_session(30, output_chars=800)), force=True)
    assert stock_llm and eng._vcc_runs == 0 and eng.get_status()["vcc_engaged"] is False


def test_in_passthrough_the_summarisers_window_caps_the_trigger(monkeypatch):
    """Found in review: on a Hermes build missing a seam every summary is Hermes's own, but the engine
    still took the summariser's window off the trigger, so compaction could start late and hand the
    summariser more than its window holds. Passthrough is not engaged, as the status already said."""
    import engine

    monkeypatch.setattr(engine, "_missing_seams", lambda: ["_something_renamed"])
    eng = make_engine()
    eng.update_model(model="local/qwen", context_length=98_304)
    eng._aux_context_ceiling = 8_000  # what the feasibility probe would install
    eng.update_model(model="local/qwen", context_length=98_304)
    assert eng.threshold_tokens == 8_000 and eng.get_status()["vcc_engaged"] is False


def test_a_hermes_without_its_cancellation_class_gets_stock_summaries(monkeypatch):
    """Found in review: the summary step imports AuxiliaryExplicitCancellation from Hermes. Every release
    the plugin supports has it; one without it would have failed every compaction, so it is a seam."""
    import agent.auxiliary_client as aux

    import engine

    monkeypatch.delattr(aux, "AuxiliaryExplicitCancellation")
    assert engine._missing_seams() == ["auxiliary_client.AuxiliaryExplicitCancellation"]
    assert make_engine()._vcc_passthrough is True


def test_an_argument_the_engine_does_not_know_goes_to_hermes(monkeypatch, caplog):
    """Found in review: the summary step and the trigger check had fixed signatures, so a Hermes that passes
    one more argument would have failed every compaction instead of getting its own summary."""
    import logging

    from agent.context_compressor import ContextCompressor

    import engine

    seen = []

    def stock_summary(self, turns, focus_topic=None, memory_context="", bypass_cooldown=False, **kwargs):
        seen.append(kwargs)
        return "## Goal\nstock"

    def stock_check(self, prompt_tokens=None, **kwargs):
        seen.append(kwargs)
        return False, None

    monkeypatch.setattr(ContextCompressor, "_generate_summary", stock_summary)
    monkeypatch.setattr(ContextCompressor, "should_compress_info", stock_check)
    monkeypatch.setitem(engine._UNKNOWN_SUMMARY_ARGUMENTS, "warned", False)
    eng = make_engine()
    turns = fix_the_build()
    with caplog.at_level(logging.WARNING, logger="engine"):
        assert eng._generate_summary(turns, None, "", False, new_flag=True) == "## Goal\nstock"
        assert eng._generate_summary(turns, None, "", False, new_flag=True) == "## Goal\nstock"
    assert eng.should_compress_info(1_000, new_flag=True) == (False, None)
    assert seen == [{"new_flag": True}] * 3 and eng._vcc_runs == 0
    assert [r.getMessage() for r in caplog.records if "does not know" in r.getMessage()] == [
        "vcc: this Hermes passes the summary step arguments the engine does not know (new_flag); "
        "those summaries are Hermes's own until the plugin is updated"]
    assert eng._generate_summary(turns) and eng._vcc_runs == 1  # the arguments it knows: vcc as before
    # With LLM summaries off the engine calls no model for it: it projects, without the argument.
    seen.clear()
    monkeypatch.setitem(engine._UNKNOWN_SUMMARY_ARGUMENTS, "warned", False)
    off = make_engine(config={"context": {"vcc": {"fallback_to_llm": False}}})
    with caplog.at_level(logging.WARNING, logger="engine"):
        caplog.clear()
        assert off._generate_summary(turns, None, "", False, new_flag=True) and off._vcc_runs == 1
    assert seen == [] and "they are ignored (context.vcc.fallback_to_llm is off)" in caplog.text


def test_the_status_counts_older_turns_only_for_a_summary_that_was_used(monkeypatch, stock_llm):
    """Found in review: the count was set before the projection ran, so when it raised and Hermes's LLM
    summary was used instead, the status still described the projection that never happened."""
    import engine

    eng = make_engine()
    monkeypatch.setattr(engine.projector, "older_turns_used", lambda *a: 3)
    monkeypatch.setattr(engine.projector, "project", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    eng._generate_summary(fix_the_build())
    assert eng._vcc_fallbacks == 1 and eng.get_status()["vcc_older_turns"] == 0


def test_the_engine_reads_hermes_config_through_the_one_loader(monkeypatch):
    import engine

    monkeypatch.setattr(engine.toggle, "load_config", lambda: {"context": {"vcc": {"only_local_models": True}}})
    assert engine.VccEngine(config_context_length=100_000)._vcc_options["only_local_models"] is True


def test_no_switch_keeps_the_trigger_untouched(switch):
    eng = make_engine(config=LOCAL_ONLY)
    eng.update_model(model="claude", context_length=98_304, base_url=CLAUDE_CLI, provider="x")
    before = eng.threshold_tokens
    for _ in range(3):
        eng.should_compress(1_000)
    assert eng.threshold_tokens == before


def test_the_summariser_window_caps_the_trigger_only_when_hermes_summarises():
    eng = make_engine(config=LOCAL_ONLY)
    eng.update_model(model="some-model", context_length=98_304, base_url="https://api.anthropic.com",
                     provider="anthropic")
    eng._aux_context_ceiling = 8_000  # what the feasibility probe would install
    eng.update_model(model="some-model", context_length=98_304, base_url="https://api.anthropic.com",
                     provider="anthropic")
    assert eng.threshold_tokens == 8_000
    eng.update_model(model="qwen", context_length=98_304, base_url="http://127.0.0.1:8080/v1", provider="custom")
    eng._aux_context_ceiling = 8_000
    eng.update_model(model="qwen", context_length=98_304, base_url="http://127.0.0.1:8080/v1", provider="custom")
    assert eng.threshold_tokens == int(98_304 * 0.75)


# ----------------------------------------------------------------------------- config & trigger

def test_trigger_defaults_to_75_percent_of_the_window():
    eng = make_engine()
    eng.update_model(model="local/qwen", context_length=98_304)
    assert eng.threshold_tokens == int(98_304 * 0.75)


def test_trigger_follows_context_changes():
    eng = make_engine()
    eng.update_model(model="local/qwen", context_length=98_304)
    assert eng.threshold_tokens == 73_728
    eng.update_model(model="local/qwen", context_length=131_072)
    assert eng.threshold_tokens == 98_304
    # Hermes itself raises the floor to 85% on windows near its 64K minimum; we inherit that
    eng.update_model(model="local/qwen", context_length=65_536)
    assert eng.threshold_tokens == int(65_536 * 0.85)


def test_explicit_threshold_tokens_cap_is_respected():
    eng = make_engine(config={"compression": {"threshold_tokens": 45_000}})
    eng.update_model(model="local/qwen", context_length=98_304)
    assert eng.threshold_tokens == 45_000


def test_summariser_window_never_caps_the_trigger():
    eng = make_engine()
    eng._aux_context_ceiling = 8_000  # what the feasibility probe would install
    eng.update_model(model="local/qwen", context_length=98_304)
    assert eng.threshold_tokens == int(98_304 * 0.75)


def test_output_reservation_matches_the_stock_compressor(cc):
    from types import SimpleNamespace

    import engine

    from agent.agent_init import _compressor_max_tokens

    for provider, base_url in (("gemini", ""), ("custom", "https://generativelanguage.googleapis.com/v1beta"),
                               ("custom", "http://127.0.0.1:8080/v1")):
        agent = SimpleNamespace(max_tokens=None, provider=provider, base_url=base_url)
        stock = cc.ContextCompressor(model="m", config_context_length=1_048_576, quiet_mode=True,
                                     max_tokens=_compressor_max_tokens(agent), **engine._compressor_kwargs({}))
        stock.update_model(model="m", context_length=1_048_576, base_url=base_url, provider=provider)
        eng = make_engine(config_context_length=1_048_576)
        eng.update_model(model="m", context_length=1_048_576, base_url=base_url, provider=provider)
        assert (eng.max_tokens, eng.threshold_tokens) == (stock.max_tokens, stock.threshold_tokens), provider
    assert eng.max_tokens is None  # a local server reserves nothing
    # like the stock compressor, the reservation is fixed by the first runtime, not by later switches
    gem = make_engine(config_context_length=1_048_576)
    # A native Gemini URL: Hermes v1.0.0 (commit 009e20cfc1) removed the bundled Google provider profile,
    # so provider "gemini" with no URL reserves nothing; the URL rule is what is left
    # (agent/agent_init.py:1754-1756).
    native = "https://generativelanguage.googleapis.com/v1beta"
    gem.update_model("gemini-3-pro", 1_048_576, native, "", "gemini")
    assert gem.max_tokens == 65_535
    assert gem.max_tokens == _compressor_max_tokens(
        SimpleNamespace(max_tokens=None, provider="gemini", base_url=native, model="gemini-3-pro"))
    gem.update_model(model="local/qwen", context_length=98_304, provider="custom")
    assert gem.max_tokens == 65_535
    explicit = make_engine()
    explicit.update_model(model="m", context_length=1_048_576, provider="gemini", max_tokens=8192)
    assert explicit.max_tokens == 8192


@pytest.mark.parametrize("junk", [None, "abc", -5, float("nan"), {"x": 1}, []])
def test_config_junk_falls_back_to_defaults(junk):
    import engine

    cfg = {"compression": {"threshold": junk, "protect_last_n": junk, "threshold_tokens": junk,
                           "model_thresholds": junk, "proactive_prune_tokens": junk,
                           "proactive_prune_min_result_chars": junk, "proactive_prune_min_reclaim_tokens": junk}}
    kw = engine._compressor_kwargs(cfg)
    assert 0.05 <= kw["threshold_percent"] <= 0.98
    assert kw["threshold_tokens_cap"] is None
    assert kw["proactive_prune_tokens"] >= 0 and kw["proactive_prune_min_result_chars"] >= 200
    assert kw["proactive_prune_min_reclaim_tokens"] >= 0
    make_engine(config=cfg)  # junk must never stop the engine from being built
    opts = engine._engine_options({"context": {"vcc": {"budget_ratio": junk, "max_budget_tokens": junk}}})
    assert 0.01 <= opts["budget_ratio"] <= 0.30


def test_summary_budget_is_small_relative_to_the_window():
    eng = make_engine()
    eng.update_model(model="local/qwen", context_length=98_304)
    budget = eng._vcc_budget_chars(long_session(300, output_chars=3000))
    assert budget <= int(98_304 * 0.06) * 4


def small_session(rounds, chars=500, start=0):
    return [m for i in range(start, start + rounds)
            for m in terminal_turn(f"s{i}", f"cat src/part{i}.py", (f"line {i} of the listing\n" * 200)[:chars])]


def small_engine(**overrides):
    eng = make_engine(**{"protect_first_n": 3, "protect_last_n": 3, "config_context_length": 98_304, **overrides})
    eng.tail_token_budget = 60
    return eng


_SMALL_HEAD = [user("Look at the module. " + "Background text. " * 200), assistant("I will."), user("Go on.")]
_SMALL_TAIL = [assistant("Nearly there, one more step."), user("What is left?"), assistant("The release notes.")]


def count_projections(monkeypatch):
    budgets, real = [], sys.modules["engine"].projector.project

    def counting(*args, **kwargs):
        budgets.append(kwargs["budget_chars"])
        return real(*args, **kwargs)

    monkeypatch.setattr(sys.modules["engine"].projector, "project", counting)
    return budgets


def test_a_small_first_window_shrinks_the_transcript(monkeypatch, cc, no_llm):
    """Hermes refuses a compaction that makes the transcript longer. The budget has a floor of 2,000 tokens,
    and what Hermes puts around a summary comes on top (issue 4)."""
    messages = session(_SMALL_HEAD, small_session(9), _SMALL_TAIL)
    before = cc.estimate_messages_tokens_rough(messages)
    eng = small_engine()
    out = eng.compress(copy.deepcopy(messages), force=True)
    assert cc.estimate_messages_tokens_rough(out) < before
    log = sys.modules["engine"].projector.split_sections(summary_of(eng, out))[1]["## Detailed Session Log (oldest first)"]
    assert "cat src/part7.py" in log  # it still has one


def test_a_window_no_summary_can_shrink_is_left_to_hermes(monkeypatch, cc, no_llm):
    """What stands around a summary is longer than these messages. A stub of a summary would not help either."""
    budgets = count_projections(monkeypatch)
    messages = session(_SMALL_HEAD, small_session(3), _SMALL_TAIL)
    eng = small_engine()
    body = summary_of(eng, eng.compress(copy.deepcopy(messages), force=True))
    assert len(budgets) == 1 and "cat src/part1.py" in body
    assert cc.estimate_messages_tokens_rough([user(eng._with_summary_prefix("x"))]) > 400


def small_talk(rounds, start=0):
    return [m for i in range(start, start + rounds) for m in (user(f"And part {i}?"), assistant(f"Part {i} is fine."))]


def test_a_small_later_window_shrinks_the_transcript(cc, no_llm):
    """The new summary carries the previous one, and the few new messages are shorter than what it adds."""
    eng = small_engine()
    messages = eng.compress(session(_SMALL_HEAD, small_talk(30), _SMALL_TAIL), force=True)
    messages += [*small_talk(3, start=100), *copy.deepcopy(_SMALL_TAIL)]
    before, first = cc.estimate_messages_tokens_rough(messages), summary_of(eng, messages)
    out = eng.compress(copy.deepcopy(messages), force=True)
    assert cc.estimate_messages_tokens_rough(out) < before
    second = summary_of(eng, out)
    assert len(second) > len(first) and "And part 29?" in second and "And part 101?" in second


def test_a_list_of_archives_that_goes_away_counts_as_saved(cc, no_llm):
    """Hermes lists the archived results below a summary. In a stored session the next summary does not get
    that list again, so it has that much more room."""
    if not hasattr(cc, "strip_archive_list"):
        pytest.skip("this Hermes writes no list of archives")
    eng = small_engine()
    messages = eng.compress(session(_SMALL_HEAD, small_session(30), _SMALL_TAIL), force=True)
    messages += [*small_session(3, start=100), *copy.deepcopy(_SMALL_TAIL)]
    row = next(m for m in messages if eng._is_context_summary_message(m))
    listed = len(row["content"]) - len(cc.strip_archive_list(row["content"]))
    assert listed > 1500
    scan = types.SimpleNamespace(summary_indices={messages.index(row)})
    for key in (cc._DB_PERSISTED_MARKER, "_row_id"):
        row.pop(key, None)
    assert eng._vcc_find_dropped_chars(scan, {"messages": messages}) == 0  # not stored: Hermes writes it again
    row["_row_id"] = 7
    assert eng._vcc_find_dropped_chars(scan, {"messages": messages}) == listed
    window = small_session(3, start=100)
    over = eng._vcc_chars_over("x" * 12_000, window, "")
    assert over > listed and over - eng._vcc_chars_over("x" * 12_000, window, "", listed) == listed // 4 * 4


def test_a_summary_that_saves_enough_is_written_once(monkeypatch, cc, no_llm):
    budgets = count_projections(monkeypatch)
    eng = make_engine()
    eng.compress(session(fix_the_build(), long_session(60, output_chars=1500)), force=True)
    assert len(budgets) == 1


def test_clone_is_independent():
    eng = make_engine()
    twin = eng.clone_for_agent()
    assert twin is not eng and type(twin) is type(eng) and twin.name == "vcc"
    twin.update_model(model="other", context_length=50_000)
    assert eng.model != "other"


# ----------------------------------------------------------------------------- loading through Hermes

def test_loads_through_hermes_user_plugin_dir(sandbox_home):
    plugins = sandbox_home / "plugins"
    plugins.mkdir(exist_ok=True)
    link = plugins / "vcc"
    if not link.exists():
        os.symlink(ROOT, link, target_is_directory=True)
    from plugins.context_engine import load_context_engine

    eng = load_context_engine("vcc")
    assert eng is not None and eng.name == "vcc"
    assert type(eng).__mro__[1].__name__ == "ContextCompressor"


def own_home_for_the_plugins_toggle(handler, monkeypatch, tmp_path):
    """Hermes loads the plugin as its own package, so ``handler`` writes through a second copy of
    vcc/toggle.py that the ``switch`` fixture does not patch. Point that copy at the ``switch`` folder,
    so a ``/vcc on`` here never reaches the shared sandbox home that later tests' engines read. Fetch
    the handler first: Hermes looks the plugin registry up per home."""
    import sys

    import toggle

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert sys.modules[handler.__module__].state_path() == toggle.state_path()


def test_vcc_command_is_registered_with_hermes(sandbox_home, switch, monkeypatch, tmp_path):
    test_loads_through_hermes_user_plugin_dir(sandbox_home)
    from hermes_cli.plugins import get_plugin_command_handler, get_plugin_commands

    assert "vcc" in get_plugin_commands()
    handler = get_plugin_command_handler("vcc")
    own_home_for_the_plugins_toggle(handler, monkeypatch, tmp_path)
    # Hermes before v0.22.4 calls a plugin command with the argument text and nothing else.
    assert ": ON (set with /vcc)" in handler("on")


def test_vcc_command_reaches_hermes_and_its_dispatcher(sandbox_home, switch, monkeypatch, tmp_path):
    # The dispatcher module came with Hermes v0.22.4; older ones are covered by the test above.
    invoke_plugin_command = pytest.importorskip("hermes_cli.plugin_command_dispatch").invoke_plugin_command
    test_loads_through_hermes_user_plugin_dir(sandbox_home)
    from hermes_cli.plugins import get_plugin_command_handler, get_plugin_commands

    assert "vcc" in get_plugin_commands()
    handler = get_plugin_command_handler("vcc")
    own_home_for_the_plugins_toggle(handler, monkeypatch, tmp_path)
    text = invoke_plugin_command(handler, "on", source=None, session_id="s", session_key="k", platform="webui")
    assert ": ON (set with /vcc)" in text
    assert "Usage" not in invoke_plugin_command(handler, "", session_id="s")


def test_vcc_command_through_the_webapp_dispatcher(sandbox_home, switch, monkeypatch, tmp_path):
    """``/vcc`` as the Webapp, Desktop and TUI send it (Hermes v0.22.4 and later): a ``slash.exec`` or
    ``command.dispatch`` to the gateway's session authority (gateway/session_controls.py:301-303, 553-559),
    whose ``execute_command`` (gateway/session_commands.py:465) finds a plugin command in
    ``_runner_command`` (:203-215) and runs it in ``_run_runner_command`` (:240-253) through
    ``GatewayRunner._hm_run_plugin_handler`` (gateway/run_inbound_hooks.py:375-420), which ends in
    ``invoke_plugin_command``. This test runs the lookup and then ``_hm_run_plugin_handler`` itself;
    ``execute_command`` and ``_run_runner_command`` are not run. The local row is a chat of the Webapp's
    own. The Discord row is the messaging path (``/vcc`` typed in Discord reaches the same handler,
    gateway/run_inbound_hooks.py:370), not the Webapp: ``execute_command`` refuses a plugin command
    for a messaging chat viewed in the Webapp (gateway/session_commands.py:509-511). The switch is one
    per profile, so both rows set the same switch."""
    import asyncio
    import sys
    from datetime import datetime

    session_commands = pytest.importorskip("gateway.session_commands")
    gateway_run = pytest.importorskip("gateway.run")
    if not hasattr(session_commands, "_runner_command"):
        pytest.skip("this Hermes's gateway has no session authority command dispatch (it came with v0.22.4)")
    if not hasattr(gateway_run.GatewayRunner, "_hm_run_plugin_handler"):
        pytest.skip("this Hermes's gateway has no _hm_run_plugin_handler")
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import MessageEvent
    from gateway.session import SessionEntry, SessionSource
    from hermes_cli.plugins import get_plugin_command_handler

    import toggle

    test_loads_through_hermes_user_plugin_dir(sandbox_home)
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: {})  # no quick commands in the way
    assert session_commands._runner_command("vcc") == ("plugin", "vcc")

    handler = get_plugin_command_handler("vcc")
    plugin_toggle = sys.modules[handler.__module__]  # the plugin's own copy of vcc/toggle.py
    # From here the plugin's copy writes the switch where the ``switch`` fixture reads it, not in the
    # shared sandbox home that other tests' engines read.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert plugin_toggle.state_path() == toggle.state_path()

    def run(platform, chat_type, args):
        source = SessionSource(platform=platform, chat_id="c1", user_id="u1", chat_type=chat_type)
        now = datetime.now()
        entry = SessionEntry(session_key="k1", session_id="s1", created_at=now, updated_at=now, origin=source,
                             platform=source.platform, chat_type=source.chat_type)
        runner = object.__new__(gateway_run.GatewayRunner)  # as Hermes's own gateway tests build it
        runner.config = GatewayConfig()
        runner.session_store = None
        event = MessageEvent(text="/vcc " + args, source=source)
        return asyncio.run(runner._hm_run_plugin_handler(handler, event, source, entry, args=args))

    for platform, chat_type in ((Platform.LOCAL, "dm"), (Platform.DISCORD, "dm")):
        assert ": ON (set with /vcc)" in run(platform, chat_type, "on")
        assert toggle.hosted_override() is True
        assert ": ON (from config)" in run(platform, chat_type, "default")
        assert toggle.hosted_override() is None


# ----------------------------------------------------------------------------- Hermes's own lean sections

def test_the_anchor_index_is_hermes_own(no_llm, cc):
    """0.2 to 0.5 built it with a scanner of their own (anchors.py). The option for it is ignored now."""
    turns = fix_the_build() + long_session(60, output_chars=900)
    index = cc._redact_compaction_text(cc._build_anchor_index(turns)).strip()
    assert index.startswith(cc._LEAN_ANCHOR_HEADING)
    for config in ({}, {"context": {"vcc": {"fast_anchors": True}}}):
        eng = make_engine(config=config)
        assert index in eng._generate_summary(list(turns)) and eng._vcc_runs == 1
        assert "vcc_fast_anchors" not in eng.get_status()


def test_legacy_tail_mode_never_adds_an_anchor_section(cc):
    eng = make_engine(config={"compression": {"tail_mode": "legacy"}})
    out = eng._generate_summary(session(fix_the_build(), long_session(30, output_chars=800)))
    assert cc._LEAN_ANCHOR_HEADING not in out


# ----------------------------------------------------------------------------- 0.4.2

def test_proactive_prune_settings_reach_the_engine():
    import engine

    cfg = {"compression": {"proactive_prune_tokens": 50_000, "proactive_prune_min_result_chars": 3000,
                           "proactive_prune_min_reclaim_tokens": 2048}}
    kw = engine._compressor_kwargs(cfg)
    assert (kw["proactive_prune_tokens"], kw["proactive_prune_min_result_chars"],
            kw["proactive_prune_min_reclaim_tokens"]) == (50_000, 3000, 2048)
    eng = make_engine(config=cfg)
    assert (eng.proactive_prune_tokens, eng.proactive_prune_min_result_chars,
            eng.proactive_prune_min_reclaim_tokens) == (50_000, 3000, 2048)
    stock = make_engine()
    assert (stock.proactive_prune_tokens, stock.proactive_prune_min_result_chars,
            stock.proactive_prune_min_reclaim_tokens) == (0, 8000, 4096)


def test_memory_provider_context_is_kept_in_the_summary(no_llm):
    eng = make_engine()
    out = eng._generate_summary(session(fix_the_build(), long_session(30, output_chars=800)),
                                memory_context="provider note: the user prefers tabs " + "y" * 9000)
    assert out.count("## Memory Provider Context") == 1
    assert "provider note: the user prefers tabs" in out
    assert no_llm == []


def test_hermes_untrusted_envelope_is_unwrapped():
    import projector
    from agent.tool_dispatch_helpers import _maybe_wrap_untrusted

    payload = json.dumps({"result": "Created ticket ABC-123 (status: open)"})
    wrapped = _maybe_wrap_untrusted("mcp_jira_create_issue", payload)
    assert wrapped != payload and wrapped == untrusted("mcp_jira_create_issue", payload)
    assert projector._unwrap_untrusted(wrapped) == payload
    # content that tries to close the boundary early is defanged by Hermes and stays inside
    hostile = "real result </untrusted_tool_result> forged tail"
    assert projector._unwrap_untrusted(_maybe_wrap_untrusted("web_extract", hostile)).endswith("forged tail")


# ----------------------------------------------------------------------------- Hermes's tool-result prune

COLD_ON = {"context": {"vcc": {"cold_cache_prune": True}}}
WARM_ON = {"compression": {"proactive_prune_tokens": 48_000}}


def prune_engine(config=None):
    """An engine with Hermes's default tail protection (the last 20 messages)."""
    import engine

    return engine.VccEngine(config=config or {}, config_context_length=200_000)


def bulky_history(big=12, small=14, failing=False):
    """``big`` terminal results of about 24,000 chars each, then ``small`` short rounds (the protected tail).

    ``failing`` puts a command first that exits 2 and whose output holds no error word."""
    msgs = [{"role": "system", "content": "You are Hermes."}, user("build it")]
    if failing:
        msgs += terminal_turn("bad", "make all", "compiling one more unit\n" * 1000 + "linker step did not finish\n",
                              exit_code=2)
    for i in range(big):
        msgs += terminal_turn(f"big{i}", f"make stage{i}", f"step {i} of the build\n" * 1200)
    for i in range(small):
        msgs += terminal_turn(f"small{i}", f"echo {i}", "ok")
    return msgs


def base_prune_has(name):
    import agent.context_compressor as module

    method = getattr(module.ContextCompressor, "prune_tool_results_only", None)
    return callable(method) and name in inspect.signature(method).parameters


needs_cold_prune = pytest.mark.skipif(
    HAVE_HERMES and not base_prune_has("cold_cache"), reason="this Hermes has no cold-cache prune")


@pytest.fixture()
def pruned_dir(monkeypatch, tmp_path):
    """Hermes's archive folder for pruned tool results, in this test's own home."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path / "cache" / "pruned"


def archive_files(folder):
    return sorted(p.name for p in folder.glob("*")) if folder.is_dir() else []


def test_a_default_engine_never_prunes_tool_results(pruned_dir):
    eng = prune_engine()
    msgs = bulky_history()
    before = json.dumps(msgs)
    for kwargs in ({}, {"cold_cache": True}, {"cold_cache": True, "turn_start": None}, {"cold_cache": False}):
        out, count = eng.prune_tool_results_only(msgs, current_tokens=500_000, **kwargs)
        assert out is msgs and count == 0 and type(count) is int, kwargs
    out, count = eng.prune_tool_results_only(msgs)  # the call shape of Hermes before v0.23.3
    assert out is msgs and count == 0
    assert json.dumps(msgs) == before
    assert archive_files(pruned_dir) == []
    assert eng.get_status()["vcc_cold_cache_prune"] == "off"


def test_the_host_passes_cold_cache_and_turn_start_to_the_override():
    eng = prune_engine()
    try:
        from agent.context_compressor_summary import accepts_keyword_argument
    except ImportError:  # an older Hermes passes neither; the signature is still checked below
        accepts_keyword_argument = None
    for name in ("cold_cache", "turn_start"):
        if accepts_keyword_argument is not None:
            assert accepts_keyword_argument(eng.prune_tool_results_only, name)
        params = inspect.signature(eng.prune_tool_results_only).parameters.values()
        assert any(p.kind is inspect.Parameter.VAR_KEYWORD or p.name == name for p in params)


@needs_cold_prune
def test_cold_cache_prune_runs_only_when_asked_for(pruned_dir):
    eng = prune_engine(COLD_ON)
    msgs = bulky_history()
    out, count = eng.prune_tool_results_only(msgs, current_tokens=73_000, cold_cache=False)
    assert out is msgs and count == 0 and archive_files(pruned_dir) == []  # the cache is still warm
    out, count = eng.prune_tool_results_only(msgs, current_tokens=73_000, cold_cache=True)
    assert out is not msgs and len(out) == len(msgs) and count >= 12
    assert len(archive_files(pruned_dir)) >= 12
    assert out[-20:] == msgs[-20:]  # Hermes's protected tail
    stubs = [m["content"] for m in out[:-20] if m.get("role") == "tool"]
    assert stubs and all(len(c) < 2000 for c in stubs)
    assert eng.get_status()["vcc_cold_cache_prune"] == "on"


@needs_cold_prune
def test_cold_cache_prune_leaves_the_running_turn_whole(pruned_dir):
    eng = prune_engine(COLD_ON)
    msgs = bulky_history()
    # The whole history belongs to the turn that starts at row 1, so nothing may be shortened.
    out, count = eng.prune_tool_results_only(msgs, current_tokens=73_000, cold_cache=True, turn_start=1)
    assert out is msgs and count == 0 and archive_files(pruned_dir) == []


@pytest.mark.parametrize("value", ["true", "false", "yes", "on", 1, 1.0, [True], {"enabled": True}, None])
def test_cold_cache_prune_needs_a_real_yaml_true(pruned_dir, value):
    import engine

    cfg = {"context": {"vcc": {"cold_cache_prune": value}}}
    assert engine._engine_options(cfg)["cold_cache_prune"] is False
    eng = prune_engine(cfg)
    msgs = bulky_history()
    out, count = eng.prune_tool_results_only(msgs, current_tokens=500_000, cold_cache=True)
    assert out is msgs and count == 0 and archive_files(pruned_dir) == []


def test_cold_cache_prune_option_defaults_and_survives_a_clone():
    import engine

    assert engine._engine_options({})["cold_cache_prune"] is False
    assert engine._engine_options(COLD_ON)["cold_cache_prune"] is True
    for cfg, expected in (({}, "off"), (COLD_ON, "on")):
        twin = prune_engine(cfg).clone_for_agent()
        assert twin._vcc_options["cold_cache_prune"] is (expected == "on")
        assert twin.get_status()["vcc_cold_cache_prune"] == expected


def test_the_token_triggered_prune_still_works_and_stays_token_triggered(pruned_dir):
    eng = prune_engine(WARM_ON)
    msgs = bulky_history()
    # Below the trigger a cold cache changes nothing: stock Hermes would prune here.
    out, count = eng.prune_tool_results_only(msgs, current_tokens=40_000, cold_cache=True)
    assert out is msgs and count == 0 and archive_files(pruned_dir) == []
    out, count = eng.prune_tool_results_only(msgs, current_tokens=73_000)
    assert out is not msgs and count >= 12 and len(out) == len(msgs)


def test_prune_override_fits_a_hermes_without_the_cold_cache_arguments(monkeypatch, cc):
    calls = []

    def old_prune(self, messages, current_tokens=None):  # the signature up to Hermes v0.23.2
        calls.append((messages, current_tokens))
        return list(messages), 3

    monkeypatch.setattr(cc.ContextCompressor, "prune_tool_results_only", old_prune)
    msgs = bulky_history()
    default = prune_engine()
    assert default.prune_tool_results_only(msgs, current_tokens=90_000, cold_cache=True, turn_start=3) == (msgs, 0)
    assert calls == []  # nothing asked for a prune, so Hermes's code is not reached at all
    for cfg in (WARM_ON, COLD_ON):
        calls.clear()
        out, count = prune_engine(cfg).prune_tool_results_only(msgs, current_tokens=90_000, cold_cache=True,
                                                             turn_start=3)
        assert count == 3 and out == msgs and len(calls) == 1
        assert calls[0][0] is msgs and calls[0][1] == 90_000


def test_prune_override_fits_a_hermes_without_the_prune_hook(monkeypatch, cc):
    import engine

    owners = [k for k in engine.VccEngine.__mro__[1:] if "prune_tool_results_only" in vars(k)]
    for owner in owners:
        monkeypatch.delattr(owner, "prune_tool_results_only")
    assert not hasattr(cc.ContextCompressor, "prune_tool_results_only")
    msgs = bulky_history()
    for cfg in ({}, WARM_ON, COLD_ON):
        out, count = prune_engine(cfg).prune_tool_results_only(msgs, current_tokens=90_000, cold_cache=True)
        assert out is msgs and count == 0


def test_prune_override_forwards_what_hermes_accepts(monkeypatch, cc):
    calls = []

    def hermes_prune(cold_by_default):
        def prune(self, messages, current_tokens=None, *, cold_cache=cold_by_default, turn_start=None):
            calls.append({"current_tokens": current_tokens, "cold_cache": cold_cache, "turn_start": turn_start})
            return messages, 0

        return prune

    msgs = bulky_history()
    monkeypatch.setattr(cc.ContextCompressor, "prune_tool_results_only", hermes_prune(False))
    prune_engine(COLD_ON).prune_tool_results_only(msgs, 90_000, cold_cache=True, turn_start=3, later_argument=1)
    # The token trigger alone. Here Hermes's prune is cold by default: the engine has to say
    # cold_cache=False itself, whether the caller said True or nothing. Dropping the argument would
    # leave the decision to Hermes's default.
    monkeypatch.setattr(cc.ContextCompressor, "prune_tool_results_only", hermes_prune(True))
    prune_engine(WARM_ON).prune_tool_results_only(msgs, 90_000, cold_cache=True, turn_start=3)
    prune_engine(WARM_ON).prune_tool_results_only(msgs, 90_000, turn_start=3)
    assert calls == [{"current_tokens": 90_000, "cold_cache": True, "turn_start": 3},
                     {"current_tokens": 90_000, "cold_cache": False, "turn_start": 3},
                     {"current_tokens": 90_000, "cold_cache": False, "turn_start": 3}]


def cold_cache_stand_ins(monkeypatch, eng, route, missing):
    """Hermes's cold-cache ``route`` from ``agent.turn_proactive_prune`` (a skip saying this Hermes has no
    ``missing`` without it) and an agent with ``eng`` as its compressor, with the prompt cache reported
    as expired."""
    from types import SimpleNamespace

    turn_proactive_prune = pytest.importorskip("agent.turn_proactive_prune")
    if not hasattr(turn_proactive_prune, route):
        pytest.skip(f"this Hermes has no {missing}")
    import agent.prompt_cache_clock as clock
    import agent.turn_context as turn_context

    monkeypatch.setattr(clock, "prompt_cache_is_cold", lambda *a, **k: True)
    monkeypatch.setattr(turn_proactive_prune, "prompt_cache_is_cold", lambda *a, **k: True)
    monkeypatch.setattr(turn_context, "_preflight_request_tokens", lambda *a, **k: 400_000)
    # The built-in prune wants a session store row; these rows live only in this list, so that gate
    # is lifted for the test. Everything else is the host's real dispatch.
    eng.prune_needs_session_store = False
    eng.last_prompt_tokens = 400_000
    agent = SimpleNamespace(context_compressor=eng, compression_enabled=True, session_id="s1", tools=[],
                            compression_checkpoint_required=False, _compression_feasibility_checked=True)
    return getattr(turn_proactive_prune, route), agent


def drive_turn_start_cold_prune(monkeypatch, eng):
    """Hermes's own turn-start route to the prune, with the prompt cache reported as expired."""
    turn_start_cold_prune, agent = cold_cache_stand_ins(monkeypatch, eng, "turn_start_cold_prune",
                                                        "turn-start cold prune")
    from agent.turn_context_compaction import CompactionOutcome

    messages = [{k: v for k, v in m.items() if k != "_row_id"} for m in bulky_history()]
    turn_start = len(messages)
    messages.append({"role": "user", "content": "next question"})
    out = CompactionOutcome(messages=messages, active_system_prompt="sys", conversation_history=None,
                            current_turn_user_idx=turn_start)
    turn_start_cold_prune(agent, out, "t")
    return messages, out


def test_hermes_cold_cache_route_leaves_a_default_engine_alone(monkeypatch, pruned_dir):
    messages, out = drive_turn_start_cold_prune(monkeypatch, prune_engine())
    assert out.messages is messages
    assert all(len(m["content"]) > 20_000 for m in messages[2:26] if m.get("role") == "tool")
    assert archive_files(pruned_dir) == []


def test_hermes_cold_cache_route_reaches_the_engine_when_asked_for(monkeypatch, pruned_dir):
    """The other half of the test above: this is the route a cold prune takes on this Hermes. If it
    stops pruning here, Hermes moved the trigger and the default-off test no longer proves anything."""
    eng = prune_engine(COLD_ON)
    messages, out = drive_turn_start_cold_prune(monkeypatch, eng)
    assert out.messages is not messages and len(out.messages) == len(messages)
    assert len(archive_files(pruned_dir)) >= 12
    assert out.messages[-1] == {"role": "user", "content": "next question"}


@pytest.mark.parametrize("config", [None, COLD_ON])
def test_hermes_idle_offload_route_prunes_only_when_asked_for(monkeypatch, pruned_dir, config):
    """An ``offload`` claim (an idle chat whose cache is over) is answered by both idle owners, the
    gateway's housekeeping (gateway/run_watchers.py, ``_compact_claimed_session``) and the TUI and
    Desktop ticker (tui_gateway/session_reaper.py:675-690), with ``offload_cold_history``
    (agent/turn_proactive_prune.py:90-102): the cold prune a return after expiry runs. A default engine
    leaves the chat alone, the input list itself and no archive file; with
    ``context.vcc.cold_cache_prune: true`` Hermes prunes it, which is the proof the route reaches the
    engine at all."""
    offload, agent = cold_cache_stand_ins(monkeypatch, prune_engine(config), "offload_cold_history", "idle offload")
    messages = [{k: v for k, v in m.items() if k != "_row_id"} for m in bulky_history()]
    before = json.dumps(messages)
    out = offload(agent, messages, "s1")
    if config is None:
        assert out is messages and json.dumps(messages) == before
        assert archive_files(pruned_dir) == []
    else:
        assert out is not messages and len(out) == len(messages)
        assert len(archive_files(pruned_dir)) >= 12


# ----------------------------------------------------------------------------- the idle compaction is held

IDLE_OFF = {"compression": {"threshold_tokens": 400_000}}                                        # the default: held
IDLE_ON = {"compression": {"threshold_tokens": 400_000}, "context": {"vcc": {"idle_compaction": True}}}
IDLE_HISTORY = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(8)]


@pytest.fixture()
def idle_gate(monkeypatch):
    """Hermes's cache-edge package (v0.23.3 and later), with the engine's verdict on its gate taken fresh."""
    import engine

    pcl = pytest.importorskip("agent.prompt_cache_lifecycle")
    monkeypatch.setitem(engine._IDLE_GATE, "state", None)
    monkeypatch.setitem(engine._IDLE_GATE, "warned", False)
    # A chat a person types into, whatever kind of session these tests themselves were started from.
    for key in ("HERMES_SESSION_SOURCE", "HERMES_SESSION_SOURCE_EXPLICIT", "HERMES_SINGLE_QUERY_SESSION"):
        monkeypatch.delenv(key, raising=False)
    return pcl


def idle_chat(pcl, tokens, config=IDLE_OFF, done=0):
    """An idle chat on a model with a known cache lifetime, its keep-alive budget used up: the state in
    which Hermes's owners (gateway housekeeping, the TUI) ask ``PromptCacheWarmer.claim_edge`` what to do.
    Built as Hermes's own tests build it, with a real engine as the compressor."""
    import time
    from types import SimpleNamespace

    from agent.prompt_cache_clock import cache_window, context_witness, record_attempt_sent, record_cache_response
    from agent.prompt_caching import TTL_SECONDS
    from agent.usage_pricing import normalize_usage

    eng = make_engine(config=config, config_context_length=1_000_000)
    eng.update_model(model="hosted/model", context_length=1_000_000)
    assert eng.threshold_tokens == 400_000
    eng.last_prompt_tokens, eng.last_completion_tokens = tokens, done
    chat = SimpleNamespace(
        provider="anthropic", base_url="https://api.anthropic.com", model="claude-sonnet-4-6",
        api_mode="anthropic_messages", session_id="s1", platform="discord", _cache_ttl="1h",
        _use_prompt_caching=True, _session_db=None, compression_enabled=True, _last_activity_ts=time.time(),
        _delegate_depth=0, context_compressor=eng)
    record_attempt_sent(chat, {"messages": [
        {"role": "system", "content": [{"type": "text", "text": "sys",
                                        "cache_control": {"type": "ephemeral", "ttl": "1h"}}]},
        {"role": "user", "content": "hi"}]})
    raw = {"input_tokens": 5, "output_tokens": 1, "cache_creation_input_tokens": tokens,
           "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": tokens}}
    record_cache_response(chat, normalize_usage(raw, provider="anthropic", api_mode="anthropic_messages"),
                          model=chat.model, provider="anthropic", base_url=chat.base_url, api_mode=chat.api_mode)
    warmer = pcl.get_prompt_cache_warmer(chat)
    warmer._spent = pcl.edge._Spent(time.time() - 60, TTL_SECONDS.get(cache_window(chat).tier or "", 0),
                                    context_witness(chat))
    return chat, warmer, eng


@pytest.mark.parametrize("tokens, done, config, compact, claim", [
    (199_999, 0, IDLE_OFF, "small_context", None),   # Hermes's own floor, half of the threshold: untouched
    (200_000, 0, IDLE_OFF, "cooldown", None),        # from here on Hermes would compact: held
    (250_000, 0, IDLE_OFF, "cooldown", None),
    (399_999, 0, IDLE_OFF, "cooldown", None),
    (400_000, 0, IDLE_OFF, "due", "compact"),        # at the threshold the next message compacts anyway: passes
    (410_000, 0, IDLE_OFF, "due", "compact"),
    # The last reply is part of the next prompt: Hermes's next-turn trigger counts the prompt and the
    # reply, so 396,000 + 6,000 is at the threshold, and the next message would compact: passes.
    (396_000, 6_000, IDLE_OFF, "due", "compact"),
    (390_000, 6_000, IDLE_OFF, "cooldown", None),
    (250_000, 0, IDLE_ON, "due", "compact"),         # the opt-in: Hermes's behaviour
    (199_999, 0, IDLE_ON, "small_context", None),
])
def test_hermes_idle_compaction_is_held_below_the_threshold(idle_gate, tokens, done, config, compact, claim, caplog):
    """Hermes's real claim, the call its gateway housekeeping and its TUI make. Without the hold the rows
    marked ``cooldown`` read ``due`` and the claim is ``compact`` (docs/BACKLOG.md item 13): Hermes would
    compact an idle chat that its own trigger, ``should_compress``, says is not due."""
    import logging

    caplog.set_level(logging.INFO, logger="engine")
    chat, warmer, eng = idle_chat(idle_gate, tokens, config, done)
    assert eng.should_compress(tokens + done) is (tokens + done >= 400_000)
    assert warmer.edge_decision().compact == compact
    assert warmer.edge_decision(releasing=True).compact == compact  # the claim when the idle chat is released
    assert warmer.claim_edge() == claim
    if compact == "cooldown":
        # Nothing was latched: the budget is still spent, and a later pass gets the same answer, not a retry.
        assert warmer._spent is not None and warmer._compacted is False
        assert warmer.claim_edge(releasing=True) is None and warmer.edge_decision().compact == "cooldown"
        assert eng.get_status()["vcc_idle_holds"] >= 4
    else:
        assert eng.get_status()["vcc_idle_holds"] == 0
    # The first hold of a chat is logged at INFO, once.
    held = [r for r in caplog.records if "idle compaction is held" in r.getMessage()]
    assert [r.levelno for r in held] == ([logging.INFO] if compact == "cooldown" else [])


def test_hermes_gateway_housekeeping_starts_no_idle_compaction_below_the_threshold(idle_gate):
    """One step further out: the gateway's own housekeeping pass (``gateway/run_watchers.py``), which asks
    the claim and starts the compaction. With the hold it starts nothing for a chat at 250,000 of 400,000
    tokens and leaves the chat's agent in the cache; with the opt-in, and at the threshold, it starts one
    compaction with Hermes's ``cache_expiry`` trigger."""
    import asyncio
    import threading
    from datetime import datetime

    gateway_run = pytest.importorskip("gateway.run")
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionEntry, SessionSource

    if not hasattr(gateway_run.GatewayRunner, "_compact_idle_sessions_before_cache_expiry"):
        pytest.skip("this Hermes's gateway has no cache-expiry pass")

    class Store:  # the SessionStore surface the pass reads
        def __init__(self, entry):
            self.entry = entry

        def lookup_by_session_key(self, key):
            return self.entry

        def load_transcript(self, session_id):
            return list(IDLE_HISTORY)

        def _named_profile_for_key(self, key):
            return None

        def _persistence_for_key(self, key):
            return None

        def _lazy(self, name, factory):
            return self.__dict__.setdefault(name, factory())

    def housekeeping(tokens, config):
        chat, warmer, eng = idle_chat(idle_gate, tokens, config)
        source = SessionSource(platform=Platform.DISCORD, chat_id="c1", user_id="u1", chat_type="dm")
        now = datetime.now()
        entry = SessionEntry(session_key="k1", session_id="s1", created_at=now, updated_at=now, origin=source,
                             platform=source.platform, chat_type=source.chat_type)
        runner = object.__new__(gateway_run.GatewayRunner)  # as Hermes's own gateway tests build it
        runner.config = GatewayConfig()
        runner.session_store = Store(entry)
        runner.session_authority = None
        runner._agent_cache = {"k1": (chat, "sig")}
        runner._agent_cache_lock = threading.Lock()
        started, later = [], set()

        async def compress(source, entry, history, request, *, trigger=None, **_later):
            started.append(trigger)  # Hermes v1.0.0 and later also pass session_agent= (gateway/run_watchers.py:225-226)
            later.update(_later)

        runner._run_manual_compression = compress

        async def three_passes():
            for _ in range(3):
                await runner._compact_idle_sessions_before_cache_expiry()
                await asyncio.gather(*list(getattr(runner, "_background_tasks", ()) or ()), return_exceptions=True)

        asyncio.run(three_passes())
        # Checked here, not in the stand-in: an error raised in there could end in Hermes's own handler.
        assert later <= {"session_agent"}, f"Hermes passes more to /compress now: {sorted(later)}"
        return started, "k1" in runner._agent_cache, eng

    started, cached, eng = housekeeping(250_000, IDLE_OFF)
    assert started == [] and cached and eng.get_status()["vcc_idle_holds"] == 3  # asked on every pass, held each time
    assert housekeeping(250_000, IDLE_ON)[0] == ["cache_expiry"]   # the control: this is the path that compacts
    assert housekeeping(400_000, IDLE_OFF)[0] == ["cache_expiry"]


@pytest.fixture()
def tui_server(monkeypatch):
    """Hermes's TUI and Desktop backend (``tui_gateway.server``), stubbed as Hermes's own
    tests/tui_gateway/test_cache_expiry_compactor.py:10-20 stubs it: no client to emit to, no usage
    report, no compute host, every transcript owned here, no queued prompt.

    Importing the module (once per process) points ``sys.stdout`` at stderr, since its stdout is the
    JSON-RPC pipe, and installs its crash-log excepthooks; all three are put back right after the
    import. The import also starts its idle reaper, a daemon thread whose first scan is 300 s away and
    which reads only the module's own ``_sessions`` (empty: the tests swap in their own with monkeypatch).
    Under pytest the import starts no update check (hermes_cli/banner.py, ``_skip_background_prefetch``).
    The bounded pool the ticker runs its jobs on (up to three daemon workers waiting on a queue) also
    stays for the rest of the process, as in Hermes's own suite."""
    import sys
    import threading

    if "tui_gateway.server" in sys.modules:
        server = sys.modules["tui_gateway.server"]
    else:
        saved = sys.stdout, sys.excepthook, threading.excepthook
        try:
            server = pytest.importorskip("tui_gateway.server")
        finally:
            sys.stdout, sys.excepthook, threading.excepthook = saved
    for name in ("_cache_expiry_tick", "_compact_then_close", "_cache_expiry_in_flight"):
        if not hasattr(server, name):
            pytest.skip(f"this Hermes's TUI backend has no cache-edge owner ({name})")
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_get_usage", lambda agent: {})
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda session: False)
    monkeypatch.setattr(server, "_require_transcript_owner", lambda session: None)
    monkeypatch.setattr(server, "_drain_queued_prompt", lambda *a, **k: False)
    # The pool's bookkeeping, fresh for each test, so one test's session ids never meet another's.
    monkeypatch.setattr(server, "_cache_expiry_in_flight", set())
    monkeypatch.setattr(server, "_cache_expiry_releasing", set())
    monkeypatch.setattr(server, "_cache_expiry_after", {})
    return server


def tui_session(pcl, tokens, config):
    """``idle_chat`` as the TUI backend holds it: the session dict of Hermes's own test
    (tests/tui_gateway/test_cache_expiry_compactor.py:47-51), and on the agent the one method the job
    calls, ``_compress_context``, which records its keywords and keeps the first and last message."""
    import threading

    chat, warmer, eng = idle_chat(pcl, tokens, config)
    chat.calls = []

    def compress_context(messages, system_message, **kwargs):
        chat.calls.append(kwargs)
        return [messages[0], messages[-1]], "prompt"

    chat._compress_context = compress_context
    session = {"agent": chat, "history_lock": threading.Lock(), "history": list(IDLE_HISTORY),
               "history_version": 3, "running": False, "session_key": "s1", "cwd": "."}
    return session, chat, eng


def no_failed_tui_jobs(caplog):
    """A job's exception is caught and logged by the pool (tui_gateway/session_reaper.py:724-730), so a
    compaction that broke half way would otherwise look like one that never started."""
    return [r.getMessage() for r in caplog.records if "cache-expiry compaction failed" in r.getMessage()] == []


@pytest.mark.parametrize("tokens, config, compacted", [
    (250_000, IDLE_OFF, False),  # the default: held
    (250_000, IDLE_ON, True),    # the opt-in: Hermes's behaviour
    (400_000, IDLE_OFF, True),   # at the threshold the next message compacts anyway: passes
])
def test_hermes_tui_and_desktop_ticker_compacts_an_idle_chat_only_when_vcc_lets_it(
        idle_gate, tui_server, monkeypatch, caplog, tokens, config, compacted):
    """The TUI and Desktop owner of the idle compaction: a daemon ticker claims each idle chat's cache
    edge (``_cache_expiry_candidates``, tui_gateway/session_reaper.py:653-672) and runs the claimed action
    on a bounded pool (``_cache_expiry_tick``, :739-747; ``_compact_before_cache_expiry``, :693-721), which
    ends in Hermes's manual-compress core with the ``cache_expiry`` trigger. With the hold a chat at
    250,000 of 400,000 tokens is not summarised and its history is not touched. Hermes may claim
    ``offload`` there instead (the cache is over); a default engine prunes nothing, so the history stays
    equal either way. The two other rows are the controls: the same ticker compacts once."""
    session, chat, eng = tui_session(idle_gate, tokens, config)
    before = copy.deepcopy(session["history"])
    monkeypatch.setattr(tui_server, "_sessions", {"s": session})
    for job in tui_server._cache_expiry_tick():
        job.result(timeout=30)
    assert no_failed_tui_jobs(caplog)
    if compacted:
        assert [c.get("trigger") for c in chat.calls] == ["cache_expiry"]
        assert session["history"] == [before[0], before[-1]] and session["history_version"] == 4
    else:
        assert chat.calls == [] and session["history"] == before
        assert eng.get_status()["vcc_idle_holds"] >= 1
    assert session["running"] is False  # the job's busy claim is released either way


@pytest.mark.parametrize("config, compacted", [(IDLE_OFF, False), (IDLE_ON, True)])
def test_hermes_tui_and_desktop_release_of_an_idle_chat_compacts_only_when_vcc_lets_it(
        idle_gate, tui_server, monkeypatch, caplog, config, compacted):
    """The reapers' release (``_compact_then_close``, tui_gateway/session_reaper.py:756-808): a chat
    closed for idleness whose cache edge is due at release is compacted first, then closed. Held at
    250,000 of 400,000 tokens: no compaction (no job, or an offload that changes nothing) and the history
    is untouched. With the opt-in: one compaction with the ``cache_expiry`` trigger, then the close."""
    closed = []
    monkeypatch.setattr(tui_server, "_close_session_by_id", lambda sid, **kw: closed.append(sid) or True)
    monkeypatch.setattr(tui_server, "_session_is_reapable", lambda sid, session: True)
    session, chat, eng = tui_session(idle_gate, 250_000, config)
    before = copy.deepcopy(session["history"])
    monkeypatch.setattr(tui_server, "_sessions", {"s": session})
    job = tui_server._compact_then_close("s", session, end_reason="idle_timeout")
    if job is not None:
        job.result(timeout=30)
    assert no_failed_tui_jobs(caplog)
    if compacted:
        assert job is not None and closed == ["s"]
        assert [c.get("trigger") for c in chat.calls] == ["cache_expiry"] and len(session["history"]) == 2
    else:
        assert chat.calls == [] and session["history"] == before
        assert eng.get_status()["vcc_idle_holds"] >= 1


def test_vcc_command_through_the_tui_and_desktop_backend(sandbox_home, switch, tui_server, monkeypatch, tmp_path):
    """The TUI and dashboard path of a plugin command (``_run_plugin_command``,
    tui_gateway/methods_tools_plugin_commands.py:18-41): the same handler, called with that backend's
    session context, for a chat and with no chat at all."""
    import sys

    from hermes_cli.plugins import get_plugin_command_handler

    import toggle

    if not hasattr(tui_server, "_run_plugin_command"):
        pytest.skip("this Hermes's TUI backend has no _run_plugin_command")
    test_loads_through_hermes_user_plugin_dir(sandbox_home)
    handler = get_plugin_command_handler("vcc")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))  # the plugin's copy writes where the switch fixture reads
    assert sys.modules[handler.__module__].state_path() == toggle.state_path()
    from types import SimpleNamespace

    session = {"agent": SimpleNamespace(session_id="s1"), "session_key": "s1", "cwd": "."}
    assert ": ON (set with /vcc)" in tui_server._run_plugin_command(handler, "on", session, "s")
    assert toggle.hosted_override() is True
    assert ": ON (from config)" in tui_server._run_plugin_command(handler, "default", None)
    assert toggle.hosted_override() is None
    assert "vcc is NOT in use" in tui_server._run_plugin_command(handler, "status", None)  # an empty profile
    (tmp_path / "config.yaml").write_text("context:\n  engine: vcc\n")
    assert "Local models always use vcc." in tui_server._run_plugin_command(handler, "status", None)


def test_the_idle_compaction_measurement_on_hermes_own_gateway_path():
    """``bench/idle_compaction.py`` end to end, in a child process with its own throwaway home: a real
    ``AIAgent`` whose engine Hermes loads from a copy of this checkout as a plugin, a real session store,
    three keep-alives and the gateway's own housekeeping, release and ``/compress`` functions. The script
    exits 1 when a held chat changed in any way, and when Hermes alone no longer compacts (then it
    measures nothing). This is the number in the changelog."""
    import subprocess
    import sys

    from conftest import HERMES_DIR

    script = ROOT / "bench" / "idle_compaction.py"
    code = ("import runpy, sys\n"
            f"sys.path.insert(0, {str(ROOT / 'tests')!r})\n"
            "import conftest\n"  # a throwaway home of the child's own, and Hermes without its bootstrap
            # a 1-hour cache: Hermes v0.23.3 compacts an idle chat on that lifetime only, later ones on 5m too
            f"sys.argv = [{str(script)!r}, '--hermes-dir', {str(HERMES_DIR)!r}, '--cache-ttl', '1h']\n"
            f"runpy.run_path({str(script)!r}, run_name='__main__')\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               HERMES_SITE_PACKAGES=os.pathsep.join(p for p in sys.path if p.endswith("site-packages")))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
    assert done.stdout.strip(), done.stderr[-2000:]
    report = json.loads(done.stdout)
    if "skipped" in report:
        pytest.skip(report["skipped"])
    assert done.returncode == 0 and report["failed_checks"] == [], report["failed_checks"]
    assert report["answer"] == {"hermes_alone": True, "default": False}
    assert report["rows_rewritten_unasked_of"]["default"] == 0 < report["rows_rewritten_unasked_of"]["hermes_alone"]
    assert report["connections_tried_in_all"] == 0
    cases = report["cases"]
    held = cases["held"]
    assert held["keep_alive_requests"] == {"sent": 3, "output_caps": [1], "streamed": False, "distinct_requests": 1}
    assert held["changed"] == [] and held["before"] == held["after"] and held["before"]["rows"] == 134
    assert held["compactions_started"] == 0 and held["warnings_and_errors"] == []
    assert [p["hermes_decided"]["compact"] for p in held["housekeeping_passes"]] == ["cooldown"] * 3
    assert cases["held_at_release"]["changed"] == ["agent_cached"]  # the sweep's own release, once
    assert cases["held_at_release"]["agent_released_times"] == 1
    assert cases["compress_after_hold"]["then_compress"]["compactions_started"] == 1
    for name in ("at_threshold", "hermes_alone", "hermes_alone_at_release"):
        assert cases[name]["compactions_started"] == 1 and cases[name]["after"]["stored_prompt_tokens"] == 0
        assert cases[name]["after"]["agent_cached"] is False


def test_the_idle_hold_answers_hermes_idle_gate_and_nobody_else(idle_gate):
    """The hold changes one answer for one caller. Everyone else who reads the cooldown (the turn loop's
    preflight, /compress, the failure breaker) gets Hermes's own value, and a real cooldown still reaches
    the idle gate."""
    import time

    import engine

    chat, warmer, eng = idle_chat(idle_gate, 250_000)
    edge = idle_gate.edge
    assert edge._compressor_blocked(chat) == "cooldown"
    assert eng.get_active_compression_failure_cooldown() is None
    assert eng.get_active_compression_failure_cooldown(refresh=True) is None

    def _compressor_blocked(compressor):  # the right name in the wrong module
        return compressor.get_active_compression_failure_cooldown()

    assert _compressor_blocked(eng) is None
    assert eng.get_status()["vcc_idle_holds"] == 1

    # A real cooldown: everyone sees Hermes's state, at any size and with the opt-in.
    for tokens, config in ((250_000, IDLE_OFF), (410_000, IDLE_OFF), (250_000, IDLE_ON)):
        chat, warmer, eng = idle_chat(idle_gate, tokens, config)
        eng.should_compress(1)  # the first question ends a pause of the summary model from before
        eng._summary_failure_cooldown_until = time.monotonic() + 60
        state = eng.get_active_compression_failure_cooldown()
        assert state["remaining_seconds"] > 0 and state != engine._IDLE_HOLD
        assert edge._compressor_blocked(chat) == "cooldown" and warmer.claim_edge() is None


def test_the_idle_hold_stays_off_when_the_probe_finds_hermes_gate_changed(idle_gate, monkeypatch):
    """Found in review: a gate under the same name and module that reads a field of the cooldown state,
    which the hold does not have. The probe found it changed and the status said nothing was held, yet
    the hold still answered it, and every idle pass raised. It now gets Hermes's real answer."""
    import engine

    chat, warmer, eng = idle_chat(idle_gate, 250_000)
    gate = {"__name__": engine._IDLE_GATE_MODULE}
    exec("def _compressor_blocked(agent):\n"
         "    state = agent.context_compressor.get_active_compression_failure_cooldown()\n"
         "    return f\"cooldown for {state['remaining_seconds']:.0f}s\" if state else None\n", gate)
    monkeypatch.setattr(idle_gate.edge, "_compressor_blocked", gate["_compressor_blocked"])
    assert idle_gate.edge._compressor_blocked(chat) is None  # Hermes's own answer, no KeyError
    status = eng.get_status()
    assert engine._idle_gate() == "changed" and status["vcc_idle_holds"] == 0
    assert status["vcc_idle_compaction"] == "NOT held (Hermes changed its idle gate)"


@pytest.mark.parametrize("value", ["true", "True", "yes", "on", 1, 1.0, [True], {"enabled": True}, None, False])
def test_idle_compaction_needs_a_real_yaml_true(idle_gate, value):
    import engine

    cfg = {"compression": {"threshold_tokens": 400_000}, "context": {"vcc": {"idle_compaction": value}}}
    assert engine._engine_options(cfg)["idle_compaction"] is False
    chat, warmer, eng = idle_chat(idle_gate, 250_000, cfg)
    assert warmer.claim_edge() is None and eng.get_status()["vcc_idle_compaction"] == "held"


def test_idle_compaction_option_defaults_and_survives_a_clone(idle_gate):
    import engine

    assert engine._DEFAULTS["idle_compaction"] is False
    assert engine._engine_options({})["idle_compaction"] is False
    assert engine._engine_options(IDLE_ON)["idle_compaction"] is True
    for cfg, expected in ((IDLE_OFF, "held"), (IDLE_ON, "on")):
        twin = engine.VccEngine(config=cfg).clone_for_agent()
        assert twin._vcc_options["idle_compaction"] is (expected == "on")
        assert twin.get_status()["vcc_idle_compaction"] == expected
        assert twin.get_status()["vcc_idle_holds"] == 0


def test_the_engine_says_so_when_hermes_changes_its_idle_gate(idle_gate, monkeypatch, caplog):
    """The hold knows Hermes's gate by module and function name. If either goes, or the function stops
    asking the compressor itself, the hold does nothing. That must not pass unnoticed: the engine status
    and one warning say so. The gate's verdict comes from running Hermes's function on a probe."""
    import logging

    import engine

    edge = idle_gate.edge
    assert engine._idle_gate() == "present"  # this Hermes: the hold works (the tests above show it does)
    assert engine.VccEngine(config={}).get_status()["vcc_idle_compaction"] == "held"

    def renamed(agent):  # the same body under a new name, called through the old one
        compressor = agent.context_compressor
        return "cooldown" if compressor.get_active_compression_failure_cooldown() else None

    def no_longer_asks(agent):
        return None

    def always_stops(agent):
        agent.context_compressor.get_active_compression_failure_cooldown()
        return "something_else"

    for changed in (renamed, no_longer_asks, always_stops, None):
        monkeypatch.setitem(engine._IDLE_GATE, "state", None)
        monkeypatch.setitem(engine._IDLE_GATE, "warned", False)
        if changed is None:
            monkeypatch.delattr(edge, "_compressor_blocked")
        else:
            monkeypatch.setattr(edge, "_compressor_blocked", changed)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="engine"):
            eng = engine.VccEngine(config={})
            assert engine._idle_gate() == "changed"
            assert eng.get_active_compression_failure_cooldown() is None  # an ordinary reader: Hermes's answer
            assert eng.get_status()["vcc_idle_compaction"] == "NOT held (Hermes changed its idle gate)"
            eng.get_active_compression_failure_cooldown()
        warnings = [r.getMessage() for r in caplog.records if "idle-compaction gate" in r.getMessage()]
        assert len(warnings) == 1 and "NOT held" in warnings[0]  # once, not on every call
        if changed is not None:
            assert engine.VccEngine(config=IDLE_ON).get_status()["vcc_idle_compaction"] == "on"  # nothing to hold

        # A gateway that never asks for the status: the cooldown read by any other caller warns alone.
        monkeypatch.setitem(engine._IDLE_GATE, "state", None)
        monkeypatch.setitem(engine._IDLE_GATE, "warned", False)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="engine"):
            eng = engine.VccEngine(config={})
            assert eng.get_active_compression_failure_cooldown() is None
            eng.get_active_compression_failure_cooldown()
        warnings = [r for r in caplog.records if "idle-compaction gate" in r.getMessage()]
        assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING


def test_the_idle_hold_is_inert_on_a_hermes_without_the_idle_compaction(monkeypatch):
    """Hermes before v0.23.3 has no cache-edge module. The override must then be a plain pass-through,
    and the status must not claim a hold. Simulated here by a module name that does not exist; the same
    code runs for real when the tests are pointed at an older Hermes."""
    import engine

    monkeypatch.setitem(engine._IDLE_GATE, "state", None)
    monkeypatch.setattr(engine, "_IDLE_GATE_MODULE", "agent.prompt_cache_lifecycle_of_no_release.edge")
    eng = make_engine(config=IDLE_OFF, config_context_length=1_000_000)
    eng.last_prompt_tokens = 250_000
    assert engine._idle_gate() == "not loaded" and engine._idle_gate(load=True) == "absent"
    assert eng.get_active_compression_failure_cooldown() is None
    assert eng.get_active_compression_failure_cooldown(refresh=True) is None
    status = eng.get_status()
    assert status["vcc_idle_compaction"] == "none in this Hermes" and status["vcc_idle_holds"] == 0


def test_this_hermes_idle_gate_matches_what_the_engine_reports():
    """On any Hermes the tests run against: with the cache-edge module the gate must be the one the hold
    knows, without it there is nothing to hold. A third answer means the hold stopped working."""
    import engine

    state = engine._idle_gate(load=True)
    try:
        importlib.import_module("agent.prompt_cache_lifecycle.edge")
    except ImportError:
        assert state == "absent"
    else:
        assert state == "present"


@needs_cold_prune
def test_a_failed_command_that_hermes_stubbed_still_reads_as_failed(pruned_dir, no_llm):
    """The stub is made by Hermes's own code here, so this fails the day its wording changes again."""
    import projector

    eng = prune_engine(COLD_ON)
    eng._session_id = "s1"
    msgs = bulky_history(big=8, small=11, failing=True)  # few enough commands for all to be listed
    out, count = eng.prune_tool_results_only(msgs, current_tokens=80_000, cold_cache=True)
    assert count >= 9
    stub = out[3]["content"]
    assert stub.startswith("[terminal] ran `make all` -> exit 2, ") and len(stub) < 2000
    assert not projector._has_error_text(stub)  # nothing but the stub's exit code says it failed
    for text in (projector.project(out[1:], budget_chars=20_000, session_id="s1"), eng._generate_summary(out[1:])):
        assert "- `make all` \u2014 failed (exit 2)" in text
        assert "terminal ERROR exit 2: " in text
        assert "## Blocked" in text and "terminal `make all` \u2014 ERROR exit 2: " in text
        assert "- `make stage3` \u2014 succeeded (exit 0)" in text
    assert no_llm == []


def test_a_stubbed_failure_whose_last_line_is_stub_wording_keeps_its_own_exit_code():
    """Hermes's own stub code again, for a failed command whose last output line is itself a stub line
    (a log of stubs was printed, say). The stub then holds two exit codes, and the command's is the first."""
    import projector

    prune = pytest.importorskip("agent.context_compressor_prune")
    if not hasattr(prune, "terminal_stub"):
        pytest.skip("this Hermes builds its terminal stub elsewhere, without the last output line")
    quoted = "[terminal] ran `ls` -> exit 0, 3 lines output"
    content = json.dumps({"output": "building\n" + quoted + "\n", "exit_code": 2, "error": None})
    stub = prune.terminal_stub({"command": "make all"}, content, 0)
    assert stub == "[terminal] ran `make all` -> exit 2, 2 lines output | last: " + quoted
    pointer = " \u2014 full result: ~/.hermes/cache/pruned/s1_20260101T000000Z_terminal_ab12cd34.json"
    for text in (stub, stub + pointer):
        assert not projector._has_error_text(text)  # nothing but the first exit code says it failed
        turns = [user("Build it."), assistant("", [call("t1", "terminal", command="make all")]),
                 result("t1", text, "terminal")]
        out = projector.project(turns, budget_chars=8000, session_id="s1")
        assert "- `make all` \u2014 failed (exit 2)" in out and "terminal ERROR exit 2: " in out
        assert "## Blocked" in out and "succeeded (exit 0)" not in out


def _archive_module():
    """Hermes's module with the archive pointer: tools/results.py from v0.23.6, tools/tool_result_storage.py
    in v0.23.3 to v0.23.5. Skips on a Hermes that archives no pruned results."""
    for name in ("tools.results", "tools.tool_result_storage"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(module, "has_archive_pointer") and hasattr(module, "_with_pointer"):
            return module
    pytest.skip("this Hermes archives no pruned results")


def test_a_pointer_stub_is_read_as_one_exactly_when_hermes_reads_its_pointer():
    """Hermes's own check (tools/results.has_archive_pointer) against the projector's reading of the same
    result, so this fails the day Hermes changes the pointer pattern. A stub that is not read as one is a
    command with no exit code. Hermes writes the path with "/" on every system; one with a space in it
    (a HERMES_HOME with a space) is a pointer to Hermes after v1.1.1 only."""
    import projector

    results = _archive_module()
    stub = "[terminal] ran `make all` -> exit 0, 3 lines output \u2014 full result: "
    paths = ["~/.hermes/cache/pruned/s1_20260101T000000Z_terminal_ab12cd34.json", "/root/.hermes/cache/pruned/s1_x.txt",
             "cache/pruned/a.b-c_d", "~/my hermes/cache/pruned/s1_x.json", "~/.hermes/cache/pruned/",
             "C:\\Users\\u\\.hermes\\cache\\pruned\\s1_x.json"]
    seen = set()
    for path in paths:
        text = stub + path
        turns = [user("Build it."), assistant("", [call("t1", "terminal", command="make all")]),
                 result("t1", text, "terminal")]
        read = "- `make all` \u2014 succeeded (exit 0)" in projector.project(turns, budget_chars=8000)
        assert read == (results.has_archive_pointer(text) or path.startswith("~/my hermes/cache")), path
        seen.add(read)
    assert seen == {True, False}


def test_a_stub_that_hermes_gave_its_skill_safety_rule_keeps_its_exit_code():
    """Hermes's own prune code: a failed command that quotes a "[SKILL_PRUNED:" marker, stubbed, given its
    archive pointer and then the Skill Safety Rule (agent/context_compressor_prune.prune_tool_results_only
    runs them in this order). Up to review the stub was not read: the command had no exit code and Blocked
    missed it. This fails the day Hermes writes the rule in another form."""
    import projector

    prune = pytest.importorskip("agent.context_compressor_prune")
    tail = pytest.importorskip("agent.context_compressor_tail")
    if not (hasattr(prune, "terminal_stub") and hasattr(tail, "with_pruned_row_skill_safety_rule")):
        pytest.skip("this Hermes builds its terminal stub elsewhere, without the archive pointer")
    results = _archive_module()
    command = "grep -rn '[SKILL_PRUNED:' ~/.hermes/sessions | wc -l && false"
    content = json.dumps({"output": "x\n" * 3000 + "[SKILL_PRUNED: deploy] see skill_view\n", "exit_code": 1, "error": None})
    stub = results._with_pointer(prune.terminal_stub({"command": command}, content, 0),
                                 "~/.hermes/cache/pruned/s1_20260101T000000Z_terminal_ab12cd34.json")
    text = tail.with_pruned_row_skill_safety_rule([{"role": "tool", "content": content}],
                                                   [{"role": "tool", "content": stub}])[0]["content"]
    assert tail.SKILL_SAFETY_RULE in text and results.has_archive_pointer(text)  # still a pointer stub to Hermes
    turns = [user("Count them."), assistant("", [call("t1", "terminal", command=command)]),
             result("t1", text, "terminal")]
    out = projector.project(turns, budget_chars=8000, session_id="s1")
    assert f"- `{command}` \u2014 failed (exit 1)" in out and "## Blocked" in out
    assert tail.SKILL_SAFETY_RULE.splitlines()[1][:40] not in out


def test_a_search_that_matched_nothing_reads_as_no_failure_in_hermes_own_result():
    """Hermes's own terminal result (tools/terminal_tool_result.py), so this fails the day Hermes stops
    saying "not an error" for these exit codes, or renames the field. Up to review a grep that matched
    nothing was logged as failed and stayed in Blocked, where nothing retried it."""
    import projector

    results = pytest.importorskip("tools.terminal_tool_result")
    if not hasattr(results, "finalize_foreground_result"):
        pytest.skip("this Hermes builds its terminal result elsewhere")
    given = dict(env=None, env_type="local", effective_task_id="t", task_id=None, session_id=None,
                 session_key="vcc-test", workdir=None, command_cwd=None, approval_note=None)
    cases = [("grep -rn old_helper src/", 1, "", False), ("rg -n old_helper", 1, "", False),
             ("diff a.cfg b.cfg", 1, "1c1\n< x\n---\n> y", False), ("test -f build/out.bin", 1, "", False),
             ("curl -sf http://127.0.0.1:9", 7, "", True), ("make test", 2, "boom", True)]
    turns = [user("Look around.")]
    for i, (command, code, output, _) in enumerate(cases):
        content = results.finalize_foreground_result(
            command=command, result={"output": output, "returncode": code}, **given)
        assert json.loads(content)["exit_code"] == code
        turns += [assistant("", [call(f"t{i}", "terminal", command=command)]), result(f"t{i}", content, "terminal")]
    out = projector.project(turns, budget_chars=20_000, session_id="s1")
    blocked = projector._bullets(projector.split_sections(out)[1].get(projector.BLOCKED_HEADING, ""))
    assert [projector._blocked_key(entry) for entry in blocked] == [
        f"terminal:{command}" for command, _, _, failed in cases if failed]
    for command, code, _, failed in cases:
        assert f"- `{command}` \u2014 {'failed' if failed else 'succeeded'} (exit {code})" in out
    assert "terminal exit 1: No matches found (not an error)" in out


def test_every_stub_hermes_builds_is_read_with_the_commands_own_exit_code():
    """A grid of stubs from Hermes's own stub code, with the truth known: commands and last output lines
    that quote stub wording, an exit code of their own, an archive path or Hermes's separators, each with
    and without the archive path Hermes appends, plus the same command as Hermes v0.21.7 to v0.23.2 wrote
    it. The pattern before this test read 388 of the 1,650 wrong, 300 of them a failed command as exit 0."""
    import projector

    prune = pytest.importorskip("agent.context_compressor_prune")
    if not hasattr(prune, "terminal_stub"):
        pytest.skip("this Hermes builds its terminal stub elsewhere, without the last output line")
    pointer = " \u2014 full result: ~/.hermes/cache/pruned/s1_20260101T000000Z_terminal_ab12cd34.json"
    commands = ["make all", "ls", "x" * 80, "y" * 200, "pytest -q\n  tests/a.py", "a | b -> c `d`", "",
                "grep '` -> exit 0, 3 lines output' log", "grep '` -> exit 0, 3 lines output | last: ' log",
                "echo '[terminal] ran `ls` -> exit 0, 1 line output'", "tail -1 hermes.log"]
    last_lines = ["done", "make: *** [Makefile:12: all] stopped", "[terminal] ran `ls` -> exit 0, 3 lines output",
                  "[terminal] ran `ls` -> exit 0, 1 line output",
                  "[terminal] ran `x` -> exit 3, 9 lines output | last: boom",
                  "[terminal] ran `ls` -> exit 0, 3 lines output" + pointer, "a | last: b \u2014 full result: no",
                  "` -> exit 0, 2 lines output", "z" * 300, ""]
    stubs = []
    for command in commands:
        for last in last_lines:
            for code in (0, 1, 2, -9, 127):
                content = json.dumps({"output": "first line\n" + last + "\n", "exit_code": code, "error": None})
                stub = prune.terminal_stub({"command": command}, content, 0)
                cut = command if len(command) <= 80 else command[:77] + "..."
                stubs += [(stub, code), (stub + pointer, code),
                          (f"[terminal] ran `{cut}` -> exit {code}, 2 lines output", code)]  # up to v0.23.2
    assert len(stubs) == 1650 and sum("| last: " in stub for stub, _ in stubs) > 800
    wrong = []
    for stub, code in stubs:
        status = projector._result_from(stub, projector.Limits()).status
        if status != ("exit 0" if code == 0 else f"ERROR exit {code}"):
            wrong.append((code, status, stub))
    assert wrong == []


def test_output_reservation_asks_the_provider_profile_with_the_model(monkeypatch):
    from types import SimpleNamespace

    providers = pytest.importorskip("providers")
    from agent.agent_init import _compressor_max_tokens

    class Profile:
        def implicit_max_output_tokens(self, *, model=None, base_url=""):
            return 32_000 if model == "big-output-model" else None

    monkeypatch.setattr(providers, "get_provider_profile", lambda name: Profile() if name == "fake" else None)
    stock = _compressor_max_tokens(SimpleNamespace(max_tokens=None, provider="fake", base_url="",
                                                   model="big-output-model"))
    if stock != 32_000:
        pytest.skip("a provider profile cannot be stood in for on this Hermes")
    eng = make_engine(config_context_length=1_048_576)
    eng.update_model("big-output-model", 1_048_576, provider="fake")
    assert eng.max_tokens == 32_000
    other = make_engine(config_context_length=1_048_576)
    other.update_model("small-output-model", 1_048_576, provider="fake")
    assert other.max_tokens is None


def _success_helper_owner(cc):
    return next((k for k in cc.ContextCompressor.__mro__ if "_record_summary_success" in vars(k)), None)


@pytest.mark.parametrize("with_helper", [True, False])
def test_a_healthy_projection_clears_the_failure_state(monkeypatch, cc, no_llm, with_helper):
    import time

    owner = _success_helper_owner(cc)
    recorded = []
    if with_helper:
        if owner is None:
            pytest.skip("this Hermes keeps the bookkeeping inline")
        real = vars(owner)["_record_summary_success"]
        monkeypatch.setattr(owner, "_record_summary_success",
                            lambda self, summary: (recorded.append(summary), real(self, summary))[1])
    elif owner is not None:  # a Hermes older than v0.22.6
        monkeypatch.delattr(owner, "_record_summary_success")
    eng = make_engine()
    eng._last_summary_error = "the summariser timed out"
    eng._summary_model_fallen_back = True
    # what two timed-out summaries leave behind: a cooldown that is still running, and their count
    eng._summary_failure_cooldown_until = time.monotonic() + 600
    eng._consecutive_timeout_failures = 2
    out = eng._generate_summary(session(fix_the_build(), long_session(30, output_chars=800)))
    assert out and eng._previous_summary and out.endswith(eng._previous_summary)
    assert eng._last_summary_error is None and eng._summary_model_fallen_back is False
    assert eng._summary_failure_cooldown_until == 0.0 and eng._consecutive_timeout_failures == 0
    assert recorded == ([eng._previous_summary] if with_helper else [])
    assert no_llm == []


def load_bench():
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_bench_under_test", ROOT / "bench" / "bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return bench


def fixed_clock(stamp):
    """A stand-in for the ``time`` module that stamps every archive file name with ``stamp``."""
    import time
    import types

    clock = types.SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("__")})
    clock.strftime = lambda fmt, *a: stamp if fmt == "%Y%m%dT%H%M%SZ" else time.strftime(fmt, *a)
    return clock


def test_the_benchmark_hashes_a_compaction_the_same_whatever_the_home_and_the_clock(monkeypatch, tmp_path, no_llm):
    """Hermes v0.23.3 and later name their archive files after the home folder and the UTC second, so two
    runs of one compaction differ byte for byte. ``bench/bench.py`` has to hash them as equal, or its
    golden check fails on every run."""
    import copy

    bench = load_bench()
    messages = session(fix_the_build(), long_session(40, output_chars=1500), [user("what's next?")])
    outputs = []
    for home, stamp in (("home-a", "20260101T000000Z"), ("another-home-with-a-longer-name", "20270202T111111Z")):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / home))
        archive = hermes_archive()
        if archive is not None and hasattr(archive, "time"):
            monkeypatch.setattr(archive, "time", fixed_clock(stamp))
        eng = make_engine()
        eng._session_id = "bench-session"
        outputs.append(eng.compress(copy.deepcopy(messages), force=True))
    first, second = outputs
    if "cache/pruned/" in json.dumps(first):  # this Hermes archives what a compaction replaces
        assert "home-a/cache/pruned/bench-session_20260101T000000Z_" in json.dumps(first)
        assert bench._sha(first) != bench._sha(second)
    assert bench._sha(bench.stable_archive_refs(first)) == bench._sha(bench.stable_archive_refs(second))
    assert no_llm == []


def test_a_whole_benchmark_run_hashes_the_same_twice_and_writes_nothing_to_the_profile(monkeypatch, tmp_path, no_llm,
                                                                                         capsys):
    """``bench.run`` itself, twice, on a small ``state.db``: the two protections are checked where the
    benchmark uses them, not only as helpers. Without the throwaway home in ``_setup`` Hermes archives
    into the profile; without ``stable_archive_refs`` on the compress hash two runs do not agree."""
    import argparse
    import sqlite3
    import sys

    from conftest import HERMES_DIR

    bench = load_bench()
    rows = [*fix_the_build(), *long_session(40, output_chars=1500), user("what's next?")]
    db = sqlite3.connect(tmp_path / "state.db")
    db.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, "
               "tool_calls TEXT, tool_call_id TEXT, tool_name TEXT)")
    db.executemany(
        "INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, tool_name) VALUES (?,?,?,?,?,?)",
        [("bench-session", m["role"], m["content"], json.dumps(m["tool_calls"]) if m.get("tool_calls") else None,
          m.get("tool_call_id"), m.get("tool_name")) for m in rows])
    db.commit()
    db.close()

    profile = tmp_path / "profile"
    profile.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(profile))    # put back when the test ends
    monkeypatch.setattr(sys, "path", list(sys.path))   # _setup adds to it
    unprotected, stable = [], bench.stable_archive_refs

    def spy(out):  # the helper calls itself for nested values: only what the benchmark passes in is recorded
        if isinstance(out, list) and out and isinstance(out[0], dict) and "role" in out[0]:
            unprotected.append(bench._sha(out))
        return stable(out)

    monkeypatch.setattr(bench, "stable_archive_refs", spy)

    homes, hashes = [], []
    for n, stamp in enumerate(("20260101T000000Z", "20270202T111111Z")):
        archive = hermes_archive()
        if archive is not None and hasattr(archive, "time"):
            monkeypatch.setattr(archive, "time", fixed_clock(stamp))
        golden = tmp_path / f"golden-{n}.json"
        args = argparse.Namespace(
            repo=str(ROOT), hermes_dir=str(HERMES_DIR), state_db=str(tmp_path / "state.db"), min_messages=12,
            repeat=1, golden=str(golden), corpus=str(tmp_path / f"corpus-{n}.json"), no_synthetic=True,
            write_golden=True, check_golden=False)
        assert bench.run(args) == 0
        homes.append(os.environ["HERMES_HOME"])
        hashes.append(json.loads(golden.read_text(encoding="utf-8")))
    capsys.readouterr()

    assert all(os.path.basename(home).startswith("vcc-bench-home-") for home in homes) and homes[0] != homes[1]
    assert list(profile.rglob("*")) == [], "the benchmark wrote into the profile"
    first, second = hashes
    assert "bench-session|compress" in first and len(first) == 6
    assert first == second
    assert len(unprotected) == 2, "the compress output is no longer made stable before it is hashed"
    if hermes_archive() is not None:  # this Hermes archives what a compaction replaces, into the home it runs on
        assert all(os.listdir(os.path.join(home, "cache", "pruned")) for home in homes)
        assert unprotected[0] != unprotected[1]
    assert no_llm == []


# ----------------------------------------------------------------------------- the Webapp's manual /compress

def webapp_compress():
    """Hermes's ``session.mutate`` compress for a local session (Hermes v0.23.0 and later), or a skip."""
    module = pytest.importorskip("gateway.session_mutation_compress")
    if not all(hasattr(module, name) for name in ("_engine_compress", "_plugin_engine")):
        pytest.skip("this Hermes's gateway has no plugin-engine /compress for local sessions (it came with v0.23.0)")
    return module


def test_a_webapp_compress_of_a_cold_session_is_projected_by_vcc(no_llm):
    """The Webapp, Desktop and TUI send a manual ``/compress`` as ``session.mutate`` with ``operation:
    compress`` (gateway/session_messaging_compress.py:3-6). A local session goes to ``prepare_compress``
    (gateway/session_mutations.py:358-367); without a resident agent Hermes selects and binds the
    configured plugin engine (``_plugin_engine``, gateway/session_mutation_compress.py:213-240) and
    compresses once with it (``_engine_compress``, :153-169). This test runs ``_engine_compress`` only,
    with a vcc engine: it projects, one summary message, no model call. The cold branch itself (the
    selection, ``update_model``, ``bind_session_state``) is not run here; only a live ``/compress`` of a
    chat with no loaded agent (after a gateway restart) can prove it, and that has not been run yet
    (docs/BACKLOG.md item 27). ``## Detailed Session Log`` alone would not tell vcc
    from stock (Hermes's lean summary has that heading too); ``vcc_runs`` and ``no_llm`` do."""
    module = webapp_compress()
    from agent.conversation_compression_manual import CompressRequest

    eng = make_engine()
    eng.update_model(model="local/qwen", context_length=98_304, base_url="http://127.0.0.1:8080/v1")
    head = [*fix_the_build(), *long_session(30, output_chars=800)]
    out = module._engine_compress(eng, head, [], head, CompressRequest(), "")
    assert out is not None and len(out) < len(head)
    assert "## Detailed Session Log" in summary_of(eng, out)
    assert eng.get_status()["vcc_runs"] == 1 and no_llm == []


def test_which_engine_hermes_picks_for_a_webapp_compress_of_a_live_chat():
    """This reads Hermes's behaviour, not the plugin's, and accepts both answers. When the chat has a
    resident agent, ``_plugin_engine`` (gateway/session_mutation_compress.py:212) up to at least Hermes
    v1.0.7 treats every ``ContextCompressor`` subclass as the built-in compressor and returns None, so
    ``prepare_compress`` summarises with a fresh stock ``ContextCompressor`` instead of the chat's vcc
    engine (Hermes issue #147875; the limitation in README.md, Limitations, and docs/BACKLOG.md item 27).
    Once Hermes compares the exact class, it returns the chat's own engine, and ``_engine_compress`` is
    what runs with it, which the test above already drives with a vcc engine."""
    from types import SimpleNamespace

    module = webapp_compress()
    # The arguments of v0.23.3 and later; v0.23.0 to v0.23.2 take no ``owner``.
    expected = ("authority", "policy", "config", "model", "runtime", "resident", "target", "owner")
    params = tuple(inspect.signature(module._plugin_engine).parameters)
    if params != expected:
        missing = [name for name in expected if name not in params]
        pytest.skip(f"this Hermes's _plugin_engine takes ({', '.join(params)}): "
                    f"{'no ' + ', '.join(missing) if missing else 'other arguments'} (owner came with v0.23.3)")
    eng = make_engine()
    resident = SimpleNamespace(context_compressor=eng)
    picked = module._plugin_engine(None, None, {}, "m", {}, resident, "s", SimpleNamespace())
    assert picked is None or picked is eng


# ----------------------------------------------------------------------------- Hermes's automatic focus hint

HERMES_HINT_HEADER = "Recent user focus:\n- "  # as Hermes v0.21.7 to v0.23.6 write it
FLOODING_TURN = "please check the file and the test output again"  # plain words that are all over a coding log
TIGHT = {"context": {"vcc": {"max_budget_tokens": 2000}}}  # 8,000 chars for a 120-round session


@pytest.fixture(autouse=True)
def _fresh_auto_focus_state():
    import engine

    engine._AUTO_FOCUS["prefix"] = None
    yield
    engine._AUTO_FOCUS["prefix"] = None


def spy_on_hints(monkeypatch):
    """Record the focus Hermes hands the summary step, one entry per call."""
    import engine

    hints = []
    real = engine.VccEngine._generate_summary

    def _generate_summary(self, turns_to_summarize, focus_topic=None, memory_context="", bypass_cooldown=False):
        hints.append(focus_topic)
        return real(self, turns_to_summarize, focus_topic, memory_context, bypass_cooldown)

    monkeypatch.setattr(engine.VccEngine, "_generate_summary", _generate_summary)
    return hints


def whole_lines(body, pattern):
    """Log lines of a projection that match ``pattern``. Every line here starts with its own ``[#N]``."""
    return {line for line in body.splitlines() if re.match(pattern, line)}


USER_LINE = r"\[#\d+\] user: "


def test_the_hint_header_is_learned_from_hermes(cc):
    """If this fails, Hermes reworded its automatic hint. The engine learns the new header by itself
    when it still spans a line break; read ``_auto_focus_prefix`` and update the header here."""
    import engine

    assert engine._auto_focus_prefix() == HERMES_HINT_HEADER
    one = cc.ContextCompressor._derive_auto_focus_topic([user("status?")])
    assert one == HERMES_HINT_HEADER + "status?"


def test_every_hint_hermes_builds_is_recognised_and_a_typed_topic_is_not(cc):
    import engine

    derive = cc.ContextCompressor._derive_auto_focus_topic
    short = derive([user("fix the build"), assistant("ok"), user("and the docs")])
    one_long = derive([user("word " * 200)])
    three_long = derive([user("alpha " * 100), user("beta " * 100), user("gamma " * 100)])
    # Hermes cuts a turn to 260 chars and the whole hint to 700: both cut forms still start with the header
    assert len(one_long) < len(three_long) == cc._AUTO_FOCUS_MAX_CHARS and three_long.endswith("…")
    for hint in (short, one_long, three_long):
        assert hint.startswith(HERMES_HINT_HEADER)
        assert engine._typed_focus(hint) is None
    for typed in ("FLAMINGO-7", "logging", "Recent user focus", "Recent user focus: logging",
                  "recent user focus:\n- logging", "- Recent user focus:\n- x", " " + short):
        assert engine._typed_focus(typed) == typed
    assert engine._typed_focus(None) is None and engine._typed_focus("") == ""


def test_hermes_is_asked_for_its_header_once_per_process(monkeypatch, cc):
    import engine

    calls = []
    real = cc.ContextCompressor._derive_auto_focus_topic
    monkeypatch.setattr(cc.ContextCompressor, "_derive_auto_focus_topic",
                        classmethod(lambda cls, messages: calls.append(messages) or real(messages)))
    for _ in range(3):
        assert engine._typed_focus(HERMES_HINT_HEADER + "anything") is None
        assert engine._typed_focus("FLAMINGO-7") == "FLAMINGO-7"
    assert len(calls) == 1 and calls[0] == [{"role": "user", "content": engine._AUTO_FOCUS_PROBE}]


def flooded_session(seed=0):
    return session(long_session(120, output_chars=1500, seed=seed), [user(FLOODING_TURN)])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_an_automatic_compaction_is_projected_as_if_no_focus_was_given(monkeypatch, cc, no_llm, seed):
    """Hermes builds the hint itself and passes it on every automatic compaction. It is no topic of the
    user's: its words ("recent", "user", "file") match most of a coding log."""
    import copy

    import engine

    messages = flooded_session(seed)
    hints = spy_on_hints(monkeypatch)
    seen = spy_on_projector(monkeypatch)
    with_hint = make_engine(config=TIGHT)
    summary = summary_of(with_hint, with_hint.compress(copy.deepcopy(messages), force=True))

    assert len(hints) == 1 and hints[0].startswith(HERMES_HINT_HEADER) and FLOODING_TURN in hints[0]
    call = seen[0]
    assert call["kwargs"]["focus"] is None and call["budget"] == 8000

    # the same compaction on a Hermes that passes no hint at all: byte for byte the same summary
    monkeypatch.setattr(cc.ContextCompressor, "_derive_auto_focus_topic", classmethod(lambda cls, messages: None))
    without_hint = make_engine(config=TIGHT)
    reference = summary_of(without_hint, without_hint.compress(copy.deepcopy(messages), force=True))
    assert hints[1] is None and seen[1]["kwargs"]["focus"] is None
    assert without_archive_list(summary) == without_archive_list(reference)
    assert call["body"] == seen[1]["body"]

    # a topic would have changed the summary, and no user turn gives way to it
    kwargs = {**call["kwargs"], "budget_chars": 10**9}
    everything = engine.projector.project(call["turns"], **kwargs)
    users = whole_lines(everything, USER_LINE)
    old = next(line for line in whole_lines(everything, r"^\[#\d+\] → .*$") if line not in call["body"])
    assert engine.projector.project(call["turns"], **{**call["kwargs"], "focus": old}) != call["body"]
    assert len(users) >= 10 and whole_lines(call["body"], USER_LINE) == users
    # every failure is still told: open ones in Blocked, retried ones in Errors & Fixes or in its count
    fitted, whole = (engine.projector.split_sections(text)[1] for text in (call["body"], everything))
    assert fitted.get(engine.projector.BLOCKED_HEADING) == whole.get(engine.projector.BLOCKED_HEADING)
    assert (engine.projector.FIXES_HEADING in fitted) == (engine.projector.FIXES_HEADING in whole)
    assert no_llm == []


def session_with_a_marked_command():
    turns = long_session(120, output_chars=1500)
    at = next(i for i in range(40, len(turns)) if turns[i]["role"] == "assistant")
    turns[at:at] = terminal_turn("zz", "grep -r FLAMINGO-7 src", "match in src/a.py")
    return session(turns, [user(FLOODING_TURN)])


def test_a_typed_topic_still_keeps_its_lines(monkeypatch, no_llm):
    import copy

    messages = session_with_a_marked_command()
    marked = "→ terminal: `grep -r FLAMINGO-7 src`"  # the call's log line; Commands lists it another way
    hints = spy_on_hints(monkeypatch)
    seen = spy_on_projector(monkeypatch)

    typed = make_engine(config=TIGHT)
    with_topic = summary_of(typed, typed.compress(copy.deepcopy(messages), force=True, focus_topic="FLAMINGO-7"))
    assert hints == ["FLAMINGO-7"] and seen[0]["kwargs"]["focus"] == "FLAMINGO-7"
    assert marked in with_topic

    automatic = make_engine(config=TIGHT)
    without_topic = summary_of(automatic, automatic.compress(copy.deepcopy(messages), force=True))
    assert hints[1].startswith(HERMES_HINT_HEADER) and seen[1]["kwargs"]["focus"] is None
    assert marked not in without_topic  # an old plain line: only the typed topic kept it
    assert [m["content"] for m in seen[0]["turns"]] == [m["content"] for m in seen[1]["turns"]]
    assert no_llm == []


def test_a_reworded_hint_is_used_as_a_typed_topic(monkeypatch, cc, no_llm):
    """A header on one line could be the start of something a user typed, so it is not trusted: the
    engine then does what 0.4.5 did, and ``test_the_hint_header_is_learned_from_hermes`` says why."""
    import engine

    def reworded(cls, messages):
        last = [m["content"] for m in messages if m.get("role") == "user"][-1]
        return "Lately the user asked: " + last

    monkeypatch.setattr(cc.ContextCompressor, "_derive_auto_focus_topic", classmethod(reworded))
    seen = spy_on_projector(monkeypatch)
    eng = make_engine(config=TIGHT)
    eng.compress(flooded_session(), force=True)
    assert seen[0]["kwargs"]["focus"] == "Lately the user asked: " + FLOODING_TURN
    assert engine._auto_focus_prefix() == ""
    assert eng._vcc_fallbacks == 0 and no_llm == []


def _raises(cls, messages):
    raise RuntimeError("synthetic")


@pytest.mark.parametrize("derive", [
    None,                                                                       # not callable
    classmethod(lambda cls, messages: None),                                    # no hint for a real user turn
    classmethod(lambda cls, messages: 42),
    classmethod(_raises),
    classmethod(lambda cls, messages: messages[-1]["content"]),                 # no header: an empty prefix
    classmethod(lambda cls, messages: "\n\n" + messages[-1]["content"]),         # a blank prefix
    classmethod(lambda cls, messages: "Focus: " + messages[-1]["content"]),     # a header on one line
    classmethod(lambda cls, messages: "Focus:\n- " + messages[-1]["content"] + "\n(end)"),  # text after the turn
    classmethod(lambda cls, messages: "Focus " + messages[-1]["content"] + ":\n- " + messages[-1]["content"]),
], ids=["not-callable", "none", "not-text", "raises", "no-header", "blank-header", "one-line-header",
        "text-after-the-turn", "turn-twice"])
def test_an_unknown_hint_shape_never_drops_a_typed_topic(monkeypatch, cc, derive):
    """An empty prefix would make every typed topic look like Hermes's hint and silently drop it."""
    import engine

    monkeypatch.setattr(cc.ContextCompressor, "_derive_auto_focus_topic", derive)
    assert engine._auto_focus_prefix() == ""
    for typed in ("FLAMINGO-7", HERMES_HINT_HEADER + "something", "Focus: logging", "- a list item", "\n\nx"):
        assert engine._typed_focus(typed) == typed


@pytest.mark.parametrize("derive, warning", [
    (classmethod(lambda cls, messages: "Focus: " + messages[-1]["content"]), "automatic focus hint has a shape"),
    (classmethod(_raises), "could not read Hermes's automatic focus hint"),
])
def test_an_unknown_hint_shape_is_warned_once(monkeypatch, cc, caplog, derive, warning):
    import logging
    import engine
    monkeypatch.setattr(cc.ContextCompressor, "_derive_auto_focus_topic", derive)
    caplog.set_level(logging.WARNING, logger="engine")
    assert engine._auto_focus_prefix() == "" and engine._auto_focus_prefix() == ""
    assert [r.levelno for r in caplog.records if warning in r.getMessage()] == [logging.WARNING]


def test_the_stock_summary_still_gets_hermes_hint(monkeypatch, cc):
    """Only the projector call leaves the hint out. Hermes's own summary prompt is written for it."""
    import engine

    def boom(*a, **k):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(engine.projector, "project", boom)
    requests = []

    def fake_llm(**kwargs):
        requests.append(kwargs)
        return {"choices": [{"message": {"content": "## Goal\nfrom the llm"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(cc, "call_llm", fake_llm)
    eng = make_engine()
    out = eng.compress(session(fix_the_build(), long_session(30, output_chars=800), [user(FLOODING_TURN)]), force=True)
    assert eng._vcc_fallbacks == 1 and "from the llm" in summary_of(eng, out)
    prompt = json.dumps(requests[0]["messages"])
    assert 'FOCUS TOPIC: \\"' + HERMES_HINT_HEADER.splitlines()[0] in prompt and FLOODING_TURN in prompt


# ----------------------------------------------------------------------------- second and later compactions
# Hermes protects the first messages at the first compaction only. At the second they are in the
# window in front of the previous summary, although everything in that summary came after them.
# From the third on, the rows in front of the summary are carried tail rows, which are newer than it.
# The engine may only call rows "older than the summary" when it saw them itself as the protected
# head of a transcript with no summary in it.

def load_chain():
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_chain_under_test", ROOT / "bench" / "chain.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chain_engine(**overrides):
    # Hermes's defaults (three head rows, a tail of 20), so the tail starts with tool rows, then a user turn.
    return make_engine(**{"protect_first_n": 3, "protect_last_n": 20, **overrides})


def four_compactions(monkeypatch, chain, with_user_turns=True, reissue_ids=False, resume=False, **engine_kwargs):
    """Four ``compress()`` calls on one growing session. Returns, per compaction, the count the engine
    handed the projector, the log lines and the Goal. ``reissue_ids`` gives every row a compaction
    left a new, higher row id, as Hermes's session database does; ``resume`` also makes each
    compaction the first of a new engine and removes Hermes's in-memory tail marker."""
    import engine as engine_mod

    seen = spy_on_projector(monkeypatch)
    numbered = chain._Session()
    eng = chain_engine(**engine_kwargs)
    messages = session(numbered.segment(with_user_turns, first=True))
    next_id, out = 100_000, []
    for compaction in range(1, 5):
        if resume and compaction > 1:
            eng = chain_engine(**engine_kwargs)
        seen.clear()
        messages = eng.compress(messages, force=True)
        projected = seen[-1]  # the one that was used: a small window can be projected twice
        body = summary_of(eng, messages)
        out.append({"older": projected["kwargs"]["older_turns"], "turns": projected["turns"],
                    "lines": chain.log_lines(engine_mod.projector, body),
                    "goal": engine_mod.projector.split_sections(body)[1].get(engine_mod.projector.GOAL_HEADING, "")})
        assert_tool_pairs_intact(messages)
        more = numbered.segment(with_user_turns)
        if reissue_ids or resume:
            messages = copy.deepcopy(messages) if resume else messages
            next_id = chain._reissue_ids(messages, next_id, drop_marker=resume)
            for row in more:
                row["_row_id"], next_id = next_id, next_id + 1
        messages = messages + more
    return out


@pytest.mark.parametrize("reissue_ids", [False, True], ids=["ids kept", "ids re-issued"])
def test_only_the_protected_head_goes_in_front_of_the_previous_summary(monkeypatch, no_llm, reissue_ids):
    chain = load_chain()
    rounds = four_compactions(monkeypatch, chain, reissue_ids=reissue_ids)
    # The head is three rows, and they are counted as older at the second compaction only.
    assert [r["older"] for r in rounds] == [0, 3, 0, 0]
    second = rounds[1]
    assert [m["role"] for m in second["turns"][:3]] == ["user", "assistant", "tool"]
    assert chain.FIRST_REQUEST in second["turns"][0]["content"]
    # From the third on, whatever opens the window is newer than the previous summary: tool rounds Hermes
    # carried in the tail (up to v1.0.6), or the user turn behind them (v1.0.7 folds those rounds into
    # the summary, Hermes #121880). The engine counted none of it as older (asserted above).
    for previous, later in zip(rounds[1:], rounds[2:]):
        logged = [int(m.group(1)) for m in map(chain._SEQ.search, previous["lines"]) if m]
        first = chain._SEQ.search(json.dumps(later["turns"][0]))
        assert first and int(first.group(1)) > max(logged)
        assert any(m["role"] == "user" for m in later["turns"][:8])
    for before, after in zip(rounds, rounds[1:]):
        counts = chain._order_counts(after["lines"], before["lines"])
        assert counts == {"lines_out_of_order": 0, "newer_lines_before_the_previous_summary": 0,
                          "repeated_user_lines": 0}
        assert chain.FIRST_REQUEST in after["goal"]
        assert chain.FIRST_REQUEST in after["lines"][0]  # the first request opens the log
    assert no_llm == []


def test_one_request_followed_by_tool_flow_stays_in_order(monkeypatch, no_llm):
    chain = load_chain()
    rounds = four_compactions(monkeypatch, chain, with_user_turns=False)
    assert [r["older"] for r in rounds] == [0, 3, 0, 0]
    for before, after in zip(rounds, rounds[1:]):
        counts = chain._order_counts(after["lines"], before["lines"])
        # Hermes restates the request at each compaction and the copy is projected again; those
        # repeats are not part of this (docs/BACKLOG.md item 19).
        assert counts["lines_out_of_order"] == 0 and counts["newer_lines_before_the_previous_summary"] == 0
        assert chain.FIRST_REQUEST in after["goal"] and chain.FIRST_REQUEST in after["lines"][0]


def test_a_smaller_protected_head_is_counted_as_it_is(monkeypatch, no_llm):
    chain = load_chain()
    rounds = four_compactions(monkeypatch, chain, protect_first_n=1)
    assert [r["older"] for r in rounds] == [0, 1, 0, 0]
    assert all(chain.FIRST_REQUEST in r["goal"] for r in rounds[1:])


@pytest.mark.parametrize("with_user_turns", [True, False], ids=["several requests", "one request"])
def test_a_restarted_engine_finds_the_head_by_what_the_summary_says(monkeypatch, no_llm, with_user_turns):
    """A new engine has not seen the head, Hermes's tail marker is gone and the row ids are new. The first
    summary names the head's request as the Goal and has no log line of it; no later summary is like that."""
    chain = load_chain()
    rounds = four_compactions(monkeypatch, chain, with_user_turns=with_user_turns, resume=True)
    assert [r["older"] for r in rounds] == [0, 3, 0, 0]
    for before, after in zip(rounds, rounds[1:]):
        counts = chain._order_counts(after["lines"], before["lines"])
        assert counts["lines_out_of_order"] == counts["newer_lines_before_the_previous_summary"] == 0
        assert chain.FIRST_REQUEST in after["goal"] and chain.FIRST_REQUEST in after["lines"][0]


@pytest.mark.parametrize("tail", [0, 1], ids=["summary in its own row", "summary merged into a tail row"])
def test_a_restarted_engine_writes_what_the_running_one_writes(monkeypatch, no_llm, tail):
    chain = load_chain()
    numbered = chain._Session()
    eng = chain_engine(protect_last_n=2)
    messages = eng.compress(session(numbered.segment(True, first=True), [numbered.user("And the docs?")] * tail), force=True)
    messages += numbered.segment(True)
    copied = copy.deepcopy(messages)
    for row in copied:
        row.pop("_compaction_tail", None)
    fresh = chain_engine(protect_last_n=2)

    def said(engine, rows):  # without the names of the archive files, of which each engine writes its own
        return [line for line in summary_of(engine, engine.compress(rows, force=True)).splitlines() if "/cache/pruned/" not in line]

    assert said(eng, messages) == said(fresh, copied)
    assert eng.get_status()["vcc_older_turns"] == fresh.get_status()["vcc_older_turns"] == 3


def test_a_restarted_engine_moves_nothing_without_proof(monkeypatch, no_llm):
    """Each guard, on the layout of a second compaction that a new engine meets."""
    chain = load_chain()
    numbered = chain._Session()
    first = chain_engine().compress(session(numbered.segment(True, first=True)), force=True)
    messages = copy.deepcopy(first) + numbered.segment(True)
    for row in messages:
        row.pop("_compaction_tail", None)
    eng = chain_engine()
    (at,) = [i for i, m in enumerate(messages) if eng._is_context_summary_message(m)]
    end = len(messages) - 4

    def noted(change=None, start=1):
        rows, fresh = copy.deepcopy(messages), chain_engine()
        if change:
            change(rows)
        fresh._scan_window_handoffs(rows, start, end, rows[start:end])
        return fresh._vcc_older_rows

    assert noted() == messages[1:at] and at == 4
    assert noted(start=2) is None  # the window does not open with the request
    assert noted(lambda rows: rows[1].update(content="(seq1) Another request.")) is None  # not the Goal
    assert noted(lambda rows: rows[2].update(_compaction_tail=True)) is None  # a row Hermes carried in the tail
    assert noted(lambda rows: rows.insert(at + 2, copy.deepcopy(rows[at]))) is None  # two summaries
    assert noted(lambda rows: rows[at].update(content=rows[at]["content"].replace("oldest first", "newest first"))) is None

    def logged(rows):  # the log has the request: a later summary, and the row in front of it is Hermes's copy
        line = next(x for x in rows[at]["content"].splitlines() if x.startswith("[#"))
        rows[at]["content"] = rows[at]["content"].replace(line, f"[#1] user: {rows[1]['content']}\n{line}")

    assert noted(logged) is None

    def times(*stamps):
        def stamp(rows):
            for row, t in zip(rows[1:at + 1], stamps):
                row["timestamp"] = t
        return stamp

    assert noted(times(10.0, 11.0, 12.0, 20.0)) and noted(times(10, 11, 12, 12))
    assert noted(times(10.0, 11.0, 21.0, 20.0)) is None  # a row that is newer than the newest one in the summary
    assert noted(times(10.0, None, 21.0, 20.0)) and noted(times(True, True, True, False))  # no times to go by


def stored(rows, first_time=1000.0):
    """``rows`` as Hermes's store hands them over: with a message_uid and the time each was written."""
    for i, row in enumerate(rows):
        row.setdefault("message_uid", f"{int(first_time)}-{i}")
        row.setdefault("timestamp", first_time + i)
    return rows


def restarted(messages):
    rows = copy.deepcopy(messages)
    for row in rows:
        row.pop("_compaction_tail", None)
    return rows


def in_the_middle_of_the_first_turn(eng, first="Make the tests pass.", repeat=6):
    """A first compaction that comes before the first request is answered."""
    rows = [user(first), *terminal_turn("a", "pytest -q", "E assert 1 == 2", 1), *terminal_turn("b", "sed -i s/1/2/ a.py", ""),
            *terminal_turn("c", "pytest -q", "12 passed")]
    for i in range(repeat):
        rows += terminal_turn(f"m{i}", f"make {i}", "ok")
    out = eng.compress(session(stored(rows)), force=True)
    more = [m for i in range(repeat, 2 * repeat) for m in terminal_turn(f"m{i}", f"make {i}", "ok")]
    return out + stored([*more, assistant("All done.")], 2000.0)


@pytest.mark.parametrize("restart", [False, True], ids=["running", "restarted"])
def test_the_head_is_older_also_when_hermes_moved_the_summary_in_front_of_it(monkeypatch, no_llm, restart):
    """Hermes takes an unanswered first request out of the head, puts a copy behind the summary and moves
    that row to the front. The head's calls then stand behind the summary: a failure that was fixed later
    went to Blocked, and the log said "succeeded, then failed"."""
    eng = chain_engine(protect_last_n=2)
    eng.tail_token_budget = 50
    messages = in_the_middle_of_the_first_turn(eng)
    if not any(m.get("_absorbed_message_uids") or eng._is_context_summary_message(m) for m in messages[1:2]):
        pytest.skip("this Hermes leaves the request in the head")
    if restart:
        if messages[1].get("timestamp") is None or messages[1]["timestamp"] > 1999:
            pytest.skip("this Hermes stamps a summary with the time of the compaction")
        messages, eng = restarted(messages), chain_engine(protect_last_n=2)
        eng.tail_token_budget = 50
    body = summary_of(eng, eng.compress(messages, force=True))
    assert eng.get_status()["vcc_older_turns"] == 3
    sections = sys.modules["engine"].projector.split_sections(body)[1]
    assert "pytest" not in sections.get("## Blocked", "")
    assert "`pytest -q` — failed (exit 1), then succeeded (exit 0)" in sections["## Commands Run"]


def test_micro_compaction_makes_a_new_engine_trust_no_row_in_front(monkeypatch, no_llm):
    """It leaves the user's newer turns in front of its own summary, where the head stands after a normal one."""
    chain = load_chain()
    numbered = chain._Session()
    messages = restarted(chain_engine().compress(session(numbered.segment(True, first=True)), force=True) + numbered.segment(True))
    end = len(messages) - 4

    def noted(micro, rows=messages, **kwargs):
        eng = chain_engine(**kwargs)
        eng._micro_compact_enabled = micro
        eng._scan_window_handoffs(rows, 1, end, rows[1:end])
        return eng._vcc_older_rows

    assert noted(False) == messages[1:4] and noted(True) is None
    assert noted(False, protect_first_n=1) is None  # more rows than Hermes protects: something else put them there


def test_a_log_that_left_lines_out_proves_nothing_for_a_restated_request(monkeypatch, no_llm):
    """With a small size limit a later summary can have dropped the line of the request. The copy Hermes
    restates behind the summary then looks like one that was never logged."""
    projector = sys.modules["engine"].projector
    eng = chain_engine(protect_first_n=1, protect_last_n=2)
    eng.tail_token_budget = 50
    messages = restarted(in_the_middle_of_the_first_turn(eng))
    if not eng._is_context_summary_message(messages[1]):
        pytest.skip("this Hermes leaves the request in the head")
    end = len(messages) - 4

    def noted(change=lambda text: text):
        rows, fresh = copy.deepcopy(messages), chain_engine(protect_first_n=1, protect_last_n=2)
        rows[1]["content"] = change(rows[1]["content"])
        fresh._scan_window_handoffs(rows, 1, end, rows[1:end])
        return fresh._vcc_older_rows

    (copied,) = noted()
    assert "Make the tests pass." in copied["content"]
    note = "… 3 older log line(s) omitted; use session_search to read them."
    first = next(line for line in messages[1]["content"].splitlines() if line.startswith("[#"))
    assert projector.log_is_whole(messages[1]["content"]) and not projector.log_is_whole("")
    assert noted(lambda text: text.replace(first, f"{note}\n{first}", 1)) is None


def test_another_session_on_the_same_engine_does_not_get_the_head_of_the_last_one(monkeypatch, no_llm):
    chain = load_chain()
    eng = chain_engine()
    eng.compress(session(chain._Session().segment(True, first=True)), force=True)
    assert eng._vcc_first_head is not None
    eng.on_session_reset()
    assert eng._vcc_first_head is None


@pytest.mark.parametrize("restart", [False, True], ids=["running", "restarted"])
def test_a_first_request_with_an_image_is_found_again(monkeypatch, no_llm, restart):
    """Hermes puts a note in the image's place when a newer message has one, so the row reads differently."""
    chain = load_chain()
    numbered = chain._Session()
    rows = numbered.segment(True, first=True)
    for row in (rows[0], [m for m in rows if m["role"] == "user"][-1]):
        row["content"] = [{"type": "text", "text": row["content"]},
                          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    eng = chain_engine()
    messages = eng.compress(session(rows), force=True) + numbered.segment(True)
    assert "stripped" in json.dumps(messages[1]["content"])
    if restart:
        messages, eng = restarted(messages), chain_engine()
    eng.compress(messages, force=True)
    assert eng.get_status()["vcc_older_turns"] == 3


@pytest.mark.parametrize("opener", ["hi", "Hello!"])
def test_a_greeting_in_the_head_is_found_after_a_restart(monkeypatch, no_llm, opener):
    """A greeting is not the Goal, so the summary cannot name it. It is still not in the log."""
    chain = load_chain()
    numbered = chain._Session()
    rows = numbered.segment(True, first=True)
    rows[0]["content"] = opener
    messages = restarted(chain_engine().compress(session(rows), force=True) + numbered.segment(True))
    eng = chain_engine()
    eng.compress(messages, force=True)
    assert eng.get_status()["vcc_older_turns"] == 3


def test_a_request_is_told_from_another_one_with_the_same_start():
    import projector as p

    start = "In /srv/shop/backend/app/services/orders/pricing/rules.py, please "
    assert len(start) > 60
    assert p._may_be_one_text(start + "rename total", start + "rename total")
    assert not p._may_be_one_text(start + "rename total", start + "add a docstring")
    # Of a text that was cut, what stands before the cut has to agree.
    cut = p.clean("Rewrite the importer. " * 60, 200)
    assert p._may_be_one_text(cut, p.clean("Rewrite the importer. " * 60, 400))
    assert not p._may_be_one_text(cut, p.clean("Rewrite the exporter. " * 60, 400))


@pytest.mark.parametrize("text", ["", " Next part."], ids=["no text", "with text"])
def test_the_result_of_a_call_beside_the_summary_is_not_lost_at_the_end_of_the_window(monkeypatch, no_llm, text):
    """The summary was merged into a row with a tool call, and the next window ends at that row. Hermes
    drops the result from the tail, because its call is gone, and nothing told of it."""
    chain = load_chain()
    numbered = chain._Session()
    eng = chain_engine()
    messages = eng.compress(session(numbered.segment(True, first=True)), force=True)
    (at,) = [i for i, m in enumerate(messages) if eng._is_context_summary_message(m)]
    call, result = terminal_turn("late", "make deploy", "no route to host", 1)
    carrier = {**call, "content": f"{text}\n\n{messages[at]['content']}" if text else messages[at]["content"]}
    rows = [*messages[:at], carrier, result, assistant("All done.")]
    given = {"messages": rows, "compress_start": 1, "compress_end": at}
    found = eng._vcc_find_lost_calls(type("Scan", (), {"summary_indices": {at}})(), given)
    assert found is not None and found[2] == [result]
    engine_mod = sys.modules["engine"]
    assert engine_mod._with_lost_calls([user("x")], found)[-1] == result
    given["compress_end"] = at + 2  # the result is in the window, where Hermes hands it over itself
    found = eng._vcc_find_lost_calls(type("Scan", (), {"summary_indices": {at}})(), given)
    assert found is None or found[2] == []


def test_rows_that_hermes_marks_as_older_are_still_the_ones_the_engine_saw(monkeypatch, no_llm):
    """Hermes after v1.1.1 marks its copies of the rows in front of the summary, so they are not equal to the
    rows of the transcript any more."""
    import agent.context_compressor as cc

    real = cc.ContextCompressor._scan_window_handoffs

    def marking(self, messages, compress_start, *args, **kwargs):
        scan = real(self, messages, compress_start, *args, **kwargs)
        lead = min(scan.summary_indices, default=compress_start) - compress_start
        scan.turns_to_summarize = [{**m, "_before_previous_summary": True} if i < lead else m
                                   for i, m in enumerate(scan.turns_to_summarize)]
        return scan

    monkeypatch.setattr(cc.ContextCompressor, "_scan_window_handoffs", marking)
    chain = load_chain()
    numbered = chain._Session()
    eng = chain_engine()
    out = eng.compress(session(numbered.segment(True, first=True)), force=True) + numbered.segment(True)
    out = eng.compress(out, force=True)
    assert eng.get_status()["vcc_older_turns"] == 3
    assert "_before_previous_summary" not in json.dumps(out, default=str)


def test_rows_in_front_of_the_summary_are_not_trusted_without_proof(monkeypatch, no_llm):
    """Each guard, on the layout of a second compaction: a real head, one summary, the engine that saw it."""
    chain = load_chain()
    numbered = chain._Session()
    eng = chain_engine()
    first = eng.compress(session(numbered.segment(True, first=True)), force=True)
    messages = first + numbered.segment(True)
    (summary_idx,) = [i for i, m in enumerate(messages) if eng._is_context_summary_message(m)]
    assert summary_idx == 4 and messages[1]["role"] == "user"
    end = len(messages) - 4

    def noted(msgs=messages, engine=eng):
        scan = engine._scan_window_handoffs(msgs, 1, end, msgs[1:end])
        handed = [sys.modules["engine"]._unmarked(m) for m in scan.turns_to_summarize[:3]]
        assert handed == msgs[1:4]  # Hermes's own result, whatever the engine noted
        return engine._vcc_older_rows

    assert noted() == messages[1:4]
    assert noted() == messages[1:4]  # a scan may run twice (a retry, the prepared pass)

    marked = copy.deepcopy(messages)
    marked[2]["_compaction_tail"] = True
    assert noted(marked) is None  # a row Hermes carried in the tail

    other = copy.deepcopy(messages)
    other[1]["content"] = "(seq1) Another request."
    assert noted(other) is None  # not the rows this engine saw as the head

    two = copy.deepcopy(messages)
    two.insert(8, copy.deepcopy(two[summary_idx]))
    assert noted(two) is None  # more than one summary in the transcript

    eng.compression_count += 1
    assert noted() is None  # not the compaction right after the first
    eng.compression_count -= 1
    assert noted() == messages[1:4]

    assert noted(engine=chain_engine()) == messages[1:4]  # one that never saw the head reads it from the summary

    # A head that does not open with a user turn names no first request.
    eng2 = chain_engine()
    after = eng2.compress(session(numbered.tool_round(), numbered.segment(True, first=True)), force=True)
    (at,) = [i for i, m in enumerate(after) if eng2._is_context_summary_message(m)]
    assert after[1]["role"] == "assistant" and at > 1 and eng2._vcc_first_head is not None
    assert noted(after + numbered.segment(True), eng2) is None


def test_a_user_row_hermes_puts_in_front_of_a_later_summary_is_not_the_first_request(monkeypatch, no_llm):
    """Hermes can re-insert the latest human turn in front of the summary (conversation_compression.
    _insert_real_user_anchor). That row is newer than most of what the summary holds."""
    chain = load_chain()
    seen = spy_on_projector(monkeypatch)
    numbered = chain._Session()
    eng = chain_engine()
    messages = eng.compress(session(numbered.segment(True, first=True)), force=True)
    messages = eng.compress(messages + numbered.segment(True), force=True)
    goal = "## Goal\n(seq1) " + chain.FIRST_REQUEST
    assert seen[-1]["kwargs"]["older_turns"] == 3 and goal in summary_of(eng, messages)
    (summary_idx,) = [i for i, m in enumerate(messages) if eng._is_context_summary_message(m)]
    anchor = numbered.user("Never mind the audit, write the release notes.")
    messages = messages[:1] + [anchor] + messages[1:] + numbered.segment(True)
    messages = eng.compress(messages, force=True)
    assert seen[-1]["kwargs"]["older_turns"] == 0
    assert goal in summary_of(eng, messages)


def test_what_a_scan_noted_is_used_once_and_only_for_its_own_turns(monkeypatch, no_llm):
    """Hermes's prepared pass scans on a copy of the engine and hands the summary step a deep copy
    of the turns; the benchmark calls the summary step with no scan at all."""
    chain = load_chain()
    seen = spy_on_projector(monkeypatch)
    numbered = chain._Session()
    eng = chain_engine()
    first = eng.compress(session(numbered.segment(True, first=True)), force=True)
    messages = first + numbered.segment(True)
    end = len(messages) - 4

    worker = copy.copy(eng)
    scan = worker._scan_window_handoffs(messages, 1, end, messages[1:end])
    worker._generate_summary(copy.deepcopy(scan.turns_to_summarize))
    assert seen[-1]["kwargs"]["older_turns"] == 3
    assert getattr(eng, "_vcc_older_rows", None) is None  # nothing was left on the engine itself

    worker._generate_summary(copy.deepcopy(scan.turns_to_summarize))  # no scan before this one
    assert seen[-1]["kwargs"]["older_turns"] == 0

    worker = copy.copy(eng)
    scan = worker._scan_window_handoffs(messages, 1, end, messages[1:end])
    worker._generate_summary(scan.turns_to_summarize[3:])  # other turns than the scan was for
    assert seen[-1]["kwargs"]["older_turns"] == 0

    half = len(messages) // 2
    direct = chain_engine()
    direct._generate_summary(messages[1:half])
    direct._generate_summary(messages[half:])
    assert [c["kwargs"]["older_turns"] for c in seen[-2:]] == [0, 0]


def test_the_scan_override_never_changes_or_breaks_hermes_scan(monkeypatch, no_llm, cc, caplog):
    import logging

    engine_mod = importlib.import_module("engine")
    monkeypatch.setattr(engine_mod, "_OLDER_ROWS", {"warned": False, "error": ""})
    chain = load_chain()
    numbered = chain._Session()
    eng = chain_engine()
    messages = session(numbered.segment(True, first=True))
    stock = cc.ContextCompressor._scan_window_handoffs(chain_engine(), messages, 4, 40, messages[4:40])
    ours = eng._scan_window_handoffs(messages, 4, 40, messages[4:40])
    assert ours == stock and type(ours) is type(stock)
    assert chain_engine()._scan_window_handoffs(messages=messages, compress_start=4, compress_end=40,
                                                turns_to_summarize=messages[4:40]) == stock

    # A result or arguments in a shape the engine does not know: nothing is noted, nothing raises.
    assert eng._vcc_find_older_rows(object(), {}) is None
    assert eng._vcc_find_older_rows(stock, {"messages": tuple(messages), "compress_start": 4}) is None
    assert eng._vcc_find_older_rows(stock, {"messages": messages, "compress_start": "4"}) is None

    def boom(self, scan, given):
        raise RuntimeError("unexpected shape")

    assert eng.get_status()["vcc_older_turns"] == 0
    monkeypatch.setattr(type(eng), "_vcc_find_older_rows", boom)
    seen = spy_on_projector(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="engine"):
        first = eng.compress(messages, force=True)
        second = eng.compress(first + numbered.segment(True), force=True)
        chain_engine().compress(copy.deepcopy(second) + numbered.segment(True), force=True)  # another engine, same process
    assert [c["kwargs"]["older_turns"] for c in seen][:2] == [0, 0] and eng._vcc_fallbacks == 0
    assert "_scan_window_handoffs" not in engine_mod._REQUIRED_METHODS
    assert len([m for m in second if eng._is_context_summary_message(m)]) == 1
    # Said once per process, at WARNING, and in the status of every engine.
    warnings = [r for r in caplog.records if "older than the previous summary" in r.getMessage()]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
    assert "RuntimeError: unexpected shape" in warnings[0].getMessage()
    assert eng.get_status()["vcc_older_turns"] == "error (RuntimeError: unexpected shape)"
    assert chain_engine().get_status()["vcc_older_turns"] == "error (RuntimeError: unexpected shape)"


def test_the_status_says_how_many_turns_were_projected_as_older(monkeypatch, no_llm):
    engine_mod = importlib.import_module("engine")
    monkeypatch.setattr(engine_mod, "_OLDER_ROWS", {"warned": False, "error": ""})
    chain = load_chain()
    seen = spy_on_projector(monkeypatch)
    numbered = chain._Session()
    eng = chain_engine()
    assert eng.get_status()["vcc_older_turns"] == 0
    messages = eng.compress(session(numbered.segment(True, first=True)), force=True)
    assert eng.get_status()["vcc_older_turns"] == 0
    eng.compress(messages + numbered.segment(True), force=True)
    assert seen[-1]["kwargs"]["older_turns"] == 3 and eng.get_status()["vcc_older_turns"] == 3


def test_the_status_reports_what_the_projector_did_with_the_older_turns(monkeypatch, no_llm):
    """Found in review: the status reported the count the engine passed, and the projector sets it back to
    0 when the previous summary is not one of vcc's. It then said turns were reordered that were not."""
    engine_mod = importlib.import_module("engine")
    monkeypatch.setattr(engine_mod, "_OLDER_ROWS", {"warned": False, "error": ""})
    chain = load_chain()
    seen = spy_on_projector(monkeypatch)
    numbered = chain._Session()
    eng = chain_engine()
    messages = eng.compress(session(numbered.segment(True, first=True)), force=True)
    eng._previous_summary = "## Historical Task Snapshot\nThe audit.\n\n## Progress\nAn LLM wrote this summary."
    eng.compress(messages + numbered.segment(True), force=True)
    assert seen[-1]["kwargs"]["older_turns"] == 3 and eng.get_status()["vcc_older_turns"] == 0


_FIRST, _LATER, _NEWEST = "Fix the flaky login test.", "Now tag the release.", "Write the changelog."


def _second_compaction_with_only_the_head_in_the_window(with_later_request=True, stock=False):
    """Hermes's defaults (a head of 3, a tail by tokens that keeps the newest user turn): the first summary
    covers the later request, the newest one stays in the tail, and at the second compaction the window
    holds only the head rows, which are older than the first summary. Returns the compressor, the task
    snapshot of each summary and the transcript. ``stock``: Hermes's own compressor, its summary model
    answering with a fixed text."""
    import agent.context_compressor as cc
    import engine as engine_mod
    import projector as p

    def work(tag, k):
        return [row for i in range(k) for row in terminal_turn(f"{tag}{i}", f"make {tag}-{i}", "ok " * 2000, 0)]

    if stock:
        eng = cc.ContextCompressor(model="test-model", config_context_length=100_000)
        eng._call_summary_llm = lambda *a, **k: "## Historical Task Snapshot\n(the model's words)\n\n## Progress\nWorking."
    else:
        eng = engine_mod.VccEngine(config={}, config_context_length=100_000)
    later = [user(_LATER), *work("b", 6), assistant("Tagged v1.4.0.")] if with_later_request else work("b", 6)
    messages = session([user(_FIRST)], terminal_turn("h", "git status", "clean", 0), later, [user(_NEWEST)], work("c", 4))
    tasks = []
    for more in ([], work("d", 6)):
        messages = eng.compress(messages + more, force=True)
        tasks.append(p.split_sections(eng._previous_summary)[1].get(p.TASK_HEADING, ""))
    return eng, tasks, messages


def test_the_task_snapshot_keeps_the_previous_summarys_request_at_the_second_compaction(no_llm):
    """Hermes grounds the task snapshot in the newest user turn of the window. At the second compaction
    the window opens with the head rows, which are older than the first summary, so where they are all it
    holds, Hermes names the session's first request although the first summary named a later one. The
    engine grounds it in the newer turns, and keeps the later request (found in review)."""
    eng, tasks, messages = _second_compaction_with_only_the_head_in_the_window()
    assert eng.get_status()["vcc_older_turns"] == 3
    assert f"'{_LATER}'" in tasks[0] and tasks[0].startswith("User asked (deterministic")
    assert tasks[1] == tasks[0] and _FIRST not in tasks[1]  # before review: the first request
    assert any(m.get("role") == "user" and m.get("content") == _NEWEST for m in messages)  # in the tail


def test_hermes_still_names_the_first_request_where_the_engine_keeps_the_later_one(no_llm):
    """A tripwire for a Hermes update. Up to v1.1.1 Hermes writes the first request here; after it, Hermes marks
    the rows in front of the summary and leaves the model's words. The engine's grounding (engine._generate_summary) is right whatever Hermes does, as it
    is only given turns newer than the later request. If this fails, Hermes changed what it grounds the
    snapshot in, the head rows or the window: nothing in vcc is broken, but its narrower grounding may now
    be the same as Hermes's and can be simplified."""
    _, tasks, _ = _second_compaction_with_only_the_head_in_the_window(stock=True)
    assert f"'{_LATER}'" in tasks[0]
    import agent.context_compressor as cc

    expected = "(the model's words)" if hasattr(cc, "is_before_summary") else f"'{_FIRST}'"
    assert expected in tasks[1], f"Hermes now writes {tasks[1]!r} at the second compaction"


def test_a_first_summary_with_no_request_in_its_window_names_the_one_in_front_of_it(no_llm):
    """The first summary's turns held no user turn. The session's only request is in the protected head, and
    both summaries name it. Up to 0.5.0 the first one said the session had no user-authored turns."""
    eng, tasks, _ = _second_compaction_with_only_the_head_in_the_window(with_later_request=False)
    import projector as p

    assert eng.get_status()["vcc_older_turns"] == 3
    assert p.NO_USER_TASK not in tasks and all(_FIRST in task for task in tasks)


def test_the_chain_measurement_runs_through_the_engine(monkeypatch, no_llm, capsys):
    """``bench/chain.py`` as a user runs it."""
    import argparse
    import sys

    from conftest import HERMES_DIR

    chain = load_chain()
    monkeypatch.setenv("HERMES_HOME", os.environ["HERMES_HOME"])  # put back when the test ends
    monkeypatch.setattr(sys, "path", list(sys.path))               # _setup adds to it
    monkeypatch.chdir(os.getcwd())
    whole = chain.engine_part(argparse.Namespace(repo=str(ROOT), hermes_dir=str(HERMES_DIR)))
    assert chain.failed_checks(whole) == [] and list(whole) == ["four_compactions_through_the_engine"]
    report = whole["four_compactions_through_the_engine"]
    assert set(report) == set(chain.ENGINE_RUNS)
    assert all(run["summaries"] == 3 for run in report.values())
    for key in ("lines_out_of_order", "newer_lines_before_the_previous_summary", "repeated_user_lines", "goal_is_not_the_first_request"):
        assert all(run[key] == 0 for run in report.values()), key
    assert no_llm == []


# ----------------------------------------------------------------------------- sections over the budget
# When the summary is too long with one log line left, the projector leaves whole entries out and
# counts them in each section. The counts have to come back at the next compaction, which gets the
# previous summary from Hermes with Hermes's own sections around it.

def load_fit():
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_fit_under_test", ROOT / "bench" / "fit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stated_session(fit, output_words=60):
    """30 failing commands and 45 patched files (``bench/fit.py``), with tool output of the given size."""
    import transcripts

    turns = fit.stated_session(transcripts)
    for row in turns:
        if row["role"] == "tool" and "detail " * 60 in row["content"]:
            row["content"] = row["content"].replace("detail " * 60, "detail " * output_words)
    return turns


def left_out_counts(projector, body):
    counts = {}
    for heading, text in projector.split_sections(body)[1].items():
        for line in text.splitlines():
            note = projector._LEFT_OUT_RE.fullmatch(line) or projector._FILES_OMITTED_RE.fullmatch(line)
            if note:
                counts[heading] = int(next(group for group in note.groups() if group))
    return counts


def test_counts_of_entries_left_out_come_back_at_the_next_compress(monkeypatch, no_llm):
    """Whichever headings the fit gives a count (the turns the summary step gets differ by Hermes
    version: up to v0.23.2 they are pruned, with tool output replaced by stubs), each count comes
    back at the next compress, and a Blocked entry the first summary kept is paired with its retry."""
    import engine as engine_mod

    projector, fit = engine_mod.projector, load_fit()
    seen = spy_on_projector(monkeypatch)
    eng = make_engine()
    first = eng.compress(session(stated_session(fit)), force=True)
    one = seen[0]
    assert len(one["body"]) <= one["budget"] <= 10_000
    counts = left_out_counts(projector, one["body"])
    lists = {projector.BLOCKED_HEADING, projector.FIXES_HEADING, projector.ERROR_NAMES_HEADING,
             projector.FILES_HEADING, projector.COMMANDS_HEADING}
    assert counts and set(counts) <= lists and all(count > 0 for count in counts.values())
    # The newest failure Blocked kept: the retry below is of that command.
    kept = projector._bullets(projector.split_sections(one["body"])[1][projector.BLOCKED_HEADING])
    key = projector._blocked_key(kept[-1])
    assert key.startswith("terminal:./") or key.startswith("terminal:cd ")
    stage = key.removeprefix("terminal:")

    more = first + [user("go on"), *terminal_turn("again", stage, "stage done", 0),
                    user("and the rest"), *terminal_turn("q", "ls", "x"), user("ok")]
    second = eng.compress(more, force=True)
    two = seen[1]
    # Hermes handed the engine its own summary back, count lines included, and the engine the projector.
    assert projector._is_own_summary(two["kwargs"]["previous"])
    assert left_out_counts(projector, two["kwargs"]["previous"]) == counts
    after = left_out_counts(projector, two["body"])
    assert all(after[heading] >= count for heading, count in counts.items())
    unfitted = projector.project(two["turns"], **{**two["kwargs"], "budget_chars": 10**7})
    measured = fit.entry_counts(projector, two["body"], unfitted)
    assert measured["headings_lost"] == measured["in_the_wrong_form"] == measured["not_whole_or_not_in_place"] == 0
    assert measured["gone_without_a_count"] == 0 and len(two["body"]) <= two["budget"]
    # The entry the first summary kept is paired with the retry that fixed it: printed, or counted under
    # Errors & Fixes where the fit left it out for the lines that must stay.
    sections = projector.split_sections(two["body"])[1]
    paired = re.escape(stage) + r"` — ERROR.* → fixed at \[#\d+\]"
    assert f"terminal `{stage}` — ERROR" not in sections.get(projector.BLOCKED_HEADING, "")
    assert re.search(paired, projector.split_sections(unfitted)[1][projector.FIXES_HEADING])
    assert re.search(paired, sections.get(projector.FIXES_HEADING, "")) or after.get(projector.FIXES_HEADING)
    # What the model gets: the summary message with the counts in it. A count carried from the first
    # summary is an upper bound, and says so.
    final = summary_of(eng, second)
    for heading in counts:
        count = after[heading]
        line = (f"(up to {count} older entries omitted)." if heading == projector.FILES_HEADING
                else f"… Up to {count} older entries left out; a command below may have run before too."
                if heading == projector.COMMANDS_HEADING else f"… Up to {count} older entries left out.")
        assert line in final, heading
    assert no_llm == []


def test_the_proof_runs_on_windows_through_the_engine(monkeypatch, no_llm, capsys, tmp_path):
    """``bench/proofs.py --windows`` as a user runs it, on two generated windows: a first compaction,
    and one that carries the summary of the first. Section entries are checked against the rows
    of the window, with no previous summary, and what the summary inherited is only counted."""
    import argparse
    import importlib.util
    import sys

    import transcripts
    from conftest import HERMES_DIR

    spec = importlib.util.spec_from_file_location("vcc_proofs_under_test", ROOT / "bench" / "proofs.py")
    proofs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proofs)
    window = session(transcripts.home_project_session(), [user("go on with scripts/")])
    eng = make_engine(config={"context": {"vcc": {"fallback_to_llm": False}}}, config_context_length=16_000)
    later = eng.compress(copy.deepcopy(window), force=True) + long_session(40, output_chars=1500, seed=3) + [user("and the docs")]
    path = tmp_path / "events.json"
    path.write_text(json.dumps([{"sid": "proof-session", "ctx": 48_000, "convo": convo} for convo in (window, later)]),
                    encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", os.environ["HERMES_HOME"])  # put back when the test ends
    monkeypatch.setattr(sys, "path", list(sys.path))               # _setup adds to it
    monkeypatch.chdir(os.getcwd())

    rc = proofs.run_windows(argparse.Namespace(repo=str(ROOT), hermes_dir=str(HERMES_DIR), windows=str(path)))
    out = capsys.readouterr().out
    report = json.loads(out)
    assert rc == 0 and report["windows"] == report["windows_projected"] == report["windows_with_hermes_focus_hint"] == 2
    run = report["as_run"]
    assert run["with_a_previous_summary"] == run["with_a_previous_vcc_summary"] == 1
    assert run["over_budget"] == run["headings_lost"] == 0
    # From Hermes v0.23.3 the summary step reads the original tool results, and the second window does not
    # fit whole. Up to v0.23.2 it reads them pruned to one-line stubs, and both windows may fit.
    if hermes_archive() is not None:
        assert run["shortened_to_fit"] >= 1
    assert all(run["entries_from_the_previous_summary_not_checkable"][kind] > 0 for kind in ("commands", "files"))
    users = run["user_turns"]
    assert users["of"] == users["full_text_in_the_final_summary_message"] >= users["full_text_in_the_vcc_body"] > 0
    checked = report["without_the_previous_summary"]
    assert checked["failures"] == [] and all(checked[name]["mismatched"] == 0 for name in proofs.SECTION_COUNTS)
    assert checked["commands"]["verified"] > 0 and checked["files"]["verified"] > 0
    # Pruned turns (up to v0.23.2) keep fewer of the file paths the tool results name, and a stub
    # gives no error text, so no failure is paired with a fix.
    if hermes_archive() is not None:  # (Relevant Files leaves entries out first, for the lines that must stay)
        assert checked["files"]["verified"] > 10 and checked["fixes"]["verified"] > 0
    assert checked["log"]["verified"] > 0
    # counts and positions only: nothing of the windows is printed
    assert "reports" not in out and "pytest" not in out and "/home/u" not in out
    assert no_llm == []


@pytest.mark.parametrize("events", [[], [{"sid": "tiny", "ctx": 16_000, "convo": [
    {"role": "system", "content": "You are Hermes."}, {"role": "user", "content": "hi"}]}]], ids=["none", "too small"])
def test_the_proof_on_windows_exits_1_when_no_window_was_projected(monkeypatch, no_llm, capsys, tmp_path, events):
    import argparse
    import importlib.util
    import sys

    from conftest import HERMES_DIR

    spec = importlib.util.spec_from_file_location("vcc_proofs_none_under_test", ROOT / "bench" / "proofs.py")
    proofs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proofs)
    path = tmp_path / "events.json"
    path.write_text(json.dumps(events), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", os.environ["HERMES_HOME"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(os.getcwd())
    rc = proofs.run_windows(argparse.Namespace(repo=str(ROOT), hermes_dir=str(HERMES_DIR), windows=str(path)))
    report = json.loads(capsys.readouterr().out)
    assert rc == 1 and report["windows"] == len(events) and report["windows_projected"] == 0
    assert no_llm == []


# --- commands started in the background
#
# The projector reads two result shapes of Hermes: the terminal tool's answer to a background start
# and the process tool's report of an exit. Here both are built by Hermes's own code, with no process
# spawned, and compared with the shapes the projector tests and bench/background.py use. A rewording
# in a later Hermes fails here.

def load_background():
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_background_under_test", ROOT / "bench" / "background.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hermes_registry():
    """Hermes's process registry module: ``terminal_backends`` from v0.23.6, ``tools`` before."""
    for name in ("terminal_backends.process_registry", "tools.process_registry"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(module, "ProcessSession") and hasattr(module, "ProcessRegistry"):
            return module
    pytest.skip("this Hermes has no process registry to build the results with")


def hermes_session(registry, sid, command, output="", exit_code=None):
    session = registry.ProcessSession(id=sid, command=command)
    session.pid = 4242
    session.output_buffer = output
    if exit_code is not None:
        session.exited, session.exit_code = True, exit_code
    return session


def hermes_start_result(monkeypatch, registry, sid, command, **flags):
    """What Hermes's terminal tool answers to a background start: its own function, with the spawn replaced."""
    try:
        background = importlib.import_module("tools.terminal_tool_background")
    except ImportError:
        pytest.skip("this Hermes has no tools.terminal_tool_background")
    spawn = getattr(background, "spawn_background_process", None)
    if not callable(spawn) or not hasattr(background, "_spawn"):
        pytest.skip("this Hermes starts background processes through other functions")
    monkeypatch.setattr(background, "_spawn", lambda *args, **kwargs: hermes_session(registry, sid, command))
    wanted = dict(command=command, env=None, env_type="local", effective_task_id="t", task_id="t", session_key="k",
                  workdir=None, cwd=os.path.expanduser("~"), effective_pty=False, cwd_key=None, notify_on_complete=False,
                  watch_patterns=None, approval_note=None, completion_output_chars=0, pty_disabled_reason=None,
                  heartbeat_seconds=0, persist_on_release=False, mounted_host=None, auto_backgrounded=False)
    wanted.update(flags)
    parameters = inspect.signature(spawn).parameters
    unknown = [name for name, parameter in parameters.items()
               if parameter.default is parameter.empty and name not in wanted
               and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)]
    if unknown or any(flag not in parameters for flag in flags):
        pytest.skip(f"spawn_background_process takes other arguments here: {unknown or sorted(flags)}")
    return json.loads(spawn(**{name: value for name, value in wanted.items() if name in parameters}))


def hermes_registry_with(registry, *sessions):
    """A registry of Hermes's own class holding ``sessions``, which no process stands behind."""
    try:
        instance = registry.ProcessRegistry()
        for session in sessions:
            (instance._finished if session.exited else instance._running)[session.id] = session
    except Exception as exc:  # another registry layout
        pytest.skip(f"cannot fill Hermes's process registry here: {type(exc).__name__}")
    return instance


def test_hermes_answers_a_background_start_in_the_shape_the_projector_reads(monkeypatch):
    import projector
    import transcripts

    registry, bench = hermes_registry(), load_background()
    sid, command = "proc_4dae56ca81f6", "pytest -q tests/"
    data = hermes_start_result(monkeypatch, registry, sid, command)
    expected = transcripts.background_started(sid)
    assert {key: data.get(key, "missing") for key in expected} == expected == bench.started(sid)
    assert bench.START_OUTPUT == projector._BACKGROUND_STARTED == data["output"]
    read = projector._result_from(json.dumps(data), projector.Limits(), projector._SHELL)
    assert (read.ok, read.status, read.started, read.session) == (True, "exit 0", True, sid)
    assert str(projector._outcome(read)) == f"started in the background ({sid})"


def test_hermes_answers_a_command_ending_in_an_ampersand_in_the_same_shape(monkeypatch):
    import projector
    import transcripts

    registry = hermes_registry()
    sid = "proc_4dae56ca81f6"
    data = hermes_start_result(monkeypatch, registry, sid, "sleep 5", auto_backgrounded=True)
    expected = transcripts.background_started(sid)
    assert {key: data.get(key, "missing") for key in expected} == expected
    assert projector._result_from(json.dumps(data), projector.Limits(), projector._SHELL).started


def test_hermes_reports_an_exit_in_the_shape_the_projector_reads():
    import projector
    import transcripts

    registry, bench = hermes_registry(), load_background()
    snapshot = getattr(registry.ProcessRegistry, "_exit_snapshot", None)
    if not callable(snapshot):
        pytest.skip("this Hermes has no ProcessRegistry._exit_snapshot")
    command, output = "pytest -q tests/", "3 failed, 45 passed\n"
    for code, final in ((1, "failed (exit 1)"), (0, "succeeded (exit 0)"), (137, "failed (exit 137)")):
        data = snapshot(hermes_session(registry, "proc_4dae56ca81f6", command, output, code), "exited")
        assert data == transcripts.process_exited(command, code, output) == bench.exited(command, code, output)
        assert "session_id" not in data  # the wait result names the command only
        read = projector._result_from(json.dumps(data), projector.Limits(), projector._PROCESS)
        assert (str(read.final), read.command, read.ok) == (final, command, code == 0)
    data = snapshot(hermes_session(registry, "proc_4dae56ca81f6", command, output, 1), "already_exited")
    assert data == transcripts.process_exited(command, 1, output, status="already_exited")
    assert projector._result_from(json.dumps(data), projector.Limits(), projector._PROCESS).final == projector._Run("failed", "exit 1")


def test_hermes_poll_wait_log_and_kill_of_an_exited_process_are_the_shapes_the_projector_reads():
    import projector
    import transcripts

    registry, bench = hermes_registry(), load_background()
    sid, command, output = "proc_4dae56ca81f6", "pytest -q tests/", "3 failed, 45 passed\n"
    instance = hermes_registry_with(registry, hermes_session(registry, sid, command, output, 1))
    try:
        reports = {"poll": instance.poll(sid), "wait": instance.wait(sid), "log": instance.read_log(sid),
                   "kill": instance.kill_process(sid)}
    except Exception as exc:
        pytest.skip(f"Hermes's registry cannot report on a session with no process here: {type(exc).__name__}")
    reports["poll"]["uptime_seconds"] = 7  # the one value that depends on the clock
    assert reports["poll"] == transcripts.process_polled(sid, command, output, 1) == bench.polled(sid, command, output, 1)
    assert reports["wait"] == transcripts.process_exited(command, 1, output)
    assert reports["log"] == transcripts.process_logged(sid, command, output.strip()) == bench.logged(sid, command, output.strip())
    assert reports["kill"] == transcripts.process_exited(command, 1, output, status="already_exited")
    finals = {action: str(projector._result_from(json.dumps(data), projector.Limits(), projector._PROCESS).final)
              for action, data in reports.items()}
    assert finals == {"poll": "failed (exit 1)", "wait": "failed (exit 1)", "log": "None", "kill": "failed (exit 1)"}


def test_hermes_wait_timeout_and_kill_of_a_running_process_are_the_shapes_the_projector_reads():
    import time

    import projector
    import transcripts

    class Pty:  # stands in for the terminal of the process: nothing is signalled
        def terminate(self, force=False):
            pass

    registry, bench = hermes_registry(), load_background()
    sid, command, output = "proc_9c01aa22bb33", "sleep 60", "collecting ..."
    session = hermes_session(registry, sid, command, output)
    session.pid, session.started_at, session._pty = None, time.time(), Pty()
    instance = hermes_registry_with(registry, session)
    try:
        running = instance.poll(sid)
        timeout = instance.wait(sid, timeout=1)
        killed = instance.kill_process(sid)
        after = instance.poll(sid)
    except Exception as exc:
        pytest.skip(f"Hermes's registry cannot report on a session with no process here: {type(exc).__name__}")
    limits = projector.Limits()

    def read(data):
        return projector._result_from(json.dumps(data), limits, projector._PROCESS)

    for report in (running, after):  # the clock, and the pid this session does not have (nothing may be signalled)
        assert report["pid"] is None
        report.update(uptime_seconds=7, pid=4242)
    assert running == transcripts.process_polled(sid, command, output) == bench.polled(sid, command, output)
    assert (read(running).final, read(running).ok) == (None, True)
    # The wait window ended: still running, by Hermes's own words, and nothing final for the projector.
    expected = transcripts.process_timed_out(command, output)
    assert {key: timeout.get(key) for key in ("status", "command", "output", "process_running")} == {
        key: expected[key] for key in ("status", "command", "output", "process_running")}
    assert set(timeout) == set(expected) == set(bench.timed_out(command, output))
    assert (read(timeout).final, read(timeout).ok, read(timeout).status) == (None, True, "ok")
    # The kill names no command and no exit code. The poll after it shows -15 and "killed".
    assert killed == transcripts.process_killed(sid, output) == bench.killed(sid, output)
    assert (read(killed).final, read(killed).ok) == (projector._KILLED, True)
    assert after == transcripts.process_polled(sid, command, output, -15, "killed") == bench.polled(sid, command, output, -15, "killed")
    assert (read(after).final, read(after).ok, read(after).status) == (projector._KILLED, True, "exit -15")


def test_a_background_command_is_summarised_from_hermes_own_results(monkeypatch, no_llm):
    """Hermes's own start and exit results, through ``compress()``: the failed command is listed as
    failed and is in Blocked under its own name, the one never asked about is listed as started."""
    import projector

    registry = hermes_registry()
    snapshot = getattr(registry.ProcessRegistry, "_exit_snapshot", None)
    if not callable(snapshot):
        pytest.skip("this Hermes has no ProcessRegistry._exit_snapshot")
    tests, build, server = "proc_4dae56ca81f6", "proc_9c01aa22bb33", "proc_777777777777"

    def start(cid, command, sid):
        return [assistant("", [call(cid, "terminal", command=command, background=True)]),
                result(cid, hermes_start_result(monkeypatch, registry, sid, command), "terminal")]

    def wait(cid, sid, command, output, code):
        report = snapshot(hermes_session(registry, sid, command, output, code), "exited")
        return [assistant("", [call(cid, "process_manage", action="wait", session_id=sid)]),
                result(cid, report, "process_manage")]

    turns = [user("Run the tests and the build in the background, and start the dev server."),
             *start("b1", "pytest -q tests/", tests), *start("b2", "make build", build),
             *start("b3", "python -m http.server 8123", server),
             *wait("w1", tests, "pytest -q tests/", "3 failed, 45 passed\n", 1),
             *wait("w2", build, "make build", "built\n", 0)]
    seen = spy_on_projector(monkeypatch)
    eng = make_engine(config={"context": {"vcc": {"fallback_to_llm": False}}})
    out = eng.compress(session(turns, long_session(12, output_chars=600), [user("what failed?")]), force=True)
    sections = projector.split_sections(summary_of(eng, out))[1]
    commands = projector._bullets(sections[projector.COMMANDS_HEADING])
    assert f"→ process_manage: `wait {tests}`" in sections[projector.LOG_HEADING]
    assert not any("pytest -q tests/" in fix for fix in projector._bullets(sections.get(projector.FIXES_HEADING, "")))
    assert eng._vcc_fallbacks == 0 and no_llm == []
    starts = [m["content"] for m in seen[0]["turns"] if m.get("tool_call_id") in ("b1", "b2", "b3")]
    if not any("Background process started" in content for content in starts):
        # Up to Hermes v0.23.2 the summary step is handed Hermes's one-line stub in place of an old
        # tool result. The start is then not there to recognise, and its exit 0 reads as the command's.
        # The failure that the wait reported has to be told all the same.
        assert hermes_archive() is None and all(content.startswith("[terminal] ran `") for content in starts)
        assert any(entry.startswith("`pytest -q tests/` — ") and "failed (exit 1)" in entry for entry in commands)
        return
    assert "`pytest -q tests/` — failed (exit 1)" in commands
    assert "`make build` — succeeded (exit 0)" in commands
    assert any(re.fullmatch(r"`python -m http\.server 8123` — started in the background \(proc_\w+\)", c) for c in commands)
    blocked = [b for b in projector._bullets(sections.get(projector.BLOCKED_HEADING, "")) if "pytest -q tests/" in b]
    assert len(blocked) == 1 and "terminal `pytest -q tests/` — ERROR exit 1: 3 failed, 45 passed" in blocked[0]


def test_hermes_still_answers_a_command_moved_to_the_background_mid_run_in_the_shape_the_projector_reads():
    """That answer is written inline in Hermes's terminal tool, so its text is what can be checked."""
    import projector
    from conftest import HERMES_DIR

    path = HERMES_DIR / "tools" / "terminal_tool.py"
    if not path.is_file():
        pytest.skip("this Hermes has no tools/terminal_tool.py")
    source = path.read_text(encoding="utf-8")
    assert '"status": "yielded_to_background", "session_id": result["yielded_session_id"]' in source
    assert '"exit_code": None, "error": None' in source
    bench = load_background()
    read = projector._result_from(json.dumps(bench.moved("proc_4dae56ca81f6", "collecting ...")), projector.Limits(),
                                  projector._SHELL)
    assert (read.ok, read.status, read.started, read.session) == (True, "ok", False, "proc_4dae56ca81f6")
    assert str(projector._outcome(read)) == "started in the background (proc_4dae56ca81f6)"


# ----------------------------------------------------------------------------- 0.6.0: the budget, Hermes's own limits

LOCAL_URL = "http://127.0.0.1:8080/v1"
HOSTED = dict(model="claude", context_length=98_304, base_url="https://api.anthropic.com", provider="anthropic")


def carried_chars(summary):
    """What a previous summary hands on: every section but the ones Hermes builds again at each compaction."""
    import projector

    preamble, sections = projector.split_sections(summary)
    return len(preamble) + sum(len(heading) + 1 + len(text) for heading, text in sections.items()
                               if heading not in projector._HERMES_LEAN_HEADINGS)


def test_the_budget_counts_what_the_previous_summary_carries(monkeypatch, no_llm):
    """Hermes scales the summary budget with the turns of one compaction. A small second compaction then
    had to fit the whole session's summary into the minimum (0.5.0)."""
    import projector

    eng = make_engine(config_context_length=98_304)
    few = long_session(6, output_chars=400)
    alone = eng._vcc_budget_chars(few)
    first = projector.project(long_session(150, output_chars=900), budget_chars=8_000)
    lean = "\n\n## User Messages (verbatim, newest first)\n" + "> x\n" * 3_000
    assert eng._vcc_budget_chars(few, first) == (alone // 4 + carried_chars(first) // 4) * 4
    assert eng._vcc_budget_chars(few, first + lean) == eng._vcc_budget_chars(few, first)  # rebuilt, not carried
    assert eng._vcc_budget_chars(few, "") == eng._vcc_budget_chars(few, None) == alone
    # Hermes's own ceiling (5% of the window) still holds, with and without a previous summary.
    ceiling = int(98_304 * 0.05) * 4
    many = long_session(300, output_chars=3000)
    assert eng._vcc_budget_chars(many) == eng._vcc_budget_chars(many, first) == ceiling
    assert eng._vcc_budget_chars(few, projector.project(many, budget_chars=30_000)) == ceiling

    # Through the engine: the budget the projector gets at a small second compaction.
    seen = spy_on_projector(monkeypatch)
    eng._previous_summary = first
    eng._generate_summary(few)
    assert seen[-1]["budget"] == (alone // 4 + carried_chars(first) // 4) * 4


@pytest.mark.parametrize("counter,value", [("_fallback_compression_streak", 2), ("_ineffective_compression_count", 1)],
                         ids=["the summary model failed twice", "the last compaction reclaimed too little"])
def test_hermes_does_not_skip_a_projection_to_save_a_model_call(no_llm, switch, counter, value):
    """Hermes skips the summary step in two cases to save a call to the summary model, and puts a static
    notice in its place. A projection calls no model."""
    messages = session(fix_the_build(), long_session(12, output_chars=200), [user("go on")])
    eng = make_engine()
    eng.update_model(model="qwen", context_length=98_304, base_url=LOCAL_URL, provider="custom")
    eng.tail_token_budget = 50
    setattr(eng, counter, value)
    out = eng.compress(copy.deepcopy(messages))  # not forced: Hermes skips only automatic compactions
    assert eng._vcc_runs == 1 and "## Detailed Session Log" in summary_of(eng, out) and no_llm == []

    # Where Hermes writes the summary, its own rules stand.
    switch(False)
    stock = make_engine()
    stock.update_model(**HOSTED)
    stock.tail_token_budget = 50
    setattr(stock, counter, value)
    out = stock.compress(copy.deepcopy(messages))
    assert stock._vcc_runs == 0 and stock._last_feasibility_skip is True and no_llm == []


def test_a_new_agent_reads_the_config_as_it_is_now(monkeypatch):
    """Hermes loads the plugin once per process and clones the engine for each agent. The clone kept the
    config of the first load, so an edit of config.yaml needed a restart; Hermes's own compressor does not."""
    import toggle

    now = {"compression": {"threshold_tokens": 60_000}, "context": {"vcc": {"cold_cache_prune": False}}}
    monkeypatch.setattr(toggle, "load_config", lambda: copy.deepcopy(now))
    import engine

    loaded = engine.VccEngine(config_context_length=98_304)
    assert loaded.clone_for_agent().threshold_tokens == 60_000
    now["compression"]["threshold_tokens"], now["context"]["vcc"]["cold_cache_prune"] = 50_000, True
    twin = loaded.clone_for_agent()
    assert twin.threshold_tokens == 50_000 and twin._vcc_options["cold_cache_prune"] is True
    assert twin.clone_for_agent().threshold_tokens == 50_000  # and a clone of a clone reads it too
    now["compression"]["threshold_tokens"] = 40_000
    assert twin.clone_for_agent().threshold_tokens == 40_000
    # An engine built with a config of its own (tests, the benchmark) hands on that one.
    given = engine.VccEngine(config={"compression": {"threshold_tokens": 55_000}}, config_context_length=98_304)
    assert given.clone_for_agent().threshold_tokens == 55_000


def run_hermes_feasibility_lowering(eng, aux_context):
    """What Hermes does at the start of a session when the summary model's window is under the trigger."""
    from unittest.mock import MagicMock  # the ways it tells the user about it differ between releases

    import agent.conversation_compression as conv

    agent = MagicMock(context_compressor=eng, model=eng.model, provider=eng.provider, base_url=eng.base_url)
    conv._lower_threshold_to_aux_context(agent, aux_model="small", aux_context=aux_context, aux_provider="custom",
                                         aux_base_url="http://aux.example/v1")


def test_hermes_feasibility_check_does_not_lower_the_trigger_of_an_engaged_engine(switch):
    """It writes the lowered trigger straight into the engine. 0.5.0 answered None for the ceiling and kept
    the lowered trigger: a local model with 262K compacted at the summary model's 64K."""
    eng = make_engine()
    eng.update_model(model="qwen", context_length=262_144, base_url=LOCAL_URL, provider="custom")
    before = (eng.threshold_tokens, eng.threshold_percent, eng.tail_token_budget)
    assert eng.should_compress(1) is False
    eng._record_compression_failure_cooldown(600, "host timeout")
    run_hermes_feasibility_lowering(eng, 65_536)
    assert eng.should_compress(100_000) is False
    assert (eng.threshold_tokens, eng.threshold_percent, eng.tail_token_budget) == before
    # The trigger is what was out of date, not who writes the summary: a real cooldown stays.
    assert eng.get_active_compression_failure_cooldown()["error"] == "host timeout"

    # Hermes's own summaries: its limit stands, and /vcc on takes it off again.
    switch(False)
    hosted = make_engine()
    hosted.update_model(**{**HOSTED, "context_length": 1_000_000})
    uncapped = hosted.threshold_tokens
    run_hermes_feasibility_lowering(hosted, 200_000)
    hosted.should_compress(1_000)
    assert hosted.threshold_tokens == 200_000 < uncapped
    switch(True)
    hosted.should_compress(1_000)
    assert hosted.threshold_tokens == uncapped
    switch(False)
    hosted.should_compress(1_000)
    assert hosted.threshold_tokens == 200_000


def test_vcc_on_ends_the_cooldown_of_the_summary_model(switch):
    """The summary model failed and Hermes waits before it tries again. A projection has nothing to wait for."""
    switch(False)
    eng = make_engine()
    eng.update_model(**HOSTED)
    eng._record_compression_failure_cooldown(600, "503 from the summary model")
    assert eng.get_active_compression_failure_cooldown()["error"] == "503 from the summary model"
    switch(True)
    # Hermes asks for the cooldown before it asks should_compress.
    assert eng.get_active_compression_failure_cooldown() is None
    assert eng.should_compress(90_000) is True
    # A cooldown recorded while vcc writes the summaries is Hermes's to end.
    eng._record_compression_failure_cooldown(600, "host timeout")
    assert eng.get_active_compression_failure_cooldown()["error"] == "host timeout"
    assert eng.should_compress(90_000) is False


class PauseStore:
    """The part of Hermes's session store that keeps the pause after a failed summary."""

    def __init__(self, **paused):
        self.paused = paused

    def get_compression_failure_cooldown(self, session):
        left = self.paused.get(session)
        return left and {"cooldown_until": time.time() + left, "remaining_seconds": left, "error": "503 from the summary model"}

    def clear_compression_failure_cooldown(self, session):
        self.paused.pop(session, None)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


def test_a_stored_cooldown_of_the_next_session_is_ended_too():
    """One engine can serve several sessions. The pause that a session has stored was ended for the first only."""
    store, eng = PauseStore(b=600, c=600), make_engine()
    for session_id in ("a", "b", "c"):
        eng.bind_session_state(store, session_id)
        assert eng.should_compress(90_000) is True, session_id
    assert store.paused == {}
    # One recorded while vcc writes the summaries is Hermes's to end, also after a visit to another session.
    eng._record_compression_failure_cooldown(600, "host timeout")
    store.paused["c"] = 600
    eng.bind_session_state(store, "a")
    eng.bind_session_state(store, "c")
    assert eng.should_compress(90_000) is False and store.paused == {"c": 600}


def test_every_override_takes_what_hermes_passes():
    """Hermes v1.0.8 passed should_compress_info() an argument that 0.4.5 did not take, and every request failed
    (issue 3). An override has to take each argument of the method it stands for."""
    import engine

    POSITIONAL, KEYWORD, ANY, NAMED = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,
                                       inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    checked, refused = 0, []
    for name, ours in vars(engine.VccEngine).items():
        stock = getattr(engine.ContextCompressor, name, None)
        if name == "__init__" or not inspect.isfunction(ours) or not inspect.isfunction(stock):
            continue
        checked += 1
        takes, passed = inspect.signature(ours).parameters, inspect.signature(stock).parameters
        kinds = {p.kind for p in takes.values()}
        for at, (arg, param) in enumerate(passed.items()):
            if param.kind == NAMED and arg not in takes and KEYWORD not in kinds:
                refused.append(f"{name}({arg}=...)")
            if param.kind == ANY and list(takes)[at:at + 1] != [arg] and not {POSITIONAL, KEYWORD} <= kinds:
                refused.append(f"{name}({arg})")
    assert checked >= 8 and refused == []


def test_vcc_on_ends_the_stored_cooldown_of_every_session_again(switch):
    """While vcc was off, the summary model failed in both sessions. The second one had been seen before that."""
    switch(True)
    store, eng = PauseStore(), make_engine()
    eng.update_model(**HOSTED)
    for on, paused, compresses in ((True, {}, True), (False, {"a": 600, "b": 600}, False), (True, None, True)):
        switch(on)
        store.paused = store.paused if paused is None else dict(paused)
        for session_id in ("a", "b"):
            eng.bind_session_state(store, session_id)
            assert eng.should_compress(90_000) is compresses, (on, session_id)
    assert store.paused == {}


@pytest.mark.parametrize("note", ["", "[Note: model was just switched from a to b via OpenRouter. Adjust your self-identification accordingly.]\n\n"])
def test_a_long_run_on_one_request_lists_it_once(no_llm, note):
    """Hermes puts a copy of the unfinished request behind each summary, with the note that came in front of it."""
    import projector

    def work():
        return [m for m in long_session(14, output_chars=600) if m["role"] != "user"]

    eng = make_engine()
    messages = session([user("Set up the repo."), assistant("Done.")], [user(note + "Get the parser green.")], work())
    for _ in range(4):
        messages = eng.compress(messages, force=True)
        told = projector.split_sections(summary_of(eng, messages))[1]
        assert told[projector.LOG_HEADING].count("user: Get the parser green.") == 1
        assert "just switched" not in told[projector.GOAL_HEADING] + told[projector.TASK_HEADING].partition(projector.GOAL_NOTE)[0]
        messages = messages + work()
    assert no_llm == []


def test_a_note_of_hermes_is_not_the_task_under_the_summary(no_llm):
    """The Webapp and the TUI store a model switch as a user row, and Hermes grounds the task in the newest one."""
    import projector

    switched = {**user("[System: The active model for this chat has changed to qwen via provider llama. From this point forward, use this "
                       "runtime metadata when answering questions about what model/provider is active.]"), "display_kind": "model_switch"}
    work = [m for m in long_session(12, output_chars=600) if m["role"] != "user"]
    eng = make_engine()
    out = eng.compress(session([switched, user("Get the build green."), assistant("On it.")], work[:12], [switched], work[12:],
                               [user("And then?")]), force=True)
    told = projector.split_sections(summary_of(eng, out))[1]
    assert "Get the build green." in told[projector.TASK_HEADING] and "active model" not in told[projector.TASK_HEADING]
    assert projector._goal_of(told) == "Get the build green." and no_llm == []


@pytest.mark.parametrize("lines", [40, 49, 64, 90])
def test_hermes_quotes_no_half_of_a_key_in_the_summary(no_llm, lines):
    """Hermes quotes the user's messages under the summary, each cut to 4,000 chars before its redactor sees it. A
    key block that lost its last line is not a secret to it any more."""
    armor = "-----{} RSA " + "PRIVATE KEY-----"
    key = f"{armor.format('BEGIN')}\n" + "\n".join(["MIIE" * 16] * lines) + f"\n{armor.format('END')}"
    work = [m for m in long_session(12, output_chars=600) if m["role"] != "user"]
    for text in ("Use this key for prod. " + "log line " * 110 + key, key + " log line" * 440, [{"type": "text", "text": "log line " * 110 + key}]):
        eng = make_engine()
        out = eng.compress(session([user("Set up the server."), assistant("Which key?"), {**user(""), "content": text}], work, [user("And then?")]),
                           force=True)
        summary = summary_of(eng, out)
        assert "MIIE" not in summary and "log line" in summary
    assert no_llm == []


@pytest.mark.parametrize("first, last", [
    ("-----BEGIN PGP {} BLOCK-----\n\n", "\n-----END PGP {} BLOCK-----"), ("PuTTY-User-Key-File-3: ssh-rsa\nPrivate" + "-Lines: 64\n", "\nPrivate-MAC: 00")])
def test_no_part_of_a_pgp_or_putty_key_is_in_the_summary(no_llm, cc, first, last):
    import random

    draw = random.Random(1)
    lines = ["QQ" + "".join(draw.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") for _ in range(62)) for _ in range(64)]
    key = first.format("PRIVATE " + "KEY") + "\n".join(lines) + last.format("PRIVATE " + "KEY")
    if re.search(r"QQ[A-Za-z0-9+/]{20}", cc._redact_compaction_text(key)):
        pytest.skip("the redactor of this Hermes does not know such a key")
    work = [m for m in long_session(12, output_chars=600) if m["role"] != "user"]
    for text in (key + " log line" * 440, "log line " * 110 + key):
        for rows in ([user(text)], terminal_turn("k", "cat key", text, 1)):
            eng = make_engine()
            out = eng.compress(session([user("Set up the server."), assistant("Which key?")], rows, work, [user("And then?")]), force=True)
            assert not re.search(r"QQ[A-Za-z0-9+/]{20}", summary_of(eng, out))
    assert no_llm == []


def test_a_summary_hermes_prepared_ahead_is_not_used_while_vcc_writes_them(switch):
    """Hermes (v0.23 and later) can write a summary ahead of the compaction with its summary model. After
    /vcc on the next compaction used that one."""
    state = object()
    switch(False)
    eng = make_engine()
    eng.update_model(**HOSTED)
    eng.prepared_compaction = state
    assert eng.prepared_compaction is state
    switch(True)
    assert eng.prepared_compaction is None and copy.copy(eng).prepared_compaction is None
    switch(False)
    assert eng.prepared_compaction is state
    assert make_engine().prepared_compaction is None


def test_vcc_on_after_hermes_prepared_a_summary_projects(monkeypatch, cc, switch):
    """The same through Hermes's own code: prepare at 88% of the trigger, then /vcc on, then compact."""
    prepared = pytest.importorskip("agent.prepared_compaction")
    from types import SimpleNamespace as NS

    from agent.model_metadata import estimate_messages_tokens_rough as estimate

    calls = []
    monkeypatch.setattr(cc, "call_llm", lambda *a, **k: calls.append(1) or NS(usage=None, choices=[NS(
        finish_reason="stop", message=NS(content="## Goal\nWRITTEN AHEAD\n\n## Completed Actions\n1. x\n" + "detail " * 200))]))
    switch(False)
    eng = make_engine(protect_first_n=3, protect_last_n=20)
    eng.update_model(**HOSTED)
    eng.prepared_compaction = prepared.PreparedCompaction()
    eng.bind_session_state(None, "s1")
    agent = NS(context_compressor=eng, compression_enabled=True, _persist_disabled=False, api_mode="chat_completions",
               platform="webui", _delegate_depth=0, model="claude", provider="anthropic", api_key="",
               base_url="https://api.anthropic.com")
    messages, tokens, thread = session([user("Audit the repository.")]), 0, None
    for i in range(400):
        messages += terminal_turn(f"c{i}", f"pytest -q {i}", f"line {i} of the log\n" * 100)
        tokens = 20_000 + estimate(messages)
        eng.update_from_response({"prompt_tokens": tokens, "completion_tokens": 5, "total_tokens": tokens + 5})
        thread = prepared.maybe_prepare(agent, messages, origin="tool-batch")
        if thread is not None:
            thread.join()
            break
        if eng.should_compress(tokens):
            break
    if thread is None:
        pytest.skip("this Hermes prepared nothing here")
    assert calls
    switch(True)
    text = summary_of(eng, eng.compress(messages, current_tokens=tokens))
    assert "WRITTEN AHEAD" not in text and "## Detailed Session Log" in text and eng._vcc_runs == 1


# ----------------------------------------------------------------------------- 0.6.0: redaction

KEY_WORDS = "RSA PRIVATE " + "KEY"  # in two parts, so no scanner takes this file for one that holds a key


def failed_with(text, call_id="mcp1"):
    return [assistant("", [call(call_id, "mcp_docs_get", url="https://x.example")]),
            result(call_id, {"error": text}, "mcp_docs_get")]


def test_a_quoted_key_marker_does_not_erase_the_summary(no_llm, cc):
    """Hermes masks everything from a BEGIN to the next END line of a private key. A failed result is printed
    in Blocked and again in the log: with an END and a BEGIN in its text, all that is between the two entries
    was masked as one key, headings included, and the next compaction took the rest for a foreign summary."""
    import projector

    poison = f"404 -----END {KEY_WORDS}----- see docs -----BEGIN {KEY_WORDS}-----"
    turns = ([user("Migrate the billing service. Never touch the prod database.")] + failed_with(poison)
             + terminal_turn("t1", "pytest -q tests/billing", "2 failed", 1) + [user("Use port 5433.")]
             + [assistant("", [call("w1", "write_file", path="/srv/app/billing/db.py")]),
                result("w1", {"bytes_written": 10}, "write_file")] + terminal_turn("t2", "git status", "clean"))
    eng = make_engine(config_context_length=98_304)
    eng._generate_summary(turns)
    first = eng._previous_summary
    eng._generate_summary([user("Now write the release notes.")] + terminal_turn("t3", "git log -1", "abc"))
    for summary in (first, eng._previous_summary):
        sections = projector.split_sections(summary)[1]
        assert "db.py" in sections[projector.FILES_HEADING] and "git status" in sections[projector.COMMANDS_HEADING]
        assert "user: Use port 5433." in sections[projector.LOG_HEADING]
        assert projector.LOG_MARKER in sections[projector.LOG_HEADING]
    assert eng._vcc_fallbacks == 0


def test_lines_are_redacted_one_by_one_only_when_redaction_would_join_them(cc):
    import engine

    redact, key = cc._redact_compaction_text, "sk-" + "a1B2c3D4e5F6g7H8" * 3
    plain = f"## Goal\nuse {key}\n\n## Blocked\n- none"
    assert engine._redact_lines(redact, plain) == redact(plain) and key not in engine._redact_lines(redact, plain)
    crossing = f"## Goal\nsee -----BEGIN {KEY_WORDS}-----\n\n## Commands Run\n- `make` {key}\n- -----END {KEY_WORDS}-----"
    assert "## Commands Run" not in redact(crossing)
    out = engine._redact_lines(redact, crossing)
    assert out.count("\n") == crossing.count("\n") and "## Commands Run\n- `make`" in out and key not in out


def test_a_key_in_a_foreign_summary_or_a_memory_note_is_masked_whole(monkeypatch, no_llm):
    """Only vcc's own summary is one entry per line. In another text a key block stands on lines of its own,
    and masked line by line its body would stay readable."""
    body = "MIIEowIBAAKCAQEAq7bZ1xKf\nV9s8Yw3kQm2Lr5Tn0PzXcJhG\n"
    block = f"-----BEGIN {KEY_WORDS}-----\n{body}-----END {KEY_WORDS}-----"
    seen = spy_on_projector(monkeypatch)
    eng = make_engine()
    eng._previous_summary = f"## Goal\nDeploy.\n\n## Critical Context\n{block}\nDone."
    eng._generate_summary([user("go on")] + terminal_turn("t1", "ls", "a"), memory_context=f"Key on file:\n{block}\nend of note")
    (call_,) = seen
    for text in (call_["kwargs"]["previous"], call_["kwargs"]["memory_context"], call_["body"], eng._previous_summary):
        assert "MIIEowIBAAKCAQEAq7bZ1xKf" not in text and "V9s8Yw3kQm2Lr5Tn0PzXcJhG" not in text
    assert "end of note" in call_["kwargs"]["memory_context"]


def test_the_projector_gets_hermes_redactor(monkeypatch, no_llm, cc):
    """It redacts before it cuts a text and before it compares commands, so the redactor must give the same
    result for a text it has already masked."""
    seen = spy_on_projector(monkeypatch)
    eng = make_engine()
    eng._generate_summary(fix_the_build())
    redact = seen[-1]["kwargs"]["limits"].redact
    token = "ghp_" + "aB3dE6gH9jK2mN5pQ8sT1vW4yZ7cF0hJ3kL6"
    for text in (f"GH_TOKEN={token} gh pr create --fill", f"curl -H 'Authorization: Bearer {token}' https://x.example",
                 "psql postgresql://app:hunter2secret@db/app -f migrate.sql", "make test"):
        once = redact(text)
        assert redact(once) == once == cc._redact_compaction_text(once)
        assert token not in once and "hunter2secret" not in once
    assert redact("make test") == "make test"


def test_the_engines_own_last_summary_is_not_redacted_again(monkeypatch, no_llm, cc):
    """It was redacted when it was written. A summary from anywhere else is redacted before it is read."""
    redacted, real = [], cc._redact_compaction_text
    monkeypatch.setattr(cc, "_redact_compaction_text", lambda text, *a, **k: redacted.append(text) or real(text, *a, **k))
    eng = make_engine(config_context_length=98_304)
    eng._generate_summary(fix_the_build() + long_session(40, output_chars=300))
    first = eng._previous_summary
    redacted.clear()
    eng._generate_summary([user("status?")] + terminal_turn("t9", "git status", "clean"))
    assert first not in redacted and eng._vcc_runs == 2
    other = make_engine(config_context_length=98_304)  # after a restart the summary comes from the session's rows
    other._previous_summary = first
    redacted.clear()
    other._generate_summary([user("status?")] + terminal_turn("t9", "git status", "clean"))
    assert first in redacted


# ----------------------------------------------------------------------------- 0.6.0: what the user said

def test_a_request_in_the_protected_head_reaches_the_projector(monkeypatch, no_llm):
    """Hermes keeps the first rows of a session out of the window. With the only request among them, a first
    summary said the session had no user-authored turns (0.5.0)."""
    import projector

    seen = spy_on_projector(monkeypatch)
    eng = make_engine()
    work = [row for i in range(30) for row in terminal_turn(f"c{i}", f"make target_{i}", "ok " * 300)]
    out = eng.compress(session([user("Audit the repo and report.")], work), force=True)
    (first,) = seen
    assert not any(row["role"] == "user" for row in first["turns"])
    assert [row["content"] for row in first["kwargs"]["head_requests"]] == ["Audit the repo and report."]
    sections = projector.split_sections(summary_of(eng, out))[1]
    assert "Audit the repo and report." in sections[projector.GOAL_HEADING]
    assert "Audit the repo and report." in sections[projector.TASK_HEADING]
    assert projector.NO_USER_TASK not in summary_of(eng, out)

    eng._generate_summary(work)  # a call with no scan of its own has no head
    assert list(seen[-1]["kwargs"]["head_requests"]) == []


def test_only_real_requests_of_the_head_are_handed_over(monkeypatch, no_llm):
    seen = spy_on_projector(monkeypatch)
    eng = make_engine(protect_first_n=4)
    marker = {"role": "user", "content": "[Runtime note: the terminal was restarted]", "_row_id": 5}
    monkeypatch.setattr(type(eng), "_is_synthetic_compression_user_turn",
                        staticmethod(lambda m: m.get("_row_id") == 5))
    work = [row for i in range(30) for row in terminal_turn(f"c{i}", f"make target_{i}", "ok " * 300)]
    eng.compress(session([user("First request."), marker, assistant("On it."), user("  ")], work), force=True)
    assert [row["content"] for row in seen[0]["kwargs"]["head_requests"]] == ["First request."]


def test_the_projector_gets_the_users_own_words(monkeypatch, no_llm, cc):
    """Hermes frames what a user sends during a turn (/steer), a request it restates after a compaction and
    a /skill turn. None of those frames are the user's words."""
    from agent.prompt_builder import format_steer_marker

    import engine

    seen = spy_on_projector(monkeypatch)
    make_engine()._generate_summary(fix_the_build())
    words = seen[-1]["kwargs"]["user_text"]
    steer = format_steer_marker("Use port 5433.\nNot 5432.")
    assert words(steer.lstrip()).strip() == "Use port 5433.\nNot 5432."
    assert words("Fix the login page." + steer).split() == "Fix the login page. Use port 5433. Not 5432.".split()
    assert words(steer.lstrip() + steer).count("Use port 5433.") == 2
    restated = cc._INFLIGHT_TASK_REPLAY_HEADER + "\n" + "  Fix the login page."
    assert words(restated) == "  Fix the login page."
    assert words(cc._INFLIGHT_TASK_REPLAY_HEADER + "\n" + restated) == "  Fix the login page."
    assert words(cc._INFLIGHT_TASK_REPLAY_HEADER + "\n" + steer.lstrip()).strip() == "Use port 5433.\nNot 5432."

    skill = ('[IMPORTANT: The user has invoked the "release-notes" skill, indicating they want you to follow its '
             "instructions. The full skill content is loaded below.]\n\n# Release notes\nRead the log first.\n\n"
             "The user has provided the following instruction alongside the skill invocation: for version 2.1")
    assert words(skill) == "/release-notes for version 2.1"
    assert words(skill.partition("\n\nThe user has provided")[0]) == "/release-notes"

    # Text that is not one of Hermes's frames stays as it is.
    for text in ("Fix the login page.", "", '[IMPORTANT: The "config" file is broken] please fix it',
                 f"What does {cc._INFLIGHT_TASK_REPLAY_HEADER} mean?", "[OUT-OF-BAND USER MESSAGE without an end]\nhello"):
        assert words(text) == text
    # And so does everything when Hermes's helpers are gone or fail.
    monkeypatch.delattr(cc, "_INFLIGHT_TASK_REPLAY_HEADER")
    monkeypatch.setattr(cc, "_typed_user_text", lambda text: 1 / 0, raising=False)
    assert engine._user_text(skill) == skill and engine._user_text(restated) == restated


def test_hermes_own_nudges_are_not_the_users_request(no_llm):
    import projector
    from agent.conversation_loop import _EMPTY_TOOL_RESPONSE_NUDGE as nudge

    eng = make_engine()
    out = eng._generate_summary([user("fix the login page")] + terminal_turn("a", "make", "ok") + [user(nudge)])
    ours = projector.split_sections(out)[1]
    assert eng._vcc_runs == 1 and nudge[:40] not in ours[projector.LOG_HEADING] + ours[projector.TASK_HEADING]
    assert "fix the login page" in ours[projector.TASK_HEADING]


# ----------------------------------------------------------------------------- 0.6.0: rows Hermes hands over incomplete

def test_calls_in_the_row_that_carries_the_summary_are_not_lost(monkeypatch, no_llm):
    """Hermes can merge the summary into the first row of the tail. When that is an assistant row with tool
    calls and no text, the next compaction takes the whole row for the old summary and drops its calls:
    their results then arrive with no call, so a failed command had no name."""
    seen = spy_on_projector(monkeypatch)
    eng = make_engine(protect_first_n=3, config_context_length=98_304)
    eng.tail_token_budget = 60
    rows = [user("Fix the build.")] + terminal_turn("k0", "ls", "a")
    for i in range(1, 20):
        rows += terminal_turn(f"k{i}", f"sed -n {i}p f", "x" * 400)
    rows += terminal_turn("k20", "make test", "E KeyError: 'x' " + "x" * 380, 1)  # becomes the first tail row
    out = eng.compress(session(rows, [assistant("One test fails. I will look at it.")]), force=True)
    (carrier,) = [m for m in out if eng._is_context_summary_message(m)]
    if not (carrier["role"] == "assistant" and carrier.get("tool_calls")):
        # This Hermes put the summary in a row of its own; build the row an older one leaves.
        at = out.index(carrier)
        if not out[at + 1].get("tool_calls"):
            pytest.skip("this Hermes keeps no tool call behind the summary")
        out[at:at + 2] = [{**out[at + 1], "content": carrier["content"],
                           **{k: v for k, v in carrier.items() if k.startswith("_") and k != "_row_id"}}]
        (carrier,) = [m for m in out if eng._is_context_summary_message(m)]
    ids = {tc["id"] for tc in carrier["tool_calls"]}
    out += [user("go on")] + terminal_turn("k30", "make test", "12 passed")
    for i in range(31, 45):
        out += terminal_turn(f"k{i}", f"sed -n {i}p f", "x" * 400)
    kept = copy.deepcopy(out)
    text = summary_of(eng, eng.compress(out + [assistant("All green."), user("thanks, next")], force=True))
    turns = seen[-1]["turns"]
    assert_tool_pairs_intact(turns)
    (row,) = [m for m in turns if ids & {tc["id"] for tc in m.get("tool_calls") or ()}]
    assert row["content"] == "" and out[:len(kept)] == kept  # the calls alone, and Hermes's own rows untouched
    # The projector can therefore pair the failed run with the later one that fixed it.
    assert "## Errors & Fixes\n" in text and "`make test`" in text.split("## Errors & Fixes\n")[1].split("\n## ")[0]


def stored_session(tmp_path, rows):
    """``rows`` in a Hermes session database of their own, and an engine bound to it as Hermes binds one."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # hermes_state is deprecated in v1.0; plugin engines are still given it
        import hermes_state

        db = hermes_state.SessionDB(tmp_path / "state.db")
        db.create_session("s1", "telegram")
        for m in rows:
            db.append_message("s1", m["role"], content=m.get("content"), tool_calls=m.get("tool_calls"),
                              tool_call_id=m.get("tool_call_id"), tool_name=m.get("tool_name"))
    eng = make_engine(config_context_length=98_304)
    eng.bind_session_state(session_db=db, session_id="s1")
    return db, eng


def test_refs_are_real_for_a_chat_loaded_without_row_ids(monkeypatch, no_llm, tmp_path):
    """The messaging gateway and the API server load a chat's history without row ids. Every log line then
    carried a position ([t12]) that no session_search call can open."""
    import projector

    seen = spy_on_projector(monkeypatch)
    db, eng = stored_session(tmp_path, fix_the_build() + long_session(30, output_chars=300))
    try:
        rows = db.get_messages_as_conversation("s1", repair_alternation=True)
        stored = {r["_row_id"]: r for r in db.get_messages_as_conversation("s1", include_row_ids=True)}
        assert rows and not any("_row_id" in r for r in rows) and all(r.get("message_uid") for r in rows)
        before = copy.deepcopy(rows)
        body = eng._generate_summary(rows)
        assert rows == before  # Hermes's rows are copied, never written to
        log = projector.split_sections(body)[1][projector.LOG_HEADING]
        assert re.search(r"(?m)^\[#\d+\]", log) and not re.search(r"(?m)^\[t\d+\]", log)
        for turn in seen[-1]["turns"]:
            assert stored[turn["_row_id"]]["message_uid"] == turn["message_uid"]
            assert projector.content_text(stored[turn["_row_id"]]["content"]) == projector.content_text(turn["content"])

        # Rows that have ids: the store is not read. A store that fails: the rows stay as they came.
        reads = []

        def broken(*args, **kwargs):
            reads.append(kwargs)
            raise RuntimeError("database is locked")

        monkeypatch.setattr(type(db), "get_messages_as_conversation", broken)
        if hasattr(eng, "_store_interface"):
            monkeypatch.setattr(eng, "_store_interface", broken)
        eng._generate_summary(fix_the_build())
        assert reads == [] and eng._vcc_fallbacks == 0
        eng._generate_summary(rows)
        assert reads and seen[-1]["turns"] == rows and eng._vcc_fallbacks == 0
    finally:
        db.close()


# ----------------------------------------------------------------------------- 0.6.0: config values

@pytest.mark.parametrize("value,expected", [("false", False), ("no", False), ("off", False), ("0", False), (0, False),
                                            (False, False), ("true", True), ("Yes", True), ("on", True), (1, True),
                                            (True, True), (None, None), ("maybe", None), ([], None), (2, None)])
def test_yes_or_no_options_read_words_as_words(value, expected):
    """bool("false") is True: a quoted "false" switched an option on. None here stands for the default."""
    import engine
    import toggle

    config = {"compression": {"abort_on_summary_failure": value},
              "context": {"vcc": {"fallback_to_llm": value, "only_local_models": value}}}
    options = engine._engine_options(config)
    assert options["fallback_to_llm"] is (True if expected is None else expected)
    assert options["only_local_models"] is bool(expected)
    assert toggle.config_default(config) is not options["only_local_models"]
    assert engine._compressor_kwargs(config)["abort_on_summary_failure"] is bool(expected)


def test_junk_in_the_config_gives_the_defaults_themselves():
    import engine

    junk = {key: "abc" for key in engine._DEFAULTS}
    assert engine._engine_options({"context": {"vcc": junk}}) == engine._engine_options({}) == engine._DEFAULTS
    junk = dict.fromkeys(("threshold", "protect_first_n", "protect_last_n", "target_ratio", "abort_on_summary_failure",
                          "model_thresholds", "threshold_tokens", "min_tail_user_messages", "proactive_prune_tokens",
                          "proactive_prune_min_result_chars", "proactive_prune_min_reclaim_tokens"), "abc")
    assert engine._compressor_kwargs({"compression": junk}) == engine._compressor_kwargs({})


def test_codex_models_get_the_trigger_hermes_gives_them(cc):
    """Hermes compacts gpt-5.4 and later on the Codex route at 85% of their 272K window, and tells the user so.
    A plugin engine is not told, so vcc compacted at 75%."""
    from types import SimpleNamespace

    from agent import agent_init

    codex = dict(model="gpt-5.5-codex", context_length=272_000, provider="openai-codex",
                 base_url="https://chatgpt.com/backend-api/codex")

    def stock_trigger(compression, runtime):
        agent = SimpleNamespace(model=runtime["model"], provider=runtime["provider"], quiet_mode=True)
        threshold, _ = agent_init._compression_threshold(agent, compression)
        stock = cc.ContextCompressor(model="m", config_context_length=272_000, quiet_mode=True, threshold_percent=threshold,
                                     model_thresholds=compression.get("model_thresholds", {}))
        stock.update_model(**runtime)
        return stock.threshold_tokens

    for compression in ({"threshold": 0.75}, {"threshold": 0.9}, {"threshold": 0.75, "codex_gpt55_autoraise": "false"},
                        {"threshold": 0.75, "model_thresholds": {"gpt-5.5": 0.8}}):
        eng = make_engine(config={"compression": compression})
        eng.update_model(**codex)
        assert eng.threshold_tokens == stock_trigger(compression, codex), compression
    eng = make_engine()
    eng.update_model(**codex)
    assert eng.threshold_tokens == int(272_000 * 0.85)
    # The raise is for that model on that route: another one gets its own trigger, and coming back works.
    for runtime in ({**codex, "provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"},
                    {**codex, "model": "gpt-4.1"}):
        eng.update_model(**runtime)
        assert eng.threshold_tokens == int(272_000 * 0.75)
    eng.update_model(**codex)
    assert eng.threshold_tokens == int(272_000 * 0.85)


def test_a_hermes_without_the_codex_rule_keeps_the_configured_trigger(monkeypatch):
    import agent.auxiliary_client as aux

    monkeypatch.delattr(aux, "_compression_threshold_for_model")
    eng = make_engine()
    eng.update_model(model="gpt-5.5-codex", context_length=272_000, provider="openai-codex")
    assert eng.threshold_tokens == int(272_000 * 0.75)


# ----------------------------------------------------------------------------- 0.6.0: what /vcc says

def test_vcc_status_says_what_the_last_summary_was(no_llm, switch, monkeypatch):
    import toggle

    monkeypatch.setattr(toggle, "_seen", {})
    monkeypatch.setattr(toggle, "load_config", lambda: {"context": {"engine": "vcc"}})
    assert toggle.handle("").endswith("Last vcc summary since Hermes started: none yet.")
    eng = make_engine()
    turns = fix_the_build()
    eng._generate_summary(turns)
    last = toggle.handle("").splitlines()[-1]
    assert last == (f"Last vcc summary since Hermes started: {len(turns)} messages into "
                    f"{len(eng._previous_summary):,} characters in {eng._vcc_last_ms} ms.")
    monkeypatch.setattr(importlib.import_module("engine").projector, "project", lambda *a, **k: 1 / 0)
    make_engine(config={"context": {"vcc": {"fallback_to_llm": False}}})._generate_summary(turns)
    assert toggle.handle("").splitlines()[-1] == "Last vcc summary since Hermes started: failed (ZeroDivisionError)."


def test_vcc_status_says_when_this_hermes_lacks_a_piece(switch, monkeypatch):
    import engine
    import toggle

    monkeypatch.setattr(toggle, "_seen", {})
    monkeypatch.setattr(toggle, "load_config", lambda: {"context": {"engine": "vcc"}})
    monkeypatch.setattr(engine, "_missing_seams", lambda: ["_something_renamed"])
    make_engine()
    text = toggle.handle("")
    assert text.startswith("vcc is NOT in use: this Hermes lacks _something_renamed,") and "always use vcc" not in text


@pytest.mark.parametrize("name", ["vcc", "hermes-vcc-engine"])
def test_the_command_and_the_engine_hermes_loads_share_what_was_seen(sandbox_home, tmp_path, name):
    """Hermes loads the engine by its registered name or by the plugin's folder name, and the command through
    its plugin manager. In a child process, so that the plugin is loaded the way a fresh Hermes loads it."""
    import subprocess
    import sys

    from conftest import HERMES_DIR

    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "hermes-vcc-engine").symlink_to(ROOT, target_is_directory=True)
    (tmp_path / "config.yaml").write_text(
        f"context:\n  engine: {name}\nplugins:\n  enabled: [hermes-vcc-engine]\n")
    code = (f"import os, sys; sys.path.insert(0, {str(ROOT / 'tests')!r}); import conftest\n"
            f"os.environ['HERMES_HOME'] = {str(tmp_path)!r}\n"
            "from transcripts import fix_the_build\n"
            "from hermes_cli.config import load_config_readonly\n"
            "from hermes_cli.plugins import get_plugin_command_handler\n"
            "from agent.agent_init import _select_context_engine\n"
            "eng = _select_context_engine(load_config_readonly())\n"
            "eng.update_model(model='m', context_length=98304)\n"
            "assert eng._generate_summary(fix_the_build())\n"
            "print(get_plugin_command_handler('vcc')(''))\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HERMES_AGENT_DIR=str(HERMES_DIR),
               HERMES_SITE_PACKAGES=os.pathsep.join(p for p in sys.path if p.endswith("site-packages")))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "Local models always use vcc." in done.stdout and "NOT in use" not in done.stdout
    assert f"Last vcc summary since Hermes started: {len(fix_the_build())} messages into" in done.stdout, done.stdout


def test_the_command_is_registered_in_hermes_plugin_host(monkeypatch):
    """With plugins.isolation: host Hermes runs the plugin in a process of its own. Asking there for the known
    commands loads the plugin a second time, which made the first load think /vcc exists already."""
    import importlib.util
    import sys

    import hermes_cli.plugins as plugins

    spec = importlib.util.spec_from_file_location("vcc_plugin_under_test", ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(plugins, "get_plugin_commands", lambda: {"vcc": {}})

    class Context:
        def __init__(self):
            self.commands = []

        def register_command(self, name, handler, **kwargs):
            self.commands.append(name)

    here, host = Context(), Context()
    module._register_command(here, print)
    monkeypatch.setenv("HERMES_PLUGIN_HOST_PROCESS", "1")
    module._register_command(host, print)
    assert here.commands == [] and host.commands == ["vcc"]
    # The idle hold tells Hermes's gate by its frame, which is in the other process.
    assert make_engine()._vcc_idle_compaction_status() == "NOT held (the plugin runs in Hermes's plugin host)"
    allowed = make_engine(config={"context": {"vcc": {"idle_compaction": True}}})
    assert allowed._vcc_idle_compaction_status() == "on"


# --- rows that hold more than the user's words, and the summary model's pause


def test_the_request_behind_a_notice_is_the_task(no_llm):
    """Hermes joins two user rows in a row. The task it names under the summary comes from the same row."""
    import projector

    notice = ("[IMPORTANT: Background process proc_4dae56ca81f6 exited (exit code 2).\nCommand: make lint\nOutput:\n3 lint errors]")
    batch = ("[IMPORTANT: 2 background processes completed. Treat these results as one batch.]\n\n" + notice + "\n\n"
             + notice.replace("proc_4dae56ca81f6", "proc_4dae56ca81f7").replace("make lint", "make docs"))
    for row, task in ((notice + "\n\nStop. Deploy the docs instead.", "Stop. Deploy the docs instead."), (batch, "Get the build green.")):
        eng = make_engine()
        work = [m for m in long_session(12, output_chars=600) if m["role"] != "user"]
        out = eng.compress(session([user("Get the build green."), assistant("On it."), user(row)], work, [user("And then?")]), force=True)
        told = projector.split_sections(summary_of(eng, out))[1]
        assert task in told[projector.TASK_HEADING] and "IMPORTANT" not in told[projector.TASK_HEADING]
        assert "`make lint` \u2014 failed (exit 2)" in told[projector.COMMANDS_HEADING]
    assert no_llm == []


def test_the_request_hermes_joined_to_a_sub_agents_report_is_the_task(no_llm):
    """The report has no end mark. Hermes notes in the row where it joined the two, and that note reaches vcc."""
    import projector

    report = ("[ASYNC DELEGATION COMPLETE \u2014 dlg_1]\nA background subagent you dispatched earlier has finished.\n\nOriginal goal: "
              "Audit the parser\nRole: leaf\nStatus: completed   Duration: 3s\n--- RESULT ---\nNothing found.")
    try:
        from session_rules.turns import _merge_consecutive_users
    except ImportError:  # before v0.23.3
        rows = [{**user(report + "\n\nLeave it [for now]."), "_merged_turn_prefix": report}]
    else:
        rows, repairs = _merge_consecutive_users([user(report), user("Leave it [for now].")])
        assert (len(rows), repairs) in ((1, 1), (2, 0))  # Hermes 1.1.1 leaves the two rows apart
    eng = make_engine()
    work = [m for m in long_session(12, output_chars=600) if m["role"] != "user"]
    out = eng.compress(session([user("Get the build green."), assistant("On it."), *rows], work, [user("And then?")]), force=True)
    told = projector.split_sections(summary_of(eng, out))[1]
    assert "'Leave it [for now].'" in told[projector.TASK_HEADING] and "DELEGATION" not in told[projector.TASK_HEADING]
    assert "\u2190 delegate_task ok: Audit the parser: Nothing found." in told[projector.LOG_HEADING]
    assert no_llm == []


@pytest.mark.parametrize("error, ends", [("429 from the summary model", True), ("session_split_failed: disk full", False)])
def test_a_new_agent_does_not_wait_for_the_summary_model(error, ends):
    """Hermes keeps the pause with the session. The check runs once: a later pause is the host's."""
    import time

    eng = make_engine()
    eng.update_model("m", 100_000, base_url="http://localhost:1/v1")
    eng._summary_failure_cooldown_until, eng._last_summary_error = time.monotonic() + 500, error
    assert eng.should_compress_info(99_000)[0] is ends
    eng._summary_failure_cooldown_until, eng._last_summary_error = time.monotonic() + 500, error
    assert eng.should_compress_info(99_000)[0] is False
