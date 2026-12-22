"""The /vcc switch: its state file and the command text. No Hermes needed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import toggle

LOCAL_ONLY = {"context": {"vcc": {"only_local_models": True}}}


@pytest.fixture(autouse=True)
def state_file(monkeypatch, tmp_path):
    path = tmp_path / toggle.STATE_FILE
    monkeypatch.setattr(toggle, "state_path", lambda: path)
    toggle._cache["entry"] = (None, None)
    monkeypatch.setattr(toggle, "_seen", {})
    return path


@pytest.fixture()
def config(monkeypatch):
    cfg: dict = {}
    monkeypatch.setattr(toggle, "load_config", lambda: cfg)
    return cfg


def test_no_file_means_the_config_decides(state_file):
    assert not state_file.exists() and toggle.hosted_override() is None
    assert toggle.hosted_mode({}) == (True, "config")
    assert toggle.hosted_mode(LOCAL_ONLY) == (False, "config")


@pytest.mark.parametrize("value", [True, False])
def test_switch_round_trip(state_file, value):
    toggle.set_hosted_override(value)
    assert toggle.hosted_override() is value
    assert toggle.hosted_mode(LOCAL_ONLY) == (value, "/vcc")
    toggle.set_hosted_override(None)
    assert not state_file.exists() and toggle.hosted_override() is None


def test_flipping_is_seen_at_once(state_file):
    for value in (True, False, True, False):
        toggle.set_hosted_override(value)
        assert toggle.hosted_override() is value


@pytest.mark.parametrize("junk", ["", "{", "[]", '{"hosted_models": "yes"}', '{"other": true}'])
def test_an_unreadable_file_leaves_it_to_the_config(state_file, junk):
    state_file.write_text(junk)
    assert toggle.hosted_override() is None


def test_write_is_atomic_and_leaves_no_temp_files(state_file):
    toggle.set_hosted_override(True)
    assert [p.name for p in state_file.parent.iterdir()] == [toggle.STATE_FILE]
    if sys.platform != "win32":
        # The plugin never calls chmod: the file is made by tempfile.mkstemp, which creates it 0600
        # on POSIX. Windows has no POSIX mode bits, so stat() has no 0600 to report there.
        assert state_file.stat().st_mode & 0o777 == 0o600


def test_status_without_arguments_changes_nothing(state_file, config):
    config.update(LOCAL_ONLY)
    text = toggle.handle("")
    assert "hosted models" in text and ": OFF (from config)" in text and "only_local_models: true" in text
    assert not state_file.exists()


@pytest.mark.parametrize("arg,value,word", [("on", True, "ON"), ("OFF", False, "OFF"), (" yes ", True, "ON")])
def test_on_and_off(state_file, config, arg, value, word):
    text = toggle.handle(arg)
    assert toggle.hosted_override() is value and f": {word} (set with /vcc)" in text


def test_default_clears_the_switch(state_file, config):
    config.update(LOCAL_ONLY)
    toggle.handle("on")
    text = toggle.handle("default")
    assert not state_file.exists() and ": OFF (from config)" in text


def test_unknown_argument_shows_usage_and_changes_nothing(state_file, config):
    toggle.handle("on")
    text = toggle.handle("sideways")
    assert text.startswith("Usage: /vcc") and toggle.hosted_override() is True


def test_hermes_session_keywords_are_accepted(config):
    # Hermes passes the session context to handlers that declare it; **kwargs takes it all.
    text = toggle.handle("off", source=object(), session_id="s", session_key="k", platform="webui")
    assert ": OFF (set with /vcc)" in text


def test_a_failed_save_says_so(monkeypatch, config):
    def boom(value):
        raise PermissionError("read-only")

    monkeypatch.setattr(toggle, "set_hosted_override", boom)
    assert "could not save" in toggle.handle("on") and toggle.hosted_override() is None


@pytest.mark.parametrize("engine", ["compressor", "VCC", "other", None])
def test_the_status_says_when_vcc_is_not_the_engine(config, engine):
    """An installed plugin whose engine is not selected answered "Local models always use vcc."."""
    config["context"] = {"engine": engine}
    first, second, *rest = toggle.handle("").splitlines()
    assert first.startswith(f"vcc is NOT in use: context.engine is {(engine or 'compressor')!r},")
    assert "hermes config set context.engine vcc" in first and "for hosted models" in rest[0]
    assert "always use vcc" not in toggle.handle("")


@pytest.mark.parametrize("engine", ["vcc", Path(toggle.__file__).parent.parent.name])
def test_the_status_of_a_selected_engine(config, engine):
    config["context"] = {"engine": engine}
    text = toggle.handle("")
    assert text.startswith("vcc for hosted models") and "Local models always use vcc." in text
    assert text.endswith("Last vcc summary since Hermes started: none yet.")


def test_what_was_seen_is_kept_per_profile(monkeypatch, config, tmp_path):
    config["context"] = {"engine": "vcc"}
    toggle.note(last="3 messages into 900 characters in 2 ms")
    assert toggle.handle("").endswith("started: 3 messages into 900 characters in 2 ms.")
    monkeypatch.setattr(toggle, "state_path", lambda: tmp_path / "other" / toggle.STATE_FILE)
    assert toggle.handle("").endswith("started: none yet.")


def test_two_profiles_checked_at_once_never_swap_their_switch(monkeypatch, tmp_path):
    """The key and the value were two entries of the cache: a check of another profile between the two reads
    answered with that profile's switch."""
    paths = {name: tmp_path / name / toggle.STATE_FILE for name in "ab"}
    now = {"profile": "a"}
    monkeypatch.setattr(toggle, "state_path", lambda: paths[now["profile"]])
    for name, value in (("b", False), ("a", True)):
        now["profile"] = name
        toggle.set_hosted_override(value)
    assert toggle.hosted_override() is True  # cached

    class Racing(dict):
        armed = True

        def __getitem__(self, key):
            value = super().__getitem__(key)
            if self.armed:  # the other thread runs right after the first read
                self.armed, now["profile"] = False, "b"
                assert toggle.hosted_override() is False
                now["profile"] = "a"
            return value

    monkeypatch.setattr(toggle, "_cache", Racing(toggle._cache))
    assert toggle.hosted_override() is True
