"""``vcc`` context engine: Hermes's own compressor with the summary LLM call swapped out.

Everything that is hard to get right stays Hermes's code: when to compact, which turns to
keep, tool-call/result pairing, the session-DB archive commit, cancellation and secret
redaction. The one thing replaced is ``_generate_summary``, the step that sends the
compacted turns to a model and waits for prose. Here it is a deterministic projection
that takes milliseconds (see ``projector.py``).

If this Hermes build doesn't look like the one the engine was written against, or the
projection fails for any reason, it hands the call back to the stock implementation.
Worst case you get the normal LLM summary, never a broken session.
"""

from __future__ import annotations

import inspect
import logging
import sys
import time
from typing import Any, Mapping, Optional

from agent.context_compressor import ContextCompressor

try:  # loaded as a package (Hermes plugin loader)
    from . import anchors, projector, toggle
except ImportError:  # loaded as a top-level module (tests, tooling)
    import anchors  # type: ignore[no-redef]
    import projector  # type: ignore[no-redef]
    import toggle  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

ENGINE_NAME = "vcc"

# Base-class pieces the override reuses. Checked once at construction; any missing one
# switches the engine to passthrough (stock LLM summaries) with a single warning.
_REQUIRED_METHODS = (
    "_generate_summary", "_compression_cancelled", "_ground_historical_task_snapshot",
    "_augment_summary_lean", "_validate_summary_user_provenance", "_with_summary_prefix",
    "_transcript_has_real_user_turn", "_is_synthetic_compression_user_turn",
    "_clear_compression_failure_cooldown", "_clear_terminal_summary_failures",
    "_reset_consecutive_overload_aborts", "_compute_summary_budget", "update_model",
)
_REQUIRED_FUNCS = (
    "_redact_compaction_text", "_reinject_pruned_skill_markers", "_collect_ghosted_skill_names",
    "_extract_pruned_skill_names", "_MAX_PRUNED_SKILL_MARKERS",
)

# Option defaults (``context.vcc`` in config.yaml).
_DEFAULTS: dict[str, Any] = {
    "budget_ratio": 0.06,        # summary budget as a share of the context window
    "min_budget_tokens": 1500,
    "max_budget_tokens": 8000,
    "fallback_to_llm": True,     # on an unexpected projection error, use the stock summary
    "fast_anchors": True,        # build Hermes's anchor index with anchors.py (same output, faster)
    "only_local_models": False,  # True: hosted models get the stock LLM summary unless /vcc on (toggle.py)
    "cold_cache_prune": False,   # True: let Hermes stub old tool results once the prompt cache has expired
    "idle_compaction": False,    # True: let Hermes compact an idle chat that is under the compaction threshold
}
_CHARS_PER_TOKEN = 4  # same rough ratio Hermes's own estimator uses

# anchors.build() must reproduce Hermes's anchor index byte for byte. It is checked against
# Hermes's builder once per process on an edge-case fixture and again on the first real
# compaction; any disagreement or error turns it off for the rest of the process.
_FAST_ANCHORS: dict[str, Any] = {"fixture_ok": None, "live_ok": False, "disabled": ""}


def _disable_fast_anchors(reason: str) -> None:
    if not _FAST_ANCHORS["disabled"]:
        _FAST_ANCHORS["disabled"] = reason
        logger.warning("vcc: fast anchor index off (%s); Hermes builds it as usual", reason)


# On every automatic compaction, and on /compress with no topic, Hermes passes a focus string it
# builds itself from the last three user turns ("Recent user focus:" and one "- <turn>" line each).
# It is written for the summary model. As a projector focus its words ("recent", "user", "with",
# "file" ...) mark a large share of the log as keep, and the budget fit then shortens or drops user
# turns and failed results to make room (bench/focus.py). So the projector gets a focus only for a
# topic someone typed. The hint is told apart by its fixed opening text, taken from Hermes's own
# function once per process, so the wording cannot drift from the Hermes that is running.
_AUTO_FOCUS: dict[str, Optional[str]] = {"prefix": None}  # None: not asked yet; "": shape unknown
_AUTO_FOCUS_PROBE = "vccprobe"


def _auto_focus_prefix() -> str:
    """What Hermes writes before the first user turn of its automatic focus hint, or "" if unknown.

    Hermes is asked for the hint of one probe turn, and everything before the probe is the prefix
    (today a header line and the first bullet). Only a prefix with text and a line break in it is
    accepted: a typed topic would have to repeat Hermes's header line to start with it, whereas an
    empty or one-word prefix would match typed topics and drop them. With an unknown shape every
    focus string is used as a typed topic, which is what 0.4.5 did.
    """
    prefix = _AUTO_FOCUS["prefix"]
    if prefix is None:
        prefix = ""
        try:
            derive = getattr(ContextCompressor, "_derive_auto_focus_topic", None)
            hint = derive([{"role": "user", "content": _AUTO_FOCUS_PROBE}]) if callable(derive) else None
            if isinstance(hint, str) and hint.endswith(_AUTO_FOCUS_PROBE) and hint.count(_AUTO_FOCUS_PROBE) == 1:
                head = hint[: -len(_AUTO_FOCUS_PROBE)]
                if head.strip() and "\n" in head:
                    prefix = head
            if callable(derive) and not prefix:
                logger.warning("vcc: Hermes's automatic focus hint has a shape this engine does not know; "
                               "it will be used as a typed /compress topic")
        except Exception as exc:  # never the reason a compaction fails
            logger.warning("vcc: could not read Hermes's automatic focus hint (%s: %s); "
                           "it will be used as a typed /compress topic", type(exc).__name__, exc)
        _AUTO_FOCUS["prefix"] = prefix
    return prefix


def _typed_focus(focus_topic: Optional[str]) -> Optional[str]:
    """``focus_topic`` when someone typed it, None when it is Hermes's automatic hint."""
    if not isinstance(focus_topic, str) or not focus_topic:
        return focus_topic
    prefix = _auto_focus_prefix()
    return None if prefix and focus_topic.startswith(prefix) else focus_topic


# Hermes protects the first messages of a session at the first compaction only. At the second they
# are in the window, in front of the previous summary's place, and so in front of turns that are
# newer than that summary. The projector has to be told which turns are older than the summary, or
# it logs them after it and keeps a Goal that is not the first request. From the third compaction
# on, the rows in front of the summary are rows Hermes carried in the tail, which are newer than it.
# Row ids cannot tell the two apart: Hermes's session database gives every row a compaction keeps a
# new, higher id. So the engine goes by what it saw itself: the head rows of a transcript that had
# no summary in it yet (_vcc_first_head), found again in front of the one summary at the very next
# compaction. After a restart that memory is gone and the order stays as it was before this.
_TAIL_MARKER = "_compaction_tail"  # Hermes sets it on every row it carries in the tail
_SCAN_ARGS = ("messages", "compress_start", "compress_end", "turns_to_summarize")
_OLDER_ROWS: dict[str, Any] = {"warned": False, "error": ""}  # the first failure of that step in this process


def _row_print(message: Any) -> tuple:
    """What identifies a head row at the next compaction: role, call ids, and a user turn's text.

    Tool output and assistant text are left out: Hermes may shorten them in place between compactions."""
    if not isinstance(message, Mapping):
        return (None,)
    role = message.get("role")
    calls = tuple(tc.get("id") for tc in message.get("tool_calls") or () if isinstance(tc, Mapping))
    text = projector.content_text(message.get("content")) if role == "user" else ""
    return (role, calls, message.get("tool_call_id"), text)


def _section(cfg: Mapping[str, Any], *path: str) -> Mapping[str, Any]:
    node: Any = cfg
    for key in path:
        node = node.get(key) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else {}


def _num(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return min(hi, max(lo, number))


def _int(value: Any, default: int, lo: int, hi: int = 1_000_000_000) -> int:
    """Hermes's strict integer parsing (bool and fractional floats fall back), then clamped."""
    if isinstance(value, bool):
        number = default
    elif isinstance(value, int):
        number = value
    elif isinstance(value, float):
        number = int(value) if value.is_integer() else default
    else:
        try:
            number = int(str(value).strip())
        except (TypeError, ValueError):
            number = default
    return min(hi, max(lo, number))


def _compressor_kwargs(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Map ``compression:`` to ContextCompressor kwargs.

    Hermes doesn't pass its compression settings to plugin engines, so read the same keys
    it reads for the built-in compressor and default them the same way.
    """
    comp = _section(cfg, "compression")
    cap = comp.get("threshold_tokens")
    try:
        cap = int(cap) if cap is not None and int(cap) > 0 else None
    except (TypeError, ValueError):
        cap = None
    thresholds = {}
    for key, value in _section(comp, "model_thresholds").items():
        try:
            thresholds[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return {
        "threshold_percent": _num(comp.get("threshold", 0.75), 0.75, 0.05, 0.98),
        "protect_first_n": int(_num(comp.get("protect_first_n", 3), 3, 0, 50)),
        "protect_last_n": int(_num(comp.get("protect_last_n", 20), 20, 1, 500)),
        "summary_target_ratio": _num(comp.get("target_ratio", 0.20), 0.20, 0.10, 0.80),
        "abort_on_summary_failure": bool(comp.get("abort_on_summary_failure", False)),
        "model_thresholds": thresholds,
        "threshold_tokens_cap": cap,
        "min_tail_user_messages": int(_num(comp.get("min_tail_user_messages", 1), 1, 1, 20)),
        "tail_mode": str(comp.get("tail_mode", "lean")).strip().lower() or "lean",
        # Opt-in proactive tool-result pruning (0 = off), same keys and floors as Hermes.
        "proactive_prune_tokens": _int(comp.get("proactive_prune_tokens", 0), 0, 0),
        "proactive_prune_min_result_chars": _int(comp.get("proactive_prune_min_result_chars", 8000), 8000, 200),
        "proactive_prune_min_reclaim_tokens": _int(comp.get("proactive_prune_min_reclaim_tokens", 4096), 4096, 0),
    }


def _engine_options(cfg: Mapping[str, Any]) -> dict[str, Any]:
    raw = _section(cfg, "context", "vcc")
    return {
        "budget_ratio": _num(raw.get("budget_ratio", _DEFAULTS["budget_ratio"]), _DEFAULTS["budget_ratio"], 0.01, 0.30),
        "min_budget_tokens": int(_num(raw.get("min_budget_tokens", _DEFAULTS["min_budget_tokens"]),
                                      _DEFAULTS["min_budget_tokens"], 300, 50_000)),
        "max_budget_tokens": int(_num(raw.get("max_budget_tokens", _DEFAULTS["max_budget_tokens"]),
                                      _DEFAULTS["max_budget_tokens"], 500, 100_000)),
        "fallback_to_llm": bool(raw.get("fallback_to_llm", _DEFAULTS["fallback_to_llm"])),
        "fast_anchors": bool(raw.get("fast_anchors", _DEFAULTS["fast_anchors"])),
        "only_local_models": bool(raw.get("only_local_models", _DEFAULTS["only_local_models"])),
        # Strict on purpose: this option lets Hermes rewrite context, so only a real YAML true turns it
        # on. With bool() the string "false" would.
        "cold_cache_prune": raw.get("cold_cache_prune", _DEFAULTS["cold_cache_prune"]) is True,
        "idle_compaction": raw.get("idle_compaction", _DEFAULTS["idle_compaction"]) is True,
    }


# Hermes v0.23.3 and later compact a chat while it sits idle: once the keep-alive requests for its
# prompt cache are used up, or when the idle chat is released, from half of the compaction threshold
# on. Hermes has no setting for it and never asks should_compress(). The one thing its gate asks the
# compressor that the engine can answer is "are you in a failure cooldown?", and it asks from one
# function. The engine answers yes to that caller only, and only while the chat is under its own
# threshold, so Hermes never starts the compaction (VccEngine.get_active_compression_failure_cooldown).
# The caller is recognised by module and function name, which is not an API: _idle_gate() runs that
# function on a probe to see that it still asks for the cooldown itself and still stops on a yes, and
# the engine status and a warning say so when it does not.
_IDLE_GATE_MODULE = "agent.prompt_cache_lifecycle.edge"
_IDLE_GATE_FUNC = "_compressor_blocked"
_COOLDOWN_METHOD = "get_active_compression_failure_cooldown"
_IDLE_HOLD = {"reason": "vcc: idle compaction held below the compaction threshold"}
_IDLE_GATE: dict[str, Any] = {"state": None, "warned": False}  # once per process, like _FAST_ANCHORS


def _tokens(value: Any) -> int:
    """A token count Hermes stored, or 0 when it is not an int (a bool is not a count)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _idle_gate(load: bool = False) -> str:
    """Whether Hermes's idle-compaction gate is the one the hold knows.

    ``present``: the gate function exists, asks the compressor for its cooldown itself and stops on
    a yes, so the hold works. ``changed``: Hermes has the module and any of that no longer holds: the
    hold does nothing. ``absent``: this Hermes has no such module (before v0.23.3), so there is no
    idle compaction to hold. ``not loaded``: Hermes has not imported the module in this process, and
    nothing can be claimed before it has. ``load=True`` imports it to find out; the cooldown call
    itself never imports. The verdict is kept for the process."""
    if _IDLE_GATE["state"] is not None:
        return _IDLE_GATE["state"]
    edge = sys.modules.get(_IDLE_GATE_MODULE)
    if edge is None:
        if not load:
            return "not loaded"
        try:
            import importlib

            edge = importlib.import_module(_IDLE_GATE_MODULE)
        except ImportError as exc:
            if getattr(exc, "name", None) in (_IDLE_GATE_MODULE, _IDLE_GATE_MODULE.rpartition(".")[0]):
                _IDLE_GATE["state"] = "absent"
                return "absent"
            return "not loaded"  # the module is there and something it imports is not: Hermes's to report
        except Exception:
            return "not loaded"
    _IDLE_GATE["state"] = "present" if _idle_gate_answers(edge) else "changed"
    return _IDLE_GATE["state"]


def _idle_gate_answers(edge: Any) -> bool:
    """Run Hermes's gate function on a probe compressor: it must ask for the cooldown from its own
    frame (that is how the hold recognises it), stop on a cooldown and pass without one."""
    from types import SimpleNamespace

    gate = getattr(edge, _IDLE_GATE_FUNC, None)
    if not callable(gate):
        return False
    callers = []

    class _Probe:
        awaiting_real_usage_after_compression = False

        def __init__(self, answer: Any) -> None:
            self.answer = answer

    def cooldown(self: Any, *args: Any, **kwargs: Any) -> Any:
        caller = sys._getframe(1)
        callers.append((caller.f_code.co_name, caller.f_globals.get("__name__")))
        return self.answer

    setattr(_Probe, _COOLDOWN_METHOD, cooldown)
    try:
        stopped = gate(SimpleNamespace(context_compressor=_Probe(dict(_IDLE_HOLD))))
        passed = gate(SimpleNamespace(context_compressor=_Probe(None)))
    except Exception:
        return False
    return bool(stopped) and not passed and callers == [(_IDLE_GATE_FUNC, _IDLE_GATE_MODULE)] * 2


_UNKNOWN_SUMMARY_ARGUMENTS = {"warned": False}


def _warn_unknown_summary_arguments(positional: int, names: list[str], to_hermes: bool) -> None:
    if not _UNKNOWN_SUMMARY_ARGUMENTS["warned"]:
        _UNKNOWN_SUMMARY_ARGUMENTS["warned"] = True
        logger.warning("vcc: this Hermes passes the summary step arguments the engine does not know (%s); %s "
                       "until the plugin is updated",
                       ", ".join([*names, *([f"{positional} positional"] if positional else [])]),
                       "those summaries are Hermes's own" if to_hermes
                       else "they are ignored (context.vcc.fallback_to_llm is off)")


def _warn_idle_gate_changed() -> None:
    if not _IDLE_GATE["warned"]:
        _IDLE_GATE["warned"] = True
        logger.warning("vcc: this Hermes's idle-compaction gate is not the one the engine knows (%s.%s); "
                       "idle compaction is NOT held back until the plugin is updated",
                       _IDLE_GATE_MODULE, _IDLE_GATE_FUNC)


# Only network endpoints can be local models. Any other scheme is a bridge to a hosted model that
# merely runs on this machine: process://claude-subscription-... drives the Claude Code CLI, and
# Hermes's rule would call its dot-less "host" an unqualified LAN name.
_NETWORK_SCHEMES = ("http", "https", "ws", "wss")


def _is_local_endpoint(base_url: Any) -> bool:
    """Hermes's own rule (loopback, LAN, link-local, ``.local`` and Tailscale hosts are local), for
    network endpoints only."""
    url = str(base_url or "").strip()
    scheme = url.split("://", 1)[0].lower() if "://" in url else ""
    if scheme and scheme not in _NETWORK_SCHEMES:
        return False
    try:
        from agent.model_metadata import is_local_endpoint
    except Exception:  # a Hermes without the helper: keep projecting, as without the option
        return True
    return bool(is_local_endpoint(url))


def _implied_max_tokens(provider: Any, base_url: Any, model: Any = None) -> Optional[int]:
    """The output reservation Hermes gives its own compressor when the agent sets none.

    Hermes asks the provider profile with the model name too, so it is passed along."""
    try:
        from types import SimpleNamespace

        from agent.agent_init import _compressor_max_tokens

        return _compressor_max_tokens(
            SimpleNamespace(max_tokens=None, provider=provider, base_url=base_url, model=model))
    except Exception:  # an older or newer Hermes without the helper: no reservation, as before
        return None


def _accepted_kwargs(func: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The keyword arguments ``func`` takes. Hermes before v0.23.3 has no cold_cache or turn_start."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return {k: v for k, v in kwargs.items() if k in params and params[k].kind in named}


def _missing_seams() -> list[str]:
    import agent.context_compressor as cc
    missing = [m for m in _REQUIRED_METHODS if not callable(getattr(ContextCompressor, m, None))]
    missing += [f for f in _REQUIRED_FUNCS if not hasattr(cc, f)]
    try:
        from agent.conversation_compression import _raise_if_stale_attempt  # noqa: F401
    except ImportError:
        missing.append("conversation_compression._raise_if_stale_attempt")
    try:
        from agent.auxiliary_client import AuxiliaryExplicitCancellation  # noqa: F401
    except ImportError:
        missing.append("auxiliary_client.AuxiliaryExplicitCancellation")
    return missing


class VccEngine(ContextCompressor):
    """ContextCompressor whose summaries are deterministic projections instead of LLM output."""

    def __init__(self, *, config: Optional[Mapping[str, Any]] = None, **overrides: Any) -> None:
        cfg = toggle.load_config() if config is None else config
        kwargs = _compressor_kwargs(cfg)
        kwargs.update(overrides)
        kwargs.setdefault("quiet_mode", True)
        super().__init__(model=kwargs.pop("model", ""), **kwargs)
        self._vcc_config = cfg
        self._vcc_options = _engine_options(cfg)
        self._vcc_overrides = dict(overrides)
        self._vcc_last_ms: Optional[float] = None
        self._vcc_runs = 0
        self._vcc_fallbacks = 0
        self._vcc_remote_passes = 0
        self._vcc_models_seen = 0
        self._vcc_idle_holds = 0  # times Hermes's idle gate was answered with the hold (it asks every pass)
        self._vcc_older_turns = 0  # turns projected as older than the previous summary at the last projection
        missing = _missing_seams()
        self._vcc_passthrough = bool(missing)
        if missing:
            logger.warning(
                "vcc: this Hermes build lacks %s; using stock LLM summaries until the plugin is updated",
                ", ".join(missing),
            )

    @property
    def name(self) -> str:
        return ENGINE_NAME

    # The summariser model never runs while this engine projects, so its context window must
    # not cap our trigger (the session-start feasibility probe installs it). When Hermes writes the
    # summary (passthrough, or a remote chat model under only_local_models), the stock rule applies.
    @property
    def _aux_context_ceiling(self) -> Optional[int]:
        return None if self._vcc_engaged() else getattr(self, "_vcc_aux_ceiling", None)

    @_aux_context_ceiling.setter
    def _aux_context_ceiling(self, value: Optional[int]) -> None:
        self._vcc_aux_ceiling = value

    def _vcc_engaged(self) -> bool:
        """Whether this engine writes the summary now, or Hermes's stock LLM summary does.

        A local model always gets vcc. A hosted one gets it when ``/vcc on`` is set, or, without a
        ``/vcc`` switch, unless ``only_local_models`` is on (see ``toggle.py``)."""
        if getattr(self, "_vcc_passthrough", False):  # a Hermes build missing a seam: Hermes summarises
            return False
        options = getattr(self, "_vcc_options", None)  # unset while ContextCompressor.__init__ runs
        if not options:
            return True
        return _is_local_endpoint(getattr(self, "base_url", "")) or self._vcc_hosted()[0]

    def _vcc_hosted(self) -> tuple[bool, str]:
        """``(hosted models get vcc?, "/vcc" or "config")``: the switch if set, else not ``only_local_models``."""
        override = toggle.hosted_override()
        if override is None:
            return not self._vcc_options["only_local_models"], "config"
        return override, "/vcc"

    def _vcc_sync_trigger(self) -> None:
        """Re-derive the trigger when ``/vcc`` flipped who writes the summary since it was computed.

        The summariser's window caps the trigger only while Hermes summarises (``_aux_context_ceiling``),
        and Hermes applies that cap when it computes the trigger, so a flip mid-session recomputes it the
        way ``update_model`` does."""
        engaged = self._vcc_engaged()
        last = getattr(self, "_vcc_trigger_engaged", None)
        self._vcc_trigger_engaged = engaged
        if last is None or last == engaged:
            return
        try:
            self._base_threshold_percent, self.threshold_percent, self.threshold_tokens = self._derive_trigger(
                self.model, self.context_length, self.provider)
            self._apply_threshold_tokens_cap()
            self._tail_token_budget = None  # lean mode recalibrates from the new trigger
        except Exception as exc:  # an older Hermes: the next update_model() recomputes it
            logger.debug("vcc: could not recompute the trigger after /vcc (%s)", exc)

    def should_compress_info(self, *args: Any, **kwargs: Any) -> tuple[bool, Optional[str]]:
        self._vcc_sync_trigger()
        return super().should_compress_info(*args, **kwargs)

    def clone_for_agent(self) -> "VccEngine":
        # A fresh instance per agent: no shared mutable state, nothing deepcopy could trip on.
        return type(self)(config=self._vcc_config, **self._vcc_overrides)

    def update_model(self, model: str, context_length: int, *args: Any, **kwargs: Any) -> None:
        # Hermes builds its own compressor with max_tokens=_compressor_max_tokens(agent) but
        # configures a plugin engine through update_model() without it, so the trigger ignored the
        # output reservation. The agent isn't visible here, so apply the part of that rule that
        # update_model's own arguments decide (native Gemini reserves 65,535 output tokens), once,
        # when the stock compressor fixes its reservation too: at the first call.
        if not self._vcc_models_seen and self.max_tokens is None and kwargs.get("max_tokens") is None:
            names = ("base_url", "api_key", "provider", "api_mode")
            given = dict(zip(names, args)) | {k: kwargs[k] for k in names if k in kwargs}
            implied = _implied_max_tokens(given.get("provider", ""), given.get("base_url", ""), model)
            if implied is not None:
                kwargs["max_tokens"] = implied
        self._vcc_models_seen += 1
        super().update_model(model, context_length, *args, **kwargs)
        self._vcc_trigger_engaged = self._vcc_engaged()  # the mode this trigger was computed for

    def prune_tool_results_only(self, messages: list[dict[str, Any]], current_tokens: Optional[int] = None,
                                **kwargs: Any) -> tuple[list[dict[str, Any]], int]:
        """Hermes's tool-result prune, only when the user asked for one.

        Hermes calls this between compactions and replaces old tool results with one-line stubs. It
        has two triggers. The token trigger (``compression.proactive_prune_tokens``) is off unless the
        user sets it. The cold-cache trigger (Hermes v0.23.3 and later) fires whenever the provider's
        prompt cache has expired or the model was switched; Hermes has no setting for it and passes
        ``cold_cache=True`` by itself. Here it needs ``context.vcc.cold_cache_prune: true``.

        With neither switch on, this returns the input list itself and 0, which every Hermes caller
        reads as "nothing pruned": no row is rewritten and no archive file is written. ``**kwargs``
        keeps the signature open on purpose: Hermes passes ``cold_cache`` and ``turn_start`` only to an
        engine whose signature takes them, and ``turn_start`` is what keeps the running turn whole when
        a prune is on. Only the arguments the installed Hermes knows are forwarded.
        """
        cold_allowed = (getattr(self, "_vcc_options", None) or {}).get("cold_cache_prune") is True
        try:
            warm_on = int(getattr(self, "proactive_prune_tokens", 0) or 0) > 0
        except (TypeError, ValueError):
            warm_on = False
        stock = getattr(super(), "prune_tool_results_only", None)
        if not callable(stock) or not (cold_allowed or warm_on):
            return messages, 0
        if not cold_allowed:
            kwargs["cold_cache"] = False  # set, not dropped: a changed Hermes default cannot turn it on
        return stock(messages, current_tokens, **_accepted_kwargs(stock, kwargs))

    def get_active_compression_failure_cooldown(self, *args: Any, **kwargs: Any) -> Any:
        """Hermes's cooldown state, except for one caller: its idle-compaction gate.

        Hermes v0.23.3 and later compact an idle chat from half of the compaction threshold on (see
        ``_IDLE_GATE_MODULE`` above). Unless ``context.vcc.idle_compaction: true`` is set, that gate is
        told the compressor is in a cooldown while the chat is under its own threshold, so Hermes
        claims no compaction and none of its pipeline starts: no summary, no rewrite, no reset of the
        stored token count, no evicted agent. The chat is measured as Hermes's next-turn trigger measures
        it (agent/usage_anchor.py): the last prompt plus the last reply, which is part of the next
        prompt (``last_prompt_tokens + last_completion_tokens``, each counted only when it is an int).
        At or above the threshold the gate gets the real answer: the next message would compact there
        anyway, and so it does when the probe finds the gate changed (``_idle_gate``). Every other caller
        always gets the real answer,
        and so does every caller on a Hermes without that gate. Keep-alive requests are not affected:
        the engine has no say in them."""
        options = getattr(self, "_vcc_options", None)  # unset while ContextCompressor.__init__ runs
        if options and not options["idle_compaction"]:
            try:
                caller = sys._getframe(1)
                from_idle_gate = (caller.f_code.co_name == _IDLE_GATE_FUNC
                                  and caller.f_globals.get("__name__") == _IDLE_GATE_MODULE)
                used = 0
                if from_idle_gate:  # every other caller pays for the frame check alone
                    used = _tokens(self.last_prompt_tokens) + _tokens(getattr(self, "last_completion_tokens", 0))
                under = from_idle_gate and used < (self.threshold_tokens or 0)
            except Exception:  # no frame to read or an odd threshold: the real answer
                from_idle_gate = under = False
            # The probe runs once per process, from the gate's own call if nothing ran it before. A gate
            # it finds changed gets the real answer: the hold could break it (it may read fields of a
            # real cooldown state that the hold does not have), and the status says nothing is held.
            gate = _idle_gate() if under or not from_idle_gate else None
            if under and gate == "present":
                self._vcc_idle_holds += 1
                if self._vcc_idle_holds == 1:
                    logger.info("vcc: Hermes's idle compaction is held for this chat (%s tokens with the last "
                                "reply, threshold %s); context.vcc.idle_compaction: true allows it",
                                used, self.threshold_tokens)
                return dict(_IDLE_HOLD)
            if gate == "changed":
                _warn_idle_gate_changed()
        stock = getattr(super(), _COOLDOWN_METHOD, None)
        return stock(*args, **kwargs) if callable(stock) else None

    def _vcc_idle_compaction_status(self) -> str:
        """``on`` (Hermes's behaviour), ``held``, or why there is nothing to hold or the hold does nothing."""
        if self._vcc_options["idle_compaction"]:
            return "on"
        gate = _idle_gate(load=True)
        if gate == "changed":
            _warn_idle_gate_changed()
            return "NOT held (Hermes changed its idle gate)"
        if gate == "absent":
            return "none in this Hermes"
        return "held" if gate == "present" else "unknown (Hermes's idle gate could not be loaded)"

    def get_status(self) -> dict[str, Any]:
        status = super().get_status()
        hosted_on, hosted_source = self._vcc_hosted()
        status.update({
            "vcc_passthrough": self._vcc_passthrough,
            "vcc_runs": self._vcc_runs,
            "vcc_fallbacks": self._vcc_fallbacks,
            "vcc_remote_passes": self._vcc_remote_passes,
            "vcc_engaged": self._vcc_engaged(),
            "vcc_model_local": _is_local_endpoint(getattr(self, "base_url", "")),
            "vcc_hosted_models": "on" if hosted_on else "off",
            "vcc_hosted_source": hosted_source,
            "vcc_cold_cache_prune": "on" if self._vcc_options["cold_cache_prune"] else "off",
            "vcc_idle_compaction": self._vcc_idle_compaction_status(),
            "vcc_idle_holds": self._vcc_idle_holds,
            # Turns placed in front of the previous summary at the last projection, or why the step
            # that finds them failed in this process (the order is then that of 0.4.5).
            "vcc_older_turns": (f"error ({_OLDER_ROWS['error']})" if _OLDER_ROWS["error"]
                                else getattr(self, "_vcc_older_turns", 0)),
            "vcc_last_ms": self._vcc_last_ms,
            "vcc_fast_anchors": (
                "off (config)" if not self._vcc_options["fast_anchors"]
                else f"off ({_FAST_ANCHORS['disabled']})" if _FAST_ANCHORS["disabled"]
                else "on" if _FAST_ANCHORS["live_ok"] else "pending first check"
            ),
        })
        return status

    def _vcc_fast_anchor_section(self, cc: Any, summary: str, turns: list[dict[str, Any]]) -> Optional[str]:
        """Hermes's anchor section for ``turns``, built faster. ``None`` leaves it to Hermes."""
        state = _FAST_ANCHORS
        if not self._vcc_options["fast_anchors"] or state["disabled"]:
            return None
        if getattr(self, "tail_mode", "lean") != "lean":
            return None  # Hermes adds no lean sections in legacy mode
        try:
            if state["fixture_ok"] is None:
                state["fixture_ok"] = anchors.verify(cc)
                if not state["fixture_ok"]:
                    _disable_fast_anchors("self-check against Hermes's builder failed")
                    return None
            if cc._LEAN_ANCHOR_HEADING in summary:
                return None  # Hermes would skip the section, so must we
            fast = anchors.build(turns, cc)
            if not state["live_ok"]:
                if fast != cc._build_anchor_index(turns):
                    _disable_fast_anchors("differed from Hermes's builder on a real compaction")
                    return None
                state["live_ok"] = True
            return fast or None
        except Exception as exc:  # the optimization must never be the reason a compaction fails
            _disable_fast_anchors(f"{type(exc).__name__}: {exc}")
            return None

    # ------------------------------------------------------------------ turns older than the summary

    def _scan_window_handoffs(self, *args: Any, **kwargs: Any) -> Any:
        """Hermes's scan, returned unchanged. On the way the engine notes which leading turns of the
        window are older than the previous summary (see ``_TAIL_MARKER`` above).

        Not one of ``_REQUIRED_METHODS``: a Hermes without this method never calls it, and with
        another signature or result shape nothing is noted, which keeps the order of 0.4.5."""
        scan = super()._scan_window_handoffs(*args, **kwargs)
        try:
            self._vcc_older_rows = self._vcc_find_older_rows(scan, dict(zip(_SCAN_ARGS, args)) | kwargs)
        except Exception as exc:  # never the reason a compaction fails
            self._vcc_older_rows = None
            reason = f"{type(exc).__name__}: {exc}"
            _OLDER_ROWS["error"] = _OLDER_ROWS["error"] or reason
            if not _OLDER_ROWS["warned"]:  # once per process, like the other warnings of this module
                _OLDER_ROWS["warned"] = True
                logger.warning("vcc: could not tell which turns are older than the previous summary (%s); "
                               "they are logged after it, as in 0.4.5", reason)
        return scan

    def _vcc_find_older_rows(self, scan: Any, given: Mapping[str, Any]) -> Optional[list[Any]]:
        """The leading rows of the window that are older than the previous summary, or None.

        Every check has to hold; otherwise all turns are projected as newer than the summary."""
        messages, start = given.get("messages"), given.get("compress_start")
        turns = getattr(scan, "turns_to_summarize", None)
        indices = getattr(scan, "summary_indices", None)
        if not (isinstance(messages, list) and type(start) is int and isinstance(turns, list)
                and isinstance(indices, (set, frozenset))):
            return None
        count = getattr(self, "compression_count", None)
        if type(count) is not int:
            return None
        if not indices:
            # No summary anywhere in the transcript: its first compaction. The rows Hermes protects
            # now are in front of everything this compaction summarises.
            first = 1 if messages and isinstance(messages[0], Mapping) and messages[0].get("role") == "system" else 0
            head = messages[first:start]
            self._vcc_first_head = (count, [_row_print(m) for m in head]) if head else None
            return None
        remembered = getattr(self, "_vcc_first_head", None)
        if remembered is None or len(indices) != 1:
            return None
        seen_at, prints = remembered
        (summary_idx,) = indices
        if count != seen_at + 1 or type(summary_idx) is not int or not start <= summary_idx < len(messages):
            return None  # only the compaction right after the one that saw the head
        lead = messages[start:summary_idx][:len(prints)]
        if len(lead) != len(prints) or turns[:len(lead)] != lead:
            return None
        if any(not isinstance(m, Mapping) or m.get(_TAIL_MARKER) for m in lead):
            return None  # a row Hermes carried in the tail is newer than the summary
        if [_row_print(m) for m in lead] != prints:
            return None
        opener = lead[0]
        if not (opener.get("role") == "user" and self._vcc_is_real_user(opener)
                and projector.content_text(opener.get("content")).strip()):
            return None  # the head has to open with a real user turn: the session's first request
        return list(lead)

    # ------------------------------------------------------------------ summary override

    def _vcc_budget_chars(self, turns: list[dict[str, Any]]) -> int:
        opts = self._vcc_options
        window = int(getattr(self, "context_length", 0) or 0)
        by_window = int(window * opts["budget_ratio"]) if window > 0 else opts["max_budget_tokens"]
        by_content = self._compute_summary_budget(turns)  # Hermes's own content-scaled budget
        tokens = min(by_window, by_content, opts["max_budget_tokens"])
        return max(opts["min_budget_tokens"], tokens) * _CHARS_PER_TOKEN

    def _vcc_is_real_user(self, message: Mapping[str, Any]) -> bool:
        try:
            return not self._is_synthetic_compression_user_turn(message)
        except Exception:
            return True

    def _generate_summary(
        self,
        turns_to_summarize: list[dict[str, Any]],
        focus_topic: Optional[str] = None,
        memory_context: str = "",
        bypass_cooldown: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[str]:
        # What the scan noted is for the one summary that follows it; taken here so it cannot be left over
        # for a later call without a scan of its own (the benchmark makes such calls). Hermes's prepared
        # pass scans its own copy first. A scan whose compaction adopts a prepared summary leaves it set
        # until the next scan replaces it.
        older_rows, self._vcc_older_rows = getattr(self, "_vcc_older_rows", None), None
        # An argument this engine does not know: Hermes's own summary takes it, unless LLM summaries are
        # off (fallback_to_llm: false), in which case the projection runs without it.
        unknown = bool(args or kwargs) and self._vcc_options["fallback_to_llm"]
        if args or kwargs:
            _warn_unknown_summary_arguments(len(args), sorted(kwargs), unknown)
        if self._vcc_passthrough or unknown:
            return super()._generate_summary(turns_to_summarize, focus_topic, memory_context, bypass_cooldown,
                                             *args, **kwargs)
        if not self._vcc_engaged():
            self._vcc_remote_passes += 1
            logger.info("vcc: the chat model (%s) is not local; using the stock LLM summary (%s)",
                        getattr(self, "provider", "") or "unknown provider",
                        "/vcc off" if self._vcc_hosted()[1] == "/vcc" else "context.vcc.only_local_models")
            return super()._generate_summary(turns_to_summarize, focus_topic, memory_context, bypass_cooldown)

        import agent.context_compressor as cc
        from agent.auxiliary_client import AuxiliaryExplicitCancellation
        from agent.conversation_compression import _raise_if_stale_attempt

        if self._compression_cancelled():
            raise AuxiliaryExplicitCancellation()
        started = time.perf_counter()
        try:
            previous = self._previous_summary or ""
            pruned_skills = list(dict.fromkeys(
                cc._collect_ghosted_skill_names(turns_to_summarize)
                + cc._extract_pruned_skill_names(previous)
            ))[: cc._MAX_PRUNED_SKILL_MARKERS]
            has_user_turn = getattr(self, "_summary_has_user_turn", None)
            if has_user_turn is None:
                has_user_turn = self._transcript_has_real_user_turn(turns_to_summarize)

            # Equality, not identity: Hermes's prepared pass hands this method a deep copy of the turns.
            older = len(older_rows) if (older_rows and previous
                                        and turns_to_summarize[:len(older_rows)] == older_rows) else 0
            redacted_previous = cc._redact_compaction_text(previous) if previous else None
            # What the projector takes as older, which can be 0 where ``older`` is not (a previous
            # summary that is not one of vcc's, a tool call and its result on two sides of the split).
            used = projector.older_turns_used(turns_to_summarize, older, redacted_previous)

            body = projector.project(
                turns_to_summarize,
                budget_chars=self._vcc_budget_chars(turns_to_summarize),
                session_id=getattr(self, "_session_id", "") or "",
                previous=redacted_previous,
                is_real_user=self._vcc_is_real_user,
                focus=_typed_focus(focus_topic),  # Hermes's automatic hint is not a topic
                memory_context=memory_context,
                older_turns=older,
            )
            if not has_user_turn:
                body = _force_no_user_task(body)

            # Same post-processing, same order, as ContextCompressor._generate_summary, with one change.
            # Hermes grounds the task snapshot in the newest user turn of the window. At the second
            # compaction the window opens with the head rows, which are older than the previous summary,
            # so with no newer user turn Hermes names the session's first request even where the previous
            # summary named a later one. When the projector merged its own previous summary and that
            # summary named a request, the snapshot is grounded in the newer turns only: their newest
            # user turn when there is one (what Hermes writes too), else the previous summary's request,
            # which the projector carried. Otherwise Hermes grounds it as always. This stays right
            # whatever Hermes does here later: it is only ever given turns newer than that request.
            summary = cc._redact_compaction_text(body)
            summary = cc._reinject_pruned_skill_markers(summary, pruned_skills)
            task_turns = turns_to_summarize[used:] if used and _names_a_request(redacted_previous) else turns_to_summarize
            summary = self._ground_historical_task_snapshot(summary, task_turns)
            anchor_section = self._vcc_fast_anchor_section(cc, summary, turns_to_summarize)
            if anchor_section:
                # _augment_summary_lean skips any section whose heading is already present, so
                # this replaces only Hermes's slow anchor scan; the rest is still its own code.
                summary += cc._redact_compaction_text(anchor_section)
            summary = self._augment_summary_lean(summary, turns_to_summarize)
            self._validate_summary_user_provenance(summary, has_user_turn)
        except AuxiliaryExplicitCancellation:
            raise
        except Exception as exc:
            self._vcc_fallbacks += 1
            if not self._vcc_options["fallback_to_llm"]:
                logger.warning("vcc: projection failed (%s); fallback disabled, no summary this pass", exc)
                return None
            logger.warning("vcc: projection failed (%s: %s); using the stock LLM summary for this pass",
                           type(exc).__name__, exc)
            return super()._generate_summary(turns_to_summarize, focus_topic, memory_context, bypass_cooldown)

        # A detached stale attempt must not publish onto shared compressor state.
        _raise_if_stale_attempt(self)
        record_success = getattr(self, "_record_summary_success", None)
        if callable(record_success):  # Hermes's own bookkeeping for a healthy summary (v0.22.6 and later)
            record_success(summary)
        else:  # the same steps, for a Hermes that has them inline
            self._previous_summary = summary
            self._clear_compression_failure_cooldown()
            self._summary_model_fallen_back = False
            self._last_summary_error = None
            self._clear_terminal_summary_failures()
            self._reset_consecutive_overload_aborts()

        self._vcc_runs += 1
        self._vcc_older_turns = used  # set only for a summary that was used, not one the fallback replaced
        self._vcc_last_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info("vcc: projected %d turns into %d chars in %.1f ms (no LLM call)",
                    len(turns_to_summarize), len(summary), self._vcc_last_ms)
        return self._with_summary_prefix(summary)


def _names_a_request(summary: Optional[str]) -> bool:
    """Whether ``summary``'s task snapshot names a request (not empty, not Hermes's no-user sentinel)."""
    if not summary:
        return False
    task = projector.split_sections(summary)[1].get(projector.TASK_HEADING, "").strip()
    return bool(task) and task != projector.NO_USER_TASK


def _force_no_user_task(body: str) -> str:
    """With no user-authored turn anywhere, the task section must be Hermes's exact sentinel."""
    preamble, sections = projector.split_sections(body)
    sections[projector.TASK_HEADING] = projector.NO_USER_TASK
    parts = [preamble] if preamble else []
    parts += [f"{heading}\n{text}".rstrip() for heading, text in sections.items()]
    return "\n\n".join(parts)
