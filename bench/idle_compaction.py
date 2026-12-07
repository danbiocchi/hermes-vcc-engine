"""Whether Hermes compacts an idle chat that is under its compaction threshold, measured on Hermes's
own gateway path with no model, no network and no private data.

Hermes v0.23.3 and later keep a chat's prompt cache warm while the chat is idle (up to three
keep-alive requests per user message) and then, or when the gateway releases the idle chat, compact
it if its context is at least half of the compaction threshold. Hermes has no setting for that. The
engine holds it while the chat is under its own threshold, unless ``context.vcc.idle_compaction:
true`` is set (``vcc/engine.py``, ``get_active_compression_failure_cooldown``). This script counts
what happens to one generated chat with the hold and without it.

What runs is Hermes's code: a real ``SessionStore`` and ``state.db`` in a throwaway ``HERMES_HOME``
that holds a generated transcript of 134 rows, a real ``AIAgent`` as the chat's cached agent (a
priced Anthropic route, platform ``discord``) whose context engine Hermes loads from a copy of this
checkout as an installed plugin, the real keep-alive controller, and then the gateway's own methods:
the housekeeping pass that claims the cache edge, the job that runs the claim through the
``/compress`` pipeline with a temporary agent, the commit to the session store and the eviction of
the cached agent; for the release cases, the gateway's idle sweep.

What stands in for the rest: the provider client is an object in this process that answers a
keep-alive with a cache read (no socket is opened: every connect and name lookup is refused in this
process, and each attempt is counted), the gateway runner is built without its ``__init__``, as
Hermes's own gateway tests build it, its route lookup returns the priced route, and the clock is
moved forward by hand and the keep-alive timers are run by hand instead of waiting for them.

Cases, each on a new chat of ``--tokens`` context tokens with ``compression.threshold_tokens:
--threshold`` and ``prompt_caching.cache_ttl: --cache-ttl``:

* ``held``: the default. Three keep-alives, then three housekeeping passes.
* ``held_at_release``: the default. No keep-alive yet; the gateway releases the agent as idle.
* ``compress_after_hold``: the default, then ``/compress`` through the gateway's own function.
* ``at_threshold``: the default, with the context at the threshold: the hold steps aside.
* ``hermes_alone``: ``context.vcc.idle_compaction: true``, which is Hermes's own behaviour.
* ``hermes_alone_at_release``: the same at the release.

For a checkout from before the hold (``--repo <older checkout>``) every case is Hermes alone.

    ~/.hermes/tools/python-*/bin/python3 -I bench/idle_compaction.py
    ~/.hermes/tools/python-*/bin/python3 -I bench/idle_compaction.py --tokens 250000 --threshold 400000 --cache-ttl 1h

For each case the report has what Hermes decided, the keep-alive requests sent, the compactions
started, the calls that reached the engine's ``compress`` and its prune hook (with the compaction
held, Hermes claims its cold-cache offload once the cache window is over, and that ends in the
hook), and the session before and after: rows, chars, transcript hash, stored token count, cached
agent, stored failure cooldown, archive files, warnings and errors.

Exit code 1 when a held case changed anything about the session, started a compaction or logged a
warning or an error, when any case tried to open a connection, when ``/compress`` did not work
after a hold, or when Hermes alone did not compact (then this script no longer measures the thing it
is for). On a Hermes without the idle compaction it says so and exits 0. Hermes v0.23.3 compacts an
idle chat only on a 1-hour cache: use ``--cache-ttl 1h`` there. The script uses internals of Hermes
v0.23.6; on a later Hermes that moved them it stops with the error instead of a count.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import shutil
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

BENCH = Path(__file__).resolve().parent
MODEL = "claude-opus-4-7"
ROUTE = {"provider": "anthropic", "api_mode": "anthropic_messages", "base_url": "https://api.anthropic.com"}
NOT_A_KEY = "sandbox-not-a-key"
HELD_CASES = ("held", "held_at_release", "compress_after_hold")
CASES = HELD_CASES + ("at_threshold", "hermes_alone", "hermes_alone_at_release")
SNAPSHOT_FIELDS = ("session_id", "rows", "chars", "transcript_sha256", "stored_prompt_tokens", "agent_cached",
                   "failure_cooldown", "archive_files")


def _load_bench():
    """``bench/bench.py`` as a module: its throwaway ``HERMES_HOME`` is reused."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vcc_bench_setup", BENCH / "bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transcript() -> list[dict]:
    """134 generated rows: 22 requests, each with two commands and their output, and a closing exchange."""
    rows: list[dict] = []
    n = 0
    for turn in range(22):
        rows.append({"role": "user", "content": f"Step {turn}: build stage {turn} and tell me what failed. " + "detail " * 40})
        for step in range(2):
            n += 1
            call_id = f"call_{n}"
            arguments = json.dumps({"command": f"make stage{turn}_{step}"})
            rows.append({"role": "assistant", "content": f"Running stage {turn}.{step}.",
                         "tool_calls": [{"id": call_id, "type": "function",
                                         "function": {"name": "terminal", "arguments": arguments}}]})
            output = "\n".join(f"line {i} of stage {turn}.{step}: compiling module_{i}.c ok" for i in range(110))
            rows.append({"role": "tool", "tool_call_id": call_id, "name": "terminal",
                         "content": json.dumps({"output": output, "exit_code": 0 if n % 5 else 2, "error": None})})
        rows.append({"role": "assistant", "content": f"Stage {turn} finished. " + "note " * 60})
    rows.append({"role": "user", "content": "And the last one?"})
    rows.append({"role": "assistant", "content": "All stages are built."})
    return rows


class Sandbox:
    """Process-wide stand-ins: no network, a clock that can be moved, a record of what Hermes logs."""

    def __init__(self) -> None:
        self.refused: list[str] = []
        self.records: list[tuple[int, str, str]] = []
        self.offset = 0.0
        self._real_time = time.time

    def install(self) -> None:
        sandbox = self

        def refuse_connect(sock, address, *args, **kwargs):
            sandbox.refused.append(f"connect {address!r}")
            raise ConnectionRefusedError("bench/idle_compaction.py opens no connection")

        def refuse_lookup(host, *args, **kwargs):
            sandbox.refused.append(f"lookup {host!r}")
            raise socket.gaierror("bench/idle_compaction.py looks up no name")

        socket.socket.connect = refuse_connect
        socket.socket.connect_ex = refuse_connect
        socket.getaddrinfo = refuse_lookup
        socket.gethostbyname = refuse_lookup
        for key in list(os.environ):  # no credential or endpoint of the caller reaches Hermes's route lookup
            if key.endswith(("_API_KEY", "_BASE_URL", "_TOKEN")) or key.startswith("HERMES_SESSION"):
                del os.environ[key]
        os.environ["ANTHROPIC_API_KEY"] = NOT_A_KEY
        time.time = lambda: sandbox._real_time() + sandbox.offset

        class Capture(logging.Handler):
            def emit(self, record):
                try:
                    text = record.getMessage()
                except Exception:
                    text = str(record.msg)
                sandbox.records.append((record.levelno, record.name, text))

        logging.getLogger().addHandler(Capture())
        logging.getLogger().setLevel(logging.INFO)

    def problems(self, since: int) -> list[str]:
        return [f"{logging.getLevelName(level)} {name}: {text[:200]}"
                for level, name, text in self.records[since:] if level >= logging.WARNING]

    def logged(self, needle: str, since: int) -> int:
        return sum(1 for _level, _name, text in self.records[since:] if needle in text)


def install_plugin(repo: Path, home: Path, threshold: int, cache_ttl: str, idle_compaction: bool) -> None:
    """This checkout as an installed plugin of the throwaway home, and the config that selects it."""
    plugin = home / "plugins" / "hermes-vcc-engine"
    if not plugin.is_dir():
        plugin.mkdir(parents=True)
        for name in ("__init__.py", "plugin.yaml"):
            shutil.copy(repo / name, plugin / name)
        shutil.copytree(repo / "vcc", plugin / "vcc", ignore=shutil.ignore_patterns("__pycache__"))
    config = {
        # The window is stated, so Hermes does not ask the provider's model list for it.
        "model": {"provider": "anthropic", "default": MODEL, "context_length": 1_000_000},
        "context": {"engine": "vcc", "vcc": {"idle_compaction": True, "fallback_to_llm": False} if idle_compaction
                    else {"fallback_to_llm": False}},
        "compression": {"threshold_tokens": threshold},
        "prompt_caching": {"cache_ttl": cache_ttl},
        "plugins": {"enabled": ["hermes-vcc-engine"]},
        "platform_toolsets": {"discord": [], "cli": []},
        "auxiliary": {"title_generation": {"enabled": False}},
    }
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


class Counters:
    """Counts around Hermes's and the engine's real functions, which still run."""

    def __init__(self) -> None:
        self.compactions_started = 0
        self.engine_compress_calls = 0
        self.prune_hook_calls = 0
        self.keep_alives: list[dict] = []
        self._wrapped: set = set()

    def reset(self) -> None:
        self.compactions_started = self.engine_compress_calls = self.prune_hook_calls = 0
        self.keep_alives = []

    def wrap_gateway(self, runner_class) -> None:
        if runner_class in self._wrapped:
            return
        self._wrapped.add(runner_class)
        real, counters = runner_class._run_manual_compression, self

        async def run_manual_compression(runner, *args, **kwargs):
            counters.compactions_started += 1
            return await real(runner, *args, **kwargs)

        runner_class._run_manual_compression = run_manual_compression

    def wrap_engine(self, engine_class) -> None:
        if engine_class in self._wrapped:
            return
        self._wrapped.add(engine_class)
        real, real_prune, counters = engine_class.compress, engine_class.prune_tool_results_only, self

        def compress(engine, *args, **kwargs):
            counters.engine_compress_calls += 1
            return real(engine, *args, **kwargs)

        def prune_tool_results_only(engine, *args, **kwargs):  # Hermes's cold-cache offload ends up here
            counters.prune_hook_calls += 1
            return real_prune(engine, *args, **kwargs)

        engine_class.compress = compress
        engine_class.prune_tool_results_only = prune_tool_results_only


def provider_client(counters: Counters, tokens: int):
    """The provider, in this process: answers a keep-alive with a cache read of the whole prefix."""
    import anthropic

    class Messages:
        def create(self, **kwargs):
            body = json.dumps({k: kwargs.get(k) for k in ("system", "messages", "tools")}, sort_keys=True, default=str)
            counters.keep_alives.append({"max_tokens": kwargs.get("max_tokens"), "stream": kwargs.get("stream"),
                                         "request_sha256": hashlib.sha256(body.encode()).hexdigest()})
            usage = SimpleNamespace(input_tokens=1000, output_tokens=1, cache_read_input_tokens=tokens - 1000,
                                    cache_creation_input_tokens=0,
                                    cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=0,
                                                                   ephemeral_1h_input_tokens=0))
            return SimpleNamespace(id="msg_generated", model=MODEL, content=[], stop_reason="max_tokens",
                                   usage=usage, type="message", role="assistant")

    class Client(anthropic.Anthropic):  # the SDK type: Hermes warms only a client that sends its output cap as given
        _messages = Messages()

        def with_options(self, **kwargs):
            return self

        @property
        def messages(self):
            return self._messages

    return Client(api_key=NOT_A_KEY)


class Chat:
    """One idle chat: a stored transcript, its cached agent with a warm prompt cache, and a gateway runner."""

    def __init__(self, sandbox: Sandbox, counters: Counters, store, config, name: str, tokens: int,
                 cache_ttl: str) -> None:
        import agent.prompt_cache_lifecycle as lifecycle
        from agent.prompt_cache_clock import record_attempt_sent, record_cache_response
        from agent.usage_pricing import normalize_usage
        from gateway.config import Platform
        from gateway.run import GatewayRunner
        from gateway.session import SessionSource
        from hermes_cli.plugins import get_plugin_context_engine
        from run_agent import AIAgent

        self.sandbox, self.counters, self.store, self.tokens = sandbox, counters, store, tokens
        self.source = SessionSource(platform=Platform.DISCORD, chat_id=name, user_id="u1", chat_type="dm",
                                    user_name="tester")
        entry = store.get_or_create_session(self.source)
        self.key, self.session_id = entry.session_key, entry.session_id
        self.rows = transcript()
        for row in self.rows:
            store.append_to_transcript(self.session_id, row)
        store.update_session(self.key, last_prompt_tokens=tokens)

        counters.wrap_engine(type(get_plugin_context_engine()))
        counters.wrap_gateway(GatewayRunner)
        self.agent = AIAgent(model=MODEL, api_key=NOT_A_KEY, platform="discord", quiet_mode=True, skip_memory=True,
                             skip_context_files=True, enabled_toolsets=[], session_id=self.session_id,
                             persistence=store.persistence, gateway_session_key=self.key, **ROUTE)
        self.engine = self.agent.context_compressor
        if not type(self.engine).__module__.startswith("hermes_plugins."):
            raise SystemExit("idle_compaction: Hermes did not load the engine from the plugin copy; refusing to run")
        engaged = getattr(self.engine, "_vcc_engaged", None)
        if callable(engaged) and not engaged():
            raise SystemExit("idle_compaction: the engine would hand the summary to a model; refusing to run")
        self.agent._anthropic_client = provider_client(counters, tokens)

        # The chat's last turn: one request with cache markers, and the usage of its reply.
        self.engine.last_prompt_tokens = tokens
        self.agent._session_messages = list(self.rows)
        self.agent._user_turn_count = 1
        marker = {"type": "ephemeral", "ttl": "1h"} if cache_ttl == "1h" else {"type": "ephemeral"}
        request = {"model": MODEL, "max_tokens": 4096,
                   "system": [{"type": "text", "text": "You are Hermes. " * 400, "cache_control": marker}],
                   "messages": [{"role": "user", "content": [{"type": "text", "text": "x " * 3000,
                                                              "cache_control": marker}]}]}
        usage = {"input_tokens": 1000, "output_tokens": 50, "cache_read_input_tokens": tokens - 2000,
                 "cache_creation_input_tokens": 1000,
                 "cache_creation": {"ephemeral_5m_input_tokens": 0 if cache_ttl == "1h" else 1000,
                                    "ephemeral_1h_input_tokens": 1000 if cache_ttl == "1h" else 0}}
        record_attempt_sent(self.agent, request)
        record_cache_response(self.agent, normalize_usage(usage, provider=ROUTE["provider"], api_mode=ROUTE["api_mode"]),
                              model=MODEL, provider=ROUTE["provider"], base_url=ROUTE["base_url"],
                              api_mode=ROUTE["api_mode"])
        self.warmer = lifecycle.get_prompt_cache_warmer(self.agent)
        self.agent._last_activity_ts = time.time()
        self.keep_alives_armed = self.warmer.start(request, SimpleNamespace(usage=usage)) is None

        self.runner = runner = object.__new__(GatewayRunner)
        runner.config = config
        runner.session_store = store
        runner.session_authority = None
        runner._agent_cache = {self.key: (self.agent, "sig")}
        runner._agent_cache_lock = threading.Lock()
        runner._running = True
        runner._resolve_session_agent_runtime = lambda **kwargs: (MODEL, dict(ROUTE, api_key=NOT_A_KEY))

    def snapshot(self) -> dict:
        from agent.context_compressor import ContextCompressor

        entry = self.store.lookup_by_session_key(self.key)
        rows = self.store.load_transcript(entry.session_id)
        pruned = Path(os.environ["HERMES_HOME"]) / "cache" / "pruned"
        files = [p.name for p in pruned.iterdir() if p.name.startswith(self.session_id)] if pruned.is_dir() else []
        return {"session_id": entry.session_id, "rows": len(rows),
                "chars": sum(len(str(row.get("content") or "")) for row in rows),
                "transcript_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest(),
                "stored_prompt_tokens": entry.last_prompt_tokens,
                "agent_cached": self.key in self.runner._agent_cache,
                # Hermes's own reading of the stored failure cooldown, not the engine's override
                "failure_cooldown": ContextCompressor.get_active_compression_failure_cooldown(self.engine, refresh=True),
                "archive_files": len(files)}

    def decision(self, releasing: bool = False) -> dict:
        d = self.warmer.edge_decision(releasing=releasing)
        return {"action": d.action, "compact": d.compact, "offload": d.offload}

    def send_keep_alives(self, count: int = 3) -> None:
        """Move the clock to each moment the armed timer would fire and run the timer's body."""
        for _ in range(count):
            run = self.warmer._run
            if run is None:
                break
            with run.lock:
                if run.timer is not None:
                    run.timer.cancel()
                    run.timer = None
            self.sandbox.offset += max(0.0, run.next_warm_at - time.time()) + 1.0
            self.warmer._refresh(run)
        spent = self.warmer._spent
        if spent is not None:  # one minute past the moment the next keep-alive would have gone out
            self.sandbox.offset += max(0.0, spent.due_at - time.time()) + 60.0

    def housekeeping(self, passes=(0.0, 600.0, 2700.0)) -> list[dict]:
        """The gateway's cache-expiry pass, three times: at once, ten minutes on and 45 minutes after that."""
        async def one_pass():
            await self.runner._compact_idle_sessions_before_cache_expiry()
            await asyncio.gather(*list(getattr(self.runner, "_background_tasks", ()) or ()), return_exceptions=True)

        seen = []
        for step in passes:
            self.sandbox.offset += step
            before = self.decision()
            asyncio.run(one_pass())
            time.sleep(0.2)  # the eviction releases the agent on a thread
            seen.append({"hermes_decided": before, "afterwards": self.decision()})
        return seen

    def release(self) -> dict:
        """The gateway's idle sweep on an agent idle for two hours, with no keep-alive sent yet."""
        runner, released = self.runner, []
        runner._spawn_release_thread = lambda target, args, name, **kwargs: released.append(name)
        runner._agent_cache_idle_ttl = lambda: 3600.0
        runner._running_agent_ids = lambda: set()
        self.agent._last_activity_ts = time.time() - 7200
        decided = self.decision(releasing=True)

        async def sweep():
            runner._gateway_loop = asyncio.get_running_loop()
            evicted = runner._sweep_idle_cached_agents()
            for _ in range(500):
                await asyncio.sleep(0.02)
                if not runner.__dict__.get("_cache_expiry_jobs") and not getattr(runner, "_background_tasks", None):
                    break
            await asyncio.gather(*list(getattr(runner, "_background_tasks", ()) or ()), return_exceptions=True)
            await asyncio.sleep(0.1)
            return evicted

        evicted = asyncio.run(sweep())
        time.sleep(0.2)
        return {"hermes_decided_at_release": decided, "agents_evicted_by_the_sweep": evicted,
                "agent_released_times": len(released)}

    def manual_compress(self) -> None:
        from agent.conversation_compression_manual import CompressRequest

        entry = self.store.lookup_by_session_key(self.key)
        history = self.store.load_transcript(entry.session_id)
        asyncio.run(self.runner._run_manual_compression(self.source, entry, history, CompressRequest()))
        time.sleep(0.2)


def run_case(name: str, sandbox: Sandbox, counters: Counters, store, config, args) -> dict:
    counters.reset()
    size = args.threshold if name == "at_threshold" else args.tokens
    chat = Chat(sandbox, counters, store, config, name, size, args.cache_ttl)
    row: dict = {"context_tokens": size, "threshold_tokens": chat.engine.threshold_tokens,
                 "idle_compaction_option": getattr(chat.engine, "_vcc_options", {}).get("idle_compaction", "not in this checkout"),
                 "engine_should_compress": bool(chat.engine.should_compress(size)),
                 "keep_alives_armed": chat.keep_alives_armed}
    refused, mark = len(sandbox.refused), len(sandbox.records)
    if name.endswith("_at_release"):
        before = chat.snapshot()
        row.update(chat.release())
    else:
        chat.send_keep_alives()
        before = chat.snapshot()
        row["housekeeping_passes"] = chat.housekeeping()
    after = chat.snapshot()
    row["keep_alive_requests"] = {"sent": len(counters.keep_alives),
                                  "output_caps": sorted({k["max_tokens"] for k in counters.keep_alives}),
                                  "streamed": any(k["stream"] for k in counters.keep_alives),
                                  "distinct_requests": len({k["request_sha256"] for k in counters.keep_alives})}
    row.update({"compactions_started": counters.compactions_started,
                "engine_compress_calls": counters.engine_compress_calls,
                "prune_hook_calls": counters.prune_hook_calls,
                "before": {k: before[k] for k in SNAPSHOT_FIELDS if k not in ("session_id", "transcript_sha256")},
                "after": {k: after[k] for k in SNAPSHOT_FIELDS if k not in ("session_id", "transcript_sha256")},
                "changed": sorted(k for k in SNAPSHOT_FIELDS if before[k] != after[k]),
                "rows_rewritten_unasked": before["rows"] - after["rows"] if before["transcript_sha256"] != after["transcript_sha256"] else 0,
                "warnings_and_errors": sandbox.problems(mark),
                "log_lines": {"Cache-expiry compaction": sandbox.logged("Cache-expiry compaction", mark),
                              "session rotation did not occur": sandbox.logged("session rotation did not occur", mark)},
                "connections_tried": len(sandbox.refused) - refused})
    if name == "compress_after_hold":
        counters.reset()
        chat.manual_compress()
        later = chat.snapshot()
        row["then_compress"] = {"compactions_started": counters.compactions_started,
                                "rows": [after["rows"], later["rows"]], "chars": [after["chars"], later["chars"]]}
    return row


def failed_checks(report: dict) -> list[str]:
    failed, cases = [], report["cases"]
    for name in HELD_CASES:
        row = cases[name]
        if row["idle_compaction_option"] is not False:
            continue  # a checkout from before the hold: nothing is claimed for it
        allowed = ["agent_cached"] if name == "held_at_release" else []  # the sweep's own release
        if [k for k in row["changed"] if k not in allowed]:
            failed.append(f"{name}: the session changed ({', '.join(row['changed'])})")
        if row["compactions_started"] or row["engine_compress_calls"]:
            failed.append(f"{name}: a compaction was started")
        if row["warnings_and_errors"]:
            failed.append(f"{name}: {len(row['warnings_and_errors'])} warning(s) or error(s)")
        if name == "held_at_release" and row["agent_released_times"] != 1:
            failed.append(f"{name}: the agent was released {row['agent_released_times']} times")
    after_hold = cases["compress_after_hold"].get("then_compress", {})
    if after_hold.get("compactions_started") != 1 or not after_hold["rows"][1] < after_hold["rows"][0]:
        failed.append("compress_after_hold: /compress did not compact")
    for name in ("at_threshold", "hermes_alone", "hermes_alone_at_release"):
        if cases[name]["compactions_started"] != 1 or not cases[name]["rows_rewritten_unasked"] > 0:
            failed.append(f"{name}: Hermes did not compact, so this script does not measure the idle compaction")
    for name, row in cases.items():
        if row["connections_tried"]:
            failed.append(f"{name}: {row['connections_tried']} connection(s) or name lookup(s) tried (all refused)")
    return failed


def run(args) -> int:
    repo, hermes_dir = Path(args.repo), Path(args.hermes_dir)
    if not (hermes_dir / "agent" / "prompt_cache_lifecycle" / "edge.py").is_file():
        print(json.dumps({"skipped": "this Hermes has no idle compaction (it came with v0.23.3)"}, indent=1))
        return 0
    sandbox = Sandbox()
    sandbox.install()
    bench = _load_bench()
    bench._setup(repo, hermes_dir)
    home = Path(os.environ["HERMES_HOME"])
    import agent.context_compressor as cc

    def no_model(*_args, **_kwargs):
        raise AssertionError("bench/idle_compaction.py makes no model call")

    cc.call_llm = no_model
    counters, cases = Counters(), {}
    store = config = None
    for name in CASES:
        hermes_alone = name.startswith("hermes_alone")
        if store is None or hermes_alone != cases_alone:
            # Hermes builds the plugin's engine once per discovery, with the config of that moment.
            install_plugin(repo, home, args.threshold, args.cache_ttl, idle_compaction=hermes_alone)
            from hermes_cli.plugins import discover_plugins

            discover_plugins(force=True)
            cases_alone = hermes_alone
        if store is None:
            from gateway.config import GatewayConfig, Platform, PlatformConfig
            from gateway.session import SessionStore

            config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="generated")})
            store = SessionStore(sessions_dir=home / "sessions", config=config)
        cases[name] = run_case(name, sandbox, counters, store, config, args)
    store.close_all_db_handles()
    held, alone = cases["held"], cases["hermes_alone"]
    report = {
        "question": f"is an idle chat at {args.tokens:,} tokens with a {args.threshold:,} threshold compacted?",
        "cache_lifetime": args.cache_ttl,
        "answer": {"hermes_alone": alone["compactions_started"] > 0, "default": held["compactions_started"] > 0},
        "rows_rewritten_unasked_of": {"rows": alone["before"]["rows"], "hermes_alone": alone["rows_rewritten_unasked"],
                                      "default": held["rows_rewritten_unasked"]},
        "cases": cases,
        "connections_tried_in_all": len(sandbox.refused),
    }
    return finish(report)


def finish(report: dict) -> int:
    """Print the report with its failed checks; the exit code: 1 when a check failed, else 0."""
    report["failed_checks"] = failed_checks(report)
    print(json.dumps(report, indent=1, default=str))
    return 1 if report["failed_checks"] else 0


def main() -> int:
    # Before the chdir below: Hermes's bootstrap can restart the script, and finds it through sys.argv[0].
    sys.argv[0] = str(Path(__file__).resolve())
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hermes-dir", default=os.environ.get("HERMES_AGENT_DIR", "~/.hermes/hermes-agent"))
    ap.add_argument("--repo", default=str(BENCH.parent), help="plugin checkout to measure")
    ap.add_argument("--tokens", type=int, default=250_000, help="context tokens of the idle chat")
    ap.add_argument("--threshold", type=int, default=400_000, help="compression.threshold_tokens")
    ap.add_argument("--cache-ttl", choices=("5m", "1h"), default="5m",
                    help="prompt_caching.cache_ttl; Hermes v0.23.3 compacts an idle chat only on 1h")
    args = ap.parse_args()
    if not 2000 < args.tokens or not 0 < args.threshold:
        ap.error("--tokens must be above 2,000 and --threshold above 0")
    for name in ("hermes_dir", "repo"):
        setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    os.chdir(os.path.expanduser("~"))  # keep Hermes's cwd-sensitive helpers away from the repo
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
