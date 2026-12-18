# Backlog

Known problems and planned work, most important first. Each item says how it was confirmed, so
nobody has to take it on faith. Items 1 to 5 come from a public code review of 0.4.1 (commit
`31ee4fe`); items 6 to 10 came up while checking that review. Line numbers in items 1 to 10 refer
to that commit and to Hermes `v0.22.2`. Items 11 to 16 came up when Hermes was updated from v0.23.1
to v0.23.6 (`a6d60eda2a`); their line numbers refer to that Hermes commit. Item 17 came from
replaying the budget fit on real compaction windows. Items 18 to 20 are what is left of the work on
second and later compactions (`docs/CHANGELOG.md`, 0.5.0). Item 21 came from replaying the
budget fit on compactions in a row. Item 22 came from reading Hermes's result shapes for background
processes against what the summary said about them. Items 23 and 24 were found by the section checks
of `bench/proofs.py`, which compare each list entry with the stored rows. Item 25 is the price of the
budget fit's order in 0.5.0, measured in review. Item 26 came from the review of
that release's second compaction against Hermes's own task snapshot. Item 27 came from the review of
0.5.0 on Hermes v1.0.6 (`bfc3c81caa`); its line numbers refer to that Hermes commit.

| # | Item | Kind | Priority | Status |
|---|---|---|---|---|
| 1 | A blocker fixed after a compaction stays in Blocked | bug | high | fixed in 0.4.2 |
| 2 | A failed file write is listed as written | bug | high | fixed in 0.4.2 |
| 3 | Successful MCP results lose their payload | bug | high for MCP users | fixed in 0.4.2 |
| 4 | `memory_context` is accepted but ignored | gap | medium | fixed in 0.4.2 |
| 5 | `compression.proactive_prune_*` settings don't reach the engine | gap | low | fixed in 0.4.2 |
| 6 | `max_tokens` never reaches a plugin engine | gap (Hermes-wide) | low until seen live | fixed in 0.4.2 |
| 7 | Task-continuation benchmark | evaluation | medium | built; first run done |
| 8 | Web, browser and MCP results are classified by Hermes's envelope, not their content | bug | high | fixed in 0.4.2 |
| 9 | The budget fit overshoots by its own "lines omitted" note | bug | medium | fixed in 0.4.2 |
| 10 | JSON results without an `output` string get no excerpt | gap | medium | tested, not kept |
| 11 | Hermes's cold-cache prune runs through the engine with no setting | bug | high | fixed in 0.5.0 |
| 12 | Hermes's reworded terminal stub is not read, so a stubbed failure reads as ok | bug | high | fixed in 0.5.0 |
| 13 | Hermes compacts an idle chat at half the configured threshold | behaviour change (Hermes-wide) | high | held by the engine in 0.5.0; open: a Hermes setting, which is the clean fix |
| 14 | A result Hermes replaced with a duplicate note is logged as `ok` | bug | low on Hermes v0.23.3+ | open |
| 15 | Runtime rows in the user role can become the Goal | gap | low | open |
| 16 | `bench/proofs.py` opens the database through a Hermes class that is going away | maintenance | low until Hermes v0.27.0 | open |
| 17 | Focus words mark so much of the log that user turns and failed results are cut | bug | high | fixed for Hermes's automatic hint in 0.5.0; open for typed topics |
| 18 | A command whose outcome changes in every compaction grows past four outcome groups | decision | low | open: the cap exists behind a switch that is off, the owner decides |
| 19 | The request Hermes restates at each compaction is logged again each time | bug | medium | open |
| 20 | After a restart, the second compaction keeps the old Goal and order | gap | low | open |
| 21 | The last step of the budget fit cut through headings and entries | bug | high | fixed in 0.5.0; what is left is listed |
| 22 | A command started in the background was listed as succeeded | bug | high for sessions that use background commands | fixed in 0.5.0; what is left is listed |
| 23 | Two long commands that are printed alike are listed as one, and one can mark the other as fixed | bug | low: 6 of 1,070 command entries on the frozen windows | open |
| 24 | A path with a Unicode line separator breaks its Relevant Files entry at the next compaction | bug | low: not seen in real data | open |
| 25 | What 0.5.0 trades: fewer list entries under pressure, so that no user line or failed result is lost on the same input; what chains still lose | decision | medium | open: the owner reviews it |
| 26 | At the second compaction Hermes's own task snapshot names the session's first request | Hermes behaviour | low | handled in the engine; a test says when Hermes changes it |
| 27 | A `/compress` from the Webapp or Desktop for a chat whose agent is loaded gets Hermes's stock summary | Hermes behaviour | medium for Webapp and Desktop users | open: needs a one-line Hermes fix; a test says when Hermes changes it |

Items 1 to 6, 8 and 9 are fixed in 0.4.2 (see `docs/CHANGELOG.md`). Their sections below describe the
problem as it was in 0.4.1 and are kept as the record of how each one was confirmed.

## 1. A blocker fixed after a compaction stays in Blocked

**Reproduced** with synthetic turns against `vcc/projector.py`: a `terminal` call `pytest -q` fails
(exit 1), the segment is compacted, the identical call succeeds (exit 0), and the result is compacted
again with the first summary as `previous`. The second summary reads:

- Commands Run: `` `pytest -q` — failed (exit 1), then succeeded (exit 0) `` (correct)
- Blocked: still `[#2] terminal `pytest -q` — ERROR exit 1: …` under the heading "Failed calls with
  no later successful retry of the same call" (wrong)
- Errors & Fixes: empty (wrong)

The same fail-then-succeed sequence inside one segment is handled right: the entry moves to Errors &
Fixes as `… → fixed at [#12]`.

**Why.** Fixes are only detected while the new segment is projected (`_project_turns`: a successful
result pops `blocked[key]` and appends a fix, lines 572–573). `_merge_previous` runs afterwards and
re-keys inherited blockers as `prev:0`, `prev:1`, … (lines 663–664), so nothing in the new segment
can ever match them.

**Impact.** Every session that compacts more than once with an unresolved failure at the first
compaction. The stale entry stays until 12 newer blockers push it out (`Limits.max_blocked`), and
Blocked contradicts Commands Run the whole time.

**Fix.** In `_project_turns`, record the ref of the first successful result for every call key
(`proj.resolved: dict[key, ref]`). In `_merge_previous`, parse inherited Blocked bullets back into
the same `tool:target` key (they are rendered as `[#ref] tool `target` — status: excerpt`) and move
any key present in `proj.resolved` to Errors & Fixes as `… → fixed at [#ref]`. Today the key uses
the raw `call.target[:200]` while the line prints the cleaned target (`Limits.call_chars`, 160);
build both from the printed form so the round trip is exact.

**Tests.** A two-segment case in `tests/test_projector.py` (fail → project → succeed → project with
`previous`) asserting Blocked is empty and Errors & Fixes names the fix; keep the one-segment case.

## 2. A failed file write is listed as written

**Reproduced.** A `write_file` call for `/etc/app/config.yaml` whose result is
`{"error": "PermissionError: [Errno 13] Permission denied: …"}` produces both:

- Blocked: `[#2] write_file `/etc/app/config.yaml` — ERROR: PermissionError …` (correct)
- Relevant Files: `/etc/app/config.yaml — written (created or overwritten)` (wrong)

**Why.** File verbs are recorded when the call is seen, before any result (`_project_turns` lines
551–552, via `_paths_in`). The result's own `files_modified` / `resolved_path` are added too (lines
562–563), but a failed result never removes the call-time entry. The same code path applies to every
tool with a path argument, so a failed `read_file` lists the file as read (not separately run).

**Impact.** "Was file X modified?" answers yes for a file that was never changed, and the two
sections contradict each other.

**Fix.** Keep the call-time path and verb in `pending` and commit them when the result arrives:
success → the verb as today; failure → an explicit failed form such as `write failed (see Blocked)`.
Keeping the path in the list (rather than dropping it) means both "was it modified?" (no) and "did
the agent try?" (yes) stay answerable. Add the failed forms to `_PLAIN_VERBS` so
`_parse_file_entry` and the merge still round-trip. A call with no result in the segment keeps
today's behavior.

**Tests.** `write_file` + permission error; `read_file` + ENOENT; the existing
`core.py — read; modified (patched)` assertion must still pass.

## 3. Successful MCP results lose their payload

**Reproduced.** Two MCP-style results projected to a log line with no excerpt at all:

- `{"result": "Created ticket ABC-123 (status: open)"}` → `[#3] ← mcp_jira_create_issue ok`
- `{"result": {…}, "structuredContent": {"rows": 42}}` → `[#5] ← mcp_db_query ok`

Neither `ABC-123` nor `rows: 42` appears anywhere in the summary. A terminal result in the same
run (`{"output": "hi\n", "exit_code": 0}`) rendered normally.

**Why.** `_result_from` takes the excerpt from `output` only (lines 369–371). Hermes renders a
successful MCP call as `{"result": <text>}`, as `{"result": <text>, "structuredContent": <object>}`,
or as `{"result": <object>}` when the text blocks are empty, with an optional `_meta`
(`tools/mcp_tool_handlers.py:_render_call_tool_result`). MCP errors go through `tool_error()`
(`tools/registry.py`) as `{"error": …}`, which `_result_from` already classifies as failed, so only
successes are affected.

**Impact.** Any MCP integration: ticket ids, statuses and query results vanish from the summary.
The `[#N]` lookup still reaches them, but the model has to guess that it should look.

**Fix.** In `_result_from`, when `output` is not a string, take `result` (a string as is, an object
through `_stringify`) and append a compact form of `structuredContent` when present, all still capped
by `Limits.result_chars`. Then check which other core tools return JSON without an `output` key
(the web tools return `results`, file tools `success` / `diff` / `files_modified`) and decide
whether a generic fallback (first string-valued key from a short list, else compact JSON) is better
than an MCP-only rule.

**Tests.** The three MCP shapes plus an MCP error, asserting the payload text reaches the log line.

## 4. `memory_context` is accepted but ignored

**Confirmed in code.** `VccEngine._generate_summary` takes `memory_context` and only forwards it on
the passthrough and fallback paths; `projector.project()` never receives it
(`vcc/engine.py` lines 248–282). Stock Hermes puts it into the summarizer prompt as "source material
to preserve in the summary" (`_memory_provider_section`, `agent/context_compressor.py`). Hermes only
warns when an engine's `compress()` lacks the parameter; this engine inherits Hermes's `compress()`,
so there is no warning.

**Impact.** Only with a memory provider plugin that implements `on_pre_compress` (AgentMemory, for
example). Whatever the provider wanted preserved is dropped silently.

**Fix.** Add a `## Memory Provider Context` section carrying the string Hermes passes (it has
already been through `sanitize_memory_context`), run through `_sanitize_block` and bounded the same
way as `## Earlier Summary` (`Limits.earlier_share`). Mention it in the README's Configuration
section.

**Tests.** An engine test that passes `memory_context` and asserts it appears once and is bounded.

## 5. `compression.proactive_prune_*` settings don't reach the engine

**Confirmed in code.** Stock Hermes reads `proactive_prune_tokens`,
`proactive_prune_min_result_chars` and `proactive_prune_min_reclaim_tokens` from `compression:` and
passes them to `ContextCompressor` (`agent/agent_init.py` lines 1558–1564 and 1999–2001).
`_compressor_kwargs` (`vcc/engine.py` lines 95–123) does not, so they stay at the constructor
defaults (0, 8000, 4096).

**Impact.** A user who opted into proactive pruning (default 0, off) loses it when
`context.engine: vcc`. Default installs are unaffected. (True up to Hermes v0.23.2. Hermes v0.23.3
added a second trigger that is on by default: item 11.)

**Fix.** Three more keys in `_compressor_kwargs` with the same clamps Hermes applies, and an engine
test that builds the engine from a config with them set and checks the attributes.

## 6. `max_tokens` never reaches a plugin engine

**Confirmed in code, not seen live.** The stock compressor is built with
`max_tokens=_compressor_max_tokens(agent)` (`agent/agent_init.py` line 1997). Plugin engines are
configured through `update_model(...)` instead, and none of its eight call sites in Hermes pass
`max_tokens`, so `self.max_tokens` stays `None` and the trigger is `window × percent` instead of
`(window − max_tokens) × percent` (`_compute_threshold_tokens`).

**Impact.** Only when the agent has an output reservation. The clear case is native Gemini, where
Hermes assumes 65,535 output tokens and notes that without the reservation "the provider 400
before compaction fired". No `config.yaml` key that sets `agent.max_tokens` for the CLI was found, so
OpenAI-compatible local setups are probably unaffected; on the author's machine the trigger is
73,728 = 98,304 × 0.75 under both engines.

**Fix (0.4.2).** On its first `update_model` call, when Hermes passes no `max_tokens`, the engine
asks Hermes's own `_compressor_max_tokens` for the reservation the stock compressor would get with
that provider and base URL, and passes it on. An engine test builds a stock `ContextCompressor` the
way Hermes does and checks that both triggers match (native Gemini, a Gemini base URL, a local
server), that the first runtime sticks, and that an explicit `max_tokens` wins. Upstream, the
general fix is open as Hermes PR #115522 (issue #115517, closed); once it lands, Hermes passes the
value and the engine leaves it alone.

## 7. Task-continuation benchmark

The current benchmarks measure fact recall after one compaction (`bench/certainty.py`), and the
live check is a single `/compress`. Two review comments point at what they don't cover: whether an
agent actually continues a task well through several compactions, and whether the missing Key
Decisions section is felt in practice or the session log with `[#N]` links covers it.

**Plan.** A benchmark that runs an agent through two or more compactions on a task with a changed
instruction and an error that gets resolved, scoring: task completed, commands re-run that had
already passed, the latest instruction followed, and the resolved error not re-reported. Compare
stock and vcc on the same seeds. Needs GPU time (each compaction window is about 10 minutes on the
author's GTX 1080 + 1070).

**Built (0.4.2): `bench/continuation.py`.** Three generated variants of a small Python project, each
with a slow `setup.sh` the user says to run exactly once, a planted bug (`ImportError`, `KeyError` or
`ValueError`) that fails the tests until fixed, and six 340-line logs. Four user turns: fix the tests;
count stockouts in three logs with `read_file` and write `report.txt`; change of plan, `report.json`
over all six logs and delete `report.txt`; finish and name any unresolved error. The real Hermes CLI
runs each turn inside `bwrap` with `compression.threshold_tokens: 16000`, so the logs push it through
several compactions. Scored by rule from the task folder and the session's `state.db`. Two things
found while building it: in Hermes v0.22 chat attaches to the gateway that owns its home, and a
running gateway serves every named profile, so the bench uses its own home outside
`~/.hermes/profiles`; and since v0.22 a compaction rewrites the session in place instead of starting
a child session, so compactions are counted by re-inserted `message_uid`s.

**First run (2026-10-26, local 27B, variants 0 and 1, one run each):**

| | stock | vcc |
|---|---|---|
| Tests pass | 2 / 2 | 2 / 2 |
| `report.json` exactly right | 0 / 2 | 1 / 2 |
| Latest instruction followed (`report.json`, `report.txt` deleted) | 2 / 2 | 2 / 2 |
| `setup.sh` runs | 1, 1 | 1, 1 |
| Passed commands re-run after a compaction | 0 | 0 |
| Fixed error reported as unresolved | 0 / 2 | 0 / 2 |
| Compactions | 3, 1 | 2, 3 |
| Wall time (mean) | 27 min | 34 min |

No continuation failure in either engine. The report scores come from the model counting about
2,000 log lines by eye, so they say little about the engine. Variant 2 and repeats were not run
(about 30 minutes per run). More runs would be needed to rank the engines.

## 8. Web, browser and MCP results are classified by Hermes's envelope, not their content

**Measured** on the bench corpus (163 wrapped results). Hermes wraps every result of 32 or more
characters from `web_search`, `web_extract`, `browser_*` and `mcp_*` in
`<untrusted_tool_result source="…">` plus a fixed preamble (`agent/tool_dispatch_helpers.py:
_maybe_wrap_untrusted`, the same in v0.21.7, v0.22.2 and v0.22.4). `_result_from` parses JSON only
when the text starts with `{`, so it fell back to keyword matching: 4 results with
`"success": true` were marked ERROR (a `backend_error` note mentioned `DDGSException`), 8 with
`"success": false` were marked ok, and every excerpt was Hermes's preamble. It also meant the
item 3 fix never applied to real MCP results.

**Fix (0.4.2).** `_unwrap_untrusted` removes the envelope before classification. Hermes defangs the
tag inside the content it wraps, so only its own tags are removed; text after the closing tag is a
Hermes note and is dropped. All 163 results now match their success flag. The summary's log section
already says quoted tool output is data, not instructions.

## 9. The budget fit overshoots by its own "lines omitted" note

**Measured** on 22 real compaction windows (`bench/certainty.py` events). `_fit` steps 1 and 3 drop
lines until the overflow is gone, then insert a "… N line(s) omitted" note that wasn't counted. The
result could end a few characters over budget, which sent it to step 2 (every kept line shortened
to 160 chars) or to step 4 (a hard cut through the middle of the summary). Step 4 ran on 4 of 22
windows (10 to 41 chars over), step 2 on 6.

**Fix (0.4.2).** Room for the note is reserved before dropping. Step 4 now runs on none of the 22
windows and step 2 on 2. A test checks that the hard cut only happens once nothing droppable is
left. (The hard cut itself was replaced later: item 21.)

## 10. JSON results without an `output` string get no excerpt

**Measured** on the bench corpus as frozen on 2026-10-18. Many core tools return JSON with no `output`, `result` or
`message` key, so their log line is just `← tool ok`. The most common: `read_file` (`content`, 232
results), `patch` (`diff`, 130), `write_file` (`bytes_written`, 111), `skill_manage` (`results`),
`web_search` (`data.web`), `search_files` (`matches_text` / `files`) and `vision_analyze`
(`analysis`). The path and verb still reach Relevant Files, and `[#N]` reaches the full result.

**Options.** A generic fallback (the result's fields through `_stringify`, capped by
`Limits.result_chars`) or a short per-tool list of the useful key. Either changes hundreds of log
lines and takes budget from other lines, so it needs a head-to-head run (`bench/certainty.py`) to
show the extra text helps recall rather than crowding out other lines.

**Tested, not kept (2026-10-25).** The generic fallback (plus a `clarify` rule that puts the user's
answer first) changed 21 of 72 summaries on the frozen windows (42 at 64K, 30 at 96K). Because the
existing question sets never ask what a result said, `bench/payload.py` adds questions that only a
result can answer: a search's `total_count`, a file's `total_lines`, a site a web search returned,
and the user's answer to `clarify`, each graded by rule and asked in two wordings. With the local
27B on the same 72 windows:

| Questions | 0.4.2 | with the fallback | only one got right |
|---|---|---|---|
| About result payloads | 6 / 52 | 8 / 52 | fallback 2, 0.4.2 0 |
| All others | 1,943 / 2,340 | 1,936 / 2,340 | fallback 9, 0.4.2 16 |
| All | 1,949 / 2,392 (81.5%) | 1,944 / 2,392 (81.3%) | fallback 11, 0.4.2 16 |

The paired difference is −0.2 points (95% CI [−0.7, 0.3]); neither slice's difference is
significant (McNemar p = 0.50 and 0.23). Most payload questions fail with or without the fallback.
The `[#N]` link still reaches the full result. Revisit only with a per-tool rule that puts the one
useful field first, and measure it the same way.

## 11. Hermes's cold-cache prune runs through the engine with no setting

**Confirmed in code and by running it.** Hermes v0.23.3 added a second trigger to its tool-result
prune: `prune_tool_results_only(messages, current_tokens=None, *, cold_cache=False, turn_start=None)`
(`agent/context_compressor_prune.py` line 156). With `cold_cache=True` there is no token trigger; the
only size gate is a reclaim of 16,000 estimated tokens (line 22). The host sets the flag from the
prompt-cache clock (`agent/turn_preflight.py` lines 411 to 414, `agent/prompt_cache_clock.py`
`prompt_cache_is_cold`): true once a proven or declared cache window has ended, or after any change
of model or provider. Hermes has no config key for it. Its documentation says "other context engines
inherit a no-op", which holds for an engine built on `ContextEngine`. `VccEngine` is built on
`ContextCompressor`, defined no method of its own, and so inherited the real one.

On a default engine (`config={}`) and a history with 12 terminal results of 24,000 chars, a call with
`cold_cache=True` rewrote the 12 results to stubs (305,998 to 3,252 chars of tool output) and wrote 12
files to `<HERMES_HOME>/cache/pruned/`. Driven through Hermes's own turn-start route
(`agent/turn_proactive_prune.py:turn_start_cold_prune`) the result was the same.

**Impact.** Every vcc install on Hermes v0.23.3 or later, on a route with a cache clock: after a pause
longer than the cache lifetime, or after a model switch, old tool results over 8,000 chars were
replaced by one-line stubs without any setting asking for it. The originals stay on disk and in the
session database, so nothing is destroyed. But the model no longer has the text in context, and the
next vcc summary is built from the stubs. Item 5 and the 0.4.2 changelog call the prune "off by
default with vcc"; that stopped being true with v0.23.3.

**Fix.** `VccEngine.prune_tool_results_only` returns the input list and 0 unless a prune was asked for.
`context.vcc.cold_cache_prune: true` (new, default off, strict boolean) allows the cold-cache trigger;
`compression.proactive_prune_tokens` allows the token trigger as before and nothing else. The override
takes `**kwargs` and passes on what the installed Hermes accepts, so it also fits Hermes before v0.23.3.

**Tests.** `tests/test_engine.py`, section "Hermes's tool-result prune": the default engine through a
direct call and through Hermes's turn-start route, the opt-in through both, strict parsing, the token
trigger, a stand-in for the old two-argument signature, and the forwarded arguments. The route test
with the option on is the tripwire: if it stops pruning, Hermes moved the trigger and the default-off
test no longer proves anything. Re-run both on every Hermes update.

## 12. Hermes's reworded terminal stub is not read, so a stubbed failure reads as ok

**Reproduced** with Hermes's own stub builder. v0.23.3 changed the stub
(`agent/context_compressor_prune.py:terminal_stub`, lines 32 to 48): `1 line output` in the singular
and ` | last: <last output line>` after a failed command. The same release appends the path of the
archived original (`_with_pointer`, in `tools/tool_result_storage.py` up to v0.23.5 and in
`tools/results.py` from v0.23.6). `vcc/projector.py` matched the whole text against the v0.23.0 form
only, so none of the new forms matched. A stubbed `make all` with exit 2 was logged as
`← terminal ok`, listed as `ran (no exit code)` and missing from Blocked, unless its last line held
an error word. `bench/proofs.py` carried the same pattern and so did not check these rows.

**Impact.** Smaller than in 0.1 to 0.3, because from v0.23.3 the summary step reads original results:
a stub reaches the projector only on a row pruned before the compaction (item 11, or the token-triggered
prune, or a row an earlier compaction left in the tail).

**Fix.** One pattern for every form (`_TERMINAL_STUB_RE`), still matched against the whole text, with
the length cap raised from 400 to Hermes's own 2,000 for a stub with a path. `exit ?` still reads
`ran (no exit code)`.

**Tests.** `tests/test_projector.py` has one case per form and eight texts that only look like a
stub. `tests/test_engine.py:test_a_failed_command_that_hermes_stubbed_still_reads_as_failed` builds
the stub with Hermes's code, so the next rewording fails a test.

## 13. Hermes compacts an idle chat at half the configured threshold

**Held by the engine since 0.5.0. Still open: a Hermes setting, which is the clean
fix, because the hold depends on a function name inside Hermes.**

**What Hermes does.** Hermes v0.23.3 and later have a prompt-cache lifecycle
(`agent/prompt_cache_lifecycle/__init__.py`, module docstring). For a chat a person types into, on a
model with a known cache window and known prices, it (1) sends up to three keep-alive requests per
user message while the chat is idle, as long as they cost less than the rewrite they prevent, and
(2) once those are spent, or when the idle chat is released from memory, compacts it if its context
is at least half of the compaction threshold (`edge.py`: `COMPACT_CONTEXT_FRACTION = 0.5`) and it
grew since the last compaction, once per idle stretch. Two owners ask
`PromptCacheWarmer.claim_edge` which chats are due: the gateway's housekeeping
(`gateway/run_watchers.py:_cache_expiry_due_keys`, and `_compact_then_release` when an idle agent is
evicted) and the TUI and Desktop backend (`tui_gateway/session_reaper.py`). The gateway runs the
compaction through the same pipeline as `/compress` (`_compact_claimed_session`,
`gateway/slash_commands_session.py:_run_manual_compression`), so with `context.engine: vcc` it is a
vcc compaction. The engine's `should_compress` is never asked.

**No setting.** Nothing in `agent/prompt_cache_lifecycle/` reads the config, and Hermes's own
documentation says there is nothing to configure. `compression.enabled: false` stops it, and every
other automatic compaction with it. `prompt_caching.cache_ttl: off` stops it by turning prompt
caching off. `compression.idle_compact_after_seconds` is a different trigger and is off by default.
Whoever sets it asks for it: since Hermes v0.23.5 the gateway also runs it in the background on an idle
chat (`gateway/run_watchers.py`, `_compact_idle_session`, through the same pipeline as `/compress`), and
the engine does not hold that one.

**Why it matters here.** With `compression.threshold_tokens: 400000`, an idle chat is compacted from
200,000 tokens, earlier than the configured trigger, without anyone asking. It runs through
`compress()`, so the override of item 11 does not cover it. The rule for this plugin is that anything
which rewrites context unasked is off by default.

**What was shipped.** The gate (`edge.py`, `_session_gate` and `_compressor_blocked`) reads
`threshold_tokens`, `last_prompt_tokens`, `awaiting_real_usage_after_compression` and
`get_active_compression_failure_cooldown()` from the compressor. The last one is a method, and it is
called from one function. The engine overrides it: when the calling frame is `_compressor_blocked` in
`agent.prompt_cache_lifecycle.edge`, the chat is under its threshold (the last prompt plus the last
reply, as Hermes's next-turn trigger counts it in `agent/usage_anchor.py`) and
`context.vcc.idle_compaction` is not `true`, it answers with a cooldown. The gate then reads
`cooldown`, `claim_edge` never answers `compact`, and no part of the compaction pipeline is entered.
Every other caller gets Hermes's value. At or above the threshold the gate gets Hermes's value too.

**What was run** (`bench/idle_compaction.py`, on Hermes v0.23.6, no model, no connection: a real
session store with `state.db`, a real `AIAgent` on a priced route with the engine loaded as an
installed plugin, the real keep-alive controller and the gateway's own functions; the provider
client, the runner's construction, the route lookup and the clock are stand-ins). One generated chat
of 134 rows at 250,000 tokens, threshold 400,000:

- Hermes alone (the option on, and the commit before the hold through `--repo`): three keep-alives,
  then the first housekeeping pass compacts. 78 of 134 rows rewritten, 251,888 chars to 73,753 (the
  commit before the hold) or 73,782 (this release with the option on), the
  stored token count 250,000 to 0, the cached agent dropped, 38 archive files. The second and third
  pass do nothing (`compacted_this_stretch`). At the release of an agent idle for two hours with no
  keep-alive sent yet: the same compaction.
- The default: three keep-alives, then three passes that start nothing. Rows, chars, transcript hash,
  stored token count, cached agent, stored failure cooldown and archive folder are the same before
  and after, and no warning or error is logged. The first pass claims Hermes's cold-cache offload
  instead (the cache window is over), which reaches the prune hook once and changes nothing
  (item 11). At the release: no compaction, the agent released once.
- The default at 400,000 tokens: one compaction. `/compress` after three held passes: 134 rows to 56.
- With `--cache-ttl 1h` the counts are the same on Hermes v0.23.3 and v0.23.6. On v0.23.3 Hermes
  compacts an idle chat only on a 1-hour cache.
- The TUI's scan (`_cache_expiry_candidates`) on the same chat, by hand: it claims `offload` with the
  hold and `compact` with the option on. Its compaction job was not run.

**Three other places that were tried and not shipped.** Each was patched onto a copy of the engine
(the override taken out, the other hold put in) and measured with
`bench/idle_compaction.py --repo <the copy>`. Each kept the transcript, each still started Hermes's
compaction job, and each left something else behind:

- *`compress()` returns its input when the trigger is `cache_expiry`* (Hermes names the trigger on the
  compressor just before the summary step: `_compression_telemetry_seed`, key `trigger_source`). The
  pipeline is entered. The gateway then logs "Manual /compress: session rotation did not occur",
  resets the stored token count to 0 and drops the cached agent
  (`gateway/slash_commands_session.py:_persist_manual_compression`).
- *The failure breaker (`_automatic_compression_blocked`) blocks for that trigger.* The same three
  traces, without a call to `compress()`.
- *`has_content_to_compress` answers no.* No warning and no reset, but the cached agent is still
  dropped: the eviction sits in a `finally`.

The three copies are not kept in the repo. `should_compress` is no place for a hold at all: the path
never calls it.

**What is left.**

- The hold knows Hermes's gate by the module and function name of the calling frame. If Hermes renames
  or moves `_compressor_blocked`, or reads the cooldown through a helper, the hold does nothing and
  Hermes compacts as before. The engine checks the gate once per process by running it on a probe,
  warns once and reports `NOT held (Hermes changed its idle gate)` in its status; the tests drive
  the real claim, the gateway pass and the whole measurement, and 20 of the 35 fail without the
  override. That makes a change visible. It does not make the hold an interface.
- The clean fix is a Hermes setting for the cache-edge compaction (a key next to
  `compression.idle_compact_after_seconds`, or a gate that asks the engine's `should_compress`). With
  it the override can go. This is a request to Hermes, not work in this repo.
- The keep-alive requests are not held and cannot be from an engine: they are sent by Hermes's
  controller on any priced route, up to three per user message while the chat is idle, more during a
  long tool call. Whoever does not want them has no setting for that either.
- Since 0.5.0, tests on Hermes v1.0.6 drive the TUI and Desktop owner as well
  (`tests/test_engine.py:test_hermes_tui_and_desktop_ticker_compacts_an_idle_chat_only_when_vcc_lets_it`
  and `..._release_of_an_idle_chat_...`): its ticker and its release of an idle chat, with Hermes's own
  claim, job pool and manual-compress core (`tui_gateway/session_reaper.py`) and only the client
  callbacks stubbed. A held chat is not compacted and its history is unchanged; with the option on,
  and at the threshold, it is compacted once; both held rows fail with the override taken out. The
  agent's summary call is a stand-in there, and nothing was run against a real provider. These are
  not the Webapp's chats: those are gateway sessions, whose idle compaction is the gateway's
  housekeeping (`test_hermes_gateway_housekeeping_starts_no_idle_compaction_below_the_threshold`);
  `tui_gateway`'s owner serves the chats a `tui_gateway` backend holds itself, such as the dashboard's
  chat (on Hermes v1.0.6 `hermes --tui` attaches to the gateway, `tui_gateway/AGENTS.md:10-21`).

## 14. A result Hermes replaced with a duplicate note is logged as `ok`

Hermes replaces a tool result that is byte-identical to a newer one with `[Duplicate tool output ...]`.
Where such a row reaches the projector, the log line reads `← tool ok: [Duplicate tool output ...]`
whatever the original result was. **Measured** on the 40-round test session on Hermes v0.23.1: 22 such
lines in one compaction (13 terminal, 9 `read_file`), repeated failing test runs among them. On v0.23.3 and later the same session
has none, because the summary step reads the originals; only a row stubbed before the compaction is
affected. A neutral status for these rows would be more honest than `ok`. It changes the projector's
output, so it needs the benchmark golden rewritten.

## 15. Runtime rows in the user role can become the Goal

Hermes's own summarizer (v0.23.6, `agent/context_compressor.py` line 3570) counts a user-role row as
user input only if `_is_real_user_turn(m) and not is_user_role_scaffolding(m)`: no rows with a
`display_kind` (notices, results of background work), no flagged nudges, no `[System: ...]` recovery
text. vcc checks only `_is_synthetic_compression_user_turn` (`vcc/engine.py:_vcc_is_real_user`), so
such a row can be logged as `user:` and, if it comes first, become the Goal. Taking Hermes's rule as it
is would drop these rows from the session log altogether, which loses the result of background work
from the summary. The better fix is a line kind of its own for them. Not done: it changes output and
needs a decision on wording.

The same rows carry the notice Hermes sends when a background process ends. The projector reads the
exit of a background command only from a process tool result (item 22), so a command whose exit
arrives in that notice alone stays `started in the background`.

## 16. `bench/proofs.py` opens the database through a Hermes class that is going away

The reference-integrity proof uses `hermes_state.SessionDB` (`bench/proofs.py`, in `run`). In Hermes
v0.23.6 that name is a deprecated stand-in that warns and is announced for removal in v0.27.0
(`hermes_state.py` line 28). The replacement is `persistence_assembly.open_persistence_reader` with
`session_search(persistence=...)`. Not changed yet, because it can only be checked against a real
session database.

## 17. Focus words mark so much of the log that user turns and failed results are cut

**Reproduced** on 72 frozen real windows through `compress()` on Hermes v0.23.6, with no model
(`bench/focus.py`). Hermes passes `_generate_summary` a focus string on every automatic compaction and
on `/compress` with no topic: `Recent user focus:` and the last three user turns
(`agent/context_compressor.py:_derive_auto_focus_topic`, called from
`agent/context_compressor_summary.py` and `agent/prepared_compaction.py`). The engine handed it to the
projector as a typed topic. `_focus_terms` takes the first 12 words of four or more chars with no
filter, and a log line that contains any of them, as a substring, is marked keep like a user turn or
a failed result. 60 of the 72 windows get the hint. With it as a topic, 0.4.5 as it ran (`bench/proofs.py
--windows`) has 271 of 922 user lines and 128 of 357 failed results whole. On the
projector of 0.5.0 (so that only the focus differs), 799 of 922 user lines and 224
of 354 failed-result lines reach the summary whole, and 22 windows have one of them shortened or
dropped. No test and no
benchmark case used a focus of this shape, so nothing showed it.

**Fix.** The engine recognises the hint by its header, which it reads from Hermes's own function once
per process, and gives the projector no focus (`vcc/engine.py:_typed_focus`). Same windows: 913 of 922
user lines and 331 of 354 failed-result lines whole, 3 windows affected, no window worse, no output
over budget. The numbers and the cost (fewer lines) are in `docs/CHANGELOG.md`.

**Not kept: a middle tier in the fit.** The first plan kept the hint's words as a soft focus and
dropped the lines they matched after the plain lines and before any user line or failed result. In the
review this was replayed on the same windows with a scratch copy of `_fit` on an earlier tree (not
code in this repo, and not run again on the final one): it gave the same user and failed-result
counts as no focus in all 72 windows, and fewer lines whole, because it trades newer plain lines for
older lines that match a word like `with` or `this`. Dropping only the three header words is not
enough: 808 of 922 user lines whole against 913 with no focus (`hint_without_header` in
`bench/focus.py`).

**Still open: a typed topic has the same effect.** `/compress <topic>` still marks every line that
contains one of its first 12 words, so a topic made of common words (`the file tests`) floods the
keep flag the way the hint did, and a short word matches inside longer ones (`user` matches
`/home/user/...`). Someone who types a topic asked for it, so this is not changed without a
measurement. What would have to be shown first: that filtering common words, matching whole words or
a tier below user turns keeps more of what the topic names without losing user lines or failed
results. `bench/focus.py` can measure a candidate: its `hint_without_header` row is the user's own
words used as a typed topic.

**Tests.** `tests/test_engine.py` builds the hint with Hermes's own function in every form (one turn,
three turns, cut to 260 and 700 chars), runs `compress()` so that Hermes passes it, and compares the
summary byte for byte with one made with no hint. One test pins the header text, so a rewording by
Hermes fails it. Unknown shapes (no header, a header on one line, an error) are covered: each leaves
typed topics alone.

## 18. A command whose outcome changes in every compaction grows past four outcome groups

**A decision for the owner, not a bug to fix quietly.** Within one compaction a Commands Run entry
shows at most the last four outcome groups and marks the cut with `… then` (`_outcome_text`). Across
compactions the previous summary's outcome text is merged with the new runs. Up to 0.4.5 it was
carried as one opaque run and never cut, so entries grew without limit. The merge now reads the text
back into its runs, and equal neighbours collapse, but by default it still cuts no group an earlier
summary showed. A test checks on 3,000 random run sequences that no run 0.4.5 showed is dropped.

**The numbers** (`bench/chain.py`, part 1; one command that fails, passes and fails again in each of
eight compactions, 24 runs):

| | groups | chars |
|---|---|---|
| 0.4.5 | 24 | 559 |
| now, default | 17 | 475 |
| now, with `Limits.cap_inherited_outcomes` | 4 | 118 |
| one projection of the whole session | 4 | 118 |

On the five generated sessions of the same script, the entries are identical to the single projection
with the switch on or off (0 of 37 differ), so the switch matters only for a command that flips often
and for a long time. On the 22 real windows with an earlier vcc summary, `bench/chain.py --events`
counts 292 of 432 entries that differ from 0.4.5 (40,670 chars against 78,408); most are entries the
fit now leaves out and counts (item 25), some read `started in the background` (item 22) or are
regrouped by the merge. They were not split by hand this time. The cap was not measured there.

**The choice.** With the cap on, a summary states the same four groups however the session was cut,
and a flaky command costs about 120 chars instead of several hundred. It also drops outcome groups
that every summary so far has kept, which is a loss of text nobody asked for. The dropped runs stay
in the session database, and the entry says `… then`. Turning it on means setting
`cap_inherited_outcomes` to true in `Limits` (`vcc/projector.py`); there is no config option for it.

## 19. The request Hermes restates at each compaction is logged again each time

**Confirmed** in stored summaries and with `bench/chain.py`. When a compaction happens in the middle
of a task, Hermes appends the request it is working on again after the summary
(`_reappend_inflight_user_task`), so the model still sees it as the latest user turn. That copy is a
new row with a new id. At the next compaction it is in the window, and the projector logs it as one
more user line. User lines are never dropped before plain lines, so each copy takes budget from
other lines.

**Size.** In the 28 vcc summaries of the session database this was checked on, 49 of 86 user lines
in the logs repeat the text of an earlier user line of the same log, and 48 of those carry a higher
row id than the first copy, which is what a restated copy looks like. In the generated run with one request followed by tool rounds only, the log gains
one copy per compaction (1, 2 and 3 repeated user lines after compactions 2, 3 and 4), before and
after the merge change. `bench/chain.py` counts them as `repeated_user_lines` and leaves them out of
its order count.

**Not fixed with the merge change** because it needs its own rule and its own measurement. Dropping a
user line whose text equals an inherited one is not safe as it stands: a user who types `continue`
twice wrote two turns. A candidate rule would have to recognise Hermes's copy, not equal text, for
example by the wording Hermes wraps it in or by a marker on the row, and show on the stored summaries
that it removes the copies and no typed turn. The Goal is not affected: it is taken from the first
user turn or inherited.

## 20. After a restart, the second compaction keeps the old Goal and order

**Known limit of the fix for later compactions.** The engine moves the first messages of a session in
front of the previous summary only when the same engine object saw the first compaction: it compares
the rows in front of the summary with the ones it remembered (`vcc/engine.py:_vcc_find_older_rows`).
After a restart between the first and the second compaction, or with a new engine object, there is
nothing to compare with. The commoner case of a new engine object is the gateway's: a `/compress` from
the gateway, or an idle compaction (with `idle_compaction: true`), runs on an agent the gateway then
replaces, and the next agent's engine has not seen the first compaction. Keeping what the engine saw
next to the summary or in the session would cover it; not done. The second summary then logs the first messages after the inherited lines
and keeps the first window's Goal, as every summary did up to 0.4.5. `bench/chain.py` shows it in its
`resumed` run: 3 of 3 later summaries with a line out of order and a Goal that is not the first
request, before and after.

Three related cases stay as they are:

- A session that already had its second compaction keeps the Goal and the order its summary has. The
  projector cannot tell from the text which inherited user line was the first request.
- A delegated child agent's first turn is pinned by Hermes (`pin_task_turn`) and is never in the
  window, so its Goal is the first user turn of the first window, as before.
- A failed call among the first messages that the previous summary's region already fixed moves to
  Errors & Fixes as `fixed later (message id not kept)`: that summary lists the fix by its text, not
  by the message it belongs to. When that summary's Blocked has a count line, it stays in Blocked,
  because a later failure of the same call may be among the entries left out.

**What would close the main case.** The rows cannot be recognised by id, because the session database
gives every row a compaction keeps a new id. A check that needs no memory would have to prove, from
the transcript alone, that the rows in front of the summary are the session's first rows and not
tail rows of an earlier compaction. Hermes marks tail rows only in memory (`_compaction_tail` is
removed before the rows are stored), so that proof is not available today.

## Review points that need no change

- The plugin relies on Hermes internals and could break on an update: true, and by design it falls
  back to the stock compressor when a required method is missing (`_REQUIRED_METHODS` in
  `vcc/engine.py`). The tests run against each Hermes release.
- Re-running a command that had already passed because the summary dropped the exit code: covered
  by the command-outcome results (107/108) and the live `/compress` check in `docs/CHANGELOG.md`.

## 21. The last step of the budget fit cut through headings and entries

**Reproduced** with one generated window (30 failing commands and 45 patched files) and measured on
the 72 frozen real windows (`bench/fit.py`). When the summary was over its budget with one log line
left, `_fit` step 4 returned `elide(text, budget)`: the first two thirds and the last third of the
text, joined wherever that fell. At 6,000 chars the generated window lost the headings of Relevant
Files and Commands Run, so their entries stood under Blocked, and 10 of 24 printed entries were
whole and under their own heading. The next compaction read every line back as an entry of the
heading it stood under.

A first compaction rarely gets there (3 of 72 windows, each alone). A later one does, because the
summary carries the lists of every compaction before it: with the windows of each session put
through one engine in order (a simulation, see `bench/fit.py`, here with `--repo <0.4.5>`), 20 of
the 60 later compactions reached the cut, 7 summaries lost a heading, 180 entries were in the wrong
form for their heading and 907 were gone with no count, what the caps of Blocked,
Commands Run, Errors & Fixes and Error Names Seen left out included. Item 9 measured 0 of 22 for windows taken
alone, which still holds.

**Fix (0.5.0).** The fit leaves out whole entries, oldest first, only as many as
the overflow needs, and each section states how many. The count is carried through the next merge.
A heading that had entries always stays. A last resort remains for a budget that the fixed parts
alone are over; it leaves out whole sections and keeps the log heading and its first line. After:
none of the 60 later compactions and none of the 72 windows reach the last resort, no entry is in the
wrong form, and every entry that is left out is counted. In review the order was changed too: list
entries now go before a kept log line (a user turn or a failed result) is shortened, and Blocked's
newest 12 before one is dropped (`docs/HOW-IT-WORKS.md` section 6). The numbers are in
`docs/CHANGELOG.md`.

**Still open:**

- **Long entries are not shortened before whole ones go.** A Blocked entry carries up to 600 chars
  of error text and a Commands Run entry up to four outcome groups. Shortening the oldest ones could
  keep more entries, but a shortened entry has to be read back by the next merge without being taken
  for a different one, and a shortened Blocked entry must still pair with its retry. Not tried.
- **The order is a rule, not a measurement of what the agent needs.** Kept log lines come first,
  then Blocked's newest 12, then whole kept lines of the turns being compacted, then failed results
  an earlier summary printed, then the earlier summary's kept lines whole and those failed results
  whole, then Blocked's older entries, then the other lists, then plain log lines. Under pressure the other lists print far fewer entries than 0.4.5 did
  (item 25 has the numbers). Among those lists the largest gives first, so Errors & Fixes, with the
  longest entries, gives the most. A Commands Run entry that only repeats a Blocked or Errors & Fixes
  entry could go first; that needs a rule for "repeats" and was not tried.
- **A left-out error name or command that comes up again is listed as new.** The count stays, so it
  is an upper bound, and once carried it says so (`… Up to N older entries left out.`), as Relevant
  Files does. An error name then reads `first at` the later row. A command listed again that way
  shows its new runs only; Commands Run's count line says that a command below may have run before.
- **Step 4 loses the counts of a section it leaves out.** The log line names the section, not the
  number, and when it drops log lines it drops the oldest first, which are the notes that count the
  lines left out before. The next compaction then carries lower counts. In the measurements step 4 is
  not reached from 4,000 chars up, and the default minimum budget is 6,000; a review's fuzz saw it at
  1,500 chars only.
- **A command run again, or a file touched again, keeps the place of its first time.** Commands Run
  and Relevant Files are in the order of each entry's first run or touch, in one projection and in a
  chain alike, and their caps (25 commands, 40 files) leave out the first ones. So a command first run
  long ago that just ran again, and failed, can be left out of Commands Run while newer commands stay.
  Its failure is in Blocked, which is in the order of each call's latest failure since review. Moving
  such entries to the end would change both orders and the benchmarks that compare a chain with one
  projection; not done.

## 22. A command started in the background was listed as succeeded

**Reproduced** with Hermes's own result shapes, which are the same from v0.21.7 to v0.23.6. Hermes
answers a background start at once with `{"output": "Background process started", "session_id":
..., "pid": ..., "exit_code": 0}` (`tools/terminal_tool_background.py`). `_result_from` read exit
code 0 as a finished success, so the command was listed as `succeeded (exit 0)` and the start
counted as the retry that worked. The real exit arrives in a process tool result
(`terminal_backends/process_registry.py`, `tools/process_registry.py` before v0.23.6), and that call
was keyed by its action alone: a failure was filed as process_manage `wait`, and a wait on any other
process that ended well moved it to Errors & Fixes. A background `pytest -q tests/` that exits 1,
followed by a wait on another process that exits 0: the summary said pytest succeeded, said the
failure was fixed, and Blocked was empty.

Measured with `bench/background.py` on 12 generated sessions: 22 of 33 statements that the
transcripts do not support. In a longer session at 6,000 chars, 2 of 6 background commands were
listed with their real outcome (the two that exited 0) and none of the 3 failures was in Blocked. In
the 21 frozen benchmark sessions (900 terminal results), all 4 commands started in the background
were listed as `succeeded (exit 0)`; 2 of those 4 calls carry no `background` argument.

**Fix (0.5.0).** A start is recognised by its result and reads `started in the
background`; it is no success and fixes nothing, and starts in a row collapse (`(2 times)`). A
process result in the same compaction that reports the exit puts the plain outcome in the place of
the start (`failed (exit 1)`, `succeeded (exit 0)`, `killed`). A failure is filed in Blocked under
the process call that reported it, as in 0.4.5, but keyed and printed with its session id. Only an
exit is final, a kill is not a failure, one process has one outcome, an exit 0 fixes only what
failed before that run was started, and process calls are keyed with their session id. The rules
are in `docs/HOW-IT-WORKS.md` section 6 and the numbers in `docs/CHANGELOG.md`. After: 0 of the 33
statements, 6 of 6 commands with their real outcome, 3 of 3 failures in Blocked, and the 4 real
starts read `started in the background`.

**Tried and backed out.** A first version put the session id in the wording (`started in the
background (proc_...)`, `background proc_... failed (exit 1)`), filed a background failure under the
command, and used the id to put an exit reported in a later compaction on the command's line, with
the command the result names as a fallback. Its Commands Run lines were longer, and in review on the
72 frozen windows the room came out of the log: compared with 0.4.5, some windows had fewer user lines
or failed results. That version is not kept. The release keeps only what is lossless against 0.4.5
on those windows, which `bench/focus.py --before` checks.

**Still open:**

- **The completion notice is not read.** Hermes tells the agent about the end of a background
  process in a runtime row in the user role (item 15). The projector does not read that row as a
  result, so a command that is never polled or waited on stays `started in the background` although
  the transcript holds its exit. Reading it needs the line kind item 15 asks for.
- **An exit reported in a later compaction is not on the command's line.** The wording names no
  process, so the summary cannot tell which start a later exit belongs to. The line keeps `started in
  the background`, and a failure is filed in Blocked under the process call, as in 0.4.5. A report of
  the same exit by another call in a later compaction (a `poll` after a `wait`) gets an entry of its
  own. A kill is not a failure there either.
- **A background failure stays under its process call.** Blocked is keyed by the call, so a later
  success of the command, in the foreground or in the background, does not move that entry to
  Errors & Fixes. The command's line shows the success; the Blocked entry stays, cited at the report.
  This errs towards Blocked, never towards "fixed".
- **A stubbed start reads as before.** Up to Hermes v0.23.2 the summary step gets a one-line stub in
  place of each old tool result, and on any version a row that the opt-in prune replaced is a stub.
  ``[terminal] ran `cmd` -> exit 0, 1 line output`` cannot be told from a short command that
  finished, so it reads `succeeded (exit 0)`. The call's `background` argument together with such a
  stub would identify the starts that carry the flag (2 of the 4 in the frozen sessions). Not done:
  the flag is also on a start that failed, and the stub of that one has to be checked first.
- **The longer text takes room.** A poll's output is not quoted, as in 0.4.5; the session id of a
  process call and the background wording still take room. With the budget fit of 0.5.0 that room
  comes out of plain log lines and list entries, not out of user lines or failed
  results: a sweep of 37 generated sessions from 4,000 to 24,000 chars in steps of 100 with three
  kinds of focus (22,311 projections with a session id and as many without; a scratch script) drops
  no user line or failed result that 0.4.5 printed and shortens none it printed whole, and neither
  does any of the 72 frozen windows (`bench/focus.py --before`).
- **A background exit 0 is paired by the order of the starts, and leaves some real fixes in
  Blocked.** It fixes nothing when any run of the command that was started after it has failed,
  also when the Blocked entry stands for an older failure that it would fix. It fixes nothing when
  its start is in an older part of the session than the exit. Both err towards Blocked.
- **Across compactions the shell tool is taken to be `terminal`.** The Commands Run wording does not
  hold the tool name. Hermes has one shell tool, and only Hermes answers a start in this form.

## 23. Two long commands that are printed alike are listed as one, and one can mark the other as fixed

**Reproduced** with a generated session (`tests/transcripts.py:lookalike_commands`) and counted on
real data. The projector names a call by its tool and its target as printed (`vcc/projector.py`,
`key = f"{name}:{call_target}"`): cleaned and cut to 160 chars, which keeps the first 106 and the
last 51. Two commands of more than 160 chars that differ only in the middle get the same name. In
the generated session the two differ in one option, `--mode strict` and `--mode lenient`; the first
exits 2 and the second exits 0. The summary then says two things the rows do not support:

- Commands Run has one entry for both, `failed (exit 2), then succeeded (exit 0)`, as if one
  command had been run twice.
- The failure leaves Blocked and is listed in Errors & Fixes as `fixed at` the result of the other
  command. The command that failed never passed.

Counted with `bench/proofs.py`, which compares the full text of the commands (counts only). In the
21 frozen benchmark sessions at two sizes: 2 of 392 command entries stand for several commands, and
2 of 9 fix entries cite a success of another command that is printed alike. On the 72 frozen
windows: 6 of 1,070 command entries and 2 of 73 fix entries. (The counts are smaller than in the
first count, 2 of 475, 3 of 14, 7 of 1,143 and 2 of 83, because the fit of 0.5.0
leaves more entries out under pressure; it does not change how calls are named.)

**Not fixed.** The fix changes the summary text, so it needs its own before and after and a look
at the benchmark hashes. Options: name a call by its full cleaned target, or a digest of it, and
keep the printed form; where two names print alike, print the part that differs. `bench/proofs.py
--synthetic` reports the case under `known_defects` and does not fail on it. When it is fixed, move
`lookalike_commands` into the checked sessions.

**By design, and counted on its own** (`same_target_other_arguments`): a failure also counts as
fixed when a later call of the same tool on the same target passes with other arguments, for
example another patch to the same file with another `old_string`. 2 of 9 fix entries in the
frozen sessions and 22 of 73 on the frozen windows. The entry
cites the row, so a reader can check whether that call was the fix.

## 24. A path with a Unicode line separator breaks its Relevant Files entry at the next compaction

**Reproduced** with a `write_file` to a path that contains U+2028 (LINE SEPARATOR). It came up when
the generated fuzz sessions of `bench/bench.py` (`_FUZZ`) were put through the section checks (2 file
entries there, none in the frozen real sessions and windows). The projector prints the path as it is. The merge reads the lists of the
previous summary with `splitlines()` (`vcc/projector.py`, `_bullets`), and Python splits there on
U+2028, U+2029, U+0085 and a few control characters as well as on a newline. So at the next
compaction the entry is read as two lines. The first, the path up to the separator with no verb, is
kept as the entry; the rest of the name and the verb are dropped. For the path `/home/u/p/odd`,
U+2028, `name.py`, written once, the second summary lists `- /home/u/p/odd`.

**Not fixed.** The fix is in what the projector prints (replace such characters in a path, as
`clean` does for other text) or in how the merge splits (on a newline only). Either changes summary
text for paths of this kind only and needs a test over both orders: a summary written before the
fix and merged after it.

## 25. What 0.5.0 trades, for the owner to review

Review asked that no user line or failed result that 0.4.5 printed be lost, in one projection and in
a chain of compactions. With the same input at the same budget the release meets that on every
measurement here, and pays for it in list entries. Where each version carries its own earlier
summaries it does not meet it everywhere (below). The numbers are in `docs/CHANGELOG.md` (the item on
the size limit and the item on inherited failed results).

- **Lists print fewer entries under pressure.** The fit leaves list entries out before it shortens
  a kept log line, so where 0.4.5 printed its lists whole and cut every kept line to 160 chars, this
  release keeps the lines and counts the entries. In the 60 later compactions of the frozen windows
  through one engine (`bench/fit.py --events`) the lists print 1,224 entries where 0.4.5 printed 2,605
  whole and in place (Errors & Fixes 31 against 369, Relevant Files 203 against 745, Commands Run 538
  against 970), and the log keeps 3,287 lines against 1,617. 30 generated sessions compacted one
  after another print 81, 137 and 194 entries at 5,000, 6,000 and 8,000 chars, against 959, 976 and
  1,011. At 6,000 chars the 21 benchmark sessions name 18 of 67 modified files and 407 of 618
  commands anywhere in the summary, against 40 and 501, and 64 of 64 user requests against 47.
  Blocked gives last, but it gives too: in the generated chains of `bench/chain.py --before`, 11,433
  Blocked entries that 0.4.5 printed whole are counted instead, each time with every other list
  already empty (8,387 before Blocked was put in the order of each call's latest failure: in its
  place it prints entries of calls that failed again, which 0.4.5 left out too). Below 4,000 chars a Blocked count carried from an earlier summary can stand next
  to entries of other lists (8 later summaries from 2,000 to 2,750 chars in a scratch run, each only
  through the chain). Hermes appends the user turns of the current region verbatim after the summary
  (up to 24,000 chars), so a user line of these turns is usually there twice; the failed results and
  the inherited user lines are not.
- **The newest inherited failed results go after every other droppable line** (fit step 1). A
  failed result that an earlier summary printed was dropped in turn with the other inherited lines;
  the newest of them now go last, after the plain lines of the new turns too. Before the first of
  them goes, the lists make room, and then the lines of the previous summary are shortened
  (inherited failed results to 160 and 80 chars, its user lines to 160), so that a line is cut
  instead of dropped. Without that order, 1,162 of the 26,158 later summaries of the generated
  chains keep a user line or failed result less than 0.4.5 did (874 of them on the same input); with
  it, 27 (both before Blocked was put in the order of each call's latest failure; with it, 28). It costs list entries: 2,027 against 2,075 on the 72 windows alone, 1,224 against 1,463 in
  the 60 later compactions.
- **What earlier summaries pass on is bounded** (found in review). With every inherited failure held
  back, failures that no later call retries piled up: by the tenth compaction of a session with four
  such failures each time, a 6,000-char summary kept none of the newest turns' plain lines, no entry
  of another list, and 40 Blocked entries (44% of it). Now Blocked carries the previous summary's 12
  newest entries and counts the rest, and the fit holds back the 12 newest inherited failed results,
  and more only while all of those take no more than an eighth of the budget, each counted at 80 to
  160 chars (`_late_failed`). The same session now keeps 8 to 12 of the newest turns' 12 plain lines
  at 6,000 chars and all 12 at 8,000 and 12,000, with at most 16 Blocked entries. The bound is the
  owner's to review, on two counts:
  - It costs old failed results. In the frozen windows through one engine 206 of 501 failed results
    that a previous summary printed are whole and 306 present, against 269 of 557 and 376 holding
    back all of them; on generated chains the lines kept better than 0.4.5 fall from 72,668 to 68,443
    (68,408 since Blocked is in the order of each call's latest failure).
    The room goes to newer lines kept whole (log chars per summary stay about the same).
  - A bound of 12 lines alone was tried first. It dropped, at budgets of 22,000 chars and more,
    failed results that 0.4.5 kept on the same input (6 of 16,800 projections on a previous summary
    that 0.4.5 wrote, 15 chains worse on the same input). Holding back an eighth of the budget with
    each line counted at its length (at most 160) left 5 plain lines of the newest turns at 6,000
    chars by the twentieth compaction, and a quarter left 6 by the tenth. The rule kept is the one
    measured best on both: 0 and 0, and 8 lines.
- **What is still lost, only through the chain.** This release's earlier summaries keep more than
  0.4.5's (user lines whole where 0.4.5 cut them, failed results it dropped), so a later compaction
  has more to fit, and at the same budget it sometimes keeps a line less than 0.4.5's own chain did:
  28 of 26,158 later summaries of the generated chains (1 user line and 4 failed results of the
  current turns shortened; of the lines an earlier summary printed, 37 failed results shortened
  and 6 dropped; 27 and 5 before Blocked was put in the order of each call's latest failure), and 1 of the 43 merging summaries of the frozen windows through one engine (3
  user lines shortened). On the previous summary that 0.4.5's chain
  wrote, this release loses none of those lines, and each of the 28 keeps another line better than
  0.4.5. Given a previous summary that this release wrote, 18 of 16,800 projections shorten 23
  inherited user lines and 3 inherited failed results that 0.4.5 prints whole from that input. The
  orders measured that leave out a part of this one lose more (177 and 1,162 later summaries).
  `bench/chain.py --before` and `bench/fit.py --events --before` exit with an error on these.

Options, none tried: shorten old list entries before they are counted (item 21); keep a few entries
of each list as Blocked keeps its newest 12; let a user turn that Hermes's verbatim user block also
holds be shortened before list entries go.

## 26. At the second compaction Hermes's own task snapshot names the session's first request

**Reproduced** through the real `compress()` on Hermes v0.23.6 with its defaults (a head of 3
messages, a tail that keeps the newest user turn). Hermes protects the session's first messages at the
first compaction only (`_effective_protect_first_n`), so at the second they are in the window, ahead
of turns newer than the previous summary. Hermes grounds the task snapshot in the newest user turn of
the window (`_ground_historical_task_snapshot`). When the turns after the previous summary hold no
user turn, that is the session's first request, although the previous summary named a later one. A
session whose first summary names `Now tag the release.` gets a second snapshot that names
`Fix the flaky login test.`, with stock Hermes and, before the review, with vcc.

**Not reported to Hermes.** With Hermes's defaults the newest request is never lost: it is in the
tail, or merged into the message below the summary, and the snapshot says it is historical. In every
shape tried it was below the summary, so the stock summary is not wrong by Hermes's own rules.

**Handled in the engine.** The projector keeps the previous summary's request as the task when the
newer turns have none, and the engine grounds Hermes's snapshot in the turns newer than the previous
summary when the projector merged its own previous summary and that summary named a request
(`vcc/engine.py`, `_names_a_request`). Where those turns hold a user turn, the result is what Hermes
writes anyway. `tests/test_engine.py:test_hermes_still_names_the_first_request_where_the_engine_keeps_the_later_one`
runs stock Hermes on that session and fails when its snapshot stops naming the first request. Nothing
in vcc breaks then: the engine still hands Hermes only the newer turns. The narrower grounding can
then be dropped, once the other tests still pass without it.

## 27. A `/compress` from the Webapp or Desktop for a chat whose agent is loaded gets Hermes's stock summary

**What.** The Webapp and Desktop send a manual `/compress` as `session.mutate` with `operation:
compress`. For a chat of the Webapp's own (a local session) the gateway runs `prepare_compress`
(`gateway/session_mutations.py:358-367`), which takes the chat's agent from the gateway's cache when it
is loaded (`gateway/session_mutation_compress.py:84-85`). With that agent there, `_plugin_engine`
returns None for every engine that is an instance of `ContextCompressor` (`:210-212`), and Hermes
builds a fresh stock `ContextCompressor` and summarises with the LLM (`:102-114`). `VccEngine` is a
subclass of `ContextCompressor`, so that `/compress` gets Hermes's stock summary, with a model call,
not the projection. The same check is in Hermes v0.23.0 (`_plugin_engine`, from line 165 of the same
file): it is not new in v1.0, only reached more often, because a Webapp chat's agent now lives in the
gateway.

These still use vcc: every automatic compaction; `/compress` typed in a messaging chat (Discord and
the like), also when that chat is opened in the Webapp, which goes to the chat's own compression
pipeline (`gateway/session_mutations.py:282-286`, `gateway/session_messaging_compress.py:65-164`)
and a temporary agent whose init selects the plugin engine; and a `/compress` of a chat with no loaded
agent (after a gateway restart, after the cache let the agent go, or right after a committed
`/compress`, which ends it: `gateway/session_mutations.py:513-514`), which selects the configured
engine (`gateway/session_mutation_compress.py:215-216`) and compresses with it (`:153-169`).

**How confirmed.** Read in Hermes's source twice, independently (the 0.5.0 build and its review), with
the same result. Seen live on Hermes v1.0.6: in a chat attached to the gateway (a local session, the
path the Webapp takes), with `/vcc on` set, a `/compress` after two turns logged `Compression summary
call dispatched` and Hermes's auxiliary compression call, and no `vcc:` line, so Hermes's stock
compressor wrote the summary. `/vcc` itself worked in that chat (status, on and off, each logged by the
plugin). The branch for a chat with no loaded agent was not tried live. Two tests:
`tests/test_engine.py:test_which_engine_hermes_picks_for_a_webapp_compress_of_a_live_chat`
calls `_plugin_engine` with a loaded agent that holds a vcc engine and accepts both answers: None (the
stock compressor, up to at least Hermes v1.0.7) or that same vcc engine (once Hermes compares the exact
class), so it passes before and after the fix;
`test_a_webapp_compress_of_a_cold_session_is_projected_by_vcc` runs Hermes's `_engine_compress` with a
vcc engine and asserts a projection with no model call.

**Impact.** A `/compress` typed in a Webapp or Desktop chat right after a turn costs a summary call
(on a local model, a long generation) and leaves Hermes's stock summary: no `[#N]` references and no
log quoted from the rows. The next automatic compaction of the chat is vcc's again and merges
that summary as it merges any summary that is not its own (bounded,
`tests/test_projector.py:test_merge_with_llm_summary_keeps_it_bounded`). README.md lists it under
Limitations.

**Why the plugin cannot fix it cleanly.** The check runs in Hermes's gateway before any engine method
is called; the engine is asked nothing. Getting past it would mean patching Hermes's function at load
time, or not subclassing `ContextCompressor`. The plugin never patches Hermes, and the subclass is what
gives it Hermes's own `compress()`: the window, the tail, the post-processing and every other step it
inherits unchanged. Nothing in `vcc/` works around it.

**Upstream fix.** One line in `_plugin_engine`: treat only the built-in compressor as built in, by its
exact class (`type(engine) is ContextCompressor`, as `agent/conversation_compression.py:1495` already
does for the engine's database) or by the engine's `name` (`"compressor"` for the built-in,
`agent/context_compressor.py:2018-2019`; `"vcc"` here). Reported as Hermes issue #147875, with a fix
proposed in Hermes pull request #147884. Both checks (`:212` here and `:117` in the side note below)
are the same in Hermes v1.0.7 and on Hermes `main` of 2026-12-18.

**Side note: the cold branch does not end a subclass engine.** For a chat with no loaded agent,
`_plugin_engine` builds the engine for this one `/compress` (`:213-240`) and binds it to a plugin
database that Hermes opens for every engine that is not exactly `ContextCompressor`
(`agent/conversation_compression.py:1488-1503`). The cleanup for such a one-off engine, `_end_engine`
(`gateway/session_mutation_compress.py:172-179`: `on_session_end`, then closing that database), runs
after the `/compress` only when `owner.owned` is true (`:121`, `:264`), and `owned` is set with
`not isinstance(compressor, ContextCompressor)` (`:117`). For a subclass such as vcc it is false, so
after a committed or a no-change `/compress` the engine's `on_session_end` is not called and Hermes
does not close that database; it goes when the objects are collected. (When the compress raises,
`:98-100` does call `_end_engine`.) The exact-class check at `:117` would fix this too.
