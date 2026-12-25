# Instant Context Compactor (Hermes VCC Engine)

![Hermes VCC Engine: instant context compaction](docs/img/banner.png)

[![ci](https://github.com/danbiocchi/hermes-vcc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/danbiocchi/hermes-vcc-engine/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Hermes 0.21.7+](https://img.shields.io/badge/Hermes-0.21.7%2B-8250df)
![LLM calls: 0](https://img.shields.io/badge/LLM%20calls-0-2ea44f)
![Dependencies: none](https://img.shields.io/badge/dependencies-none-2ea44f)
[![views](https://hits.sh/github.com/danbiocchi/hermes-vcc-engine.svg?label=views&color=8250df)](https://hits.sh/github.com/danbiocchi/hermes-vcc-engine/)

**Hermes compaction in 0.05 seconds instead of 8 minutes, and the agent remembers more afterwards.**

When a [Hermes Agent](https://github.com/NousResearch/hermes-agent) conversation fills its context window, Hermes stops and asks your model to summarize everything so far. On a local model you wait minutes for that. This plugin builds the summary with fixed rules and no model call. It keeps the exact commands, exit codes, errors and files, and every line links back to the original message.

![Compaction step: stock Hermes 8 min 8 s, VCC Engine 0.055 s. Wait before the model can reply: 8 min 59 s vs 1 min 10 s. Questions answered correctly after compaction: VCC 91.0%, full transcript 87.1%, stock 76.2%.](docs/img/results.svg)

## Install

```bash
hermes plugins install danbiocchi/hermes-vcc-engine --enable
hermes config set context.engine vcc
```

Restart Hermes: on Hermes v1.0 and later that is the gateway, where every session runs (the CLI, the TUI, the Webapp, Desktop and messaging); on an older Hermes, the CLI or the gateway you use. Each compaction now logs `vcc: projected N turns into M chars in X ms (no LLM call)`.

To go back, run `hermes config set context.engine compressor`.

It needs Hermes `0.21.7` or newer and has no dependencies. The tests pass on `v0.21.7`, `v0.22.2`, `v0.22.4`, `v0.22.5`, every release from `v0.23.0` to `v0.23.6` and every release from `v1.0.0` to `v1.1.1`. On an older Hermes, the tests for things it does not have are skipped.

## Is it for you?

Yes, if you run Hermes on a local or slow model and long sessions stall every time the context fills up. Yes too if you need the agent to keep facts straight across compactions: which command failed, which error came up, which files it changed.

On a fast cloud API the stock summary already takes seconds, so you gain little speed. You can keep both: set `only_local_models: true` and hosted models get Hermes's normal summary while local ones get this one ([configuration](#configuration)).

## How it works

Hermes compacts by keeping the start and the recent end of the conversation and replacing the middle with a summary. The plugin changes one thing: who writes that summary. Hermes still decides when to compact, what stays verbatim, how tool calls are paired, and how messages are redacted and archived.

```mermaid
flowchart TD
    A["Prompt reaches the compaction threshold"] --> B["Hermes splits the conversation<br/>head / middle / recent tail"]
    B --> C["VCC Engine summarizes the middle<br/>rules only, no model call, ~0.05 s"]
    C --> D["Hermes adds its own extras<br/>redaction, verbatim user messages, anchors"]
    D --> E["Model continues with<br/>head + summary with [#N] links + tail"]
    B --> F[("Hermes session database<br/>originals archived, not deleted")]
    E -. "session_search(session_id, around_message_id=N)" .-> F
```

The summary is copied from the recorded messages, not written. This is the output for a small test session where the build fails, the agent patches a file, and the tests pass:

```
## Goal
The build in ~/proj is red, please fix it and keep the public API unchanged.

## Errors & Fixes
- [#1001] terminal `cd ~/proj && pytest -q` — ERROR exit 1: E ImportError: cannot import name 'parse' from 'proj.core' 1 failed → fixed at [#1008]

## Relevant Files
- /home/u/proj/proj/core.py — read; modified (patched)

## Commands Run
- `cd ~/proj && pytest -q` — failed (exit 1), then succeeded (exit 0)

## Detailed Session Log (oldest first)
[#1001] → terminal: `cd ~/proj && pytest -q`
[#1002] ← terminal ERROR exit 1: E ImportError: cannot import name 'parse' from 'proj.core' 1 failed
[#1005] → patch: `/home/u/proj/proj/core.py`
[#1008] ← terminal exit 0: 48 passed in 1.2s
```

Each `[#N]` is the id of the original message. Nothing is deleted: Hermes archives the originals, and the agent can open any of them in full with `session_search`. On the next compaction the previous summary is merged: the goal, the file and command lists and the log carry forward, each command's runs are counted together, and the notes that say how many log lines and files were left out keep adding up.

The sample is shortened. The [full output](docs/HOW-IT-WORKS.md#a-worked-example), the [step-by-step walk through `compress()`](docs/HOW-IT-WORKS.md#3-what-vcc-changes-inside-hermes) and the [reasons it is fast](docs/HOW-IT-WORKS.md#4-why-it-is-faster) are in [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## The evidence

All numbers come from real Hermes sessions on real hardware: Qwen3.8-27B (IQ3_S, llama.cpp) on a GTX 1080 + GTX 1070, with version 0.4.0 of the plugin unless a row names another.

The recall test took 23 real compaction windows and asked the model 416 machine-graded questions about what happened before the cut, each in two wordings. The model saw the exact message list Hermes sends after compaction.

![Share of questions answered correctly. All questions: VCC Engine 91.0%, full window 87.1%, stock Hermes 76.2%, other VCC plugin 74.5%. Independent questions: 88.3%, 83.8%, 70.4%, 67.4%. Unseen windows: 90.4%, 90.2%, 81.1%, 80.1%.](docs/img/holdout.svg)

The lead over stock Hermes is +14.8 points (95% CI +10.7 to +19.1, p < 0.001). It holds on questions written without reading the summarizer, and on windows never looked at during development.

![Questions answered correctly per question type, VCC Engine vs stock Hermes: Did command X succeed? 107/108 vs 71/108. Was command X run? 41/46 vs 25/46. Was error X raised? 18/18 vs 5/18. Did the last command succeed? 24/26 vs 18/26.](docs/img/recall.svg)

| | Stock Hermes | VCC Engine |
|---|---:|---:|
| Summary step, median | 488 s (2 of 23 runs hit Hermes's 15-minute limit) | **0.055 s** |
| Wait before the model can start replying, median | 539 s | **70 s** |
| Model calls per compaction | 1 long generation | **0** |
| Same input gives the same summary | No | **Yes** |
| Statements of a summary that contradict the stored messages, 21 real sessions (0.6.2) | not applicable | **0 of 2,589** |
| `[#N]` links that open the right message, 45 stored summaries (0.6.2) | not applicable | **1,013 / 1,013** |

What these numbers don't show:

- They come from one user's sessions and one local model. Yours may differ.
- The questions are factual. They don't test whether the agent finishes its next task, and they don't ask about decisions or reasoning, which is what an LLM summary is written to capture.
- The +3.8 point lead over never compacting is not statistically significant (p = 0.10). Read it as "about as good as the full transcript".
- The wait is 9x shorter, not 9,000x, because the model still has to read the new prompt after any compaction.
- They were measured before Hermes v0.23.3. Since then Hermes gives the summary step the original tool results instead of one-line stubs, and appends a list of archived tool results to every summary. Summaries are more complete and larger now, with either engine, and the measurements have not been repeated.

Every table, the statistics, the question types where VCC doesn't lead, and nine threats to validity are in [section 7 of HOW-IT-WORKS](docs/HOW-IT-WORKS.md#7-how-it-is-tested-and-how-to-reproduce-it).

## Configuration

Everything is optional. The keys go under `context.vcc` in `config.yaml`.

| Key | Default | Effect |
|---|---|---|
| `budget_ratio` | `0.06` | Summary size as a share of the context window. Hermes allows at most 5%, so only a smaller value changes anything |
| `min_budget_tokens` | `1500` | Smallest summary budget |
| `max_budget_tokens` | `8000` | Largest summary budget |
| `fallback_to_llm` | `true` | If the summary raises an error, use Hermes's stock summary for that pass |
| `only_local_models` | `false` | Use vcc only while the chat model runs locally; hosted models get Hermes's stock summary |
| `cold_cache_prune` | `false` | Let Hermes replace old tool results with one-line stubs once the prompt cache has expired or the model was switched |
| `idle_compaction` | `false` | Let Hermes compact a chat while it sits idle, before it reaches the compaction threshold |

You can also switch hosted models from any chat with `/vcc on`, `/vcc off` and `/vcc default`. Local models always use vcc. `/vcc` alone says whether vcc is in use and what its last summary was.

Hermes v0.23.3 and later shorten old tool results between compactions by themselves, once the prompt cache has expired. With vcc that happens only if you set `cold_cache_prune: true`, or `compression.proactive_prune_tokens` for Hermes's token-triggered prune.

Hermes v0.23.3 and later also compact a chat while it sits idle, from half of the compaction threshold on: with `compression.threshold_tokens: 400000`, from 200,000 tokens. Hermes has no setting for it. With vcc that happens only if you set `idle_compaction: true`. By default an idle chat is left as it is until it reaches the threshold you configured, measured as Hermes's own next-turn trigger measures it: the last prompt plus the last reply. Measured on Hermes's own gateway path with a generated chat at 250,000 tokens: 78 of 134 rows rewritten before, none now. The hold recognises Hermes's idle check by name, so it can stop working after a Hermes update; the engine status (`vcc_idle_compaction`) and the tests say so when it does. The keep-alive requests Hermes sends to an idle chat are not affected. `compression.idle_compact_after_seconds` is Hermes's own opt-in idle compaction (off by default) and is not held: setting it asks for it.

Ranges, how the budget is computed, what counts as a local model, the prune settings, the idle compaction and its limit, and the `/vcc` details are in [section 8](docs/HOW-IT-WORKS.md#8-configuration).

## Security and privacy

- The runtime code makes no network calls and starts no subprocesses. It uses the Python standard library only, with no telemetry.
- It reads Hermes's config and writes one file: a single boolean in `<HERMES_HOME>/vcc_state.json`, when you use `/vcc`.
- Through Hermes's own methods it asks the session store for message ids, and ends the pause that a failed summary call of Hermes's left stored for the session. That is a field of the session's row in `state.db`, and the only thing there it changes.
- It never modifies or deletes session messages.
- Tool output is treated as data. Control characters and chat-template markers are stripped, and quoted text can't open a new section. Fuzz tests cover this.
- Hermes's redactor sees every quoted text before it is cut, and the finished summary again.
- If a Hermes internal it depends on is missing after an update, the engine runs as the stock compressor and logs a warning.

The full list, including the private Hermes internals the engine relies on, is in [section 9](docs/HOW-IT-WORKS.md#9-security-and-privacy). To report a problem, see [SECURITY.md](.github/SECURITY.md).

## Limitations

- It quotes and doesn't reason. There is no Key Decisions section. A reason survives as an excerpt of what the assistant wrote; when a text has to be cut, sentences with "because", "instead of" and the like are kept first (in English, German, French, Spanish, Portuguese, Italian and Russian).
- "Fixed" means the same call later succeeded: the same tool on the same target. A fix that used a different command isn't paired with the failure.
- "Failed" means a non-zero exit code, an error or `success: false` in the tool's result, a call that timed out or was refused, or an exit 0 that Hermes itself marks as masked by a pipe. A grep with no match or a diff that found a difference is not a failure.
- A command started in the background reads `started in the background (proc_…)` until a process result or Hermes's completion notice says how it ended. If neither ever reaches the chat, it stays that way.
- The summary has a size limit. When everything fits, it lists up to 40 files, 25 commands, 12 fixes and 20 error names. When it doesn't, requests, open failures, files and commands each get a share, newest first; list entries are left out whole and counted, and requests and failed results may be shortened ([section 6](docs/HOW-IT-WORKS.md#6-what-it-gives-up)). Anything left out is still in Hermes's database.
- A topic typed with `/compress <topic>` keeps the lines that match it longer, those of its rarest word first. A topic made only of common words helps little.
- The `[#N]` links help only if the agent calls `session_search`.
- The prompt cache still resets after a compaction, as it does with stock Hermes.
- A manual `/compress` sent from the Webapp or Desktop for a chat whose agent is loaded in the gateway is summarised by Hermes's stock compressor, with an LLM call, because Hermes hands that path only to engines that are not subclasses of its own compressor (`gateway/session_mutation_compress.py:210-212`, [Hermes issue #147875](https://github.com/NousResearch/hermes-agent/issues/147875), fix proposed in [#172772](https://github.com/NousResearch/hermes-agent/pull/172772)). Automatic compaction, `/compress` typed in a messaging chat (Discord and the like, also when it is opened in the Webapp) and a `/compress` of a chat with no loaded agent use vcc ([BACKLOG item 27](docs/BACKLOG.md)).

[Section 6](docs/HOW-IT-WORKS.md#6-what-it-gives-up) covers each of these in detail, and [BACKLOG item 27](docs/BACKLOG.md) the last one.

## Benchmarks and development

```bash
git clone https://github.com/danbiocchi/hermes-vcc-engine && cd hermes-vcc-engine
uv venv --python 3.14 && uv pip install pytest
.venv/bin/python -m pytest tests -q          # 1067 tests; CI runs Python 3.11 to 3.14

PY=$(ls -d ~/.hermes/tools/python-*/bin/python3 | head -1)
$PY -I bench/proofs.py --synthetic           # the log and the lists against the stored rows, with planted errors; CPU only
$PY -I bench/bench.py --check-golden         # timings; fails if any output byte changed
$PY -I bench/chain.py                        # several compactions in a row against one: order, goal, counts; no model
$PY -I bench/fit.py                          # what a summary under pressure still holds, next to another version; no model
$PY -I bench/background.py                   # commands started in the background: what the summary says; no model
$PY -I bench/idle_compaction.py              # is an idle chat under the threshold compacted: Hermes's gateway path; no model
```

`bench/bench.py` reads your `state.db` read-only and runs Hermes on a throwaway home folder in the system temp directory, which it deletes afterwards, so its compactions write nothing to your profile.

You can rerun the full head-to-head on your own sessions and model. It takes hours, and your sessions never leave your machine. The commands are in [To reproduce](docs/HOW-IT-WORKS.md#to-reproduce).

Version history is in [docs/CHANGELOG.md](docs/CHANGELOG.md). Known problems and planned work are in [docs/BACKLOG.md](docs/BACKLOG.md).

## Research background

The plugin is an independent, Hermes-specific implementation of the idea in [*View-oriented Conversation Compiler for Agent Trace Analysis*](https://arxiv.org/abs/2603.29678) (VCC, Lvmin Zhang and Maneesh Agrawala): compile an agent trace into a shorter view whose lines keep stable references to the full trace. It is not the authors' compiler, and the numbers on this page are this project's own. [Section 2](docs/HOW-IT-WORKS.md#2-the-idea-from-the-vcc-paper-and-how-this-plugin-adapts-it) explains what was adapted, with the related work.

## License

Apache-2.0.
