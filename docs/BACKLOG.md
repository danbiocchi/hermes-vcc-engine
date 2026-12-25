# Backlog

Known problems and planned work. Item numbers stay as they are, because the changelog and the tests refer to them. How each closed item was found and fixed is in [CHANGELOG.md](CHANGELOG.md) and in this file's history.

## Open

| # | Item | Kind | Priority |
|---|---|---|---|
| 13 | Hermes compacts an idle chat at half the configured threshold | Hermes behaviour | held by the engine; needs a Hermes setting |
| 27 | A `/compress` from the Webapp or Desktop for a chat whose agent is loaded gets Hermes's stock summary | Hermes behaviour | medium for Webapp and Desktop users |
| 7 | Does an agent continue a task as well after several compactions? | evaluation | medium |
| 29 | Hermes caps a summary at 5% of the window, so `budget_ratio` above `0.05` has no effect | Hermes behaviour | low |
| 31 | With a small size limit, two runs of one command can be counted as one | gap | low |
| 33 | Rows that Hermes joined without noting their lengths are split by rules | gap | low |

### 13. Hermes compacts an idle chat at half the configured threshold

Hermes v0.23.3 and later compact a chat while it sits idle once its context is at least half of the compaction threshold, and has no setting for it. With `compression.threshold_tokens: 400000` that is from 200,000 tokens, earlier than anyone asked for. It happens only on a model whose cache window and prices Hermes knows.

The engine holds it. Hermes's gate (`agent/prompt_cache_lifecycle/edge.py:_compressor_blocked`) asks the compressor for its failure cooldown, and the engine answers that one caller with a cooldown while the chat is under its threshold. `context.vcc.idle_compaction: true` gives Hermes's behaviour back. Section 8 of [HOW-IT-WORKS.md](HOW-IT-WORKS.md) has the details.

**What is left.** The hold knows the gate by its module and function name. If Hermes renames it, the hold does nothing, the engine warns once, and its status reads `NOT held`. The clean fix is a Hermes setting, or a gate that asks the engine's `should_compress`. Three other places for the hold were tried (`compress()`, the failure breaker, `has_content_to_compress`), and each left a trace in the session: a stored token count of 0, a dropped agent or a warning.

### 27. A `/compress` from the Webapp or Desktop for a chat whose agent is loaded gets Hermes's stock summary

For a chat whose agent is in the gateway's cache, Hermes runs a manual `/compress` through `_plugin_engine` (`gateway/session_mutation_compress.py`), which returns nothing for every engine that is an instance of `ContextCompressor`. `VccEngine` is a subclass, so Hermes builds its stock compressor and summarises with a model call. The next automatic compaction is vcc's again and merges that summary.

Not affected: automatic compaction, `/compress` typed in a messaging chat, and a `/compress` of a chat with no loaded agent.

**Upstream.** Reported as Hermes issue [#147875](https://github.com/NousResearch/hermes-agent/issues/147875); the fix, comparing the exact class, is proposed in pull request [#172772](https://github.com/NousResearch/hermes-agent/pull/172772). The plugin cannot fix it without patching Hermes, which it never does. `tests/test_engine.py:test_which_engine_hermes_picks_for_a_webapp_compress_of_a_live_chat` passes before and after the fix.

### 7. Does an agent continue a task as well after several compactions?

`bench/certainty.py` asks factual questions. `bench/continuation.py` runs the real Hermes CLI through a small coding task whose context crosses the trigger several times. The first run (2026-10-26, a local 27B model, two variants, one run per engine) showed no failure to continue with either engine: tests pass 2 of 2, the changed instruction followed 2 of 2, no passed command run again, no fixed error reported as open. That is too few runs to rank them, at about 30 minutes each. One run with 0.6.0 (2026-12-22, a local 35B model, a third variant, three compactions): the tests pass, the report is right, the changed instruction was followed, setup ran once, nothing that had passed was run again, and no fixed error was reported as open.

A run with 0.6.1 (2026-12-22, the same model, a fourth variant, nine compactions, 90 minutes) ended early. The tests passed, the changed instruction was followed, setup ran once and nothing that had passed was run again. The report was wrong: the agent had counted by eye, found the difference itself and was reading the logs again when the context went over the model's window. Hermes had stopped compacting by then. The benchmark compacts from 16,000 tokens, three long logs in the tail that Hermes keeps are more than that, and Hermes stops after two compactions that leave a session over the threshold, whichever engine writes the summary. The last summary had the fixed error as fixed. Before the next run the threshold has to go up, or the logs have to be shorter.

### 29. Hermes caps a summary at 5% of the window

`_compute_summary_budget` allows at most 5% of the context window, and the engine never asks for more than Hermes allows. `budget_ratio` can therefore make a summary smaller, not larger: its default of `0.06` means "whatever Hermes allows", up to `max_budget_tokens`.

### 31. With a small size limit, two runs of one command can be counted as one

A process is started in the first messages of a session, which Hermes keeps out of the first summary. Its end is reported after them, by its id only. The same command also runs in the foreground there, with the same outcome, and the size limit drops the log line of that call. The second summary then takes the two runs for one, and can leave a failure in Blocked that the second run had fixed. It showed in 2 of 101 sessions built for it. The end's log line would have to say that its report named no command.

A failure that was fixed can also stay open when its later success is among the older runs that a long history no longer shows (3 of 17,274 random sessions).

With several background runs of one command at a time, the "fixed" line of a refused retry can be missing. And a refused retry is not back in Blocked when a compaction falls between it and the success of a run that was started before it: the summary has one Blocked entry per call, the failure, and the reason of the refusal is gone with the rows. Commands Run has both the refusal and the success.

For tools other than the shell there is no Commands Run to look into. When such a call failed in the first messages of a session and its retry was skipped or refused before the first compaction, Blocked shows the retry.

### 33. Rows that Hermes joined without noting their lengths are split by rules

Hermes joins user rows that follow each other. From v1.0.8 on it notes the length of each, in memory only, and each row is read by itself. Without that note the split has to go by the text, and a doubt is settled so that no output passes for a request: a request between two reports of background processes can count as output. A model switch between two requests stays in the text, as if the user had quoted it, and so does what a shell hook printed, inside the lines that say so. So does the rest of a personality whose own text has a "]" in front of a blank line.

## Closed

| # | Item | Closed in |
|---|---|---|
| 1 | A blocker fixed after a compaction stayed in Blocked | 0.4.2 |
| 2 | A failed file write was listed as written | 0.4.2 |
| 3 | Successful MCP results lost their payload | 0.4.2 |
| 4 | `memory_context` was accepted but ignored | 0.4.2 |
| 5 | `compression.proactive_prune_*` settings did not reach the engine | 0.4.2 |
| 6 | `max_tokens` never reached a plugin engine | 0.4.2 |
| 8 | Web, browser and MCP results were classified by Hermes's envelope | 0.4.2 |
| 9 | The size fit went over by its own "lines omitted" note | 0.4.2 |
| 10 | JSON results without an `output` string get no excerpt | tested in 0.4.2, not kept: it took room from better lines |
| 11 | Hermes's cold-cache prune ran through the engine with no setting | 0.5.0 |
| 12 | Hermes's reworded terminal stub was not read, so a stubbed failure read as ok | 0.5.0 |
| 14 | A result Hermes replaced with a duplicate note was logged as `ok` | 0.6.0: `outcome not kept` |
| 15 | Hermes's notices in the user role could become the Goal | 0.6.0: they are results |
| 16 | `bench/proofs.py` opens the database through a Hermes class that is going away | 0.6.0: it uses the reader Hermes offers now, and the old class only where that is missing |
| 18 | A command's outcome could grow past four groups | 0.6.0: always the newest four |
| 19 | A request that Hermes restates was logged again each time | 0.6.0 |
| 21 | The last step of the size fit cut through headings and entries | 0.5.0; the fit is new in 0.6.0 |
| 22 | A command started in the background was listed as succeeded | 0.5.0; exits in notices and later compactions 0.6.0 |
| 23 | Two long commands that are printed alike were listed as one, and one could mark the other as fixed | 0.6.0: a cut command ends in a short hash |
| 24 | A path with a Unicode line separator broke its entry at the next compaction | 0.6.0 |
| 25 | Under pressure the lists gave way to the log, down to no entry at all | 0.6.0: each part has a share |
| 26 | At the second compaction Hermes's own task snapshot names the session's first request | handled in 0.5.0; a test says when Hermes changes it |
| 28 | Several open background runs of the same command could not be told apart in a later compaction | 0.6.0: a summary gives the process id of each. Only summaries of 0.5.0 and older have none |
| 32 | Outcomes were compared as the text they are printed as | after 0.6.1: one small type prints a run and reads it back |
| 20 | After a restart between the first and the second compaction, or when the first one came before the first request was answered, the first messages were logged after newer ones | after 0.6.1: the previous summary itself says that they are not in it yet |
| 17 | A typed `/compress` topic made of common words matched most of the log | after 0.6.1: the lines of its rarest word come first |
| 30 | Reasons were found by English words only | after 0.6.1: German, French, Spanish, Portuguese, Italian and Russian too |
| 34 | The summary of a small window could be longer than the window, so Hermes refused the compaction or cut the summary ([issue 4](https://github.com/danbiocchi/hermes-vcc-engine/issues/4)) | after 0.6.1: such a summary is written once more with a smaller limit |
| 35 | Hermes's main branch after v1.1.1 marks the rows in front of a summary, so the engine did not find them, and has stubs for calls that did not finish, which were read as done | after 0.6.1: both are read (tested on main of 2026-12-25) |

## By design

- "Fixed" goes by the tool and its target. A later patch of the same file counts as the retry of a failed one, also with other content. The entry cites both messages.
- The plugin relies on private parts of Hermes and could break on an update. It then runs as the stock compressor and warns. The tests run against each Hermes release.
