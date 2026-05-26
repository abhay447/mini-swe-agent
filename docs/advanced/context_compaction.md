# Context compaction requirements

This document specifies how mini-SWE-agent should estimate prompt size and compact conversation history when a run approaches the language model context window.

## Goals

Context compaction should let long-running agents continue working without losing the stable prompt prefix or the most recent task state. It should reduce prompt size before the model rejects a request for exceeding the context window, while preserving enough information for the agent to make correct next-step decisions.

The compaction design has seven goals:

1. Trigger predictably when the current prompt reaches a configured fraction of the model context window.
2. Preserve the static prompt prefix so provider prompt caching can still apply.
3. Keep recent work available in two tiers: durable world state and current running memory.
4. Keep the freshest interactions verbatim whenever possible.
5. Avoid repeated compactions on adjacent turns.
6. Preserve a full audit trail even when the prompt sent to the model is compacted.
7. Offer simple sliding-window, deterministic coding-memory, and LLM-assisted memory strategies.

## Definitions

An interaction is a contiguous group of messages that begins with an agent/model response and includes the resulting observations or follow-up user/tool messages until the next agent/model response. The initial system message and initial task/user message are seed messages, not interactions.

World state is durable information extracted from older interactions. It should contain facts that remain true across the task, such as files inspected, decisions made, constraints discovered, bugs fixed, commands run successfully, and known failures that affect future work.

Current running memory is a compact summary of the most recent interactions. It should preserve near-term control-flow state: the current plan, recently executed commands, active errors, files being edited, and pending verification.

Verbatim interactions are unmodified original messages retained after the compaction memory message. These are the freshest source of truth.

The message archive is the full, uncompact history of the run. It is used for auditability and future retrieval workflows. Compaction may change the prompt messages sent to the model, but it should not destroy the archive.

## Strategy selection

Compaction should be configurable from both YAML and the `mini` CLI. The CLI flag is:

```bash
mini \
  --compaction-strategy coding_memory \
  --compaction-threshold 0.7 \
  --compaction-context-window 1000000 \
  --compaction-chars-per-token 4 \
  --compaction-cooldown 3 \
  --compaction-recent-interactions 10 \
  --compaction-verbatim-interactions 3
```

Supported strategies:

- `off`: disable compaction.
- `sliding_window`: preserve seed messages and keep only the freshest interactions that fit.
- `coding_memory`: preserve seed messages, insert tiered memory, and retain freshest verbatim interactions when they fit.
- `llm_memory`: ask the active model to summarize memory tiers first, then apply the same truncation and fitting fallback as `coding_memory`.

The default strategy is `coding_memory`.

The CLI flags map to these agent config keys:

- `--compaction-strategy` -> `agent.compaction_strategy`
- `--compaction-threshold` -> `agent.compaction_threshold`
- `--compaction-context-window` -> `agent.compaction_context_window`
- `--compaction-chars-per-token` -> `agent.compaction_chars_per_token`
- `--compaction-cooldown` -> `agent.compaction_cooldown`
- `--compaction-recent-interactions` -> `agent.compaction_recent_interactions`
- `--compaction-verbatim-interactions` -> `agent.compaction_verbatim_interactions`

## Triggering

Before every model call, the agent should estimate the token usage of the exact message array that will be sent to the model, including static tool schemas when the active model sends tools.

Provider token counting is preferred. If provider token metadata is unavailable, the agent may use a deterministic character-based fallback estimate, as long as a context window is configured.

Compaction must trigger when:

- `compaction_threshold` is greater than `0`.
- The model reports a context window.
- `estimated_tokens / context_window >= compaction_threshold`.
- The compaction cooldown has elapsed.

The default threshold is `0.7`, so compaction starts at 70% of the context window.

If token usage cannot be estimated and no fallback context window is configured, compaction should not run. The agent should continue normally.

The fallback context window should be configurable with `compaction_context_window`. The fallback character-to-token ratio should be configurable with `compaction_chars_per_token`.

## Cooldown

Compaction should not run too frequently. After compaction, the agent records the current model-call count. Further compactions are skipped until at least `compaction_cooldown` model calls have passed.

The default cooldown is `3` model calls.

## Prompt caching

The agent must keep the first two seed messages in place and unchanged:

1. System prompt.
2. Initial task/user prompt.

The compaction memory message should be inserted after these seed messages. This preserves the stable prompt prefix for providers that support prompt caching.

## Memory layout

After compaction, the message array should have this shape:

```text
[
  system seed message,
  initial task/user seed message,
  compaction memory message,
  optional verbatim messages from the freshest interactions
]
```

The full uncompact archive should remain available separately from this compacted prompt array.

The compaction memory message should contain both memory tiers:

```text
<context_compaction>
Older conversation history was compacted because the prompt approached the model context window.

## World State
...

## Current Running Memory
...

Use the verbatim interactions below as the freshest source of truth.
</context_compaction>
```

The memory message must be marked in `extra` metadata so future compactions can remove and replace prior compaction messages instead of recursively summarizing them.

## Strategy behavior

### Sliding window

The `sliding_window` strategy is intentionally simple:

1. Preserve the seed messages unchanged.
2. Remove prior compaction messages.
3. Keep the most recent interactions that fit under the threshold.
4. Drop older interactions without summarizing them.

This strategy is cheap and deterministic, but it can lose important long-term task state.

### Coding memory

The `coding_memory` strategy is the default. It is designed for coding agents where command outputs, file contents, and error logs dominate prompt growth.

It should:

1. Preserve the seed messages unchanged.
2. Summarize older interactions into world state.
3. Summarize recent interactions into current running memory.
4. Prefer summaries of useful command-output information over retaining large raw outputs.
5. Keep the freshest interactions verbatim when they fit.

The verbose command outputs should remain in the message archive even when compacted out of the model prompt. A future retrieval tool can use the archive to recover a full output by message ID without rerunning the command.

### LLM memory

The `llm_memory` strategy has the same final prompt layout as `coding_memory`, but it first asks the active model to summarize the durable world state and current running memory. The generated summaries are then passed through the same candidate-fitting loop as deterministic memory:

1. Preserve the seed messages unchanged.
2. Ask the model for compact world-state and running-memory summaries.
3. Insert the LLM-generated summaries into the compaction memory message.
4. Reduce verbatim interactions and truncate summaries if the candidate remains too large.
5. Fall back to deterministic summaries if the model summary call fails.

This strategy can preserve semantic task state better than pure truncation, but it costs extra model calls during compaction and depends on the active model producing useful summaries.

## Retention policy

Compaction should follow this retention order:

1. Preserve the seed messages unchanged.
2. Summarize older interactions into world state.
3. Summarize the most recent `compaction_recent_interactions` interactions into current running memory.
4. Keep the most recent `compaction_verbatim_interactions` interactions verbatim if the post-compaction estimate fits under the threshold.

Defaults:

- `compaction_recent_interactions = 10`
- `compaction_verbatim_interactions = 3`

## Fallback compression

After building a compacted candidate, the agent should estimate the candidate token usage again.

If the candidate is still at or above the threshold, the agent should progressively reduce retained detail:

1. Keep the same memory tiers but reduce the number of verbatim interactions.
2. If needed, drop verbatim interactions entirely.
3. Shorten summary text and retry.

If every fallback candidate is still too large, the agent should keep the smallest candidate and log a warning. It should not raise solely because compaction failed to get below the threshold.

## Serialization

Serialized trajectories should include:

- Last known token usage estimate.
- Number of compactions performed.
- The compacted message array, including the memory message metadata.
- The full message archive when compaction has occurred.

This allows inspection tools and downstream runners to understand when and how history was compacted.

## Test requirements

The compaction test suite should cover:

- Token usage estimation receives the current seed messages before query.
- Fallback character-based estimation can trigger compaction when provider token counting is unavailable.
- CLI compaction flags are passed into agent config without dropping explicit zero-like values.
- The 70% threshold triggers compaction in the agent loop.
- `off` disables compaction.
- `sliding_window` keeps recent interactions without inserting a memory message.
- Seed messages are preserved unchanged.
- The compaction memory message contains `World State` and `Current Running Memory`.
- `llm_memory` uses a model-generated summary before truncating memory text.
- `llm_memory` falls back to deterministic summaries when the summary call fails.
- Older interactions are summarized into world state.
- The last three interactions are retained verbatim when the compacted prompt fits.
- Verbatim interactions are reduced when the compacted prompt remains too large.
- Large command outputs are truncated in summaries rather than copied wholesale.
- Cooldown prevents repeated compaction on adjacent turns.
- Prior compaction messages are replaced rather than summarized recursively.
- Serialized model stats include token usage and compaction count.
- The uncompact message archive is serialized after compaction.
