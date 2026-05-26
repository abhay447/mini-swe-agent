"""Basic agent class. See https://mini-swe-agent.com/latest/advanced/control_flow/ for visual explanation
or https://minimal-agent.com for a tutorial on the basic building principles.
"""

import json
import logging
import math
import time
import traceback
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel, Field

from minisweagent import Environment, Model, __version__
from minisweagent.exceptions import InterruptAgentFlow, LimitsExceeded, TimeExceeded
from minisweagent.models.utils.content_string import get_content_string
from minisweagent.utils.serialize import recursive_merge


class AgentConfig(BaseModel):
    """Check the config files in minisweagent/config for example settings."""

    system_template: str
    """Template for the system message (the first message)."""
    instance_template: str
    """Template for the first user message specifying the task (the second message overall)."""
    step_limit: int = 0
    """Maximum number of steps the agent can take."""
    cost_limit: float = 3.0
    """Stop agent after exceeding (!) this cost."""
    wall_time_limit_seconds: int = 0
    """Stop agent after this many seconds of wall-clock time. 0 means no limit."""
    compaction_threshold: float = Field(default=0.7, ge=0)
    """Call compact_messages() when estimated tokens reach this fraction of the context window. 0 disables."""
    compaction_strategy: Literal["off", "sliding_window", "coding_memory", "llm_memory"] = "coding_memory"
    """Compaction strategy: off, sliding_window, coding_memory, or llm_memory."""
    compaction_context_window: int = Field(default=0, ge=0)
    """Fallback context window when the model cannot report one. 0 means unknown."""
    compaction_chars_per_token: float = Field(default=4.0, gt=0)
    """Fallback character/token ratio when provider token counting is unavailable."""
    compaction_cooldown: int = Field(default=3, ge=0)
    """Minimum number of model calls between compactions."""
    compaction_recent_interactions: int = Field(default=10, ge=0)
    """Number of recent interactions to summarize in current running memory."""
    compaction_verbatim_interactions: int = Field(default=3, ge=0)
    """Number of recent interactions to keep verbatim after compaction."""
    output_path: Path | None = None
    """Save the trajectory to this path."""


@dataclass
class TokenUsage:
    tokens: int
    """Estimated input tokens for the current request."""
    context_window: int | None = None
    """Model context window, if known."""
    ratio: float | None = None
    """tokens / context_window, if the context window is known."""
    threshold: float = 0.7
    """Configured ratio that triggers compaction."""
    threshold_reached: bool = False
    """Whether the estimate reached the configured threshold."""


class DefaultAgent:
    def __init__(self, model: Model, env: Environment, *, config_class: type = AgentConfig, **kwargs):
        """See the `AgentConfig` class for permitted keyword arguments."""
        self.config = config_class(**kwargs)
        self.messages: list[dict] = []
        self.message_archive: list[dict] = []
        self.model = model
        self.env = env
        self.extra_template_vars = {}
        self.logger = logging.getLogger("agent")
        self.cost = 0.0
        self.n_calls = 0
        self.token_usage: TokenUsage | None = None
        self._world_state = ""
        self._n_compactions = 0
        self._n_compaction_model_calls = 0
        self._last_compaction_call = -10**9
        self._start_time = time.time()

    def get_template_vars(self, **kwargs) -> dict:
        return recursive_merge(
            self.config.model_dump(),
            self.env.get_template_vars(),
            self.model.get_template_vars(),
            {
                "n_model_calls": self.n_calls,
                "model_cost": self.cost,
                "elapsed_seconds": int(time.time() - self._start_time),
            },
            self.extra_template_vars,
            kwargs,
        )

    def _render_template(self, template: str) -> str:
        return Template(template, undefined=StrictUndefined).render(**self.get_template_vars())

    def add_messages(self, *messages: dict) -> list[dict]:
        self.logger.debug(messages)  # set log level to debug to see
        self.messages.extend(messages)
        self.message_archive.extend(deepcopy(list(messages)))
        return list(messages)

    def handle_uncaught_exception(self, e: Exception) -> list[dict]:
        return self.add_messages(
            self.model.format_message(
                role="exit",
                content=str(e),
                extra={
                    "exit_status": type(e).__name__,
                    "submission": "",
                    "exception_str": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
        )

    def run(self, task: str = "", **kwargs) -> dict:
        """Run step() until agent is finished. Returns dictionary with exit_status, submission keys."""
        self.extra_template_vars |= {"task": task, **kwargs}
        self.messages = []
        self.message_archive = []
        self.add_messages(
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
        )
        while True:
            try:
                self.step()
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except Exception as e:
                self.handle_uncaught_exception(e)
                raise
            finally:
                self.save(self.config.output_path)
            if self.messages[-1].get("role") == "exit":
                break
        return self.messages[-1].get("extra", {})

    def step(self) -> list[dict]:
        """Query the LM, execute actions."""
        return self.execute_actions(self.query())

    def query(self) -> dict:
        """Query the model and return model messages. Override to add hooks."""
        if 0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded(
                {
                    "role": "exit",
                    "content": "TimeExceeded",
                    "extra": {"exit_status": "TimeExceeded", "submission": ""},
                }
            )
        self.estimate_token_usage(compact=True)
        self.n_calls += 1
        message = self.model.query(self.messages)
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self.add_messages(message)
        return message

    def _estimate_token_usage_for_messages(self, messages: list[dict]) -> TokenUsage | None:
        estimate = self.model.estimate_token_usage(messages) if hasattr(self.model, "estimate_token_usage") else None
        if not isinstance(estimate, dict) or "tokens" not in estimate:
            if not self.config.compaction_context_window:
                return None
            estimate = {
                "tokens": math.ceil(len(json.dumps(messages, default=str)) / self.config.compaction_chars_per_token),
                "context_window": self.config.compaction_context_window,
            }
        token_usage = TokenUsage(
            tokens=estimate["tokens"],
            context_window=estimate.get("context_window") or self.config.compaction_context_window or None,
            threshold=self.config.compaction_threshold,
        )
        if token_usage.context_window:
            token_usage.ratio = token_usage.tokens / token_usage.context_window
            token_usage.threshold_reached = (
                self.config.compaction_threshold > 0 and token_usage.ratio >= self.config.compaction_threshold
            )
        return token_usage

    def estimate_token_usage(self, *, compact: bool = False) -> TokenUsage | None:
        """Estimate prompt tokens and trigger compaction if configured."""
        self.token_usage = self._estimate_token_usage_for_messages(self.messages)
        if self.token_usage and self.token_usage.threshold_reached and compact and self.config.compaction_strategy != "off":
            self.compact_messages(self.token_usage)
            self.token_usage = self._estimate_token_usage_for_messages(self.messages)
        return self.token_usage

    def compact_messages(self, token_usage: TokenUsage) -> None:
        """Compact conversation history into memory tiers before querying the model."""
        if self.config.compaction_strategy == "off":
            return
        if self.n_calls - self._last_compaction_call < self.config.compaction_cooldown:
            return
        if len(self.messages) <= 2:
            return
        if self.config.compaction_strategy == "sliding_window":
            self._compact_sliding_window(token_usage)
            return
        source_messages = [message for message in self.messages if not self._is_compaction_message(message)]
        seed_messages = deepcopy(source_messages[:2])
        interactions = self._split_interactions(source_messages[2:])
        if not interactions:
            return

        old_world_state = self._world_state
        older_interactions = (
            interactions[: -self.config.compaction_recent_interactions]
            if self.config.compaction_recent_interactions
            else interactions
        )
        llm_current_memory = None
        if older_interactions:
            if self.config.compaction_strategy == "llm_memory":
                self._world_state = self._llm_world_state(old_world_state, older_interactions) or self._merge_world_state(
                    old_world_state, self._summarize_interactions(older_interactions)
                )
            else:
                self._world_state = self._merge_world_state(old_world_state, self._summarize_interactions(older_interactions))
        if self.config.compaction_strategy == "llm_memory":
            llm_current_memory = self._llm_current_memory(interactions)

        candidate_messages = self.messages
        for summary_chars in (800, 400, 200):
            for n_verbatim in range(min(self.config.compaction_verbatim_interactions, len(interactions)), -1, -1):
                candidate_messages = self._build_compacted_messages(
                    seed_messages=seed_messages,
                    interactions=interactions,
                    n_verbatim=n_verbatim,
                    summary_chars=summary_chars,
                    current_running_memory=llm_current_memory,
                    memory_source="llm" if llm_current_memory else "deterministic",
                )
                estimate = self._estimate_token_usage_for_messages(candidate_messages)
                if estimate is None or not estimate.threshold_reached:
                    self.messages = candidate_messages
                    self._last_compaction_call = self.n_calls
                    self._n_compactions += 1
                    return
        self.messages = candidate_messages
        self._last_compaction_call = self.n_calls
        self._n_compactions += 1
        if token_usage.context_window:
            self.logger.warning(
                "Compacted messages but token estimate is still above %.1f%% of the context window.",
                token_usage.threshold * 100,
            )

    def _compact_sliding_window(self, token_usage: TokenUsage) -> None:
        source_messages = [message for message in self.messages if not self._is_compaction_message(message)]
        seed_messages = deepcopy(source_messages[:2])
        interactions = self._split_interactions(source_messages[2:])
        if not interactions:
            return
        candidate_messages = self.messages
        for n_verbatim in range(min(self.config.compaction_recent_interactions, len(interactions)), -1, -1):
            verbatim_interactions = interactions[-n_verbatim:] if n_verbatim else []
            candidate_messages = [
                *seed_messages,
                *[message for interaction in verbatim_interactions for message in interaction],
            ]
            estimate = self._estimate_token_usage_for_messages(candidate_messages)
            if estimate is None or not estimate.threshold_reached:
                self.messages = candidate_messages
                self._last_compaction_call = self.n_calls
                self._n_compactions += 1
                return
        self.messages = candidate_messages
        self._last_compaction_call = self.n_calls
        self._n_compactions += 1
        if token_usage.context_window:
            self.logger.warning(
                "Sliding-window compaction still exceeds %.1f%% of the context window.",
                token_usage.threshold * 100,
            )

    def _is_compaction_message(self, message: dict) -> bool:
        return bool(message.get("extra", {}).get("compaction"))

    def _split_interactions(self, messages: list[dict]) -> list[list[dict]]:
        interactions: list[list[dict]] = []
        current: list[dict] = []
        for message in messages:
            if self._is_agent_message(message) and current:
                interactions.append(current)
                current = []
            current.append(message)
        if current:
            interactions.append(current)
        return interactions

    def _is_agent_message(self, message: dict) -> bool:
        return message.get("role") == "assistant" or message.get("object") == "response"

    def _merge_world_state(self, current: str, update: str) -> str:
        if not current:
            return update
        return f"{current}\n\n{update}"

    def _last_interactions(self, interactions: list[list[dict]], n_interactions: int) -> list[list[dict]]:
        if n_interactions <= 0:
            return []
        return interactions[-n_interactions:]

    def _summarize_interactions(self, interactions: list[list[dict]], *, max_chars: int = 800) -> str:
        return "\n".join(
            f"- Interaction {i}: {self._summarize_interaction(interaction, max_chars=max_chars)}"
            for i, interaction in enumerate(interactions, 1)
        )

    def _summarize_interaction(self, interaction: list[dict], *, max_chars: int) -> str:
        parts = []
        for message in interaction:
            role = message.get("role") or message.get("type") or message.get("object") or "message"
            text = self._truncate_text(get_content_string(message).strip(), max_chars)
            if text:
                parts.append(f"{role}: {text}")
        return " | ".join(parts) if parts else "No text content."

    def _llm_world_state(self, old_world_state: str, interactions: list[list[dict]]) -> str | None:
        return self._summarize_interactions_with_model(
            "Update the durable world state for this coding-agent run.",
            (
                "Return stable facts that remain useful later: files inspected or edited, decisions made, "
                "constraints discovered, successful commands, unresolved failures, and current task status."
            ),
            interactions,
            prefix=f"Existing world state:\n{old_world_state or 'None yet.'}\n\n",
        )

    def _llm_current_memory(self, interactions: list[list[dict]]) -> str | None:
        return self._summarize_interactions_with_model(
            "Summarize the current running memory for this coding-agent run.",
            (
                "Return the near-term state needed for the next action: current plan, recent commands, "
                "active errors, files being edited, and pending verification."
            ),
            self._last_interactions(interactions, self.config.compaction_recent_interactions),
        )

    def _summarize_interactions_with_model(
        self, title: str, instructions: str, interactions: list[list[dict]], *, prefix: str = ""
    ) -> str | None:
        if not interactions:
            return None
        prompt = (
            f"{prefix}{instructions}\n\n"
            "Conversation interactions to compact:\n"
            f"{self._render_interactions_for_model_summary(interactions)}\n\n"
            "Return only the compact summary. Do not include a bash command or markdown code block."
        )
        try:
            summary_message = self._query_compaction_summary(
                [
                    self.model.format_message(role="system", content=title),
                    self.model.format_message(role="user", content=prompt),
                ]
            )
        except Exception as e:
            self.logger.warning("LLM compaction summary failed; falling back to deterministic summary: %s", e)
            return None
        summary = get_content_string(summary_message).strip()
        return summary or None

    def _render_interactions_for_model_summary(self, interactions: list[list[dict]]) -> str:
        return "\n\n".join(
            f"Interaction {i}:\n"
            + "\n".join(
                f"{message.get('role') or message.get('type') or message.get('object') or 'message'}: "
                f"{get_content_string(message).strip()}"
                for message in interaction
            )
            for i, interaction in enumerate(interactions, 1)
        )

    def _query_compaction_summary(self, messages: list[dict]) -> dict:
        self._n_compaction_model_calls += 1
        if all(hasattr(self.model, attr) for attr in ("_query", "_prepare_messages_for_api")):
            response = self.model._query(self.model._prepare_messages_for_api(messages))  # noqa: SLF001
            if hasattr(self.model, "_calculate_cost"):
                self.cost += self.model._calculate_cost(response).get("cost", 0.0)  # noqa: SLF001
            return response.choices[0].message.model_dump()
        summary_message = self.model.query(messages)
        self.cost += summary_message.get("extra", {}).get("cost", 0.0)
        return summary_message

    def _truncate_text(self, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return f"{text[:max_chars].rstrip()}... [truncated]"

    def _build_compacted_messages(
        self,
        *,
        seed_messages: list[dict],
        interactions: list[list[dict]],
        n_verbatim: int,
        summary_chars: int,
        current_running_memory: str | None = None,
        memory_source: str = "deterministic",
    ) -> list[dict]:
        recent_interactions = self._last_interactions(interactions, self.config.compaction_recent_interactions)
        running_memory = current_running_memory or self._summarize_interactions(recent_interactions, max_chars=summary_chars)
        memory = self.model.format_message(
            role="user",
            content=(
                "<context_compaction>\n"
                "Older conversation history was compacted because the prompt approached the model context window.\n\n"
                "## World State\n"
                f"{self._truncate_text(self._world_state, summary_chars * 4) or 'No older state compacted yet.'}\n\n"
                "## Current Running Memory\n"
                f"{self._truncate_text(running_memory, summary_chars * 4)}\n\n"
                "Use the verbatim interactions below as the freshest source of truth.\n"
                "</context_compaction>"
            ),
            extra={
                "compaction": True,
                "n_compactions": self._n_compactions + 1,
                "verbatim_interactions": n_verbatim,
                "summary_interactions": len(recent_interactions),
                "summary_source": memory_source,
            },
        )
        verbatim_interactions = interactions[-n_verbatim:] if n_verbatim else []
        return [*seed_messages, memory, *[message for interaction in verbatim_interactions for message in interaction]]

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions in message, add observation messages, return them."""
        outputs = [self.env.execute(action) for action in message.get("extra", {}).get("actions", [])]
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))

    def serialize(self, *extra_dicts) -> dict:
        """Serialize agent state to a json-compatible nested dictionary for saving."""
        last_message = self.messages[-1] if self.messages else {}
        last_extra = last_message.get("extra", {})
        agent_data = {
            "info": {
                "model_stats": {
                    "instance_cost": self.cost,
                    "api_calls": self.n_calls,
                    "tokens": asdict(self.token_usage) if self.token_usage else None,
                    "compactions": self._n_compactions,
                    "compaction_model_calls": self._n_compaction_model_calls,
                },
                "config": {
                    "agent": self.config.model_dump(mode="json"),
                    "agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
                "mini_version": __version__,
                "exit_status": last_extra.get("exit_status", ""),
                "submission": last_extra.get("submission", ""),
            },
            "messages": self.messages,
            "message_archive": self.message_archive if self._n_compactions else [],
            "trajectory_format": "mini-swe-agent-1.1",
        }
        return recursive_merge(agent_data, self.model.serialize(), self.env.serialize(), *extra_dicts)

    def save(self, path: Path | None, *extra_dicts) -> dict:
        """Save the trajectory of the agent to a file if path is given. Returns full serialized data.
        You can pass additional dictionaries with extra data to be (recursively) merged into the output data.
        """
        data = self.serialize(*extra_dicts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2))
        return data
