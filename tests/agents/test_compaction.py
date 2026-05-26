import json

import pytest

from minisweagent.agents.default import DefaultAgent, TokenUsage
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output
from minisweagent.models.utils.content_string import get_content_string


class DummyEnvironment:
    def execute(self, action: dict, cwd: str = "") -> dict:
        return {"returncode": 0, "output": action.get("command", "")}

    def get_template_vars(self, **kwargs) -> dict:
        return {}

    def serialize(self) -> dict:
        return {"info": {"config": {"environment_type": "tests.agents.test_compaction.DummyEnvironment"}}}


class ShrinkingTokenModel(DeterministicModel):
    def estimate_token_usage(self, messages: list[dict]) -> dict:
        self.last_estimated_messages = list(messages)
        return {
            "tokens": 50 if any(message.get("extra", {}).get("compaction") for message in messages) else 70,
            "context_window": 100,
        }


class MessageCountTokenModel(DeterministicModel):
    def estimate_token_usage(self, messages: list[dict]) -> dict:
        self.last_estimated_messages = list(messages)
        return {"tokens": len(messages) * 10, "context_window": 100}


class InvalidTokenEstimateModel(DeterministicModel):
    def estimate_token_usage(self, messages: list[dict]):
        self.last_estimated_messages = list(messages)
        return object()


class RecordingDeterministicModel(DeterministicModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.query_messages: list[list[dict]] = []

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        self.query_messages.append(list(messages))
        return super().query(messages, **kwargs)


class SummaryDeterministicModel(ShrinkingTokenModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.summary_prompts: list[str] = []

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        if messages and "coding-agent run" in text(messages[0]):
            self.summary_prompts.append(text(messages[-1]))
            return make_output("LLM summary: edited factorial.py and tests are pending.", [])
        return super().query(messages, **kwargs)


class FailingSummaryModel(ShrinkingTokenModel):
    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        if messages and "coding-agent run" in text(messages[0]):
            raise RuntimeError("summary failed")
        return super().query(messages, **kwargs)


def make_agent(model: DeterministicModel, **kwargs) -> DefaultAgent:
    return DefaultAgent(
        model=model,
        env=DummyEnvironment(),
        system_template="system prompt",
        instance_template="task: {{task}}",
        cost_limit=0,
        **kwargs,
    )


def add_seed_messages(agent: DefaultAgent) -> None:
    agent.add_messages({"role": "system", "content": "system"}, {"role": "user", "content": "task"})


def add_interactions(agent: DefaultAgent, n_interactions: int) -> None:
    for i in range(n_interactions):
        agent.add_messages(
            {"role": "assistant", "content": f"assistant {i}", "extra": {"actions": [{"command": f"echo {i}"}]}},
            {"role": "user", "content": f"<returncode>0</returncode>\n<output>output {i}</output>"},
        )


def text(message: dict) -> str:
    return get_content_string(message)


def test_token_usage_estimate_includes_seed_messages_before_query():
    model = DeterministicModel(outputs=[make_output("next", [])], token_count=69, context_window=100)
    agent = make_agent(model)
    add_seed_messages(agent)

    agent.query()

    assert model.last_estimated_messages is not None
    assert text(model.last_estimated_messages[0]) == "system"
    assert text(model.last_estimated_messages[1]) == "task"
    assert agent.token_usage is not None
    assert agent.token_usage.tokens == 69
    assert agent.token_usage.context_window == 100
    assert agent.token_usage.ratio == 0.69
    assert not agent.token_usage.threshold_reached


def test_seventy_percent_context_window_triggers_compaction_before_query():
    model = ShrinkingTokenModel(outputs=[make_output("next", [])])
    agent = make_agent(model)
    add_seed_messages(agent)
    add_interactions(agent, 1)

    agent.query()

    assert agent._n_compactions == 1
    assert agent.messages[2]["extra"]["compaction"]
    assert agent.token_usage is not None
    assert not agent.token_usage.threshold_reached


def test_fallback_character_estimate_triggers_compaction_without_model_estimator():
    model = DeterministicModel(outputs=[make_output("next", [])])
    agent = make_agent(model, compaction_context_window=100, compaction_chars_per_token=1)
    add_seed_messages(agent)
    agent.add_messages({"role": "assistant", "content": "x" * 120}, {"role": "user", "content": "observation"})

    agent.query()

    assert agent._n_compactions == 1
    assert agent.token_usage is not None
    assert agent.token_usage.context_window == 100


def test_realistic_coding_run_triggers_compaction_with_large_tool_output(tmp_path):
    large_output = "x" * 5000
    model = RecordingDeterministicModel(
        outputs=[
            make_output(
                "Create a factorial file and emit a large command output.",
                [
                    {
                        "command": (
                            "python - <<'PY'\n"
                            "from pathlib import Path\n"
                            "Path('test_factorial.py').write_text('def factorial(n):\\n    return 1 if n <= 1 else n * factorial(n - 1)\\n')\n"
                            f"print({large_output!r})\n"
                            "PY"
                        )
                    }
                ],
            ),
            make_output(
                "Submit the completed task.",
                [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && echo wrote factorial"}],
            ),
        ]
    )
    agent = DefaultAgent(
        model=model,
        env=LocalEnvironment(cwd=str(tmp_path)),
        system_template="system prompt",
        instance_template="task: {{task}}",
        cost_limit=0,
        compaction_context_window=1000,
        compaction_chars_per_token=1,
        compaction_cooldown=0,
    )

    result = agent.run("Write a factorial program in python, call it test_factorial.py")

    assert result["exit_status"] == "Submitted"
    assert (tmp_path / "test_factorial.py").exists()
    assert agent._n_compactions >= 1
    assert len(model.query_messages) == 2
    second_prompt = model.query_messages[1]
    assert second_prompt[0]["content"] == "system prompt"
    assert "factorial program" in text(second_prompt[1])
    assert second_prompt[2]["extra"]["compaction"]
    compaction_text = text(second_prompt[2])
    assert "## World State" in compaction_text
    assert "## Current Running Memory" in compaction_text
    assert "[truncated]" in compaction_text
    assert large_output[:1000] not in json.dumps(second_prompt)
    assert large_output in json.dumps(agent.message_archive)


def test_invalid_model_token_estimate_is_ignored_without_fallback():
    agent = make_agent(InvalidTokenEstimateModel(outputs=[make_output("next", [])]))
    add_seed_messages(agent)

    agent.query()

    assert agent.token_usage is None


def test_off_strategy_disables_compaction():
    agent = make_agent(ShrinkingTokenModel(outputs=[make_output("next", [])]), compaction_strategy="off")
    add_seed_messages(agent)
    add_interactions(agent, 1)

    agent.query()

    assert agent._n_compactions == 0
    assert not any(message.get("extra", {}).get("compaction") for message in agent.messages)


def test_sliding_window_strategy_keeps_recent_interactions_without_memory_message():
    agent = make_agent(MessageCountTokenModel(outputs=[]), compaction_strategy="sliding_window")
    add_seed_messages(agent)
    add_interactions(agent, 5)

    agent.compact_messages(TokenUsage(tokens=120, context_window=100, ratio=1.2, threshold_reached=True))

    assert agent._n_compactions == 1
    assert not any(message.get("extra", {}).get("compaction") for message in agent.messages)
    assert [text(message) for message in agent.messages[2::2]] == ["assistant 3", "assistant 4"]


def test_compaction_preserves_seed_messages_for_prompt_caching():
    agent = make_agent(ShrinkingTokenModel(outputs=[]))
    add_seed_messages(agent)
    add_interactions(agent, 4)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    assert text(agent.messages[0]) == "system"
    assert text(agent.messages[1]) == "task"
    assert agent.messages[2]["extra"]["compaction"]


def test_compaction_builds_world_state_and_current_running_memory_tiers():
    agent = make_agent(ShrinkingTokenModel(outputs=[]))
    add_seed_messages(agent)
    add_interactions(agent, 12)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    memory_text = text(agent.messages[2])
    assert "## World State" in memory_text
    assert "assistant 0" in memory_text
    assert "assistant 1" in memory_text
    assert "## Current Running Memory" in memory_text
    assert "assistant 2" in memory_text
    assert "assistant 11" in memory_text


def test_llm_memory_strategy_uses_model_summary_before_truncation():
    model = SummaryDeterministicModel(outputs=[])
    agent = make_agent(model, compaction_strategy="llm_memory")
    add_seed_messages(agent)
    add_interactions(agent, 12)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    memory = agent.messages[2]
    assert model.summary_prompts
    assert "LLM summary: edited factorial.py and tests are pending." in text(memory)
    assert memory["extra"]["summary_source"] == "llm"
    assert agent.serialize()["info"]["model_stats"]["compaction_model_calls"] >= 1


def test_llm_memory_strategy_falls_back_to_deterministic_summary():
    agent = make_agent(FailingSummaryModel(outputs=[]), compaction_strategy="llm_memory")
    add_seed_messages(agent)
    add_interactions(agent, 12)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    memory = agent.messages[2]
    assert "assistant 0" in text(memory)
    assert memory["extra"]["summary_source"] == "deterministic"


def test_zero_recent_interactions_moves_all_history_to_world_state():
    agent = make_agent(ShrinkingTokenModel(outputs=[]), compaction_recent_interactions=0)
    add_seed_messages(agent)
    add_interactions(agent, 4)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    memory_text = text(agent.messages[2])
    assert "## World State" in memory_text
    assert "assistant 0" in memory_text
    assert "assistant 3" in memory_text
    current_memory = memory_text.split("## Current Running Memory", 1)[1].split("Use the verbatim", 1)[0]
    assert "assistant" not in current_memory


def test_compaction_truncates_large_command_outputs_in_memory():
    agent = make_agent(ShrinkingTokenModel(outputs=[]))
    add_seed_messages(agent)
    for i in range(12):
        output = "x" * 2000 if i == 0 else f"output {i}"
        agent.add_messages(
            {"role": "assistant", "content": f"assistant {i}", "extra": {"actions": [{"command": f"echo {i}"}]}},
            {"role": "user", "content": f"<returncode>0</returncode>\n<output>{output}</output>"},
        )

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    memory_text = text(agent.messages[2])
    assert "[truncated]" in memory_text
    assert "x" * 1000 not in memory_text


def test_compaction_keeps_last_three_interactions_verbatim_when_they_fit():
    agent = make_agent(ShrinkingTokenModel(outputs=[]))
    add_seed_messages(agent)
    add_interactions(agent, 12)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    assert agent.messages[2]["extra"]["verbatim_interactions"] == 3
    assert [text(message) for message in agent.messages[3::2]] == ["assistant 9", "assistant 10", "assistant 11"]
    assert [text(message) for message in agent.messages[4::2]] == [
        "<returncode>0</returncode>\n<output>output 9</output>",
        "<returncode>0</returncode>\n<output>output 10</output>",
        "<returncode>0</returncode>\n<output>output 11</output>",
    ]


def test_compaction_reduces_verbatim_interactions_when_prompt_stays_too_large():
    agent = make_agent(DeterministicModel(outputs=[], token_count=70, context_window=100))
    add_seed_messages(agent)
    add_interactions(agent, 3)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    assert len(agent.messages) == 3
    assert agent.messages[2]["extra"]["verbatim_interactions"] == 0


def test_compaction_cooldown_prevents_adjacent_compactions():
    agent = make_agent(DeterministicModel(outputs=[], token_count=70, context_window=100))
    add_seed_messages(agent)
    add_interactions(agent, 2)
    usage = TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True)

    agent.compact_messages(usage)
    agent.n_calls += 1
    agent.compact_messages(usage)

    assert agent._n_compactions == 1


def test_compaction_replaces_prior_compaction_message_without_resummarizing_it():
    agent = make_agent(ShrinkingTokenModel(outputs=[]))
    add_seed_messages(agent)
    agent.add_messages(
        {
            "role": "user",
            "content": "<context_compaction>old compacted memory</context_compaction>",
            "extra": {"compaction": True},
        }
    )
    add_interactions(agent, 2)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    assert sum(1 for message in agent.messages if message.get("extra", {}).get("compaction")) == 1
    assert "old compacted memory" not in text(agent.messages[2])


def test_compaction_stats_are_serialized():
    agent = make_agent(ShrinkingTokenModel(outputs=[]))
    add_seed_messages(agent)
    add_interactions(agent, 1)
    agent.token_usage = TokenUsage(tokens=50, context_window=100, ratio=0.5, threshold_reached=False)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    model_stats = agent.serialize()["info"]["model_stats"]
    assert model_stats["compactions"] == 1
    assert model_stats["tokens"]["tokens"] == 50


def test_full_message_archive_is_serialized_after_compaction():
    agent = make_agent(ShrinkingTokenModel(outputs=[]))
    add_seed_messages(agent)
    add_interactions(agent, 6)

    agent.compact_messages(TokenUsage(tokens=70, context_window=100, ratio=0.7, threshold_reached=True))

    data = agent.serialize()
    assert len(data["message_archive"]) > len(data["messages"])
    assert any("assistant 0" in text(message) for message in data["message_archive"])


@pytest.mark.parametrize(
    ("config", "bad_value"),
    [
        ({"compaction_strategy": "unknown"}, "unknown"),
        ({"compaction_chars_per_token": 0}, 0),
        ({"compaction_threshold": -0.1}, -0.1),
        ({"compaction_context_window": -1}, -1),
        ({"compaction_cooldown": -1}, -1),
        ({"compaction_recent_interactions": -1}, -1),
        ({"compaction_verbatim_interactions": -1}, -1),
    ],
)
def test_invalid_compaction_config_is_rejected(config, bad_value):
    with pytest.raises(Exception) as exc_info:
        make_agent(DeterministicModel(outputs=[]), **config)

    assert str(bad_value) in str(exc_info.value)
