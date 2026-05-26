from minisweagent.agents.default import DefaultAgent, TokenUsage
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
