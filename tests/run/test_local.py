import json
import re
from unittest.mock import patch

from minisweagent.models.test_models import DeterministicModel, make_output
from minisweagent.run.mini import DEFAULT_CONFIG_FILE, main
from tests.conftest import assert_observations_match


def _make_model_from_fixture(text_outputs: list[str], cost_per_call: float = 1.0, **kwargs) -> DeterministicModel:
    """Create a DeterministicModel from trajectory fixture data (raw text outputs)."""

    def parse_command(text: str) -> list[dict]:
        match = re.search(r"```mswea_bash_command\s*\n(.*?)\n```", text, re.DOTALL)
        return [{"command": match.group(1)}] if match else []

    return DeterministicModel(
        outputs=[make_output(text, parse_command(text), cost=cost_per_call) for text in text_outputs],
        cost_per_call=cost_per_call,
        **kwargs,
    )


def test_local_end_to_end(local_test_data):
    """Test the complete flow from CLI to final result using real environment but deterministic model"""

    model_responses = local_test_data["model_responses"]
    expected_observations = local_test_data["expected_observations"]

    with (
        patch("minisweagent.run.mini.configure_if_first_time"),
        patch("minisweagent.models.litellm_model.LitellmModel") as mock_model_class,
        patch("minisweagent.agents.utils.prompt_user.prompt_session.prompt", side_effect=lambda *a, **kw: ""),
        patch(
            "minisweagent.agents.utils.prompt_user._multiline_prompt_session.prompt", side_effect=lambda *a, **kw: ""
        ),
        patch("builtins.input", return_value=""),  # For LimitsExceeded handling
    ):
        mock_model_class.return_value = _make_model_from_fixture(model_responses)
        agent = main(
            model_name="tardis",
            config_spec=[str(DEFAULT_CONFIG_FILE)],
            yolo=True,
            task="Blah blah blah",
            output=None,
            cost_limit=10,
            model_class=None,
            agent_class=None,
            environment_class=None,
            compaction_strategy=None,
            compaction_threshold=None,
            compaction_context_window=None,
            compaction_chars_per_token=None,
            compaction_cooldown=None,
            compaction_recent_interactions=None,
            compaction_verbatim_interactions=None,
            exit_immediately=False,
        )  # type: ignore

    assert agent is not None
    messages = agent.messages

    # Verify we have the right number of messages
    # Should be: system + user (initial) + (assistant + user) * number_of_steps
    expected_total_messages = 2 + (len(model_responses) * 2)
    assert len(messages) == expected_total_messages, f"Expected {expected_total_messages} messages, got {len(messages)}"

    assert_observations_match(expected_observations, messages)

    assert agent.n_calls == len(model_responses), f"Expected {len(model_responses)} steps, got {agent.n_calls}"


def test_mini_end_to_end_triggers_compaction_with_large_output(tmp_path, monkeypatch):
    large_output = "x" * 5000
    model = DeterministicModel(
        outputs=[
            make_output(
                "Create factorial and emit large stdout.",
                [
                    {
                        "command": (
                            "python - <<'PY'\n"
                            "from pathlib import Path\n"
                            "Path('test_factorial.py').write_text("
                            "'def factorial(n):\\n    return 1 if n <= 1 else n * factorial(n - 1)\\n'"
                            ")\n"
                            f"print({large_output!r})\n"
                            "PY"
                        )
                    }
                ],
            ),
            make_output(
                "Submit.",
                [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && echo wrote factorial"}],
            ),
        ]
    )
    output = tmp_path / "run.traj.json"
    monkeypatch.chdir(tmp_path)

    with (
        patch("minisweagent.run.mini.configure_if_first_time"),
        patch("minisweagent.run.mini.get_model", return_value=model),
    ):
        agent = main(
            model_name="deterministic",
            config_spec=["mini_textbased.yaml"],
            yolo=True,
            task="Write a factorial program in test_factorial.py, print a large output, then submit.",
            output=output,
            cost_limit=10,
            model_class="deterministic",
            agent_class=None,
            environment_class=None,
            compaction_strategy="coding_memory",
            compaction_threshold=0.7,
            compaction_context_window=1000,
            compaction_chars_per_token=1,
            compaction_cooldown=0,
            compaction_recent_interactions=None,
            compaction_verbatim_interactions=None,
            exit_immediately=True,
        )  # type: ignore

    assert agent.messages[-1]["extra"]["exit_status"] == "Submitted"
    assert (tmp_path / "test_factorial.py").exists()
    assert output.exists()
    assert agent._n_compactions >= 1
    assert any(message.get("extra", {}).get("compaction") for message in agent.messages)
    assert large_output not in str(agent.messages)
    assert large_output in str(agent.message_archive)
    trajectory = json.loads(output.read_text())
    assert trajectory["info"]["model_stats"]["compactions"] >= 1
    assert trajectory["message_archive"]
