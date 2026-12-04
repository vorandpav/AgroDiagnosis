"""Adapter from the course gateway client to a chat turn."""

from types import SimpleNamespace

from src.services.consult_llm import OpenAIChatCompleter


def test_adapter_reads_a_tool_call() -> None:
    """A gateway tool call becomes a name plus raw JSON arguments."""

    class Completions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["model"] == "bonsai2-27b"
            assert "extra_body" not in kwargs
            message = SimpleNamespace(
                content=None,
                tool_calls=[
                    SimpleNamespace(
                        id="call_1",
                        function=SimpleNamespace(
                            name="reject_upload",
                            arguments='{"reason": "не лист"}',
                        ),
                    )
                ],
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    turn = OpenAIChatCompleter(client, "bonsai2-27b").complete([], [])
    assert turn.content is None
    assert turn.tool_calls[0].call_id == "call_1"
    assert turn.tool_calls[0].name == "reject_upload"
    assert turn.tool_calls[0].arguments == '{"reason": "не лист"}'
