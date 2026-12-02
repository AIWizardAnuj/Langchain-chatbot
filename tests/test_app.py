from pathlib import Path
import unittest
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        msg = next(self.messages)
        if msg.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": tc["name"],
                            "args": '{"city": "Tokyo"}',
                            "id": tc["id"],
                            "index": 0,
                        }
                        for tc in msg.tool_calls
                    ],
                )
            )
        else:
            for word in msg.content.split(" "):
                yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))


class TestChatbotApp(unittest.TestCase):
    def test_chat_flow_with_tool_call_and_reset(self) -> None:
        fake = FakeToolModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_weather",
                                "args": {"city": "Tokyo"},
                                "id": "call_1",
                            }
                        ],
                    ),
                    AIMessage(content="It is always sunny in Tokyo!"),
                ]
            )
        )

        with patch("langchain_google_genai.ChatGoogleGenerativeAI", return_value=fake):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.title[0].value, "LangChain assistant")
            self.assertEqual(len(at.chat_input), 1)

            at.toggle(key="enable_tracing").set_value(False).run()
            at.chat_input[0].set_value("Weather in Tokyo?").run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        messages = at.session_state["messages"]
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["content"], "Weather in Tokyo?")
        self.assertIn("It is always sunny in Tokyo!", messages[1]["content"])
        self.assertEqual(len(messages[1]["steps"]), 1)
        self.assertEqual(messages[1]["steps"][0]["name"], "get_weather")
        self.assertIn("Tokyo", messages[1]["steps"][0]["output"])

        # Clicking New conversation resets messages and feedback state
        at.button(key="new_conversation").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["messages"], [])


if __name__ == "__main__":
    unittest.main()
