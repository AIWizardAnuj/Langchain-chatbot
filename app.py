from collections.abc import Iterator
from datetime import datetime, timezone
import os
import time
from typing import Any
import uuid

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
import streamlit as st

st.set_page_config(
    page_title="LangChain assistant",
    page_icon=":material/smart_toy:",
    layout="centered",
)


def _load_credentials() -> None:
    """Load credentials from .env and Streamlit secrets into environment variables."""
    load_dotenv()
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str) and key not in os.environ:
                os.environ[key] = value
    except Exception:
        # Local runs without .streamlit/secrets.toml rely on .env / shell env.
        pass


_load_credentials()

# Import Langfuse after environment variables and secrets are loaded.
from langfuse import get_client, propagate_attributes  # noqa: E402
from langfuse.langchain import CallbackHandler  # noqa: E402

PROVIDERS: dict[str, dict[str, Any]] = {
    "Google Gemini": {
        "env_var": "GOOGLE_API_KEY",
        "models": ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash"],
    },
    "OpenAI": {
        "env_var": "OPENAI_API_KEY",
        "models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Groq": {
        "env_var": "GROQ_API_KEY",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "groq:openai/gpt-oss-120b"],
    },
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant. "
    "Use the available tools whenever they help answer the user's question."
)

SUGGESTIONS = {
    ":blue[:material/wb_sunny:] Weather in Tokyo": "What is the weather in Tokyo?",
    ":green[:material/schedule:] Current UTC time": "What is the current UTC time?",
    ":violet[:material/code:] Explain LangChain agents": (
        "Briefly explain how LangChain tool-calling agents work."
    ),
}


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's always sunny in {city}!"


def get_current_utc_time() -> str:
    """Get the current date and time in UTC."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _has_langfuse_keys() -> bool:
    return bool(
        os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")
    )


def _build_chat_model(
    provider: str, model_name: str, temperature: float
) -> BaseChatModel:
    if provider == "Google Gemini":
        if model_name == "gemini-3.5-flash-lite":
            return ChatGoogleGenerativeAI(model=model_name)
        return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)
    if provider == "OpenAI":
        return ChatOpenAI(model=model_name, temperature=temperature)
    if provider == "Groq":
        return ChatGroq(model=model_name, temperature=temperature)
    raise ValueError(f"Unsupported provider: {provider}")


@st.cache_resource(max_entries=10)
def get_agent(
    provider: str,
    model_name: str,
    temperature: float,
    system_prompt: str,
) -> Any:
    """Build and cache a LangChain tool-calling agent for the selected configuration."""
    model = _build_chat_model(provider, model_name, temperature)
    return create_agent(
        model,
        tools=[get_weather, get_current_utc_time],
        system_prompt=system_prompt,
    )


def _init_session_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("feedback_sent", {})
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"session_{uuid.uuid4().hex[:8]}"


def _reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.feedback_sent = {}
    st.session_state.session_id = f"session_{uuid.uuid4().hex[:8]}"


def _record_feedback(msg_idx: int, score: int, trace_id: str | None) -> None:
    if st.session_state.feedback_sent.get(msg_idx) == score:
        return
    st.session_state.feedback_sent[msg_idx] = score
    if trace_id and _has_langfuse_keys():
        try:
            langfuse = get_client()
            langfuse.create_score(
                trace_id=trace_id,
                name="user-feedback",
                value=float(score),
                data_type="NUMERIC",
            )
            langfuse.flush()
        except Exception:
            pass
    icon = ":material/thumb_up:" if score == 1 else ":material/thumb_down:"
    st.toast("Feedback recorded", icon=icon)


def _render_tool_steps(steps: list[dict[str, str]]) -> None:
    with st.expander(
        f"Used {len(steps)} tool(s)", icon=":material/build:", expanded=False
    ):
        for step in steps:
            st.markdown(f"**`{step['name']}`**")
            if step.get("args"):
                st.caption(f"Arguments: `{step['args']}`")
            if step.get("output"):
                st.code(step["output"], language="text")


def _stream_agent_response(
    agent: Any,
    conversation: list[dict[str, str]],
    provider: str,
    model_name: str,
    temperature: float,
    enable_tracing: bool,
    status_container: Any,
    tool_steps: list[dict[str, str]],
    trace_holder: dict[str, str | None],
) -> Iterator[str]:
    """Stream text tokens from the LangChain agent while recording tool steps and Langfuse traces."""
    start_time = time.perf_counter()
    langfuse_client = get_client() if enable_tracing else None
    langfuse_handler = CallbackHandler() if enable_tracing else None
    run_config: dict[str, Any] = (
        {"callbacks": [langfuse_handler]} if langfuse_handler else {}
    )

    def _iterate_stream() -> Iterator[str]:
        for mode, data in agent.stream(
            {"messages": conversation},
            config=run_config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "updates" and isinstance(data, dict):
                model_update = data.get("model")
                if isinstance(model_update, dict):
                    for msg in model_update.get("messages", []):
                        if isinstance(msg, AIMessage) and msg.tool_calls:
                            for tc in msg.tool_calls:
                                status_container.markdown(
                                    f":material/build: Calling **`{tc['name']}`** "
                                    f"with `{tc.get('args', {})}`"
                                )
                tools_update = data.get("tools")
                if isinstance(tools_update, dict):
                    for msg in tools_update.get("messages", []):
                        if isinstance(msg, ToolMessage):
                            tool_name = msg.name or "tool"
                            output_text = str(msg.content)
                            tool_steps.append(
                                {"name": tool_name, "output": output_text}
                            )
                            status_container.markdown(
                                f":material/check_circle: **`{tool_name}`** → `{output_text}`"
                            )
            elif mode == "messages" and isinstance(data, tuple) and len(data) == 2:
                chunk, meta = data
                if (
                    isinstance(chunk, AIMessageChunk)
                    and isinstance(meta, dict)
                    and meta.get("langgraph_node") == "model"
                ):
                    text = chunk.text
                    if text:
                        yield text

    try:
        if enable_tracing:
            with propagate_attributes(
                trace_name="streamlit-langchain-chatbot",
                session_id=st.session_state.session_id,
                tags=["streamlit", "langchain", provider.lower().replace(" ", "-")],
                metadata={"model": model_name, "temperature": str(temperature)},
            ):
                yield from _iterate_stream()
        else:
            yield from _iterate_stream()

        elapsed = time.perf_counter() - start_time
        if tool_steps:
            status_container.update(
                label=f"Used {len(tool_steps)} tool(s) ({elapsed:.1f}s)",
                state="complete",
            )
        else:
            status_container.update(
                label=f"Thought for {elapsed:.1f}s",
                state="complete",
            )
    except Exception:
        status_container.update(label="Error generating response", state="error")
        raise
    finally:
        if langfuse_handler is not None:
            trace_holder["trace_id"] = langfuse_handler.last_trace_id
        if langfuse_client is not None:
            try:
                langfuse_client.flush()
            except Exception:
                pass


_init_session_state()

with st.sidebar:
    st.header("Settings", icon=":material/tune:")

    selected_provider = st.segmented_control(
        "Model provider",
        list(PROVIDERS.keys()),
        default="Google Gemini",
        key="provider",
    )
    provider = selected_provider or "Google Gemini"
    provider_info = PROVIDERS[provider]

    model_name = st.selectbox(
        "Model",
        provider_info["models"],
        key=f"model_{provider}",
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        disabled=(model_name == "gemini-3.5-flash-lite"),
        help=(
            "gemini-3.5-flash-lite uses fixed sampling defaults."
            if model_name == "gemini-3.5-flash-lite"
            else None
        ),
        key="temperature",
    )

    system_prompt = st.text_area(
        "System prompt",
        value=DEFAULT_SYSTEM_PROMPT,
        height=100,
        key="system_prompt",
    )

    langfuse_ready = _has_langfuse_keys()
    if langfuse_ready:
        enable_tracing = st.toggle(
            "Langfuse tracing",
            value=True,
            key="enable_tracing",
        )
        st.caption(f"Session: `{st.session_state.session_id}`")
    else:
        enable_tracing = False
        st.caption("Langfuse tracing unavailable (missing keys)")

    st.button(
        "New conversation",
        icon=":material/add_comment:",
        width="stretch",
        key="new_conversation",
        on_click=_reset_conversation,
    )

    api_env_var = str(provider_info["env_var"])
    has_api_key = bool(os.environ.get(api_env_var))
    if not has_api_key:
        st.warning(
            f"Set `{api_env_var}` in `.env` or Streamlit secrets.",
            title="API key missing",
            icon=":material/key:",
        )

st.title("LangChain assistant", icon=":material/smart_toy:")
st.caption(
    f"Model: `{model_name}` ({provider}) · Tools: `get_weather`, `get_current_utc_time`"
)

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("steps"):
            _render_tool_steps(msg["steps"])
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            score = st.feedback("thumbs", key=f"feedback_{idx}")
            if score is not None:
                _record_feedback(idx, score, msg.get("trace_id"))

prompt = st.chat_input(
    "Ask a question...",
    submit_mode="stop",
    key="chat_input",
)

if not st.session_state.messages:
    suggestions_slot = st.empty()
    selected_suggestion = suggestions_slot.pills(
        "Try asking:",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="suggestion_pills",
    )
    if selected_suggestion:
        prompt = SUGGESTIONS[selected_suggestion]
    if prompt:
        suggestions_slot.empty()

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not has_api_key:
        with st.chat_message("assistant"):
            st.error(
                f"Cannot reach {provider} because `{api_env_var}` is not configured. "
                "Add it to `.env` or Streamlit secrets and try again.",
                title="Missing API key",
                icon=":material/error:",
            )
    else:
        conversation = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
        tool_steps: list[dict[str, str]] = []
        trace_holder: dict[str, str | None] = {"trace_id": None}

        with st.chat_message("assistant"):
            status_container = st.status(
                ":shimmer[Thinking]",
                type="compact",
                expanded=False,
            )
            try:
                agent = get_agent(provider, model_name, temperature, system_prompt)
                response_stream = _stream_agent_response(
                    agent=agent,
                    conversation=conversation,
                    provider=provider,
                    model_name=model_name,
                    temperature=temperature,
                    enable_tracing=enable_tracing,
                    status_container=status_container,
                    tool_steps=tool_steps,
                    trace_holder=trace_holder,
                )
                raw_response = st.write_stream(response_stream)
                response_text = (
                    raw_response
                    if isinstance(raw_response, str)
                    else "".join(str(part) for part in raw_response)
                )
                if not response_text:
                    response_text = "_No text response returned._"
                    st.markdown(response_text)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                        "steps": tool_steps,
                        "trace_id": trace_holder["trace_id"],
                    }
                )
                new_idx = len(st.session_state.messages) - 1
                score = st.feedback("thumbs", key=f"feedback_{new_idx}")
                if score is not None:
                    _record_feedback(new_idx, score, trace_holder["trace_id"])
            except Exception as exc:
                st.error(
                    f"Request failed: {exc}",
                    title="Model error",
                    icon=":material/error:",
                )
