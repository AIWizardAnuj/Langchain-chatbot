import uuid
from dotenv import load_dotenv
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello":"World"}

@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q":q}

# 1. Load environment variables before importing and initializing Langfuse
load_dotenv()

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler


def get_weather(city: str) -> str:
    """Get the weather for a city"""
    return f"It's always sunny in {city}!"


# Initialize model and agent
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
agent = create_agent(
    model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant.",
)


def main():
    # Initialize Langfuse client and callback handler
    langfuse = get_client()
    langfuse_handler = CallbackHandler()

    # Generate a unique session ID for the conversation
    session_id = f"session_{uuid.uuid4().hex[:8]}"
    print(f"Chatbot ready (Session ID: {session_id}). Type 'exit' to quit.")

    try:
        while True:
            user = input("You: ").strip()
            if user.lower() in {"exit", "quit"}:
                break

            # Propagate trace attributes following Langfuse best practices:
            # - Descriptive trace_name
            # - Group turns under the same session_id
            # - Useful tags and metadata for filtering in Langfuse dashboard
            with propagate_attributes(
                trace_name="weather-chatbot",
                session_id=session_id,
                tags=["weather", "langchain", "agent"],
                metadata={"model": "gemini-3.5-flash-lite"},
            ):
                result = agent.invoke(
                    {"messages": [{"role": "user", "content": user}]},
                    config={"callbacks": [langfuse_handler]},
                )

            print("Bot:", result["messages"][-1].text)
    finally:
        # Flush pending events to Langfuse before exit
        print("Flushing traces to Langfuse...")
        langfuse.flush()


if __name__ == "__main__":
    main()
