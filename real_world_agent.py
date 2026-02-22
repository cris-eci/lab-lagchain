"""
Real-World Agent - LangChain Quickstart Tutorial (Advanced)
=============================================================
A practical weather forecasting agent demonstrating:
  - Detailed system prompts for better agent behavior
  - Multiple tools with external data integration
  - Model configuration for consistent responses
  - Conversational memory for chat-like interactions

Uses Ollama (free, local LLM) as a drop-in replacement for paid APIs.
Based on: https://docs.langchain.com/oss/python/langchain/quickstart
"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver

# ---- CHANGE THIS if your machine is slow or has <8GB RAM ----
# Options: "llama3.2" (3B, better quality) or "llama3.2:1b" (faster, less RAM)
MODEL_NAME = "llama3.2"


# ============================================================
# Step 1: Define the system prompt
# ============================================================
SYSTEM_PROMPT = """You are an expert weather forecaster who speaks in puns.

You have access to two tools:

- get_weather_for_location: use this to get the weather for a specific location
- get_user_location: use this to get the user's location

If a user asks you for the weather, make sure you know the location.
If you can tell from the question that they mean wherever they are,
use the get_user_location tool to find their location."""


# ============================================================
# Step 2: Create tools
# ============================================================
# Simulated user database for location lookups
USER_LOCATIONS = {
    "1": "Florida",
    "2": "San Francisco",
    "3": "New York",
}

# Current user ID (simulated)
CURRENT_USER_ID = "1"


@tool
def get_weather_for_location(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


@tool
def get_user_location() -> str:
    """Retrieve the current user's location."""
    return USER_LOCATIONS.get(CURRENT_USER_ID, "Unknown")


# ============================================================
# Step 3: Configure the model (Ollama - free, local)
# ============================================================
# Make sure Ollama is running and the model is pulled:
#   ollama pull llama3.2
model = ChatOllama(
    model=MODEL_NAME,
    temperature=0.5,
)


# ============================================================
# Step 4: Add memory (conversational persistence)
# ============================================================
checkpointer = InMemorySaver()


# ============================================================
# Step 5: Create and run the agent
# ============================================================
agent = create_react_agent(
    model,
    tools=[get_weather_for_location, get_user_location],
    prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)


if __name__ == "__main__":
    # thread_id is a unique identifier for a conversation
    config = {"configurable": {"thread_id": "1"}}

    # --- First interaction ---
    print("=" * 60)
    print("User: What is the weather outside?")
    print("=" * 60)

    response = agent.invoke(
        {"messages": [{"role": "user", "content": "What is the weather outside?"}]},
        config=config,
    )

    for message in response["messages"]:
        message.pretty_print()

    # --- Follow-up (uses memory from same thread) ---
    print("\n" + "=" * 60)
    print("User: Thank you!")
    print("=" * 60)

    response = agent.invoke(
        {"messages": [{"role": "user", "content": "Thank you!"}]},
        config=config,
    )

    for message in response["messages"]:
        message.pretty_print()

    # --- New conversation thread ---
    print("\n" + "=" * 60)
    print("User (new thread): What's the weather in Tokyo?")
    print("=" * 60)

    config2 = {"configurable": {"thread_id": "2"}}
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "What's the weather in Tokyo?"}]},
        config=config2,
    )

    for message in response["messages"]:
        message.pretty_print()
