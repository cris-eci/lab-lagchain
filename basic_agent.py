"""
Basic Agent - LangChain Quickstart Tutorial
=============================================
A simple agent that can answer questions and call tools.
Uses Ollama (free, local LLM) as a drop-in replacement for paid APIs.

Based on: https://docs.langchain.com/oss/python/langchain/quickstart
"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# ---- CHANGE THIS if your machine is slow or has <8GB RAM ----
# Options: "llama3.2" (3B, better quality) or "llama3.2:1b" (faster, less RAM)
MODEL_NAME = "llama3.2"


# --- Define a simple tool ---
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


# --- Initialize model (Ollama - free, runs locally) ---
# Make sure Ollama is running and the model is pulled:
#   ollama pull llama3.2
model = ChatOllama(model=MODEL_NAME, temperature=0)

# --- Create the agent ---
agent = create_react_agent(
    model,
    tools=[get_weather],
    prompt="You are a helpful assistant.",
)

# --- Run the agent ---
if __name__ == "__main__":
    print("=" * 60)
    print("Basic Agent - LangChain Quickstart")
    print("=" * 60)

    response = agent.invoke(
        {"messages": [{"role": "user", "content": "What is the weather in San Francisco?"}]}
    )

    for message in response["messages"]:
        message.pretty_print()
