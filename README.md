# LangChain LLM Chain Tutorial

A hands-on implementation of the [LangChain Quickstart Tutorial](https://docs.langchain.com/oss/python/langchain/quickstart), demonstrating how to build AI agents using LangChain and LangGraph with a **free, local LLM** (Ollama).

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   User Query                     │
└─────────────────┬───────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────┐
│              LangGraph ReAct Agent               │
│  ┌───────────────────────────────────────────┐  │
│  │         Ollama LLM (llama3.2)             │  │
│  │         (Free, Local Model)               │  │
│  └───────────────────┬───────────────────────┘  │
│                      │                           │
│           ┌──────────┴──────────┐               │
│           ▼                     ▼               │
│  ┌────────────────┐  ┌──────────────────┐      │
│  │  Tool: Weather │  │ Tool: Location   │      │
│  └────────────────┘  └──────────────────┘      │
│                                                  │
│  ┌───────────────────────────────────────────┐  │
│  │     InMemorySaver (Conversation Memory)   │  │
│  └───────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

### Components

| Component | Description |
|-----------|-------------|
| **Ollama (ChatOllama)** | Free, local LLM runtime — no API key needed |
| **LangGraph ReAct Agent** | Agent framework that reasons and acts using tools |
| **Tools** | Custom Python functions the agent can call (`get_weather`, `get_user_location`) |
| **InMemorySaver** | Conversation memory to maintain state across interactions |

## Project Structure

```
lab-lagchain/
├── basic_agent.py        # Simple agent with one tool
├── real_world_agent.py   # Advanced agent with memory, multiple tools, system prompts
├── ch02.ipynb            # Supplementary: Understanding text data & embeddings
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
├── .gitignore
└── README.md
```

## Prerequisites

- **Python 3.10+**
- **Ollama** installed and running ([https://ollama.ai](https://ollama.ai))

## Installation

### 1. Install Ollama

```bash
# Linux
curl -fsSL https://ollama.ai/install.sh | sh

# macOS (via Homebrew)
brew install ollama
```
![ollama installation](imgs/ollama-download.png)

### 2. Pull a model

```bash
ollama pull llama3.2
```
![Pulling the model](imgs/pulling-the-model.png)

### 3. Start Ollama (if not running as a service)
```bash
ollama serve
```
![ollama-service](imgs/ollama-service.jpg)
### 4. Clone the repository and install dependencies

```bash
git clone https://github.com/<your-username>/lab-langchain-llm-chain.git
cd lab-langchain-llm-chain

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```
![installing dependencies](imgs/dependencies.png)
### 5. (Optional) Configure environment variables

```bash
cp .env.example .env
# Edit .env if you want to enable LangSmith tracing
```

## Usage

### Basic Agent

A simple agent with a single weather tool:

```bash
python basic_agent.py
```

**Expected output:**

```
============================================================
Basic Agent - LangChain Quickstart
============================================================
================================ Human Message =================================
What is the weather in San Francisco?
================================== Ai Message ==================================
Tool Calls:
  get_weather (call_xxx)
  Args:
    city: San Francisco
================================= Tool Message =================================
Name: get_weather
It's always sunny in San Francisco!
================================== Ai Message ==================================
The weather in San Francisco is sunny!
```
![basic agent example](imgs/basic-agent-example.png)
### Real-World Agent (Advanced)

A practical weather forecasting agent with:
- **Detailed system prompt** — the agent speaks in weather puns
- **Multiple tools** — weather lookup + user location detection
- **Conversation memory** — remembers context across messages

```bash
python real_world_agent.py
```

**Expected output:**

```
============================================================
User: What is the weather outside?
============================================================
================================ Human Message =================================
What is the weather outside?
================================== Ai Message ==================================
Tool Calls:
  get_user_location (call_xxx)
================================= Tool Message =================================
Name: get_user_location
Florida
================================== Ai Message ==================================
Tool Calls:
  get_weather_for_location (call_xxx)
  Args:
    city: Florida
================================= Tool Message =================================
Name: get_weather_for_location
It's always sunny in Florida!
================================== Ai Message ==================================
Looks like Florida is having a "sun-derful" day! ☀️

============================================================
User: Thank you!
============================================================
================================== Ai Message ==================================
You're "thund-erfully" welcome! Have a "sun-sational" day!
```
![real-world-agent-example](imgs/real-world-agent-1.png)
![real-world-agent-example](imgs/real-world-agent-2.png)
![real-world-agent-example](imgs/real-world-agent-3.png)
## Key Concepts Demonstrated

1. **Tool Creation**: Using `@tool` decorator to create callable functions for the agent
2. **Model Configuration**: Setting up Ollama as a free local LLM alternative
3. **System Prompts**: Guiding agent behavior with detailed instructions
4. **Conversational Memory**: Using `InMemorySaver` to maintain state across interactions
5. **ReAct Agent Pattern**: The agent reasons about which tool to use, acts on it, and observes the result

## Adapting for OpenAI (Optional)

If you have an OpenAI API key, you can easily swap the model:

```python
# Replace:
from langchain_ollama import ChatOllama
model = ChatOllama(model="llama3.2", temperature=0)

# With:
from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-4.1", temperature=0)
```

## References

- [LangChain Quickstart Tutorial](https://docs.langchain.com/oss/python/langchain/quickstart)
- [Ollama Documentation](https://ollama.ai)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)

## Author

Cristian — AREP 2026-1
