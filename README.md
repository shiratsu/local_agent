# Local AI Agent

A local AI assistant with access to tools for file operations, shell commands, and more. Powered by Ollama and Llama 3.2.

## Prerequisites

- Python 3.8+
- [Ollama](https://ollama.ai) installed and running
- `llama3.2:latest` model pulled in Ollama
- Required Python packages (see `requirements.txt`)

## Installation

1. Create and activate a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
```

Your shell prompt should now be prefixed with `(venv)`. To leave the environment later, run `deactivate`.

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Make sure Ollama is running:
```bash
ollama serve
```

4. Pull the Llama 3.2 model (if not already pulled):
```bash
ollama pull llama3.2:latest
```

> **Note:** The `venv/` directory is already git-ignored, so it won't be committed. Remember to activate the environment (`source venv/bin/activate`) in each new shell session before running the app.

## Running the Agent

Start the interactive REPL:

```bash
python3 agent.py
```

You should see:
```
Local AI Agent  (model: llama3.2:latest)
Commands: 'clear' = reset history, 'exit'/'quit' = stop

You:
```

## How to Use

### Basic Interaction

Simply type natural language requests. The agent will decide which tools to use automatically.

### Example Requests

#### 1. Create and write to a file
```
You: Write a shopping list to shopping.txt with items: milk, bread, eggs
```

The agent will call `write_file` with the appropriate path and content.

#### 2. Read a file
```
You: Read the shopping.txt file I just created
```

The agent will call `read_file` to retrieve the contents.

#### 3. List directory contents
```
You: What files are in the current directory?
```

The agent will call `list_directory`.

#### 4. Run shell commands
```
You: Show me the current date and time
```

The agent will call `run_shell` with a command like `date`.

#### 5. Complex workflows
```
You: Create a Python script that prints "Hello World", then run it
```

The agent will:
1. Call `write_file` to create the script
2. Call `run_shell` to execute it

### Available Tools

| Tool | Purpose | Parameters |
|------|---------|-----------|
| `get_datetime` | Get current date and time | None |
| `read_file` | Read file contents | `path` (file path) |
| `write_file` | Write text to a file | `path` (file path), `content` (text) |
| `list_directory` | List directory contents | `path` (optional, defaults to current) |
| `run_shell` | Execute shell commands | `command` (shell command) |

### REPL Commands

- `clear` - Reset conversation history (keeps system prompt)
- `exit` or `quit` - Stop the agent
- Any other text - Send to the agent as a message

## Example Session

```
You: Create a file called hello.txt with the text "Hello World"
  [tool] write_file({"path": "hello.txt", "content": "Hello World"})
Assistant: I've created the file hello.txt with the text "Hello World".

You: Read the file back
  [tool] read_file({"path": "hello.txt"})
Assistant: The file contains: "Hello World"

You: List files in current directory
  [tool] list_directory({"path": "."})
Assistant: Here are the files in the current directory:
- agent.py
- hello.txt
- README.md
- requirements.txt

You: exit
```

## Tips

- **Long-running commands**: The agent has a 30-second timeout for shell commands, so very long operations may fail.
- **File paths**: Use relative paths (e.g., `notes.txt`) or absolute paths (e.g., `/home/user/notes.txt`). The `~` home shortcut is also supported.
- **Overwriting files**: `write_file` overwrites existing files. Be careful!
- **Multi-step tasks**: Ask the agent to do multiple things in one message, and it will execute them in sequence.

## Troubleshooting

### "Error connecting to Ollama"
Make sure Ollama is running:
```bash
ollama serve
```

### "Model not found"
Pull the model:
```bash
ollama pull llama3.2:latest
```

### "Command timed out"
Shell commands are limited to 30 seconds. Try a simpler command or break it into smaller steps.

## Architecture

- **Agent class**: Manages conversation history and orchestrates tool calls
- **Tool registry**: Maps tool names to Python functions
- **REPL loop**: Handles user input and displays agent responses
- **Ollama integration**: Uses the Ollama API for LLM inference with tool-calling capability

## What if you want to switch LLM?

The project is currently hardcoded to Ollama + Llama 3.2. There are two files to update when switching providers.

### 1. Change the model/import in `agent.py`

Replace the Ollama import and model name at the top:

```python
# Before (Ollama)
import ollama
MODEL = "llama3.2:latest"

# After (e.g. Anthropic Claude)
import anthropic
MODEL = "claude-sonnet-4-6"
client = anthropic.Anthropic()
```

### 2. Replace the `ollama.chat()` call

The call appears in two places — `Agent.chat()` in `agent.py` and `_run_agent()` in `app.py`. Each provider returns a differently shaped response object, so the unpacking logic needs to change too.

**Ollama (current):**
```python
response = ollama.chat(model=MODEL, messages=history, tools=TOOLS)
m = response.message
content = m.content
tool_calls = m.tool_calls          # list of objects with .function.name / .function.arguments
```

**Anthropic Claude:**
```python
response = client.messages.create(
    model=MODEL,
    system=SYSTEM_PROMPT,
    messages=history,              # must NOT include the system message
    tools=TOOLS,                   # schema uses "input_schema" instead of "parameters"
    max_tokens=4096,
)
# unpack content blocks
for block in response.content:
    if block.type == "tool_use":
        name, args = block.name, block.input
    elif block.type == "text":
        content = block.text
```

**OpenAI (or compatible):**
```python
from openai import OpenAI
client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o",
    messages=history,
    tools=TOOLS,                   # same format as Ollama — no changes needed
)
m = response.choices[0].message
content = m.content
tool_calls = m.tool_calls          # list of objects with .function.name / .function.arguments
```

### What does NOT need to change

- The tool-execution loop (`TOOL_REGISTRY`, calling functions, appending results to history)
- The SSE streaming logic in `app.py`
- The `TOOLS` schema — unless switching to Anthropic, which uses `input_schema` instead of `parameters`

### Tip: isolate the provider behind a wrapper

To make future switches easier, wrap the LLM call in a single function:

```python
def llm_chat(messages: list[dict]) -> tuple[str, list]:
    """Returns (text_content, tool_calls) normalized for any provider."""
    ...
```

That way `Agent.chat()` and `_run_agent()` never need to change again.
