# Local AI Agent

A local AI assistant with access to tools for file operations, shell commands, and more. Powered by Ollama and Llama 3.2.

## Prerequisites

- Python 3.8+
- [Ollama](https://ollama.ai) installed and running
- `llama3.2:latest` model pulled in Ollama
- Required Python packages (see `requirements.txt`)

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Make sure Ollama is running:
```bash
ollama serve
```

3. Pull the Llama 3.2 model (if not already pulled):
```bash
ollama pull llama3.2:latest
```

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
