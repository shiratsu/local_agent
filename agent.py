import json
import os
import subprocess
from datetime import datetime

import ollama
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = "llama-3.3-70b-versatile"
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])


def _is_ollama(model: str) -> bool:
    return ":" in model


def _prepare_for_ollama(messages: list[dict]) -> list[dict]:
    """Convert normalized history to Ollama-compatible format."""
    out = []
    for m in messages:
        if m["role"] == "tool":
            out.append({"role": "tool", "content": m["content"]})
        elif m["role"] == "assistant" and "tool_calls" in m:
            out.append({
                "role": "assistant",
                "content": m.get("content", ""),
                "tool_calls": [
                    {"function": {"name": tc["function"]["name"],
                                  "arguments": json.loads(tc["function"]["arguments"])}}
                    for tc in m["tool_calls"]
                ],
            })
        else:
            out.append(m)
    return out


def llm_chat(model: str, messages: list[dict]) -> dict:
    """Call the right provider and return a normalized assistant turn dict.

    Normalized tool_calls format:
      [{"id": str, "type": "function", "function": {"name": str, "arguments": str (JSON)}}]
    """
    if _is_ollama(model):
        response = ollama.chat(model=model, messages=_prepare_for_ollama(messages), tools=TOOLS)
        m = response.message
        turn: dict = {"role": "assistant", "content": m.content or ""}
        if m.tool_calls:
            turn["tool_calls"] = [
                {"id": f"ollama_{i}", "type": "function",
                 "function": {"name": tc.function.name,
                              "arguments": json.dumps(tc.function.arguments or {})}}
                for i, tc in enumerate(m.tool_calls)
            ]
        return turn
    else:
        response = groq_client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        m = response.choices[0].message
        turn = {"role": "assistant", "content": m.content or ""}
        if m.tool_calls:
            turn["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in m.tool_calls
            ]
        return turn

SYSTEM_PROMPT = (
    "You are a helpful local AI assistant with access to tools. "
    "Use tools when needed to answer accurately."
)

# ── Tool implementations ────────────────────────────────────────────────────

# get the current date and time as a string
def get_datetime() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# read the contents of a local file based on a given path, return the content or an error message if it fails
def read_file(path: str) -> str:
    try:
        with open(os.path.expanduser(path)) as f:
            return f.read()
    except Exception as e:
        return f"Error: {e}"

# write text content to a local file at a specified path, return a success message or an error if it fails
def write_file(path: str, content: str) -> str:
    try:
        with open(os.path.expanduser(path), "w") as f:
            f.write(content)
        return f"Written {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"

# list the contents of a local directory, return a sorted list of entries or an error message if it fails
def list_directory(path: str = ".") -> str:
    try:
        entries = sorted(os.listdir(os.path.expanduser(path)))
        return "\n".join(entries) if entries else "(empty)"
    except Exception as e:
        return f"Error: {e}"

# execute a shell command and return its combined stdout and stderr output, handle timeouts and other exceptions gracefully
def run_shell(command: str) -> str:
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=30
        )
        output = (result.stdout + result.stderr).strip()
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 30s"
    except Exception as e:
        return f"Error: {e}"


TOOL_REGISTRY = {
    "get_datetime": get_datetime,
    "read_file": read_file,
    "write_file": write_file,
    "list_directory": list_directory,
    "run_shell": run_shell,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a local file (overwrites if it exists).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write"},
                    "content": {"type": "string", "description": "Text content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and folders in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (defaults to current directory)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command and return its output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                },
                "required": ["command"],
            },
        },
    },
]


# ── Agent ───────────────────────────────────────────────────────────────────

class Agent:
    def __init__(self, model: str = MODEL, system: str = SYSTEM_PROMPT):
        self.model = model
        self.history: list[dict] = []
        if system:
            self.history.append({"role": "system", "content": system})

    def chat(self, user_message: str) -> str:
        self.history.append({"role": "user", "content": user_message})

        while True:
            turn = llm_chat(self.model, self.history)
            self.history.append(turn)

            if not turn.get("tool_calls"):
                return turn["content"]

            for tc in turn["tool_calls"]:
                name = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"] or "{}")
                print(f"  \033[36m[tool]\033[0m {name}({json.dumps(args, ensure_ascii=False)})")
                fn = TOOL_REGISTRY.get(name)
                result = fn(**args) if fn else f"Unknown tool: {name}"
                self.history.append({"role": "tool", "tool_call_id": tc["id"], "content": str(result)})

    def clear(self):
        system = self.history[0] if self.history and self.history[0]["role"] == "system" else None
        self.history = [system] if system else []


# ── REPL ────────────────────────────────────────────────────────────────────

def main():

    # Initialize the agent and start the REPL loop
    agent = Agent()
    print(f"Local AI Agent  (model: {MODEL})")
    print("Commands: 'clear' = reset history, 'exit'/'quit' = stop\n")

    while True:
        try:
            # Read user input with basic editing support, handle EOF and interrupts gracefully
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user_input.lower() == "clear":
            agent.clear()
            print("Conversation cleared.\n")
            continue

        try:
            reply = agent.chat(user_input)
            print(f"Agent: {reply}\n")
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
