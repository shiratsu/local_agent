import asyncio
import json
import sqlite3
import threading

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import ollama
from agent import MODEL, SYSTEM_PROMPT, TOOL_REGISTRY, TOOLS, llm_chat, _is_ollama

app = FastAPI()

current_model: str = MODEL

DB_PATH = "conversations.db"
_db_lock = threading.Lock()


def _init_db() -> tuple[sqlite3.Connection, int]:
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL DEFAULT '',
            tool_calls TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );
    """)
    con.commit()
    row = con.execute("SELECT id FROM conversations ORDER BY id DESC LIMIT 1").fetchone()
    if row:
        conv_id = row[0]
    else:
        cur = con.execute("INSERT INTO conversations DEFAULT VALUES")
        con.commit()
        conv_id = cur.lastrowid
    return con, conv_id


def _load_history(con: sqlite3.Connection, conv_id: int) -> list[dict]:
    rows = con.execute(
        "SELECT role, content, tool_calls FROM messages WHERE conversation_id = ? ORDER BY id",
        (conv_id,),
    ).fetchall()
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for role, content, tool_calls_json in rows:
        msg: dict = {"role": role, "content": content}
        if tool_calls_json:
            msg["tool_calls"] = json.loads(tool_calls_json)
        msgs.append(msg)
    return msgs


def _persist(msg: dict) -> None:
    content = msg.get("content", "")
    if isinstance(content, list):
        # Multimodal: store only text parts
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    tc = json.dumps(msg["tool_calls"]) if "tool_calls" in msg else None
    with _db_lock:
        _db.execute(
            "INSERT INTO messages (conversation_id, role, content, tool_calls) VALUES (?, ?, ?, ?)",
            (_conv_id, msg["role"], content or "", tc),
        )
        _db.commit()


_db, _conv_id = _init_db()
history: list[dict] = _load_history(_db, _conv_id)


class ChatRequest(BaseModel):
    message: str
    files: list[dict] = []


class ModelRequest(BaseModel):
    model: str


class SwitchRequest(BaseModel):
    id: int


def _run_agent(msg: str, files: list[dict], q: asyncio.Queue, loop: asyncio.AbstractEventLoop, model: str) -> None:
    if files:
        text_parts = [msg] if msg else []
        image_files = [f for f in files if f.get("type") == "image"]
        text_files = [f for f in files if f.get("type") == "text"]

        for f in text_files:
            ext = f["name"].rsplit(".", 1)[-1] if "." in f["name"] else ""
            text_parts.append(f"\n\n[File: {f['name']}]\n```{ext}\n{f['content']}\n```")

        full_text = "".join(text_parts) or "(no message)"

        if image_files and not _is_ollama(model):
            content: list | str = [{"type": "text", "text": full_text}]
            for img in image_files:
                content.append({"type": "image_url", "image_url": {"url": f"data:{img['mime']};base64,{img['data']}"}})
            user_msg: dict = {"role": "user", "content": content}
        elif image_files and _is_ollama(model):
            user_msg = {"role": "user", "content": full_text, "images": [img["data"] for img in image_files]}
        else:
            user_msg = {"role": "user", "content": full_text}
    else:
        user_msg = {"role": "user", "content": msg}

    history.append(user_msg)
    _persist(user_msg)

    def put(event: dict) -> None:
        asyncio.run_coroutine_threadsafe(q.put(event), loop)

    try:
        while True:
            turn = llm_chat(model, history)
            history.append(turn)
            _persist(turn)

            if not turn.get("tool_calls"):
                put({"type": "done", "reply": turn["content"]})
                break

            for tc in turn["tool_calls"]:
                name = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"] or "{}")
                put({"type": "tool_start", "name": name, "args": args})
                fn = TOOL_REGISTRY.get(name)
                result = fn(**args) if fn else f"Unknown tool: {name}"
                tool_msg: dict = {"role": "tool", "tool_call_id": tc["id"], "content": str(result)}
                history.append(tool_msg)
                _persist(tool_msg)
                put({"type": "tool_result", "name": name, "result": str(result)})

    except Exception as exc:
        put({"type": "error", "message": str(exc)})
    finally:
        asyncio.run_coroutine_threadsafe(q.put(None), loop)


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    loop = asyncio.get_event_loop()
    q: asyncio.Queue = asyncio.Queue()
    threading.Thread(target=_run_agent, args=(req.message, req.files, q, loop, current_model), daemon=True).start()

    async def stream():
        while True:
            event = await q.get()
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/api/conversations")
async def list_conversations() -> dict:
    rows = _db.execute("""
        SELECT c.id, c.created_at,
               (SELECT content FROM messages
                WHERE conversation_id = c.id AND role = 'user'
                ORDER BY id LIMIT 1) as preview
        FROM conversations c
        ORDER BY c.id DESC
    """).fetchall()
    return {
        "conversations": [{"id": r[0], "created_at": r[1], "preview": r[2]} for r in rows],
        "current": _conv_id,
    }


@app.post("/api/conversations/switch")
async def switch_conversation(req: SwitchRequest) -> dict:
    global history, _conv_id
    _conv_id = req.id
    history = _load_history(_db, _conv_id)
    return {"ok": True, "conversation_id": _conv_id}


@app.get("/api/history")
async def get_history() -> dict:
    return {"messages": [m for m in history if m["role"] != "system"]}


GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama3-70b-8192",
    "llama3-8b-8192",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

@app.get("/api/models")
async def list_models() -> dict:
    models = list(GROQ_MODELS)
    try:
        result = ollama.list()
        models += [m.model for m in result.models]
    except Exception:
        pass  # Ollama not running — skip silently
    return {"models": models, "current": current_model}


@app.post("/api/model")
async def set_model(req: ModelRequest) -> dict:
    global current_model
    current_model = req.model
    return {"ok": True, "model": current_model}


@app.post("/api/clear")
async def clear() -> dict:
    global history, _conv_id
    with _db_lock:
        cur = _db.execute("INSERT INTO conversations DEFAULT VALUES")
        _db.commit()
        _conv_id = cur.lastrowid
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    return {"ok": True, "conversation_id": _conv_id}


# Must be last — catches all remaining paths
app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
