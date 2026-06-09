# Update History

## File Upload Feature

### Overview

Added the ability to attach files (text, code, images) to chat messages. Files are processed in the browser and sent inline with the chat request — no separate upload endpoint required.

---

### Backend (`app.py`)

#### 1. Import `_is_ollama`
```python
from agent import ..., _is_ollama
```
The app needs to know which LLM provider is being used because Groq and Ollama have different formats for sending images to the model. `_is_ollama` checks if the model name contains `:` (e.g. `llama3.2:latest`), which is the Ollama naming convention.

#### 2. `ChatRequest.files`
```python
class ChatRequest(BaseModel):
    message: str
    files: list[dict] = []
```
The request body now accepts an optional `files` array. Each dict has this shape:
- Text file: `{ name, type: "text", mime, content: "file text..." }`
- Image file: `{ name, type: "image", mime: "image/png", data: "base64..." }`

#### 3. Updated `_persist`
```python
content = msg.get("content", "")
if isinstance(content, list):
    content = " ".join(p.get("text", "") for p in content if ...)
```
When images are involved, the message `content` becomes a list (multimodal format) instead of a plain string. Since SQLite stores plain text, only the text parts are extracted for persistence. Image data is intentionally not stored — it would bloat the DB and is not needed for history display.

#### 4. Updated `_run_agent`
This is the most significant change. It builds the user message differently depending on what files were attached.

**Step 1 — Separate text and image files:**
```python
image_files = [f for f in files if f.get("type") == "image"]
text_files  = [f for f in files if f.get("type") == "text"]
```

**Step 2 — Embed text file contents into the message:**
```python
for f in text_files:
    ext = f["name"].rsplit(".", 1)[-1] if "." in f["name"] else ""
    text_parts.append(f"\n\n[File: {f['name']}]\n```{ext}\n{f['content']}\n```")
```
Each text/code file is appended as a fenced markdown code block (e.g. ` ```python `) so the LLM sees it as structured code, not raw text.

**Step 3 — Build the final message in the right format for the provider:**

| Scenario | Format |
|---|---|
| No images | `{"role": "user", "content": "text + embedded files"}` |
| Images + Groq | `{"role": "user", "content": [{"type": "text", ...}, {"type": "image_url", ...}]}` |
| Images + Ollama | `{"role": "user", "content": "text", "images": ["base64..."]}` |

Groq uses the OpenAI-style multimodal format with `image_url` objects. Ollama uses its own format with a top-level `images` field containing raw base64 strings.

---

### Frontend (`index.html`)

#### 5. New CSS
Three new visual components were styled:
- `#file-previews` — the strip that appears above the input bar when files are queued
- `.fp-chip` — individual file chips (thumbnail + filename + ✕ remove button)
- `.msg-image` / `.msg-file` — how files appear inside the sent message bubble

#### 6. `pendingFiles` state
```javascript
let pendingFiles = [];
```
A module-level array that holds processed file objects waiting to be sent. It is cleared into `filesToSend` when the user hits Send.

#### 7. `processFile(file)`
```javascript
function processFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    if (file.type.startsWith('image/')) {
      reader.readAsDataURL(file);   // → base64 data URL
    } else {
      reader.readAsText(file);      // → raw string
    }
  });
}
```
Uses the browser's `FileReader` API to read the file locally — no server round-trip needed. Images become base64-encoded strings; everything else is read as plain text. This runs entirely in the browser before the message is sent.

#### 8. `renderFilePreviews()`
Rebuilds the preview strip from `pendingFiles`. Each chip shows:
- **Image**: a small thumbnail + filename
- **Text file**: a 📄 icon + filename

Each chip has an ✕ button that splices that entry out of `pendingFiles` and re-renders.

#### 9. Updated `send()`
Key changes:
```javascript
// Allow send with files even if text is empty
if ((!text && pendingFiles.length === 0) || busy) return;

// Snapshot and clear pending files before async work
const filesToSend = pendingFiles.splice(0);
renderFilePreviews();  // clears the preview strip

// Pass files to user bubble display
addUserMsg(text, filesToSend);

// Include files in the API request
body: JSON.stringify({ message: text, files: filesToSend }),
```
`pendingFiles.splice(0)` atomically moves all items into `filesToSend` and empties the array, preventing double-sends.

#### 10. Updated `addUserMsg(text, files)`
```javascript
for (const f of files) {
  if (f.type === 'image') {
    extra += `<img class="msg-image" src="data:${f.mime};base64,${f.data}" ... />`;
  } else {
    extra += `<div class="msg-file">📄 ${esc(f.name)}</div>`;
  }
}
```
Images are rendered inline as thumbnails directly from the base64 data (no server needed). Text files show just the filename chip — the full content is sent to the LLM but does not clutter the UI.

---

### Data Flow Summary

```
User picks file
    → FileReader reads it in browser (base64 or text)
    → stored in pendingFiles[]
    → preview chip shown above input

User hits Send
    → filesToSend = pendingFiles snapshot
    → addUserMsg() renders files in bubble
    → fetch('/api/chat', { message, files: filesToSend })

Backend _run_agent()
    → text files → appended as code blocks to message text
    → image files → multimodal content (Groq) or images field (Ollama)
    → LLM receives the full context
```
