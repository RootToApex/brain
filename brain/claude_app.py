"""claude.ai 내보내기의 대화와 프로젝트·메모리 문서를 로컬에서 읽는다."""
import hashlib
import json
import re
from pathlib import Path

from .embed import private_makedirs, private_open, restrict_files


DOC_NAME = re.compile(r"(?:project|memory)-[\w-]{1,80}-[0-9a-f]{16}\.md")


def _read(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _text(message):
    content = message.get("content")
    if isinstance(content, str):
        return content if content.strip() else message.get("text", "")
    parts = [p["text"] for p in (content or [])
             if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)]
    return "".join(parts) or message.get("text", "")


def export_message_files(export_dir):
    """내보내기에서 대화가 든 파일 경로."""
    root = Path(export_dir).expanduser()
    return [str(p) for p in [root / "conversations.json", *sorted((root / "design_chats").glob("*.json"))] if p.is_file()]


def iter_export_messages(export_dir, paths=None):
    """conv.iter_messages 형태의 메시지. 순번은 빈 메시지도 포함한 원본 순번이다."""
    root = Path(export_dir).expanduser()
    conversations = root / "conversations.json"
    sources = []
    selected = set(map(str, paths)) if paths is not None else None
    if conversations.exists() and (selected is None or str(conversations) in selected):
        sources.append((conversations, _read(conversations), "chat_messages"))
    for path in sorted((root / "design_chats").glob("*.json")):
        if selected is not None and str(path) not in selected:
            continue
        sources.append((path, [_read(path)], "messages"))
    seen = set()
    for path, chats, key in sources:
        for chat in chats:
            for no, message in enumerate(chat.get(key, []), 1):
                role = {"human": "user", "user": "user", "assistant": "assistant"}.get(
                    message.get("sender") or message.get("role"))
                text = _text(message)
                uuid = message.get("uuid")
                if not uuid or uuid in seen or not role or not text or not text.strip():
                    continue
                seen.add(uuid)
                yield {"uuid": uuid, "session_id": chat.get("uuid"), "file": str(path), "line": no,
                       "source": "claude_app", "location_kind": "message",
                       "ts": message.get("created_at") or chat.get("created_at") or "",
                       "role": role, "text": text, "title": chat.get("name") or chat.get("title") or ""}


def _doc_name(kind, identity, title):
    safe = re.sub(r"[^\w-]+", "-", title, flags=re.UNICODE).strip("-_")[:80] or "untitled"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return "%s-%s-%s.md" % (kind, safe, digest)


def _export_json_files(folder):
    try:
        return sorted(p for p in folder.iterdir() if p.name.endswith(".json"))
    except FileNotFoundError:
        return []


def _export_documents(root):
    for path in _export_json_files(root / "projects"):
        project = _read(path)
        sections = [project.get("description") or "", project.get("prompt_template") or ""]
        sections.extend("## %s\n\n%s" % (doc.get("filename") or "문서", doc.get("content") or "")
                        for doc in project.get("docs", []))
        yield "project", str(path.relative_to(root)), project.get("name") or path.stem, "\n\n".join(s for s in sections if s)
    for path in _export_json_files(root / "memories"):
        memory = _read(path)
        identity = str(path.relative_to(root))
        body = memory.get("conversations_memory") or ""
        if memory.get("project_memories"):
            body += "\n\n## 프로젝트 메모리\n\n" + json.dumps(memory["project_memories"], ensure_ascii=False, indent=2)
        yield "memory", identity, path.stem + " conversations_memory", body
        for no, item in enumerate(memory.get("memory_files", []), 1):
            title = item.get("path") or "memory-%d" % no
            updated = "갱신: %s\n\n" % item["updated_at"] if item.get("updated_at") else ""
            yield "memory", "%s:%d:%s" % (identity, no, title), title, updated + (item.get("content") or "")


def export_doc_names(export_dir):
    """현행 내보내기가 만드는 파일 이름. 원본 폴더가 없으면 목록을 확인할 수 없다."""
    root = Path(export_dir).expanduser()
    if not root.is_dir():
        return None
    return {_doc_name(kind, identity, title) for kind, identity, title, _ in _export_documents(root)}


def export_docs(export_dir, out_dir):
    """프로젝트마다 문서 하나, 메모리 파일마다 하나와 대화 메모리 문서를 쓴다. → 경로 목록."""
    root, out = Path(export_dir).expanduser(), Path(out_dir).expanduser()
    private_makedirs(out)
    written = []
    for kind, identity, title, body in _export_documents(root):
        path = out / _doc_name(kind, identity, title)
        text = "# %s\n\n%s\n" % (title, body)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            with open(path, "w", encoding="utf-8", opener=private_open) as f:
                f.write(text)
        written.append(str(path))
    restrict_files(written)
    return written
