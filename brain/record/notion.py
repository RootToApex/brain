"""노션 MCP 대행 호출 + 결과 해석. 모델 말이 아니라 실제 tool_use 입력·tool_result 를 본다.

읽기 오류는 대체 모델로 다시 시도할 수 있다. 쓰기 중계는 한 번만 실행한다.
"""
from collections import Counter
import json
from pathlib import Path
import re

from .claude import CWD, ClaudeError, run_notion, run_notion_multi

T_CREATE = "mcp__claude_ai_Notion__notion-create-pages"
T_UPDATE = "mcp__claude_ai_Notion__notion-update-page"
T_QUERY = "mcp__claude_ai_Notion__notion-query-data-sources"
T_FETCH = "mcp__claude_ai_Notion__notion-fetch"
INPUT_REJECTED = "입력 검증 거부"
TARGET_MISSING = "노션 대상 없음"
REQUEST_REJECTED = "노션 요청 거부"
WRITE_DENIED = "쓰기 전 차단"
_WRITE_UNKNOWN = "노션 쓰기 결과 미확인"


class NotionError(Exception):
    def __init__(self, kind, msg, uncertain=False, calls=None):
        super().__init__("%s: %s" % (kind, msg))
        self.kind, self.uncertain, self.calls = kind, uncertain, calls or []


def _same(a, b):
    return json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(b, sort_keys=True, ensure_ascii=False)


def _api_rejection(result):
    """노션 API 오류의 바깥 상태 코드만 쓴다."""
    try:
        error = json.loads(result.strip().removeprefix("Error:").lstrip())
    except ValueError:
        return None
    if not isinstance(error, dict) or not (error.get("name") == "APIResponseError" or error.get("object") == "error"):
        return None
    status, code = error.get("status"), error.get("code")
    if type(status) is not int or not 400 <= status < 500 or not isinstance(code, str) or not code:
        return None
    message = error.get("message")
    if isinstance(error.get("body"), str):
        try:
            body = json.loads(error["body"])
        except ValueError:
            body = None
        if isinstance(body, dict):
            message = body.get("message", message)
    detail = "%d %s" % (status, code)
    if isinstance(message, str) and message:
        detail += " · " + message.partition(" Value must be one of the following:")[0]
    return status, code, detail


def legacy_rejection(error):
    """이전 last_error 에 남은 노션 API 거부. 잘린 본문은 바깥 오류 헤더로 판정한다."""
    prefix = _WRITE_UNKNOWN + ": "
    if not error or not error.startswith(prefix):
        return None
    raw = error[len(prefix):].strip().removeprefix("Error:").lstrip()
    parsed = _api_rejection(raw)
    if parsed:
        return parsed[2]
    # 기존 저장 길이 때문에 body 문자열이 잘리면, 완전한 바깥 헤더만 따로 읽는다.
    header = re.match(r'^(\{.*?),\s*"body"\s*:\s*"\{\s*\\"object\\"\s*:\s*\\"error\\"', raw)
    if header and _api_rejection(header.group(1) + "}"):
        return raw
    return None


_HOOK_BLOCK = re.compile(r"PreToolUse:\S+ hook error: ")  # 실행 전에 막힌 호출에 Claude Code 가 돌려주는 결과


def _write_result(r, tool, args, calls):
    uses = r.get("uses", [x["name"] for x in calls])
    if r.get("incomplete") or r.get("is_error"):
        raise NotionError("쓰기 중계 미완료", "도구 호출의 전체 결과를 확인할 수 없음", uncertain=True, calls=calls)
    if not uses and not calls:
        raise NotionError("호출 안 됨", "도구를 부르지 않음")
    if len(uses) == len(r["calls"]) and all(x["is_error"] and _HOOK_BLOCK.match(x["result"]) for x in r["calls"]):
        raise NotionError(WRITE_DENIED, r["calls"][0]["result"][:300], calls=calls)
    if uses != [tool] or len(calls) != 1 or r["denials"]:
        raise NotionError("쓰기 호출 불일치", "요청한 도구 한 건의 결과를 확인할 수 없음", uncertain=True, calls=calls)
    call = calls[0]
    if not _same(call["input"], args):
        raise NotionError("페이로드 불일치", "모델이 인자를 바꿔 호출함", uncertain=True, calls=calls)
    result = call["result"] or ""
    if call["is_error"]:
        if re.match(r"^(?:Error:\s*)?InputValidationError\b", result.strip()):
            raise NotionError(INPUT_REJECTED, result[:300], calls=calls)
        rejection = _api_rejection(result)
        if rejection:
            status, code, detail = rejection
            if status == 400 and code == "validation_error":
                raise NotionError(INPUT_REJECTED, detail, calls=calls)
            kind = {400: REQUEST_REJECTED, 404: TARGET_MISSING}.get(status, "노션 API 거부")
            raise NotionError(kind, detail, calls=calls)
    if (call["is_error"] or not result.strip() or "InputValidationError" in result[:200]
            or "exceeds maximum allowed tokens" in result[:300]):
        raise NotionError(_WRITE_UNKNOWN, result[:300] or "도구 응답 없음", uncertain=True, calls=calls)
    if tool == T_UPDATE and _PERSIST.search(result[:2000]):
        raise NotionError("응답 본문 없음", "수정 결과가 외부 파일로 빠짐", uncertain=True, calls=calls)
    return calls


def relay(c, tool, args, paginate=False, cost_box=None):
    """→ 호출 목록. 마지막 실패는 NotionError. uncertain=True 면 서버에 반영됐을 수 있음."""
    write = tool in (T_CREATE, T_UPDATE)
    models = [c["notion_model"]]
    if not write:
        models.append(c.get("notion_fallback_model", "sonnet"))
    last = None
    for model in models:
        try:
            r = run_notion(tool, args, model, c["claude_timeout_sec"], paginate=paginate, write=write)
        except ClaudeError as e:  # 시간 초과 등: 보냈는지 모름
            # 사용량 예산에 막힌 건 보내기 전이라 '결과 미확인'이 아니다
            raise NotionError("노션 호출 실패", str(e), uncertain=(write and e.kind != "사용량 예산")) from e
        if cost_box is not None:
            cost_box.append(r["cost"])
        calls = [x for x in r["calls"] if x["name"] == tool]
        if write:
            return _write_result(r, tool, args, calls)
        if r["denials"]:
            last = NotionError("허용 밖 도구 시도", json.dumps(r["denials"], ensure_ascii=False)[:300], calls=calls)
        if not calls:
            last = last or NotionError("호출 안 됨", "도구를 부르지 않음")
            continue
        first = dict(calls[0]["input"] or {})
        if not _same(first, args):
            last = NotionError("페이로드 불일치", "읽기 호출 인자 다름", calls=calls)
            continue
        if calls[0]["is_error"] or "InputValidationError" in (calls[0]["result"] or "")[:200]:
            last = NotionError("노션 오류", (calls[0]["result"] or "")[:300], calls=calls)
            continue
        return calls
    raise last


_PERSIST = re.compile(r"<persisted-output>.*?saved to:\s*(\S+)", re.S)


def unpersist(text):
    """큰 도구 결과는 Claude Code 가 파일로 빼고 '<persisted-output> … saved to: <경로>' 만 준다.
    그 파일을 읽어 원래 결과로 — 잘린 결과를 파싱 실패나 '0행'으로 보지 않는다."""
    m = _PERSIST.search((text or "")[:2000])
    if not m:
        return text
    path = Path(m.group(1).rstrip(".,)"))
    # claude -p 는 고정 CWD 를 프로젝트명으로 써 세션별 tool-results 에 저장한다.
    home = Path.home()
    project = re.sub(r"[^a-zA-Z0-9-]", "-", CWD)
    try:
        root = home / ".claude" / "projects" / project
        parts = path.relative_to(root).parts
        if len(parts) < 3 or parts[1] != "tool-results":
            raise ValueError
        path = path.resolve(strict=True)
        root = home.resolve() / ".claude" / "projects" / project
        path.relative_to(root / parts[0] / "tool-results")
    except (OSError, RuntimeError, ValueError):
        raise NotionError("응답 본문 없음", "허용된 도구 결과 파일을 확인할 수 없음") from None
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read()
    except OSError as e:
        raise NotionError("결과 파일 못 읽음", "%s: %s" % (path, e))
    try:  # 파일이 [{type:text,text:..}] 꼴로 저장될 수 있다
        d = json.loads(raw)
        if isinstance(d, list):
            return "\n".join(x.get("text", "") for x in d if isinstance(x, dict))
    except ValueError:
        pass
    return raw


def jresult(text):
    text = unpersist(text)
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text or "", re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                pass
    raise NotionError("결과 파싱 실패", (text or "")[:200])


def page_id_of(url_or_id):
    h = re.findall(r"[0-9a-f]{32}", (url_or_id or "").replace("-", ""))
    if not h:
        return url_or_id
    x = h[-1]
    return "%s-%s-%s-%s-%s" % (x[:8], x[8:12], x[12:16], x[16:20], x[20:])


def confirmed_page_id(value):
    if not isinstance(value, str):
        return None
    value = value.lower()
    pid = r"[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    if value.startswith(("https://", "http://")):
        path = re.split(r"[?#]", value, maxsplit=1)[0].rstrip("/")
        hit = re.search(r"(?:/|-)" + "(" + pid + r")$", path)
        return page_id_of(hit.group(1)) if hit else None
    return page_id_of(value) if re.fullmatch(pid, value) else None


def unescape(s):
    return re.sub(r"\\([\[\]\\*_`])", r"\1", s or "")


def create_pages(c, ds, pages, cost_box=None):
    """pages: [{"properties":..., "content":...}] → [{"id","key","properties"}]"""
    args = {"parent": {"type": "data_source_id", "data_source_id": ds}, "pages": pages, "allow_async": False}
    expected = {p["properties"].get("기록 키") for p in pages}
    calls = relay(c, T_CREATE, args, cost_box=cost_box)
    try:
        d = jresult(calls[0]["result"])
    except (NotionError, ValueError, TypeError) as e:
        raise NotionError("생성 결과 읽기 실패", str(e), uncertain=True, calls=calls) from e
    returned = d.get("pages") if isinstance(d, dict) else None
    if not isinstance(returned, list):
        raise NotionError("생성 결과 형식 오류", "페이지 목록을 확인할 수 없음", uncertain=True, calls=calls)
    out = []
    keys = Counter()
    ids = Counter()
    for p in returned:
        if not isinstance(p, dict):
            continue
        pid = confirmed_page_id(p.get("id"))
        url_id = confirmed_page_id(p.get("url"))
        if pid and url_id and pid != url_id:
            continue
        pid = pid or url_id
        props = p.get("properties")
        props = props if isinstance(props, dict) else {}
        key = props.get("기록 키")
        ids[pid] += 1
        if isinstance(key, str):
            keys[key] += 1
        if pid and (key is None or isinstance(key, str)) and key in expected:
            out.append({"id": pid, "key": key, "properties": props})
    out = [o for o in out if ids[o["id"]] == 1 and (o["key"] is None or keys[o["key"]] == 1)]
    if not out:
        raise NotionError("결과 없음", "기록 키와 페이지 ID 를 확인할 수 없음", uncertain=True, calls=calls)
    return out


def update_page(c, page_id, props, cost_box=None):
    args = {"page_id": page_id, "command": "update_properties", "properties": props, "allow_async": False}
    calls = relay(c, T_UPDATE, args, cost_box=cost_box)
    return calls[0]["result"]


def fetch_page(c, page_id, cost_box=None):
    calls = relay(c, T_FETCH, {"id": page_id}, cost_box=cost_box)
    d = jresult(calls[0]["result"])
    m = re.search(r"<properties>\s*(\{.*?\})\s*</properties>", d.get("text", ""), re.S)
    props = json.loads(m.group(1)) if m else {}
    return {"title": d.get("title"), "props": props, "edited": d.get("page_last_edited_at")}


def rows_by_keys(c, db, keys, cost_box=None):
    """기록 키로 행 찾기. rows/SQL 모드는 무료 워크스페이스 사용 한도가 있어 view 모드로 끝까지 읽고 거른다.
    끝까지 못 읽었으면 NotionError(부분 응답을 '없음'으로 보지 않는다)."""
    rows, complete = read_view(c, c["notion"]["%s_view" % db], cost_box)
    if not complete:
        raise NotionError("부분 응답", "보기를 끝까지 못 읽음")
    ks = set(keys)
    return [r for r in rows if r.get("기록 키") in ks]


def read_view(c, view_url, cost_box=None, page_size=50):
    """view 모드로 끝까지(has_more 따라). → (행 목록, 완결 여부)."""
    calls = relay(c, T_QUERY, view_args(view_url, page_size), paginate=True, cost_box=cost_box)
    rows, more, cursor = view_result(calls[0])
    for x in calls[1:]:
        # 같은 보기를 직전 커서로 이은 쪽만 받는다. 어긋난 호출부터는 버리고 아래에서 커서로 직접 잇는다
        if not more or x["is_error"] or not _same(x["input"], view_args(view_url, page_size, cursor)):
            break
        more_rows, more, cursor = view_result(x)
        rows.extend(more_rows)
    # 결과가 파일로 빠지면 모델은 next_cursor 를 못 본다 → 남은 쪽은 여기서 커서로 이어 읽는다
    pages = 0
    while more and pages < 60:
        more_rows, more, cursor = read_view_page(c, view_url, page_size, cursor, cost_box)
        rows.extend(more_rows)
        pages += 1
    # 같은 행이 두 번 오면 하나로
    seen, out = set(), []
    for r in rows:
        u = r.get("url")
        if u in seen:
            continue
        seen.add(u)
        out.append(r)
    return out, not more


def relay_multi(c, items, cost_box=None):
    """읽기 호출 여러 개를 한 번에(변경분 수집용). items=[(도구, 인자)] → [호출 결과 dict 또는 NotionError].
    인자가 바뀐 호출·안 된 호출은 그 자리만 실패로(부분 응답을 전체로 보지 않는다). 쓰기 도구에는 쓰지 않는다."""
    assert all(t not in (T_CREATE, T_UPDATE) for t, _ in items)
    try:
        r = run_notion_multi(items, c["notion_model"], c["claude_timeout_sec"])
    except ClaudeError as e:
        raise NotionError("노션 호출 실패", str(e))
    if cost_box is not None:
        cost_box.append(r["cost"])
    out = []
    used = set()
    for t, a in items:
        hit = None
        for j, x in enumerate(r["calls"]):
            if j not in used and x["name"] == t and _same(x["input"] or {}, a):
                hit = j
                break
        if hit is None:
            out.append(NotionError("호출 안 됨", "인자 그대로 호출되지 않음"))
            continue
        used.add(hit)
        x = r["calls"][hit]
        if x["is_error"]:
            out.append(NotionError("노션 오류", (x["result"] or "")[:300]))
        else:
            out.append(x)
    return out


def view_args(view_url, page_size, cursor=None):
    a = {"data": {"mode": "view", "view_url": view_url, "page_size": page_size}}
    if cursor:
        a["data"]["start_cursor"] = cursor
    return a


def view_result(call):
    """view 호출 결과 → (행, has_more, next_cursor). 필수 칸이 빠진 응답을 '0행'이나 '마지막 쪽'으로 보지 않는다."""
    call = dict(call, result=unpersist(call["result"]))
    if "exceeds maximum allowed tokens" in (call["result"] or "")[:300]:
        raise NotionError("응답 잘림", "MCP 출력 상한 초과 — page_size 를 줄일 것")
    d = jresult(call["result"])
    d = d if isinstance(d, dict) else {}
    rows, more, cursor = d.get("results"), d.get("has_more"), d.get("next_cursor")
    if (not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows) or not isinstance(more, bool)
            or (more and not (isinstance(cursor, str) and cursor))):
        raise NotionError("응답 형식 오류", "보기 응답의 results·has_more·next_cursor 를 확인할 수 없음")
    return rows, more, cursor


def read_view_page(c, view_url, page_size, cursor=None, cost_box=None):
    calls = relay(c, T_QUERY, view_args(view_url, page_size, cursor), cost_box=cost_box)
    return view_result(calls[0])


def fetch_many(c, page_ids, cost_box=None):
    """본문 백업용: 페이지 여러 개 fetch → {page_id: (본문 텍스트, 마지막 편집) 또는 NotionError}."""
    res = relay_multi(c, [(T_FETCH, {"id": pid}) for pid in page_ids], cost_box)
    out = {}
    for pid, x in zip(page_ids, res):
        if isinstance(x, NotionError):
            out[pid] = x
            continue
        try:
            d = jresult(x["result"])
            out[pid] = (d.get("text") or "", d.get("page_last_edited_at"))
        except NotionError as e:
            out[pid] = e
    return out
