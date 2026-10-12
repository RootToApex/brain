"""노션 MCP 대행 호출 + 결과 해석. 모델 말이 아니라 실제 tool_use 입력·tool_result 를 본다.

페이로드 불일치(모델이 인자를 바꿈)·입력 검증 실패는 한 번 더(대체 모델로) 시도한다.
"""
import json
import re

from .claude import ClaudeError, run_notion

T_CREATE = "mcp__claude_ai_Notion__notion-create-pages"
T_UPDATE = "mcp__claude_ai_Notion__notion-update-page"
T_QUERY = "mcp__claude_ai_Notion__notion-query-data-sources"
T_FETCH = "mcp__claude_ai_Notion__notion-fetch"


class NotionError(Exception):
    def __init__(self, kind, msg, uncertain=False, calls=None):
        super().__init__("%s: %s" % (kind, msg))
        self.kind, self.uncertain, self.calls = kind, uncertain, calls or []


def _same(a, b):
    return json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(b, sort_keys=True, ensure_ascii=False)


def relay(c, tool, args, paginate=False, cost_box=None):
    """→ 호출 목록. 마지막 실패는 NotionError. uncertain=True 면 서버에 반영됐을 수 있음."""
    last = None
    for model in (c["notion_model"], c.get("notion_fallback_model", "sonnet")):
        try:
            r = run_notion(tool, args, model, c["claude_timeout_sec"], paginate=paginate)
        except ClaudeError as e:  # 시간 초과 등: 보냈는지 모름
            raise NotionError("노션 호출 실패", str(e), uncertain=(tool in (T_CREATE, T_UPDATE)))
        if cost_box is not None:
            cost_box.append(r["cost"])
        calls = [x for x in r["calls"] if x["name"] == tool]
        if r["denials"]:
            last = NotionError("허용 밖 도구 시도", json.dumps(r["denials"], ensure_ascii=False)[:300], calls=calls)
        if not calls:
            last = last or NotionError("호출 안 됨", "도구를 부르지 않음")
            continue
        first = dict(calls[0]["input"] or {})
        if not _same(first, args):
            if tool in (T_CREATE, T_UPDATE) and not calls[0]["is_error"]:
                raise NotionError("페이로드 불일치", "모델이 인자를 바꿔 호출함", calls=calls)
            last = NotionError("페이로드 불일치", "읽기 호출 인자 다름", calls=calls)
            continue
        if calls[0]["is_error"] or "InputValidationError" in (calls[0]["result"] or "")[:200]:
            last = NotionError("노션 오류", (calls[0]["result"] or "")[:300], calls=calls)
            if "validation" in (calls[0]["result"] or "").lower() and tool in (T_CREATE, T_UPDATE):
                raise last  # 서버가 거부 — 같은 페이로드로 다시 해도 같다
            continue
        return calls
    raise last


def jresult(text):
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


def unescape(s):
    return re.sub(r"\\([\[\]\\*_`])", r"\1", s or "")


def create_pages(c, ds, pages, cost_box=None):
    """pages: [{"properties":..., "content":...}] → [{"id","key","properties"}]"""
    args = {"parent": {"type": "data_source_id", "data_source_id": ds}, "pages": pages, "allow_async": False}
    calls = relay(c, T_CREATE, args, cost_box=cost_box)
    d = jresult(calls[0]["result"])
    out = []
    for p in d.get("pages", []):
        out.append({"id": page_id_of(p.get("id") or p.get("url")), "key": (p.get("properties") or {}).get("기록 키"),
                    "properties": p.get("properties") or {}})
    if not out:
        raise NotionError("결과 없음", calls[0]["result"][:200], uncertain=True)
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


def rows_query(c, ds, flt, limit=100, cost_box=None):
    args = {"data": {"mode": "rows", "data_source_url": "collection://" + ds, "filter": flt, "limit": limit}}
    calls = relay(c, T_QUERY, args, cost_box=cost_box)
    d = jresult(calls[0]["result"])
    return d.get("results", []), bool(d.get("has_more"))


def read_view(c, view_url, cost_box=None):
    """view 모드로 끝까지(has_more 따라). → (행 목록, 완결 여부)."""
    args = {"data": {"mode": "view", "view_url": view_url, "page_size": 50}}
    calls = relay(c, T_QUERY, args, paginate=True, cost_box=cost_box)
    rows, complete = [], False
    for x in calls:
        if x["is_error"]:
            continue
        if "exceeds maximum allowed tokens" in (x["result"] or "")[:300]:
            raise NotionError("응답 잘림", "MCP 출력 상한 초과 — page_size 를 줄일 것")
        d = jresult(x["result"])
        rows.extend(d.get("results", []))
        complete = not d.get("has_more")
    # 같은 행이 두 번 오면 하나로
    seen, out = set(), []
    for r in rows:
        u = r.get("url")
        if u in seen:
            continue
        seen.add(u)
        out.append(r)
    return out, complete
