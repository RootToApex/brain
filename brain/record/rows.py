"""후보 → 행, 포착 경로 묶기, 필수 칸 검사 뒤 로컬 원본 표에 기록.

결정·할 일·미결 논의·설정 변경·지식 초안은 로컬 SQLite(records)가 원본 — 노션 대기열로 보내지 않는다.
노션 발행은 검증된 지식만(send.publish_verified)."""
import datetime
import json
import re

from . import now_iso, parse_ts, today
from .check import find_masked, mask_secrets
from .db import bump, changelog, tx
from .local import props as row_props
from ..text import jaccard, trigrams

DB_OF = {"결정": "decision", "번복": "decision", "철회": "decision", "미결 논의": "decision",
         "할 일": "todo", "할 일 끝남": "todo", "지식": "knowledge", "설정 변경": "decision"}
OPEN_TODO = ("열림", "진행", "막힘", "검증 대기")
RETRACT_MARK = "재추출 철회"                         # 재추출로 거둔 행 표시(비슷한 행 찾기·관련 결정 목록에서 뺀다)
REVIEW_NEXT = "원문 구간과 대조해 유효·폐기·대상 판정"


def _date(ts):
    return (ts or now_iso())[:10]


def _chunks(text, n=1800):
    out = []
    for line in (text or "").split("\n"):
        while len(line) > n:
            out.append(line[:n])
            line = line[n:]
        out.append(line)
    return out


def quote_md(text):
    return "\n".join("> " + ln if ln.strip() else ">" for ln in _chunks(text))


def location(con, uuid, a, b):
    r = con.execute("SELECT file, line, session_id FROM messages WHERE uuid=?", (uuid,)).fetchone() if uuid else None
    if not r:
        return "메시지 %s [%s-%s]" % (uuid, a, b)
    return "%s#%s 메시지 %s [%s-%s]" % (r["file"], r["line"], uuid, a, b)


def evidence(cand):
    q = re.sub(r"\s+", " ", cand.get("quote") or "")[:60]
    return "세션 %s · 메시지 %s · %s · “%s”" % ((cand.get("session_id") or "-")[:8], cand.get("src_uuid") or "-",
                                          _date(cand.get("ts")), q)


def merge_reasons(old, add="", drop_prefixes=()):
    """검토 사유를 순서대로 읽고 지정한 접두사의 기존 사유를 뺀다."""
    left = [reason for reason in (old or "").split(" / ") if reason and not reason.startswith(drop_prefixes)]
    if add:
        left.append(add)
    return left


def review(props, reason, owner="주간 검토", nxt=REVIEW_NEXT):
    props["검토"] = "확인 필요"
    props["검토 사유"] = " / ".join(merge_reasons(props.get("검토 사유"), reason))
    props["검토 담당"] = owner
    props["검토 다음 행동"] = nxt
    props["date:검토 올린 날:start"] = today()
    props["date:검토 올린 날:is_datetime"] = 0


def body_md(con, cand, paths):
    out = ["## 인용", quote_md(cand.get("quote") or "")]
    if cand.get("proposal_quote"):
        out += ["", "## 승인 대상 제안", quote_md(cand["proposal_quote"])]
    out += ["", "## 원문 위치",
            "- " + location(con, cand.get("src_uuid"), cand.get("src_start"), cand.get("src_end")),
            "- 세션 %s" % (cand.get("session_id") or "-"),
            "- 포착 경로: %s" % ", ".join(paths)]
    if cand.get("proposal_uuid"):
        out.append("- 제안 메시지 %s" % cand["proposal_uuid"])
    return "\n".join(out)


def want_valid(cand, data, kind):
    """이 후보가 '유효'를 시도해도 되나(정산·rec 공통 정책). → (시도, 아니면 사유, 검토 담당).
    오너 승인(확실성 승인·결정자 오너·발화 오너) + 인용 글자 그대로 + 그 자리 진행 지시 아님(lasting) + 소급 '전역' 아님."""
    if kind not in ("결정", "번복", "철회"):
        return False, ("미결 논의" if kind == "미결 논의" else ""), "주간 검토"
    if not (cand.get("certainty") == "승인" and cand.get("decider") == "오너" and cand.get("speaker") == "오너"):
        return False, "확정 아님(%s · 발화 %s · 결정자 %s)" % (cand.get("certainty"), cand.get("speaker"), cand.get("decider")), "주간 검토"
    if data.get("_quote_mismatch"):
        return False, "", "주간 검토"  # 사유는 build_props 가 이미 달았다
    if kind == "결정" and data.get("lasting") is False:
        return False, "그 자리 진행 지시(다음 세션에 지킬 규칙 아님) — 결정 아님 의심", "주간 검토"
    held, why, owner = retro_global_policy(cand.get("_retro"), cand.get("axis"))
    if held:
        return False, why, owner
    return True, "", ""


RETRO_GLOBAL = "소급 전역 결정 — 지금도 유효한 전역 규칙인지 허브 확인"


def retro_global_policy(retro, axis):
    """소급 전역 정책 한 곳 — 자동 확정(want_valid)과 축 변경(change_axis: set-axis·주간 검토 judge_axes)이 같이 쓴다.
    → (막음, 사유, 검토 담당)."""
    if retro and axis == "전역":
        return True, RETRO_GLOBAL, "허브"
    return False, "", ""


def is_retro_row(con, r):
    """이 행이 소급(수집 기준 시각 since 이전 원문)에서 나왔나: props.소급, 또는 이어진 후보의 원문 ts < since(usage.retro_unconfirmed_ids 와 같은 판별)."""
    from .db import meta_get
    p = row_props(r)
    if p.get("소급") is not None:
        return True
    since = meta_get(con, "since")
    if not since or not r.get("record_key"):
        return False
    cd = con.execute("SELECT ts FROM candidates WHERE req_key=?", (r["record_key"],)).fetchone()
    return bool(cd and cd["ts"] and cd["ts"] < since)


def change_axis(con, rid, axis, why):
    """행의 축을 바꾸는 한 곳(set-axis·주간 검토 judge_axes). '축 판정 안 됨' 검토 사유를 걷고, 결정이면 소급 전역 정책을 다시 본다:
    소급 행이 '전역'이 되면 유효 → 미확정(검토 담당 허브) — 처음부터 전역으로 추출됐을 때와 같은 결과. 호출부 트랜잭션 안에서.
    → dict(old, left(남은 검토 사유), held(정책으로 미확정이 됐나))."""
    from . import local
    r = local.get(con, rid)
    p = row_props(r)
    up = {"축": axis}
    reasons = merge_reasons(p.get("검토 사유"))
    left = merge_reasons(p.get("검토 사유"), drop_prefixes=("축 판정 안 됨",))
    if len(left) != len(reasons):
        if left:
            up["검토 사유"] = " / ".join(left)
        else:
            up.update({k: None for k in REVIEW_KEYS})
    held = False
    if r["db"] == "decision" and r["status"] == "유효" and is_retro_row(con, r):
        block, reason, owner = retro_global_policy(True, axis)
        if block:
            rp = {"검토 사유": " / ".join(left)}
            review(rp, reason, owner=owner, nxt="원문을 보고 brain-rec confirm(오너 인용) 또는 retract")
            up.update(rp)
            if not p.get("대체한 결정"):  # 다른 행을 대체한 행은 상태를 두고 허브 확인만(demote 와 같은 이유 — 옛 행 상태가 어긋난다)
                up["상태"] = "미확정"
                held = True
            left = left + [reason]
    local.update(con, r["page_id"], up, why)
    return {"old": r["axis"], "left": left, "held": held}


VALID_CLEAR = ("확정 아님", "오너 원문 대조 실패", "인용이 원문과", "그 자리 진행 지시", "소급 전역 결정")
REVIEW_KEYS = ("검토", "검토 사유", "검토 담당", "검토 다음 행동", "date:검토 올린 날:start", "date:검토 올린 날:is_datetime")


def make_valid(con, c, row, quote, decider, evidence, session=None, uuid=None):
    """미확정 결정 → 유효. 유효로 바꾸는 모든 입구(정산·rec·confirm·주간 검토)가 이 함수 하나를 지난다.
    ① 결정자 오너: 인용이 오너 원문 메시지에 실제로 있어야 한다(verify_owner_quote — uuid 를 주면 그 메시지, session 을 주면 그 세션의
       최근 오너 메시지, 둘 다 없으면 행을 만든 후보의 원문 메시지, 그것도 없으면 후보의 세션). 결정자 허브: 근거만(결정자 '허브' 표기).
    ② 결정자·확정 근거·확정 인용 기록, 확정 관련 검토 사유 정리 ③ 행이 번복·철회 후보에서 왔으면 옛 행 상태 전이(apply_transition).
    호출부 트랜잭션 안에서. → dict(ok, why, moved)."""
    from . import local
    rid = row if isinstance(row, str) else (row.get("page_id") or row.get("display_id"))
    r = local.get(con, rid)
    if not r or r["db"] != "decision":
        return {"ok": False, "why": "결정 행 아님: %s" % rid}
    if r["status"] != "미확정":
        return {"ok": False, "why": "%s 는 %s — 미확정만 유효로 올린다" % (rid, r["status"])}
    cd = con.execute("SELECT * FROM candidates WHERE req_key=?", (r["record_key"],)).fetchone() if r["record_key"] else None
    cd = dict(cd) if cd else {}
    q = (quote or "").strip()
    ver = None
    if decider == "오너":
        if not q:
            return {"ok": False, "why": "오너 인용 없음 — 인용을 주거나 결정자 허브로"}
        if uuid or session:
            ver = verify_owner_quote(con, c, q, session or None, uuid or None)
        else:
            ver = verify_owner_quote(con, c, q, cd.get("session_id") or None, cd.get("src_uuid") or None)
        if not ver.get("ok"):
            return {"ok": False, "why": "오너 원문 대조 실패: %s" % ver.get("why")}
        if not (evidence or "").strip():
            evidence = "오너 인용 대조 · 세션 %s · 메시지 %s · %s" % ((ver.get("session") or "-")[:8], ver.get("uuid") or "-",
                                                         (ver.get("ts") or "")[:10])
    elif decider == "허브":
        if not (evidence or "").strip():
            return {"ok": False, "why": "결정자 허브는 근거(evidence)가 있어야 한다"}
    else:
        return {"ok": False, "why": "결정자는 오너 또는 허브(%s)" % decider}
    p = row_props(r)
    target = None
    tdata = json.loads(cd.get("data") or "{}")
    if cd.get("kind") in ("번복", "철회") or (cd.get('kind') == '결정' and tdata.get('supersedes')):
        rel = p.get("대체한 결정") or []
        target = local.get(con, rel[0]) if rel else None
        if not target:
            target = resolve_target(con, cd["kind"], tdata, {})
        if target and (target["page_id"] == r["page_id"] or target["status"] in ("대체됨", "철회됨")):
            target = None
        if not target and tdata.get('supersedes'):
            return {'ok': False, 'why': '대체 대상 없음·이미 종결됨 — 전이 보류'}
        if target:  # 과거 번복이 더 나중 결정을 바꾸지 않게 — 선후가 '앞'이 아니면 유효로 올리지 않고 허브 확인
            order = time_order(con, target, r)
            if order != "앞":
                return {"ok": False, "owner": "허브",
                        "why": ORDER_HOLD % (target["display_id"], "뒤(역전)" if order == "역전" else "뒤일 수 있음(불명확)")}
    up = {"상태": "유효", "결정자": [decider], "확정 근거": evidence}
    if ver:
        up["확정 인용"] = "“%s” (메시지 %s)" % (re.sub(r"\s+", " ", q)[:300], ver.get("uuid") or "-")
    left = merge_reasons(p.get("검토 사유"), drop_prefixes=VALID_CLEAR)
    if left:
        up["검토 사유"] = " / ".join(left)
    else:
        up.update({k: None for k in REVIEW_KEYS})
    local.update(con, r["page_id"], up, "유효(결정자 %s)" % decider)
    moved = None
    if target:
        moved = (target["display_id"], apply_transition(con, cd["kind"], tdata, r["page_id"], target, "확정"))
    return {"ok": True, "why": "", "moved": moved}


def demote_decision(con, did, reason, owner="허브"):
    """유효 결정 → 미확정(검토 담당 owner). 소급에서 잘못 유효가 된 행을 되돌리는 정식 경로. 옛 행을 대체한 결정은 거부.
    호출부 트랜잭션 안에서. → (ok, 메시지)."""
    from . import local
    r = local.get(con, did)
    if not r or r["db"] != "decision":
        return False, "결정 행 아님: %s" % did
    if r["status"] != "유효":
        return False, "%s 는 %s — 유효만 되돌린다" % (did, r["status"])
    p = row_props(r)
    if p.get("대체한 결정"):
        return False, "%s 는 %s 를 대체했다 — 되돌리면 옛 행 상태가 어긋난다(손으로 확인)" % (did, p["대체한 결정"])
    if not (reason or "").strip():
        return False, "사유가 비었다"
    up = {"상태": "미확정", "검토 사유": p.get("검토 사유")}
    review(up, reason, owner=owner, nxt="원문을 보고 brain-rec confirm(오너 인용) 또는 retract")
    local.update(con, r["page_id"], up, "미확정으로(demote)")
    return True, "%s 유효 → 미확정 (%s)" % (did, reason)


ACTIVE_STATUS = {"decision": ("유효", "일부 대체", "미확정"), "todo": OPEN_TODO + ("기다림",), "note": ("초안", "검증됨")}
CLOSED_STATUS = {"decision": ("대체됨", "철회됨"), "todo": ("끝남", "미실행 종결", "중복", "대체됨", "보류(조건 부족)"), "note": ("반려",)}


def _waiting_dates(con, day):
    from .check import missing_fields
    ready, incomplete = [], 0
    for r in con.execute("SELECT * FROM records WHERE db='todo' AND status='기다림'"):
        p = row_props(r)
        date = (p.get("시작 날짜") or "").strip()
        if date and date <= day and is_active(dict(r), p):
            if missing_fields("todo", p):
                incomplete += 1
            else:
                ready.append(r["page_id"])
    return ready, incomplete


def waiting_lines(con):
    """KST 날짜 도래 전환과 당일 알림·조건형 기다림 목록. 모델 판단 없이 날짜만 비교한다."""
    from . import local
    day = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).date().isoformat()
    ready, incomplete = _waiting_dates(con, day)
    if ready:
        with tx(con):
            ready, incomplete = _waiting_dates(con, day)
            for did in ready:
                local.update(con, did, {"상태": "열림"}, "기다림 날짜 도래")
                changelog(con, "기다림 날짜 도래", did, {"날짜": day})
    lines = []
    for r in con.execute("""SELECT DISTINCT r.display_id, r.title FROM changelog c
                          JOIN records r ON r.page_id=c.page_id
                          WHERE c.kind='기다림 날짜 도래' AND json_extract(c.detail,'$.날짜')=?
                          ORDER BY r.display_id""", (day,)):
        lines.append("때가 된 일: %s·%s" % (r["display_id"], re.sub(r"\s+", " ", r["title"] or "")))
    if incomplete:
        lines.append("날짜 지났으나 조건 부족 %d건" % incomplete)
    conditions = []
    for r in con.execute("SELECT * FROM records WHERE db='todo' AND status='기다림' ORDER BY display_id"):
        p = row_props(r)
        if (p.get("시작 조건") or "").strip() and is_active(dict(r), p):
            conditions.append((r, p))
    lines.append("기다리는 일 %d건(조건형)" % len(conditions))
    for r, p in conditions[:10]:
        lines.append("- %s %s — %s" % (r["display_id"], re.sub(r"\s+", " ", r["title"] or "")[:100],
                                      re.sub(r"\s+", " ", p["시작 조건"]).strip()[:200]))
    if len(conditions) > 10:
        lines.append("… 외 %d건" % (len(conditions) - 10))
    return lines


def is_active(r, p=None):
    """주입·recall 기본 결과에 낼 행인가: 반려 지식·철회됨·대체됨·미실행 종결·끝남·재추출로 거둔 행은 빼고 옵션으로만.
    (노션에서 가져온 조사·운영법 지식처럼 검증 칸이 없는 행은 살아 있는 것으로 본다.)"""
    p = p if p is not None else row_props(r)
    return r.get("status") not in CLOSED_STATUS.get(r.get("db"), ()) and not p.get(RETRACT_MARK)


def current_search_body(r, p):
    """현재 검색·주입용 본문. 일부 대체는 남은 범위만, 없으면 현재 후보 제외(None)."""
    if r.get("status") == "일부 대체":
        remaining = (p.get("남은 범위") or "").strip()
        return "남은 범위: %s" % remaining if remaining else None
    if r.get("db") == "note":
        return p.get("근거 상세") or p.get("해결법") or p.get("내용") or ""
    return p.get("내용") or p.get("다음 행동") or p.get("근거 상세") or p.get("해결법") or ""


def search_sentence(r, p):
    """검색 전용. 현재 원문과 지문이 맞는 검색 문장만 읽고, 나머지는 현재 본문으로."""
    from .search_text import fresh
    return p['검색 문장'] if fresh(r, p) else current_search_body(r, p)


def shown_body(r, p, n=200):
    """주입·recall 에 보일 본문. 일부 대체 행은 '남은 범위'를 먼저(옛 내용이 대부분 폐기된 행)."""
    body = p.get("내용") or p.get("다음 행동") or p.get("근거 상세") or p.get("해결법") or ""
    if r.get("status") == "일부 대체" and (p.get("남은 범위") or "").strip():
        body = "남은 범위: %s ‖ 옛 내용(일부 대체됨): %s" % (p["남은 범위"], body)
    return re.sub(r"\s+", " ", body)[:n]


def build_props(c, cand, data, paths, source="정산"):
    """후보 하나 → (db, props). 상태도 여기서 판정한다."""
    kind = cand["kind"]
    db = DB_OF[kind]
    title = (c.get("title_prefix") or "") + _strip_prefix(c, data.get("title") or cand.get("quote", "")[:60])
    p = {"제목": title[:200], "근거": evidence(cand), "축": cand.get("axis") or "미정",
         "출처": source, "기록 키": cand["req_key"]}
    if data.get("documents"):
        p["문서 반영"] = data["documents"]
    if p["축"] == "미정":
        review(p, "축 판정 안 됨(%s)" % (data.get("_axis_raw") or "-"))
    if data.get("_quote_mismatch"):
        review(p, "인용이 원문과 글자 그대로 맞지 않음 — 유효 금지")
    if db == "decision":
        p.update({"종류": "결정", "date:날짜:start": _date(cand.get("ts")), "date:날짜:is_datetime": 0,
                  "내용": data.get("content", ""), "이유": data.get("reason", ""),
                  "적용 범위": data.get("scope", ""), "검토한 대안": data.get("alternatives", ""),
                  "포착 경로": list(paths)})
        dec = cand.get("decider")
        p["결정자"] = ["오너"] if dec == "오너" else (["허브"] if dec == "허브" else [])
        if cand.get("speaker") in ("허브", "서브에이전트") or cand.get("proposal_uuid"):
            p["의논 참여자"] = ["허브"]
        # 행은 늘 '미확정'으로 만들고, 유효는 호출부가 make_valid(원문 대조·결정자·전이)로만 올린다
        p["상태"] = "미확정"
        ok, why, owner = want_valid(cand, data, kind)
        if ok:
            p["_want_valid"] = True
        elif why:
            review(p, why, owner=owner)
        if kind == "철회":
            p["철회 근거"] = data.get("withdraw_reason") or cand.get("quote", "")[:300]
        if (kind == "번복" or data.get('supersedes')) and data.get("partial"):
            p["대체된 부분"] = data.get("content", "")
    elif db == "todo":
        p.update({"종류": "작업", "내용": data.get("content", ""), "다음 행동": data.get("next_action", ""),
                  "끝남 기준": data.get("done_criteria", "")})
        waiting = data.get("wait_date") is not None or data.get("wait_until") is not None
        p.update({"상태": "기다림" if waiting else "열림",
                  "시작 날짜": (data.get("wait_date") or "").strip(),
                  "시작 조건": (data.get("wait_until") or "").strip()})
        if cand.get("speaker") == "타인 인용":
            review(p, "타인 지시 인용")
    else:
        kt = data.get("knowledge_type") or ("트러블슈팅" if data.get("symptom") else "TIL")
        p.update({"종류": kt, "검증": "초안", "내용": data.get("content", ""), "증상": data.get("symptom", ""),
                  "원인": data.get("cause", ""), "해결법": data.get("fix", ""), "결과": data.get("result", "")})
    from .search_text import options, properties, source as search_source, validate
    if options(c)['enabled'] and data.get('search_text'):
        row = dict(title=p['제목'], db='note' if db == 'knowledge' else db,
                   status=p.get('상태') or p.get('검증'), props=p)
        if validate(search_source(row), data['search_text']):
            p.update(properties(row, data['search_text']))
    return db, {k: v for k, v in p.items() if v not in ("", None)}


def _copy_rows(con, db):
    from .local import rows as lrows
    return lrows(con, db)


def _target_ids(related):
    """대상 글에 적힌 ID → (노션 페이지 끝 8자리, 표시 ID). 없으면 None."""
    pm = re.search(r"P-([0-9a-f]{8})", related)
    # 한글 조사와 붙은 표시 ID는 허용하고 영문 식별자에 들어간 D는 제외한다.
    m = re.search(r"(?<![A-Za-z0-9_])(?:DEC|D)-\s*(\d+)(?![A-Za-z0-9_])", related)
    m = m or re.fullmatch(r"\s*(\d+)\s*", related)
    return pm and pm.group(1), m and "DEC-%s" % m.group(1)


def find_target(con, related):
    """번복·철회 대상: 표시 ID(DEC-12 / D-12 / 12), 노션 시절 P-xxxxxxxx, 또는 제목 일치 하나일 때만.
    ID 를 적었으면 그 행만 본다 — 없는 ID 를 제목에서 찾지 않는다."""
    if not related:
        return None
    rows = _copy_rows(con, "decision")
    page, did = _target_ids(related)
    if page:
        hit = [r for r in rows if (r.get("notion_page_id") or "").replace("-", "").endswith(page)]
        if len(hit) == 1:
            return hit[0]
    if did:
        hit = [r for r in rows if r["display_id"] == did]
        if len(hit) == 1:
            return hit[0]
    if page or did:
        return None
    hit = [r for r in rows if related.strip() and related.strip() in (r["title"] or "")]
    return hit[0] if len(hit) == 1 else None


def local_target(con, uuid, related):
    """같은 대화 앞 결정 → 그 후보로 만든 로컬 행. 여럿이면 제목이 가장 닮은 것."""
    cands = [dict(r) for r in con.execute(
        "SELECT * FROM candidates WHERE src_uuid=? AND kind IN ('결정','번복') AND status='행됨'", (uuid,))]
    if not cands:
        return None
    tg = trigrams(related)
    best = max(cands, key=lambda x: jaccard(tg, trigrams(json.loads(x["data"] or "{}").get("title", ""))))
    r = con.execute("SELECT * FROM records WHERE record_key=?", (best["req_key"],)).fetchone()
    return dict(r) if r else None


def retired(r, p=None):
    """철회됨 결정 · 재추출로 거둔 행."""
    p = p if p is not None else row_props(r)
    return r.get("status") == "철회됨" or bool(p.get(RETRACT_MARK))


def _strip_prefix(c, t):
    pre = (c.get("title_prefix") or "").strip()
    t = (t or "").strip()
    return t[len(pre):].strip() if pre and t.startswith(pre) else t


def similar(con, db, text, thr=0.6, title=None, c=None):
    """제목끼리·제목+내용끼리 trigram Jaccard 중 큰 값."""
    tg = trigrams(text)
    tt = trigrams(title or "")
    best = (0, None)
    for r in _copy_rows(con, db):
        p = row_props(r)
        if retired(r, p):
            continue  # 거둔 행과 같은 문구를 다시 정하면 새 행이다(재채택·재추출)
        s = jaccard(tg, trigrams("%s %s" % (r["title"], p.get("내용", "") or p.get("다음 행동", ""))))
        if title:
            s = max(s, jaccard(tt, trigrams(_strip_prefix(c or {}, r["title"]))))
        if s > best[0]:
            best = (s, r)
    return best[1] if best[0] >= thr else None


def enqueue(con, c, key, op, db, target, props, content, cand_id, allowed_ids, source_text=None):
    """기존 설정 이력·GitHub 갱신·주간 검토 호출을 로컬 기록 함수로 연결한다."""
    return write_local_row(con, key, op, db, props, content, cand_id, target=target)


def write_local_row(con, key, op, db, props, content, cand_id, *, target=None):
    """필수 칸 검사 뒤 로컬 원본 표에 기록한다."""
    from .check import missing_fields
    from . import local
    props = dict(props)
    if op == "create":
        props.setdefault("기록 키", key)
        if db == "todo":
            props["상태"] = "기다림" if props.get("상태") == "기다림" else "열림"
    check_props = props
    if op == "update" and db == "todo":
        current = local.get(con, target)
        if current:
            merged = row_props(current)
            merged.update(props)
            if merged.get("상태") == "기다림":
                check_props = merged
    miss = missing_fields(db, check_props, op)
    if db == "todo" and any(
            x in ("다음 행동", "끝남 기준") or x.startswith("시작 ") for x in miss):
        if cand_id is not None:
            con.execute("UPDATE candidates SET status='조건 부족', note=? WHERE id=?",
                        ("필수 칸 없음: " + ", ".join(miss), cand_id))
        return "조건 부족"
    if miss:
        con.execute("""INSERT OR IGNORE INTO queue(req_key,op,db,target,payload,status,last_error,cand_id,created_at,updated_at)
          VALUES(?,?,?,?,?,?,?,?,?,?)""", (key, op, db, "local", json.dumps({"props": props, "content": content}, ensure_ascii=False),
                                         "검사 거부", "필수 칸 없음: " + ", ".join(miss), cand_id, now_iso(), now_iso()))
        return "검사 거부"
    if op == "update":
        return "기록" if local.update(con, target, props, "갱신(%s)" % key) else "대상 없음"
    did, new = local.create(con, db, props, content or "")
    return "기록" if new else "중복 요청"


def merge_captures(con, c):
    """수집된 답 UUID로 훅 포착을 후보와 묶는다. 후보가 없으면 원문을 포착만으로 보존한다."""
    n = 0
    for cap in [dict(r) for r in con.execute("SELECT * FROM captures WHERE status='대기' AND answer_uuid IS NOT NULL")]:
        ans = con.execute("SELECT * FROM messages WHERE uuid=?", (cap["answer_uuid"],)).fetchone()
        if not ans:
            continue  # 원문 UUID가 수집되기 전에는 대기
        hits = [dict(r) for r in con.execute(
            "SELECT * FROM candidates WHERE src_uuid=? AND (kind IN ('결정','번복','철회','미결 논의') "
            "OR EXISTS (SELECT 1 FROM json_each(candidates.paths) WHERE value='rec'))",
            (cap["answer_uuid"],))]
        with tx(con):
            if hits:
                for h in hits:
                    paths = json.loads(h["paths"] or "[]")
                    if cap["path"] not in paths:
                        paths.append(cap["path"])
                    con.execute("UPDATE candidates SET paths=? WHERE id=?", (json.dumps(paths, ensure_ascii=False), h["id"]))
                    _patch_paths(con, h["req_key"], paths)
                con.execute("UPDATE captures SET status='묶음', cand_id=? WHERE id=?", (hits[0]["id"], cap["id"]))
            else:
                con.execute("UPDATE captures SET status='포착만' WHERE id=?", (cap["id"],))
            n += 1
    return n


def _append_review(con, did, rp):
    """이미 있는 행에 검토 사유를 덧붙인다(앞 사유 유지)."""
    from . import local
    r = local.get(con, did)
    old = row_props(r).get("검토 사유") if r else None
    if old:
        rp["검토 사유"] = " / ".join(merge_reasons(old, rp["검토 사유"]))
    local.update(con, did, rp, "검토")


def _patch_paths(con, cand_key, paths):
    """이미 기록한 행이면 포착 경로를 고친다."""
    from . import local
    r = con.execute("SELECT page_id FROM records WHERE record_key=?", (cand_key,)).fetchone()
    if r:
        local.update(con, r["page_id"], {"포착 경로": paths}, "포착 경로 추가")


def _decision_day(r):
    p = row_props(r)
    return (p.get("date:날짜:start") or "")[:10] or (r.get("created_at") or "")[:10]


def requestion_check(con, cand, thr=6.0, cover=0.5):
    """허브 질문이 '이미 있던' 결정과 겹치면 재질문(사후 감지, 막는 장치 아님).
    ① 질문 시각보다 앞선 결정만 비교(날짜가 아니라 시각 — 결정의 원문 메시지 ts 를 알면 그 ts < 질문 ts,
    ts 를 모르면 날짜가 질문 날짜보다 앞설 때만) ② BM25 점수가 thr 이상이고 ③ 그 결정의 제목 낱말 절반 이상(cover)이 질문에 나올 때만.
    옛 규칙보다 잘못 걸리는 일이 적다. 걸리면 새 규칙 카운터(requestion_v2)를 올린다."""
    from ..text import bm25_rank, tokenize
    qts = parse_ts(cand.get("ts"))
    qday = (cand.get("ts") or "")[:10]
    ts_of = {r["page_id"]: parse_ts(r["ts"]) for r in con.execute(
        "SELECT r.page_id, c.ts FROM records r JOIN candidates c ON c.req_key=r.record_key WHERE r.db='decision' AND c.ts IS NOT NULL")}

    def before(r):
        t = ts_of.get(r["page_id"])
        if t is not None and qts is not None:
            return t < qts
        d = _decision_day(r)
        return bool(d) and (not qday or d < qday)
    rows = [r for r in _copy_rows(con, "decision") if r["status"] in ("유효", "일부 대체") and before(r)]
    if not rows:
        return None
    qtok = set(tokenize(cand.get("quote", "")))
    rank = bm25_rank(cand.get("quote", ""), [tokenize("%s %s" % (r["title"], row_props(r).get("내용", ""))) for r in rows])
    for score, i in rank:
        if score < thr:
            break
        tt = set(tokenize(rows[i]["title"]))
        if tt and len(tt & qtok) / len(tt) >= cover:
            bump(con, today(), "requestion_v2")
            return rows[i]
    return None


def resolve_target(con, kind, data, props):
    """번복·철회 대상 찾기(정산·rec 공통). 못 찾았거나 이미 대체·철회된 대상이면 props 에 검토 사유를 달고 None."""
    if kind not in ("번복", "철회") and not (kind == '결정' and data.get('supersedes')):
        return None
    target = find_target(con, data.get("related"))
    if not target and data.get("_related_uuid") and not any(_target_ids(data.get("related") or "")):
        target = local_target(con, data["_related_uuid"], data.get("related") or "")
    if not target:
        review(props, "번복·철회 대상 모호(%s)" % (data.get("related") or "-"))
        return None
    if target["status"] in ("대체됨", "철회됨"):
        review(props, "대상이 이미 %s — 쓰지 않음" % target["status"])
        return None
    props["대체한 결정"] = [target["display_id"]]
    return target


def origin_bounds(con, r):
    """결정 행의 원문 시각 범위 → (하한, 상한) datetime(모르면 None). 선후 검사용.
    ① 후보(기록 키로 이어짐)의 원문 ts → 정확 ② 결정 날짜(date:날짜) → 그날(KST 날짜일 수 있어 앞으로 9시간 넓힘)
    ③ 둘 다 없으면 하한 모름, 상한 = 행을 만든 시각(결정은 행보다 먼저 있었다)."""
    import datetime
    r = r if isinstance(r, dict) else dict(r)
    cd = con.execute("SELECT ts FROM candidates WHERE req_key=?", (r.get("record_key"),)).fetchone() if r.get("record_key") else None
    t = parse_ts(cd["ts"]) if cd and cd["ts"] else None
    if t is not None:
        return t, t
    day = (row_props(r).get("date:날짜:start") or "")[:10]
    if day:
        d0 = parse_ts(day + "T00:00:00Z")
        if d0 is not None:
            return d0 - datetime.timedelta(hours=9), d0 + datetime.timedelta(days=1)
    return None, parse_ts(r.get("created_at"))


def time_order(con, target, mine):
    """옛 행(target)과 새 결정(mine)의 원문 시각 선후 → '앞'(target ≤ mine, 전이 가능) / '역전'(target 이 뒤) / '불명확'."""
    from . import local
    target = target if isinstance(target, dict) else local.get(con, target)
    mine = mine if isinstance(mine, dict) else local.get(con, mine)
    t_lo, t_hi = origin_bounds(con, target)
    n_lo, n_hi = origin_bounds(con, mine)
    if t_hi is not None and n_lo is not None and t_hi <= n_lo:
        return "앞"
    if t_lo is not None and n_hi is not None and t_lo > n_hi:
        return "역전"
    return "불명확"


ORDER_HOLD = "번복·철회 대상 %s 의 원문 시각이 이 결정보다 %s — 선후 확인 전 전이 보류"


def apply_transition(con, kind, data, mine_did, target, why="번복", manual=False):
    """새 행(mine_did, 유효)이 옛 행(target)을 바꾼다: 옛 행 상태 + 양쪽 관계. 호출부의 트랜잭션 안에서(정산·rec·supersede 공통).
    바꾸기 직전 원문 시각 선후 검사 — 대상 원문 시각 ≤ 새 결정 원문 시각일 때만. 역전·불명확이면 전이 보류(새 행에 확인 필요·허브).
    manual(허브가 손으로 고른 supersede)은 명백한 역전만 막는다.
    → 옛 행 새 상태 또는 None(보류 — 새 행에 검토만)."""
    from . import local
    if mine_did == target["page_id"]:
        return None
    order = time_order(con, target, mine_did)
    if order == "역전" or (order == "불명확" and not manual):
        rp = {}
        review(rp, ORDER_HOLD % (target["display_id"], "뒤(역전)" if order == "역전" else "뒤일 수 있음(불명확)"), owner="허브",
               nxt="원문 시각을 보고 brain-rec supersede 로 직접 바꾸거나 그대로 둔다")
        _append_review(con, mine_did, rp)
        return None
    new_state = "철회됨" if kind == "철회" else ("일부 대체" if data.get("partial") else "대체됨")
    if new_state == "일부 대체" and not (data.get("remaining_scope") or "").strip():
        rp = {}
        review(rp, "일부 대체인데 남은 범위 없음 — 옛 행 상태 안 바꿈")
        local.update(con, mine_did, rp, "검토")
        return None
    up = {"상태": new_state}
    if new_state == "일부 대체":
        up["남은 범위"] = data.get("remaining_scope", "")
    if data.get("_supersede_reason"):
        up["대체 근거"] = data["_supersede_reason"]
    old_rel = json.loads(local.get(con, target["page_id"])["props"]).get("대체된 결정") or []
    up["대체된 결정"] = sorted(set(old_rel) | {mine_did})
    local.update(con, target["page_id"], up, "%s(%s)" % (new_state, why))
    mp = json.loads(local.get(con, mine_did)["props"])
    rel = mp.get("대체한 결정") or []
    if target["display_id"] not in rel:
        local.update(con, mine_did, {"대체한 결정": sorted(set(rel) | {target["display_id"]})}, "관계(%s)" % why)
    return new_state


def supersede(con, old_did, new_did, reason, partial_remaining=None):
    """옛 결정을 이미 있는 새 결정이 대체한다(번복 경로와 같은 상태 전이). 호출부 트랜잭션 안에서. → (ok, 메시지)."""
    from . import local
    if old_did == new_did:
        return False, "%s 는 자기 자신을 대체할 수 없다" % old_did
    old, new = local.get(con, old_did), local.get(con, new_did)
    if not old or old["db"] != "decision" or not new or new["db"] != "decision":
        return False, "결정 행 아님: %s / %s" % (old_did, new_did)
    if new["status"] not in ("유효", "일부 대체"):
        return False, "%s 는 %s — 유효한 결정만 대체할 수 있다" % (new_did, new["status"])
    if old["status"] in ("대체됨", "철회됨"):
        return False, "%s 는 이미 %s" % (old_did, old["status"])
    if time_order(con, old, new) == "역전":  # 명백한 역전은 손으로 골라도 막는다(불명확은 허브 판단으로 진행)
        return False, "%s 의 원문 시각이 %s 보다 뒤 — 옛 결정이 더 나중이라 대체하지 않음" % (old_did, new_did)
    data = {"_supersede_reason": reason}
    if partial_remaining is not None:
        if not partial_remaining.strip():
            return False, "일부 대체의 남은 범위는 비울 수 없음"
        data.update(partial=True, remaining_scope=partial_remaining)
    st = apply_transition(con, "번복", data, new_did, old, "supersede", manual=True)
    return bool(st), "%s → %s (대체한 결정 %s)" % (old_did, st, new_did)


def retract_decision(con, did, reason):
    """결정 철회(중복·잘못 들어감): 새 행 없이 옛 행만 '철회됨' + 철회 근거. 호출부 트랜잭션 안에서. → (ok, 메시지)."""
    from . import local
    r = local.get(con, did)
    if not r or r["db"] != "decision":
        return False, "결정 행 아님: %s" % did
    if r["status"] in ("대체됨", "철회됨"):
        return False, "%s 는 이미 %s" % (did, r["status"])
    replaced = row_props(r).get("대체한 결정")
    if replaced and r["status"] != "미확정":
        return False, ("%s 는 %s 를 대체했다 — 철회 전에 먼저 옛 결정의 원문과 상태를 확인하고 "
                       "허브에서 어떤 규칙을 유지할지 정해야 한다") % (did, ", ".join(replaced))
    if not (reason or "").strip():
        return False, "사유가 비었다"
    local.update(con, r["page_id"], {"상태": "철회됨", "철회 근거": reason}, "철회(retract)")
    return True, "%s → 철회됨 (%s)" % (did, reason)


def reject_note(con, did, reason, by=None):
    """지식 초안을 손으로 반려(틀린 초안 거두기): 행은 지우지 않고 검증만 '반려' + 사유, 정정본이 있으면 연결만.
    호출부 트랜잭션 안에서. → (ok, 메시지). 이미 노션에 발행된 행은 로컬만 바꾸면 사본이 남으므로 거부한다."""
    from . import local
    r = local.get(con, did)
    if not r or r["db"] != "note":
        return False, "지식 행 아님: %s" % did
    if r["status"] == "반려":
        return False, "%s 는 이미 반려" % did
    if not (reason or "").strip():
        return False, "사유가 비었다"
    if r.get("notion_page_id"):
        return False, ("%s 는 이미 노션에 발행됐다 — 노션 사본을 먼저 보관 처리한 뒤 다시 한다" % did)
    up = {"검증": "반려", "반려 사유": reason, "주간 검토 판정": "반려: " + reason[:300]}
    if by:
        new = local.get(con, by)
        if not new or new["db"] != "note":
            return False, "정정본이 지식 행 아님: %s" % by
        if new["page_id"] == r["page_id"]:
            return False, "정정본이 자기 자신이다"
        if new["status"] == "반려":
            return False, "정정본 %s 가 반려 상태다" % by
        up["정정본"] = [new["page_id"]]
    local.update(con, r["page_id"], up, "반려(note-reject)")
    # 대기 중인 발행은 전송 직전 확인(send)이 거른다. 이미 나간 요청은 결과를 확인해야 해서 그대로 둔다
    inflight = con.execute("SELECT 1 FROM queue WHERE req_key=? AND status IN ('보냄','결과 미확인')",
                           ("pub:" + did,)).fetchone()
    return True, "%s → 반려 (%s)%s%s" % (
        did, reason, " · 정정본 %s" % by if by else "",
        " · 노션 전송 결과를 기다리는 중 — 노션에 사본이 생겼는지 확인할 것" if inflight else "")


def close_todo(con, did, state, text, why):
    """할 일 닫기(끝남: 끝남 근거 / 미실행 종결: 종결 사유). 호출부 트랜잭션 안에서. → (ok, 메시지)."""
    from . import local
    r = local.get(con, did)
    if not r or r["db"] != "todo":
        return False, "할 일 행 아님: %s" % did
    if r["status"] == "기다림" and state == "끝남":
        return False, "%s 는 기다림 — 끝내려면 먼저 연다" % did
    allowed = ACTIVE_STATUS["todo"] if state == "미실행 종결" else OPEN_TODO
    if r["status"] not in allowed:
        return False, "%s 는 이미 %s" % (did, r["status"])
    if not (text or "").strip():
        return False, "근거·사유가 비었다"
    up = {"상태": state, ("끝남 근거" if state == "끝남" else "종결 사유"): text}
    local.update(con, did, up, why)
    return True, "%s %s → %s" % (did, r["status"], state)


def find_todo(con, related, text=""):
    """'할 일 끝남' 대상: TSK-n, 또는 열린 할 일 중 제목이 하나만 맞을 때."""
    from . import local
    m = re.search(r"TSK-*\s*(\d+)", related or "")
    if m:
        r = local.get(con, "TSK-%s" % m.group(1))
        return r if r and r["db"] == "todo" and r["status"] in OPEN_TODO else None
    rel = (related or "").strip()
    opens = [r for r in local.rows(con, "todo") if r["status"] in OPEN_TODO]
    hit = [r for r in opens if rel and (rel in (r["title"] or "") or ((r["title"] or "") and r["title"] in rel))]
    return hit[0] if len(hit) == 1 else None


def plan_done(con, c, cand, data):
    """추출 '할 일 끝남' → 오너 확인이면 대상 할 일을 끝남으로(닫힘≠끝남: GitHub 닫힘만으로는 오지 않는다), 아니면 대상에 검토.
    오너 확인 = 모델이 오너 승인으로 봤고, 인용이 그 메시지(실제 오너 말)에 그대로 있을 때."""
    from . import local
    t = find_todo(con, data.get("related"), data.get("title", ""))
    if not t:
        return "대상 없음", None
    if t["status"] not in OPEN_TODO:
        return "이미 닫힘", t["display_id"]
    ev = "%s · %s" % (evidence(cand), (data.get("content") or "")[:300])
    if not (cand.get("speaker") == "오너" and cand.get("certainty") == "승인"):
        why = "오너 확인 없음"
    elif data.get("_quote_mismatch") or not cand.get("src_uuid"):
        why = "인용이 원문과 맞지 않음"
    else:
        why = verify_owner_quote(con, c, cand["quote"], cand.get("session_id"), cand["src_uuid"])["why"]
    if not why:
        ok, _ = close_todo(con, t["page_id"], "끝남", ev, "끝남(정산)")
        return ("끝남" if ok else "닫기 실패"), t["display_id"]
    up = {}
    review(up, "끝남 신호(%s): %s" % (why, ev[:200]), owner="허브", nxt="오너 확인 뒤 brain-rec done")
    local.update(con, t["page_id"], up, "끝남 신호 검토")
    return "끝남 검토", t["display_id"]


# 사람이 고른 값이 아닌 자동 갱신 — 되돌리기를 막지 않는다
_AUTO_EDITS = ("포착 경로 추가", "중복 의심 연결", "검색 문장 채움", "갱신(gh:", "재추출 되돌림(")


def _row_log(con, did):
    """행의 변경 이력 → [(이력 번호, 사유, 내용)] 오래된 것 먼저."""
    return [(e["id"], e["kind"][len("로컬 행 "):], json.loads(e["detail"])) for e in con.execute(
        "SELECT id, kind, detail FROM changelog WHERE page_id=? AND kind LIKE '로컬 행 %' ORDER BY id", (did,))]


def _settled_valid(con, did):
    """정산이 행을 만든 그 자리에서 유효로 올린 결정인가. confirm·주간 검토가 올린 행은 미확정 사유가 있었거나 그 사이 다른 이력이 있다."""
    log = _row_log(con, did)
    at = max((i for i, (_, why, _) in enumerate(log) if why.startswith("유효(")), default=None)
    if at is None:
        return False
    reasons = merge_reasons((log[at][2].get("전") or {}).get("검토 사유"))
    return (all(why in ("생성", "중복 의심 연결") for _, why, _ in log[:at])
            and not any(x.startswith(VALID_CLEAR) for x in reasons))


def _undo(con, did, by, caused, settled, hold=""):
    """거두는 후보(by)가 이미 있던 행 did 에 가한 전이를 변경 이력의 앞 값으로 되돌린다. caused(앞 값, 뒤 값)가 그 전이를 고르고
    settled(사유)가 정산이 자동으로 한 전이인지 가린다. 못 되돌리면(hold = 호출부가 아는 이유) 그대로 두고 허브 확인으로 올린다. → 되돌렸나."""
    from . import local
    p = row_props(local.get(con, did))
    log = _row_log(con, did)
    at = max((i for i, (_, _, d) in enumerate(log) if caused(d.get("전") or {}, d.get("후") or {})), default=None)
    if at is None:
        hold = hold or "변경 이력에 그 전이가 없음"
    elif not hold:
        eid, label, d = log[at]
        undone = {m.group(1) for _, why, _ in log for m in [re.match(r"재추출 되돌림\(이력 (\d+)\)", why)] if m}
        if not settled(label):
            hold = "자동 정산이 한 전이가 아님"
        elif (any(str(i) not in undone and not why.startswith(_AUTO_EDITS) for i, why, _ in log[at + 1:])
              or any(p.get(k) != v for k, v in d["후"].items())):
            hold = "그 뒤 고친 행"
    if not hold:
        up = {k: d["전"].get(k) for k in d["후"]}
        if p.get("검색 문장"):
            up["검색 문장 상태"] = "최신"  # 되돌린 원문과 지문이 다르면 local.update 가 다시 '갱신 필요'로 내린다
        return local.update(con, did, up, "재추출 되돌림(이력 %d)" % eid)
    rp = {}
    review(rp, "재추출로 거둔 %s 이(가) 바꾼 상태를 되돌리지 않음(%s)" % (by, hold), owner="허브",
           nxt="지금 상태·관계가 맞는지 보고 고치거나 그대로 둔다")
    _append_review(con, did, rp)
    return False


def undo_replacements(con, r):
    """거두는 결정 r 이 대체·철회한 옛 결정을 되돌린다. 호출부 트랜잭션 안에서. → (되돌린 ID, 확인 대상으로 남긴 ID)."""
    from . import local
    mine = r["page_id"]
    p = row_props(r)
    newer = p.get("대체된 결정")  # r 을 대체한 결정이 살아 있으면 옛 결정을 되살리지 않는다
    hold = "%s 이(가) 다시 대체함" % ", ".join(newer) if newer else ""
    back, held = [], []
    for did in p.get("대체한 결정") or []:
        old = local.get(con, did)
        op = row_props(old) if old else {}
        if mine not in (op.get("대체된 결정") or []) or op.get(RETRACT_MARK):
            continue  # 전이가 적용된 적 없거나 그 행도 이미 거뒀다
        ok = _undo(con, did, mine, lambda a, b: mine in (b.get("대체된 결정") or []) and mine not in (a.get("대체된 결정") or []),
                   lambda why: why.endswith("(정산)") or why.endswith("(확정)") and _settled_valid(con, mine), hold)
        (back if ok else held).append(did)
    return back, held


def undo_done(con, cand):
    """거두는 '할 일 끝남' 후보가 끝낸 할 일을 되돌린다. 호출부 트랜잭션 안에서. → 되돌렸나(이미 끝남이 아니면 None)."""
    from . import local
    t = local.get(con, cand["note"])
    if not t or t["status"] != "끝남":
        return None
    ev = evidence(cand)
    return _undo(con, t["page_id"], "끝남 신호", lambda a, b: b.get("상태") == "끝남" and (b.get("끝남 근거") or "").startswith(ev),
                 lambda why: why == "끝남(정산)")


def rec_near(con, c, cand, data):
    """정산 후보와 가까운 rec 행(같은 세션 + 같은 원문 메시지, 또는 rec_near_min 분 안이면서 유사도 rec_near_sim 이상). → rec 후보 dict 또는 None.
    자동 흡수는 폐지 — 찾은 rec 행은 새 행에 '중복 의심' 표시와 서로 연결하는 데만 쓴다(같은 메시지의 다른 결정이
    유사도·UUID 로 사라졌다). 데이터 손실보다 중복이 낫다. 같은 결정 두 행이 유효로 남으면 주간 검토(review.judge_dups)가 하나를 철회."""
    if "rec" in json.loads(cand.get("paths") or "[]") or not cand.get("session_id"):
        return None
    db = DB_OF.get(cand["kind"])
    kinds = [k for k, v in DB_OF.items() if v == db]
    t0 = parse_ts(cand.get("ts"))
    tg = trigrams("%s %s" % (data.get("title", ""), data.get("content", "")))
    best = None
    for r in con.execute("SELECT * FROM candidates WHERE status='행됨' AND session_id=? AND paths LIKE '%%\"rec\"%%' AND kind IN (%s)"
                         % ",".join("?" * len(kinds)), [cand["session_id"]] + kinds):
        r = dict(r)
        rd = json.loads(r["data"] or "{}")
        near_uuid = r["src_uuid"] or (rd.get("_near_msg") or {}).get("uuid")
        same_msg = bool(cand.get("src_uuid") and near_uuid == cand["src_uuid"])
        t1 = parse_ts(r["ts"])
        gap = abs((t0 - t1).total_seconds()) if (t0 and t1) else None
        sim = jaccard(tg, trigrams("%s %s" % (rd.get("title", ""), rd.get("content", ""))))
        close = gap is not None and gap <= c.get("rec_near_min", 20) * 60 and sim >= c.get("rec_near_sim", 0.1)
        if (same_msg or close) and (best is None or sim > best[0]):
            best = (sim, r)
    return best[1] if best else None


def link_dup(con, a_did, b_did):
    """두 행을 '중복 의심 행' 칸으로 서로 잇는다(표시만 — 상태는 안 바꾼다). 호출부 트랜잭션 안에서."""
    from . import local
    for x, y in ((a_did, b_did), (b_did, a_did)):
        r = local.get(con, x)
        if not r:
            continue
        cur = row_props(r).get("중복 의심 행") or []
        if y not in cur:
            local.update(con, x, {"중복 의심 행": sorted(set(cur) | {y})}, "중복 의심 연결")


def plan_rows(con, c, allowed_ids):
    """대기 후보 → 로컬 원본 행. 반환 dict(건수). allowed_ids 는 작업자 호출 호환용."""
    from .db import meta_get
    stats = {"기록": 0, "묶음": 0, "재질문": 0, "검사 거부": 0, "중복 요청": 0, "같은 행 있음": 0}
    since = meta_get(con, "since") or ""
    cands = [dict(r) for r in con.execute("SELECT * FROM candidates WHERE status='대기' ORDER BY id")]
    for cand in cands:
        cand["_retro"] = bool(since and cand.get("ts") and cand["ts"] < since)  # 소급(기준 시각 앞 원문) — 전역 정책
        data = json.loads(cand["data"] or "{}")
        paths = json.loads(cand["paths"] or "[]")
        with tx(con):
            if cand["kind"] == "허브 질문":
                hit = requestion_check(con, cand)
                if hit:
                    bump(con, today(), "requestion")
                    changelog(con, "재질문 발생", hit["page_id"], {"cand": cand["id"], "quote": cand["quote"][:200]})
                    stats["재질문"] += 1
                con.execute("UPDATE candidates SET status='질문 기록' WHERE id=?", (cand["id"],))
                continue
            if cand["kind"] == "할 일 끝남":
                res, did = plan_done(con, c, cand, data)
                stats[res] = stats.get(res, 0) + 1
                con.execute("UPDATE candidates SET status=?, note=? WHERE id=?", ("행됨" if res == "끝남" else res, did, cand["id"]))
                continue
            # 같은 원문 위치·같은 종류가 이미 행이 됐으면 하나로 묶는다
            # 단, 같은 경로(정산끼리)에서 나온 것은 한 메시지 안 여러 결정이므로 묶지 않는다
            dups = con.execute("""SELECT * FROM candidates WHERE id<>? AND src_uuid=? AND kind=? AND status='행됨'
              AND src_start<? AND src_end>?""", (cand["id"], cand["src_uuid"], cand["kind"], cand["src_end"] or 0, cand["src_start"] or 0)).fetchall()
            # rec 행은 위치만으로 묶지 않는다(한 메시지의 다른 결정이 사라졌다) — 아래 rec_near 가 유사도로 본다
            dup = next((d for d in dups if set(json.loads(d["paths"] or "[]")) != set(paths)
                        and "rec" not in json.loads(d["paths"] or "[]")), None)
            if dup:
                dp = json.loads(dup["paths"] or "[]")
                for x in paths:
                    if x not in dp:
                        dp.append(x)
                con.execute("UPDATE candidates SET paths=? WHERE id=?", (json.dumps(dp, ensure_ascii=False), dup["id"]))
                _patch_paths(con, dup["req_key"], dp)
                con.execute("UPDATE candidates SET status='묶음', note=? WHERE id=?", ("후보 %d" % dup["id"], cand["id"]))
                stats["묶음"] += 1
                continue
            near = rec_near(con, c, cand, data)  # 흡수하지 않는다 — 새 행에 '중복 의심' 표시 + 서로 연결만
            near_row = con.execute("SELECT page_id, display_id FROM records WHERE record_key=?",
                                   (near["req_key"],)).fetchone() if near else None
            source = "즉시" if "rec" in paths else "정산"
            db, props = build_props(c, cand, data, paths, source)
            if data.get("_capture_only"):
                review(props, "%s 포착, 정산 미추출 — 원문 대조 필요" % paths[0])
            if near_row:
                review(props, "중복 의심: %s" % near_row["display_id"])
            # 내용 기반 흡수(같은 제목·내용이면 '같은 행 있음')를 없앤다 — 축·세션·적용 범위가 달라도 같은 문구면
            # 사라졌다. 건너뛰는 것은 같은 요청 키의 재처리('중복 요청')뿐, 나머지는 두 행 + '중복 의심' 연결.
            sim = similar(con, db, "%s %s" % (data.get("title", ""), data.get("content", "")), title=data.get("title"), c=c)
            if sim and (sim["record_key"] == cand["req_key"] or (near_row and sim["page_id"] == near_row["page_id"])):
                sim = None
            if sim:
                review(props, "중복 의심: %s" % sim["display_id"])
            resolve_target(con, cand["kind"], data, props)
            content = body_md(con, cand, paths)
            st = write_local_row(con, cand["req_key"], "create", db, props, content, cand["id"])
            if st == "기록" and (near_row or sim):
                mine = con.execute("SELECT page_id FROM records WHERE record_key=?", (cand["req_key"],)).fetchone()
                for other in (near_row, sim):
                    if other:
                        link_dup(con, mine["page_id"], other["page_id"])
                stats["중복 의심"] = stats.get("중복 의심", 0) + 1
            if st == "기록" and props.get("_want_valid"):  # 유효는 make_valid 한 곳으로(원문 대조·결정자·번복 전이)
                mine = con.execute("SELECT page_id FROM records WHERE record_key=?", (cand["req_key"],)).fetchone()
                res = make_valid(con, c, mine["page_id"], cand["quote"], "오너", evidence(cand), uuid=cand["src_uuid"])
                if res["ok"]:
                    stats["유효"] = stats.get("유효", 0) + 1
                else:
                    rp = {}
                    review(rp, res["why"], owner=res.get("owner") or "주간 검토")
                    _append_review(con, mine["page_id"], rp)
            stats[st] = stats.get(st, 0) + 1
            if st != "조건 부족":
                con.execute("UPDATE candidates SET status='행됨' WHERE id=?", (cand["id"],))
    return stats


# ---------- rec: 오너 인용 대조·마지막 오너 메시지 ----------

def _ws(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


def _jsonl_owner(path, max_bytes=3_000_000):
    """세션 jsonl 끝부분의 오너 메시지 → [(uuid, text, ts, session_id)] (오래된 것 먼저)."""
    from .collect import ParseError, parse_line
    import os
    out = []
    try:
        sz = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, sz - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return out
    for ln in data.splitlines():
        try:
            obj = json.loads(ln)
            m = parse_line(obj) if isinstance(obj, dict) else None
        except (ValueError, ParseError, AttributeError):
            continue
        if m and m["role"] == "user":
            out.append((m["uuid"], m["text"], m["ts"], m["session_id"]))
    return out


def _session_paths(con, c, sid, excluded=False):
    """열어도 되는 세션 원문 파일 경로. 수집 제외 프로젝트의 파일은 훅이 예전에 남긴 경로여도 뺀다(excluded=True 면 그 뺀 경로만)."""
    import glob
    from .collect import excluded_project
    from .db import meta_get
    paths = []
    h = meta_get(con, "prompt:%s" % sid)
    if h:
        try:
            tp = json.loads(h).get("transcript")
            if tp:
                paths.append(tp)
        except ValueError:
            pass
    paths += [p for p in glob.glob(c["projects_glob"].replace("*.jsonl", "%s.jsonl" % sid)) if p not in paths]
    return [p for p in paths if excluded_project(c, p) == excluded]


def recent_sessions(con, hours=6):
    """프롬프트 훅이 최근에 본 세션들(최근 먼저)."""
    out = []
    for r in con.execute("SELECT k, v FROM meta WHERE k LIKE 'prompt:%'"):
        try:
            v = json.loads(r["v"])
        except ValueError:
            continue
        t = parse_ts(v.get("ts"))
        if t and (parse_ts(now_iso()) - t).total_seconds() <= hours * 3600:
            out.append((v.get("ts"), r["k"][len("prompt:"):]))
    return [s for _, s in sorted(out, reverse=True)]


def hook_prompt(con, sid):
    """프롬프트 훅이 남긴 세션의 마지막 오너 프롬프트 본문(정제) 또는 None. UUID 가 없어 '유효' 근거가 못 된다 — 근처 메시지 찾기 힌트로만."""
    from .collect import is_owner_text, owner_body
    from .db import meta_get
    h = meta_get(con, "prompt:%s" % sid) if sid else None
    if not h:
        return None
    try:
        v = json.loads(h)
    except ValueError:
        return None
    t = v.get("text") or ""
    return owner_body(t) if is_owner_text(t) else None  # 옛 훅이 넣은 서브에이전트 보고·작업 알림은 오너 말이 아니다


def owner_messages(con, c, session=None, uuid=None, n=None, skipped=None):
    """오너 메시지 후보 → [(uuid, text, ts, session_id)] 최근 먼저. uuid 를 주면 그 메시지 하나만, session 을 함께 주면 그 세션의 메시지일 때만.
    출처: messages 표 + 세션 jsonl(작업자가 아직 안 모은 방금 메시지 — 훅이 남긴 transcript 경로도 쓴다).
    프롬프트 훅이 남긴 본문(UUID 없음)은 넣지 않는다 — 유효 확정은 UUID 있는 실제 오너 메시지와 대조될 때만.
    skipped 목록을 주면 수집 제외 프로젝트라 열지 않은 원문 경로를 거기에 더한다."""
    from .collect import owner_body
    n = n or c.get("rec_quote_recent", 30)
    sessions = [session] if session else recent_sessions(con)
    if uuid:
        r = con.execute("SELECT uuid, text, ts, session_id, role FROM messages WHERE uuid=?", (uuid,)).fetchone()
        if r and (not session or r["session_id"] == session):  # 재개 세션에 복사된 메시지는 아래 그 세션 jsonl 에서 찾는다
            return [(r["uuid"], owner_body(r["text"]), r["ts"], r["session_id"])] if r["role"] == "user" else []
    seen, out = set(), []
    for sid in sessions:
        got = []
        for p in _session_paths(con, c, sid):
            got += _jsonl_owner(p)
        if skipped is not None:
            skipped += _session_paths(con, c, sid, excluded=True)
        got += [(r["uuid"], r["text"], r["ts"], r["session_id"]) for r in con.execute(
            "SELECT uuid, text, ts, session_id FROM messages WHERE session_id=? AND role='user' ORDER BY ts DESC LIMIT ?", (sid, n))]
        # 인용 대조는 정제 본문에서만 — 정제 전 표 본문도 같은 함수로 뗀다. UUID 없는 줄은 근거가 못 된다
        got = [(mu, owner_body(t), ts, s_) for mu, t, ts, s_ in got if mu and (not session or s_ == sid)]
        got.sort(key=lambda x: x[2] or "", reverse=True)
        k = 0
        for m in got:
            key = m[0]
            if key in seen:
                continue
            seen.add(key)
            if uuid and m[0] != uuid:
                continue
            out.append(m)
            k += 1
            if k >= n:
                break
    return out


def match_owner_quote(msgs, quote, masked=False):
    """msgs = [(uuid, 본문, ts, session)] 중 인용이 든 첫 메시지 → dict(ok, uuid, start, end, quote, session, ts, why) 또는 None.
    masked=True 면 모델이 본 가린 본문(check.mask_secrets)에서 찾고(check.find_masked — 가려진 글자가 걸리면 여러 메시지를 통틀어
    원문이 한 가지일 때만), 돌려주는 인용은 그 위치의 원문이다. 4글자 미만 인용('해')은 가린 글자와 무관하므로 원문에서 본다."""
    q = _ws(quote)
    if masked and len(q) >= 4:
        hit = find_masked([(mask_secrets(text or ""), text or "") for _, text, _, _ in msgs], quote, loose_ws=True)
        if hit is None:
            return None
        n, a, b, raw = hit
        mu, _, ts, sid = msgs[n]
        return {"ok": True, "uuid": mu, "start": a, "end": b, "quote": raw, "session": sid, "ts": ts, "why": ""}
    for mu, text, ts, sid in msgs:
        t = _ws(text)
        hit = (q == t or q.rstrip(".!?~ ") == t.rstrip(".!?~ ")) if len(q) < 4 else (q in t)
        if hit:
            match = re.search(r"\s+".join(re.escape(w) for w in quote.strip().split()), text or "")
            a, b = match.span() if match else (0, len(text or ""))
            return {"ok": True, "uuid": mu, "start": a, "end": b, "quote": (text or "")[a:b],
                    "session": sid, "ts": ts, "why": ""}
    return None


def verify_owner_quote(con, c, quote, session=None, uuid=None, masked=False):
    """인용이 오너 원문 메시지에 실제로 있나. → dict(ok, uuid, start, end, session, ts, why).
    4글자 미만 인용('해')은 메시지 전체가 그 말일 때만 맞다고 본다. masked 는 match_owner_quote 참고."""
    if not (session or uuid):
        return {"ok": False, "why": "--session 또는 --message-uuid 가 필요"}
    q = _ws(quote)
    if not q:
        return {"ok": False, "why": "인용 없음"}
    skipped = []
    msgs = owner_messages(con, c, session, uuid, skipped=skipped)
    if not msgs:
        why = "오너 메시지를 못 찾음(%s)" % (" · ".join(k + v for k, v in (("메시지 ", uuid), ("세션 ", session)) if v) or "최근 세션 없음")
        if skipped:
            why += ". 수집 제외 프로젝트의 원문은 조회하지 않는다"
        return {"ok": False, "why": why}
    found = match_owner_quote(msgs, quote, masked)
    if found:
        return found
    return {"ok": False, "why": "인용이 %s 오너 메시지 %d개에 없음" % ("지정한" if uuid else "최근", len(msgs))}


def last_owner(con, c, session):
    """세션의 마지막 오너 메시지 → (uuid, ts) 또는 (None, None). UUID 있는 jsonl·messages 메시지만.
    프롬프트 훅이 남긴 본문은 힌트 — 같은 본문의 메시지가 있으면 그것을 고른다(오너가 말한 직후 수집 전이면 jsonl 에서 직접)."""
    if not session:
        return None, None
    msgs = owner_messages(con, c, session)
    hint = _ws(hook_prompt(con, session) or "")
    if hint:
        for mu, text, ts, _ in msgs:
            if _ws(text) == hint:
                return mu, ts
    for mu, _, ts, _ in msgs[:1]:
        return mu, ts
    return None, None


def rec_proposal(con, c, session, owner_uuid, proposal_uuid=None):
    """같은 세션의 오너 답 이전 허브 응답. 수집 전에는 세션 원문에서 찾는다."""
    if not session or not owner_uuid:
        return None
    from .collect import ParseError, parse_line
    msgs = {}
    for path in _session_paths(con, c, session):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        m = parse_line(obj) if isinstance(obj, dict) else None
                    except (ValueError, TypeError, ParseError):
                        continue
                    if m and m.get("session_id") == session and m.get("uuid"):
                        msgs[m["uuid"]] = m
        except OSError:
            continue
    for r in con.execute("SELECT uuid,role,text,ts FROM messages WHERE session_id=? ORDER BY ts,rowid", (session,)):
        msgs[r["uuid"]] = dict(r)
    ordered = sorted(msgs.values(), key=lambda m: m.get("ts") or "")
    previous = []
    for m in ordered:
        if m["uuid"] == owner_uuid:
            break
        if m["role"] == "assistant":
            previous.append(m)
    else:
        return None
    if proposal_uuid:
        return next((m for m in previous if m["uuid"] == proposal_uuid), None)
    return previous[-1] if previous else None
