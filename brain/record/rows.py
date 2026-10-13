"""후보 → 행, 포착 경로 묶기, 필수 칸 검사 뒤 로컬 원본 표에 기록.

결정·할 일·미결 논의·설정 변경·지식 초안은 로컬 SQLite(records)가 원본 — 노션 대기열로 보내지 않는다.
노션 발행은 검증된 지식만(send.publish_verified)."""
import hashlib
import json
import re

from . import now_iso, parse_ts, today
from .check import check_payload
from .db import bump, changelog, tx
from ..text import jaccard, trigrams

DB_OF = {"결정": "decision", "번복": "decision", "철회": "decision", "미결 논의": "decision",
         "할 일": "todo", "할 일 끝남": "todo", "지식": "knowledge", "설정 변경": "decision"}
OPEN_TODO = ("열림", "진행", "막힘", "검증 대기")
RETRACT_MARK = "재추출 철회"                         # 재추출로 거둔 행 표시(비슷한 행 찾기·관련 결정 목록에서 뺀다)
REVIEW_NEXT = "원문 구간과 대조해 유효·폐기·대상 판정"


def ds_of(c, db):
    return c["notion"]["%s_ds" % db]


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


def review(props, reason, owner="주간 검토", nxt=REVIEW_NEXT):
    props["검토"] = "확인 필요"
    props["검토 사유"] = ((props.get("검토 사유") + " / ") if props.get("검토 사유") else "") + reason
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
    if cand.get("_retro") and (cand.get("axis") == "전역"):
        return False, "소급 전역 결정 — 지금도 유효한 전역 규칙인지 허브 확인", "허브"
    return True, "", ""


VALID_CLEAR = ("확정 아님", "오너 원문 대조 실패", "인용이 원문과", "그 자리 진행 지시", "소급 전역 결정")
REVIEW_KEYS = ("검토", "검토 사유", "검토 담당", "검토 다음 행동", "date:검토 올린 날:start", "date:검토 올린 날:is_datetime")


def make_valid(con, c, row, quote, decider, evidence, session=None, uuid=None):
    """미확정 결정 → 유효. 유효로 바꾸는 모든 입구(정산·rec·confirm·주간 검토·rec 흡수)가 이 함수 하나를 지난다.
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
    p = json.loads(r["props"] or "{}")
    up = {"상태": "유효", "결정자": [decider], "확정 근거": evidence}
    if ver:
        up["확정 인용"] = "“%s” (메시지 %s)" % (re.sub(r"\s+", " ", q)[:300], ver.get("uuid") or "훅 기록")
    left = [x for x in (p.get("검토 사유") or "").split(" / ") if x and not x.startswith(VALID_CLEAR)]
    if left:
        up["검토 사유"] = " / ".join(left)
    else:
        up.update({k: None for k in REVIEW_KEYS})
    local.update(con, r["page_id"], up, "유효(결정자 %s)" % decider)
    moved = None
    if cd.get("kind") in ("번복", "철회"):
        data = json.loads(cd.get("data") or "{}")
        rel = p.get("대체한 결정") or []
        target = local.get(con, rel[0]) if rel else None
        if not target:
            target = resolve_target(con, cd["kind"], data, {})
        if target and target["page_id"] != r["page_id"] and target["status"] not in ("대체됨", "철회됨"):
            moved = (target["display_id"], apply_transition(con, cd["kind"], data, r["page_id"], target, "확정"))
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
    p = json.loads(r["props"] or "{}")
    if p.get("대체한 결정"):
        return False, "%s 는 %s 를 대체했다 — 되돌리면 옛 행 상태가 어긋난다(손으로 확인)" % (did, p["대체한 결정"])
    if not (reason or "").strip():
        return False, "사유가 비었다"
    up = {"상태": "미확정"}
    review(up, reason, owner=owner, nxt="원문을 보고 brain-rec confirm(오너 인용) 또는 retract")
    if p.get("검토 사유"):
        up["검토 사유"] = p["검토 사유"] + " / " + up["검토 사유"]
    local.update(con, r["page_id"], up, "미확정으로(demote)")
    return True, "%s 유효 → 미확정 (%s)" % (did, reason)


ACTIVE_STATUS = {"decision": ("유효", "일부 대체", "미확정"), "todo": OPEN_TODO, "note": ("초안", "검증됨")}
CLOSED_STATUS = {"decision": ("대체됨", "철회됨"), "todo": ("끝남", "미실행 종결", "중복", "대체됨"), "note": ("반려",)}


def is_active(r, p=None):
    """주입·recall 기본 결과에 낼 행인가: 반려 지식·철회됨·대체됨·미실행 종결·끝남·재추출로 거둔 행은 빼고 옵션으로만.
    (노션에서 가져온 조사·운영법 지식처럼 검증 칸이 없는 행은 살아 있는 것으로 본다.)"""
    p = p if p is not None else json.loads(r.get("props") or "{}")
    return r.get("status") not in CLOSED_STATUS.get(r.get("db"), ()) and not p.get(RETRACT_MARK)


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
        if kind == "번복" and data.get("partial"):
            p["대체된 부분"] = data.get("content", "")
    elif db == "todo":
        p.update({"종류": "작업", "상태": "열림", "다음 행동": data.get("next_action") or data.get("content", ""),
                  "끝남 기준": data.get("done_criteria", "")})
        if cand.get("speaker") == "타인 인용":
            review(p, "타인 지시 인용")
    else:
        kt = data.get("knowledge_type") or ("트러블슈팅" if data.get("symptom") else "TIL")
        p.update({"종류": kt, "검증": "초안", "내용": data.get("content", ""), "증상": data.get("symptom", ""),
                  "원인": data.get("cause", ""), "해결법": data.get("fix", ""), "결과": data.get("result", "")})
    return db, {k: v for k, v in p.items() if v not in ("", None)}


def _copy_rows(con, db):
    from .local import rows as lrows
    return lrows(con, db)


def find_target(con, related):
    """번복·철회 대상: 표시 ID(DEC-12 / D-12 / 12), 노션 시절 P-xxxxxxxx, 또는 제목 일치 하나일 때만."""
    if not related:
        return None
    rows = _copy_rows(con, "decision")
    pm = re.search(r"P-([0-9a-f]{8})", related)
    if pm:
        hit = [r for r in rows if (r.get("notion_page_id") or "").replace("-", "").endswith(pm.group(1))]
        if len(hit) == 1:
            return hit[0]
    m = re.search(r"(?:DEC|D)-*\s*(\d+)", related) or re.fullmatch(r"\s*(\d+)\s*", related)
    if m:
        hit = [r for r in rows if r["display_id"] == "DEC-%s" % m.group(1)]
        if len(hit) == 1:
            return hit[0]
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
    p = p if p is not None else json.loads(r.get("props") or "{}")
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
        p = json.loads(r["props"] or "{}")
        if retired(r, p):
            continue  # 거둔 행과 같은 문구를 다시 정하면 새 행이다(재채택·재추출)
        s = jaccard(tg, trigrams("%s %s" % (r["title"], p.get("내용", "") or p.get("다음 행동", ""))))
        if title:
            s = max(s, jaccard(tt, trigrams(_strip_prefix(c or {}, r["title"]))))
        if s > best[0]:
            best = (s, r)
    return best[1] if best[0] >= thr else None


LOCAL_DBS = ("decision", "todo", "knowledge")


def enqueue(con, c, key, op, db, target, props, content, cand_id, location_s, allowed_ids, source_text=None):
    """필수 칸 검사 → 로컬 원본 표(결정·할 일·지식 초안). 반환 상태: 기록 / 중복 요청 / 검사 거부.
    (이름은 노션 대기열 시절 그대로 — 호출부를 바꾸지 않으려고. 노션 발행은 send.publish_verified 만.)"""
    from .check import missing_fields
    from . import local
    props = dict(props)
    if op == "create":
        props.setdefault("기록 키", key)
    miss = missing_fields(db, props, op)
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
    """훅 후보(승인 신호·선택지 답)를 원문 위치로 정산 후보와 묶는다. 정산이 못 뽑았으면 미확정+검토 후보로."""
    n = 0
    for cap in [dict(r) for r in con.execute("SELECT * FROM captures WHERE status='대기' AND answer_uuid IS NOT NULL")]:
        seg = con.execute("SELECT s.status FROM messages m JOIN segments s ON s.id=m.seg_id WHERE m.uuid=?",
                          (cap["answer_uuid"],)).fetchone()
        if not seg or seg["status"] != "성공":
            continue  # 정산이 아직 이 구간을 안 봤다
        hits = [dict(r) for r in con.execute(
            "SELECT * FROM candidates WHERE (src_uuid=? OR (proposal_uuid IS NOT NULL AND proposal_uuid=?)) AND kind IN ('결정','번복','철회','미결 논의')",
            (cap["answer_uuid"], cap["proposal_uuid"] or "-"))]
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
                ans = con.execute("SELECT * FROM messages WHERE uuid=?", (cap["answer_uuid"],)).fetchone()
                key = hashlib.sha1(("cap:%s:%s" % (cap["answer_uuid"], cap["path"])).encode()).hexdigest()[:20]
                data = {"title": "%s: %s" % (cap["path"], (cap["answer_text"] or "")[:40]),
                        "content": "제안: %s\n답: %s" % ((cap["proposal_text"] or "")[:1500], cap["answer_text"] or ""),
                        "_capture_only": True}
                cur = con.execute("""INSERT OR IGNORE INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,proposal_uuid,
                  proposal_quote,speaker,decider,certainty,axis,data,paths,session_id,ts,status,created_at)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                  (key, "결정", cap["answer_text"] or "", cap["answer_uuid"], 0, len(cap["answer_text"] or ""),
                                   cap["proposal_uuid"], cap["proposal_text"] or "", "오너", "오너", "제안", "미정",
                                   json.dumps(data, ensure_ascii=False), json.dumps([cap["path"]], ensure_ascii=False),
                                   cap["session_id"], ans["ts"] if ans else cap["ts"], "대기", now_iso()))
                con.execute("UPDATE captures SET status='단독 후보', cand_id=? WHERE id=?", (cur.lastrowid, cap["id"]))
            n += 1
    return n


def _append_review(con, did, rp):
    """이미 있는 행에 검토 사유를 덧붙인다(앞 사유 유지)."""
    from . import local
    r = local.get(con, did)
    old = json.loads(r["props"] or "{}").get("검토 사유") if r else None
    if old:
        rp["검토 사유"] = old + " / " + rp["검토 사유"]
    local.update(con, did, rp, "검토")


def _patch_paths(con, cand_key, paths):
    """이미 기록한 행이면 포착 경로를 고친다."""
    from . import local
    r = con.execute("SELECT page_id FROM records WHERE record_key=?", (cand_key,)).fetchone()
    if r:
        local.update(con, r["page_id"], {"포착 경로": paths}, "포착 경로 추가")


def _decision_day(r):
    p = json.loads(r["props"] or "{}")
    return (p.get("date:날짜:start") or "")[:10] or (r.get("created_at") or "")[:10]


def requestion_check(con, cand, thr=6.0, cover=0.5):
    """허브 질문이 '이미 있던' 결정과 겹치면 재질문(사후 감지, 막는 장치 아님).
    ① 질문 시각보다 앞선 결정만 비교(날짜가 아니라 시각 — 결정의 원문 메시지 ts 를 알면 그 ts < 질문 ts,
    ts 를 모르면 날짜가 질문 날짜보다 앞설 때만) ② BM25 점수가 thr 이상이고 ③ 그 결정의 제목 낱말 절반 이상(cover)이 질문에 나올 때만.
    옛 규칙보다 잘못 걸리는 일이 적다. 걸리면 새 규칙 카운터(requestion_v2)를 올린다."""
    from ..search import bm25_rank
    from ..text import tokenize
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
    rank = bm25_rank(cand.get("quote", ""), [tokenize("%s %s" % (r["title"], json.loads(r["props"] or "{}").get("내용", ""))) for r in rows])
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
    if kind not in ("번복", "철회"):
        return None
    target = find_target(con, data.get("related"))
    if not target and data.get("_related_uuid"):
        target = local_target(con, data["_related_uuid"], data.get("related") or "")
    if not target:
        review(props, "번복·철회 대상 모호(%s)" % (data.get("related") or "-"))
        return None
    if target["status"] in ("대체됨", "철회됨"):
        review(props, "대상이 이미 %s — 쓰지 않음" % target["status"])
        return None
    props["대체한 결정"] = [target["display_id"]]
    return target


def apply_transition(con, kind, data, mine_did, target, why="번복"):
    """새 행(mine_did, 유효)이 옛 행(target)을 바꾼다: 옛 행 상태 + 양쪽 관계. 호출부의 트랜잭션 안에서(정산·rec·supersede 공통).
    → 옛 행 새 상태 또는 None(일부 대체인데 남은 범위 없음 — 새 행에 검토만)."""
    from . import local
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


def supersede(con, old_did, new_did, reason):
    """옛 결정을 이미 있는 새 결정이 대체한다(번복 경로와 같은 상태 전이). 호출부 트랜잭션 안에서. → (ok, 메시지)."""
    from . import local
    old, new = local.get(con, old_did), local.get(con, new_did)
    if not old or old["db"] != "decision" or not new or new["db"] != "decision":
        return False, "결정 행 아님: %s / %s" % (old_did, new_did)
    if new["status"] not in ("유효", "일부 대체"):
        return False, "%s 는 %s — 유효한 결정만 대체할 수 있다" % (new_did, new["status"])
    if old["status"] in ("대체됨", "철회됨"):
        return False, "%s 는 이미 %s" % (old_did, old["status"])
    st = apply_transition(con, "번복", {"_supersede_reason": reason}, new_did, old, "supersede")
    return bool(st), "%s → %s (대체한 결정 %s)" % (old_did, st, new_did)


def retract_decision(con, did, reason):
    """결정 철회(중복·잘못 들어감): 새 행 없이 옛 행만 '철회됨' + 철회 근거. 호출부 트랜잭션 안에서. → (ok, 메시지)."""
    from . import local
    r = local.get(con, did)
    if not r or r["db"] != "decision":
        return False, "결정 행 아님: %s" % did
    if r["status"] in ("대체됨", "철회됨"):
        return False, "%s 는 이미 %s" % (did, r["status"])
    if not (reason or "").strip():
        return False, "사유가 비었다"
    local.update(con, r["page_id"], {"상태": "철회됨", "철회 근거": reason}, "철회(retract)")
    return True, "%s → 철회됨 (%s)" % (did, reason)


def close_todo(con, did, state, text, why):
    """할 일 닫기(끝남: 끝남 근거 / 미실행 종결: 종결 사유). 호출부 트랜잭션 안에서. → (ok, 메시지)."""
    from . import local
    r = local.get(con, did)
    if not r or r["db"] != "todo":
        return False, "할 일 행 아님: %s" % did
    if r["status"] not in OPEN_TODO:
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
        return r if r and r["db"] == "todo" else None
    rel = (related or "").strip()
    opens = [r for r in local.rows(con, "todo") if r["status"] in OPEN_TODO]
    hit = [r for r in opens if rel and (rel in (r["title"] or "") or ((r["title"] or "") and r["title"] in rel))]
    return hit[0] if len(hit) == 1 else None


def plan_done(con, cand, data):
    """추출 '할 일 끝남' → 오너 확인이면 대상 할 일을 끝남으로(닫힘≠끝남: GitHub 닫힘만으로는 오지 않는다), 아니면 대상에 검토."""
    from . import local
    t = find_todo(con, data.get("related"), data.get("title", ""))
    if not t:
        return "대상 없음", None
    if t["status"] not in OPEN_TODO:
        return "이미 닫힘", t["display_id"]
    ev = "%s · %s" % (evidence(cand), (data.get("content") or "")[:300])
    if cand.get("speaker") == "오너" and cand.get("certainty") == "승인":
        ok, _ = close_todo(con, t["page_id"], "끝남", ev, "끝남(정산)")
        return ("끝남" if ok else "닫기 실패"), t["display_id"]
    up = {}
    review(up, "끝남 신호(오너 확인 없음): %s" % ev[:200], owner="허브", nxt="오너 확인 뒤 brain-rec done")
    local.update(con, t["page_id"], up, "끝남 신호 검토")
    return "끝남 검토", t["display_id"]


def rec_near(con, c, cand, data):
    """정산 후보와 같은 세션·같은 메시지 근처의 rec 행. → rec 후보 dict 또는 None.
    흡수는 유사도 문턱을 넘을 때만(한 메시지에 결정이 여럿이면 같은 UUID 라도 서로 다른 행이다). 같은 원문 메시지
    (rec 인용이 대조된 메시지 또는 rec 가 남긴 '세션 근처 메시지')는 가산점(rec_near_uuid_bonus)일 뿐이다."""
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
        if not same_msg and (gap is None or gap > c.get("rec_near_min", 20) * 60):
            continue
        sim = jaccard(tg, trigrams("%s %s" % (rd.get("title", ""), rd.get("content", ""))))
        if same_msg:
            sim += c.get("rec_near_uuid_bonus", 0.05)
        # 같은 승인 직후(수 분 안)에 허브가 요약해 넣은 rec 행은 쓴 문구가 달라 유사도가 낮다 — 가까울수록 문턱을 낮춘다
        close = same_msg or (gap is not None and gap <= c.get("rec_near_close_sec", 300))
        need = c.get("rec_near_close_sim", 0.1) if close else c.get("rec_near_sim", 0.2)
        if sim >= need and (best is None or sim > best[0]):
            best = (sim, r)
    return best[1] if best else None


def plan_rows(con, c, allowed_ids):
    """대기 후보 → 로컬 원본 행. 반환 dict(건수)."""
    from .db import meta_get
    stats = {"기록": 0, "묶음": 0, "재질문": 0, "검사 거부": 0, "중복 요청": 0, "같은 행 있음": 0}
    since = meta_get(con, "since") or ""
    cands = [dict(r) for r in con.execute("SELECT * FROM candidates WHERE status='대기' ORDER BY id")]
    for cand in cands:
        cand["_retro"] = bool(since and cand.get("ts") and cand["ts"] < since)  # 소급(기준 시각 앞 원문) — 전역 정책
        data = json.loads(cand["data"] or "{}")
        paths = json.loads(cand["paths"] or "[]")
        loc = location(con, cand["src_uuid"], cand["src_start"], cand["src_end"])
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
                res, did = plan_done(con, cand, data)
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
            near = rec_near(con, c, cand, data)
            if near:  # 허브가 rec 로 이미 넣은 것 — 새 행 대신 포착 경로만 더한다
                dp = json.loads(near["paths"] or "[]")
                for x in paths:
                    if x not in dp:
                        dp.append(x)
                con.execute("UPDATE candidates SET paths=? WHERE id=?", (json.dumps(dp, ensure_ascii=False), near["id"]))
                _patch_paths(con, near["req_key"], dp)
                r = con.execute("SELECT page_id, display_id, status FROM records WHERE record_key=?", (near["req_key"],)).fetchone()
                note = "rec %s" % (r["display_id"] if r else near["id"])
                # 정산 쪽이 오너 승인이고 원문 대조를 통과하면 rec 행(미확정)을 유효로 — 같은 전이 함수
                ok_v, _, _ = want_valid(cand, data, cand["kind"])
                if r and r["status"] == "미확정" and ok_v:
                    res = make_valid(con, c, r["page_id"], cand["quote"], "오너", evidence(cand), uuid=cand["src_uuid"])
                    note += " · 유효로 올림" if res["ok"] else " · 유효 못 올림(%s)" % res["why"][:80]
                    if res["ok"]:
                        stats["rec 유효로"] = stats.get("rec 유효로", 0) + 1
                con.execute("UPDATE candidates SET status='같은 행 있음', note=? WHERE id=?", (note, cand["id"]))
                stats["같은 행 있음"] += 1
                continue
            source = "즉시" if "rec" in paths else "정산"
            db, props = build_props(c, cand, data, paths, source)
            if data.get("_capture_only"):
                review(props, "%s 포착, 정산 미추출 — 원문 대조 필요" % paths[0])
            sim = similar(con, db, "%s %s" % (data.get("title", ""), data.get("content", "")), title=data.get("title"), c=c)
            same = sim and json.loads(sim["props"] or "{}").get("내용", "") == data.get("content")
            if same:
                con.execute("UPDATE candidates SET status='같은 행 있음', note=? WHERE id=?", (sim["display_id"], cand["id"]))
                stats["같은 행 있음"] += 1
                continue
            if sim:
                review(props, "중복 의심: %s" % sim["display_id"])
            target = resolve_target(con, cand["kind"], data, props)
            content = body_md(con, cand, paths)
            src = con.execute("SELECT text FROM messages WHERE uuid=?", (cand["src_uuid"],)).fetchone() if cand["src_uuid"] else None
            st = enqueue(con, c, cand["req_key"], "create", db, ds_of(c, db), props, content, cand["id"], loc, allowed_ids,
                         (src["text"] if src else "") + "\n" + (cand.get("proposal_quote") or ""))
            if st == "기록" and props.get("_want_valid"):  # 유효는 make_valid 한 곳으로(원문 대조·결정자·번복 전이)
                mine = con.execute("SELECT page_id FROM records WHERE record_key=?", (cand["req_key"],)).fetchone()
                res = make_valid(con, c, mine["page_id"], cand["quote"], "오너", evidence(cand), uuid=cand["src_uuid"])
                if res["ok"]:
                    stats["유효"] = stats.get("유효", 0) + 1
                else:
                    rp = {}
                    review(rp, res["why"])
                    _append_review(con, mine["page_id"], rp)
            stats[st] = stats.get(st, 0) + 1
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
            m = parse_line(json.loads(ln))
        except (ValueError, ParseError, AttributeError):
            continue
        if m and m["role"] == "user":
            out.append((m["uuid"], m["text"], m["ts"], m["session_id"]))
    return out


def _session_paths(con, c, sid):
    import glob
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
    return paths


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


def owner_messages(con, c, session=None, uuid=None, n=None):
    """오너 메시지 후보 → [(uuid, text, ts, session_id)] 최근 먼저. uuid 를 주면 그 메시지 하나만.
    출처: messages 표 + 세션 jsonl(작업자가 아직 안 모은 방금 메시지) + 프롬프트 훅이 남긴 마지막 프롬프트."""
    from .collect import is_owner_text
    from .db import meta_get
    n = n or c.get("rec_quote_recent", 30)
    sessions = [session] if session else recent_sessions(con)
    if uuid:
        r = con.execute("SELECT uuid, text, ts, session_id, role FROM messages WHERE uuid=?", (uuid,)).fetchone()
        if r:
            return [(r["uuid"], r["text"], r["ts"], r["session_id"])] if r["role"] == "user" else []
    seen, out = set(), []
    for sid in sessions:
        got = []
        for p in _session_paths(con, c, sid):
            got += _jsonl_owner(p)
        got += [(r["uuid"], r["text"], r["ts"], r["session_id"]) for r in con.execute(
            "SELECT uuid, text, ts, session_id FROM messages WHERE session_id=? AND role='user' ORDER BY ts DESC LIMIT ?", (sid, n))]
        h = meta_get(con, "prompt:%s" % sid)
        if h:
            try:
                v = json.loads(h)
                if is_owner_text(v.get("text")):  # 옛 훅이 넣은 서브에이전트 보고·작업 알림은 오너 말이 아니다
                    got.append((None, v.get("text") or "", v.get("ts") or "", sid))
            except ValueError:
                pass
        got.sort(key=lambda x: x[2] or "", reverse=True)
        k = 0
        for m in got:
            key = m[0] or ("prompt", m[3], m[1])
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


def verify_owner_quote(con, c, quote, session=None, uuid=None):
    """인용이 오너 원문 메시지에 실제로 있나. → dict(ok, uuid, start, end, session, ts, why).
    4글자 미만 인용('해')은 메시지 전체가 그 말일 때만 맞다고 본다."""
    q = _ws(quote)
    if not q:
        return {"ok": False, "why": "인용 없음"}
    msgs = owner_messages(con, c, session, uuid)
    if not msgs:
        return {"ok": False, "why": "오너 메시지를 못 찾음(%s)" % ("메시지 " + uuid if uuid else "세션 " + (session or "최근 세션 없음"))}
    for mu, text, ts, sid in msgs:
        t = _ws(text)
        hit = (q == t or q.rstrip(".!?~ ") == t.rstrip(".!?~ ")) if len(q) < 4 else (q in t)
        if hit:
            i = (text or "").find(quote.strip())
            a, b = (i, i + len(quote.strip())) if i >= 0 else (0, len(text or ""))
            return {"ok": True, "uuid": mu, "start": a, "end": b, "session": sid, "ts": ts, "why": ""}
    return {"ok": False, "why": "인용이 %s 오너 메시지 %d개에 없음" % ("지정한" if uuid else "최근", len(msgs))}


def last_owner(con, c, session):
    """세션의 마지막 오너 메시지 → (uuid, ts) 또는 (None, None)."""
    if not session:
        return None, None
    for mu, _, ts, _ in owner_messages(con, c, session, n=3):
        if mu:
            return mu, ts
    return None, None
