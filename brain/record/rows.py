"""후보 → 행, 포착 경로 묶기, 쓰기 직전 검사 뒤 대기열 등록."""
import hashlib
import json
import re

from . import now_iso, today
from .check import check_payload
from .db import bump, changelog, tx
from ..text import jaccard, trigrams

DB_OF = {"결정": "decision", "번복": "decision", "철회": "decision", "미결 논의": "decision",
         "할 일": "todo", "지식": "knowledge", "설정 변경": "decision"}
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
        review(p, "인용이 원문과 글자 그대로 맞지 않음")
    if db == "decision":
        p.update({"종류": "결정", "date:날짜:start": _date(cand.get("ts")), "date:날짜:is_datetime": 0,
                  "내용": data.get("content", ""), "이유": data.get("reason", ""),
                  "적용 범위": data.get("scope", ""), "검토한 대안": data.get("alternatives", ""),
                  "포착 경로": list(paths)})
        dec = cand.get("decider")
        p["결정자"] = ["오너"] if dec == "오너" else (["허브"] if dec == "허브" else [])
        if cand.get("speaker") in ("허브", "서브에이전트") or cand.get("proposal_uuid"):
            p["의논 참여자"] = ["허브"]
        confirmed = (cand.get("certainty") == "승인" and dec == "오너" and cand.get("speaker") == "오너")
        if kind in ("결정", "번복", "철회") and confirmed:
            p["상태"] = "유효"
        else:
            p["상태"] = "미확정"
            why = {"미결 논의": "미결 논의"}.get(kind) or "확정 아님(%s · 발화 %s · 결정자 %s)" % (
                cand.get("certainty"), cand.get("speaker"), dec)
            review(p, why)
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
        p.update({"종류": kt, "검증": "초안", "증상": data.get("symptom", ""), "원인": data.get("cause", ""),
                  "해결법": data.get("fix", ""), "결과": data.get("result", "")})
    return db, {k: v for k, v in p.items() if v not in ("", None)}


def _copy_rows(con, db):
    return [dict(r) for r in con.execute("SELECT * FROM notion_copy WHERE db=?", (db,))]


def find_target(con, related):
    """번복·철회 대상: 표시 ID(D-12 / 12) 또는 제목 일치 하나일 때만."""
    if not related:
        return None
    rows = _copy_rows(con, "decision")
    pm = re.search(r"P-([0-9a-f]{8})", related)
    if pm:
        hit = [r for r in rows if r["page_id"].replace("-", "").endswith(pm.group(1))]
        if len(hit) == 1:
            return hit[0]
    m = re.search(r"D-*(\d+)", related) or re.fullmatch(r"\s*(\d+)\s*", related)
    if m:
        hit = [r for r in rows if (r.get("display_id") or "").lstrip("D-") == m.group(1)]
        if len(hit) == 1:
            return hit[0]
    hit = [r for r in rows if related.strip() and related.strip() in (r["title"] or "")]
    return hit[0] if len(hit) == 1 else None


def local_target(con, uuid, related):
    """같은 대화 앞 결정(아직 노션에 없을 수 있음) → 대기열 참조 '@q:<요청 키>'. 여럿이면 제목이 가장 닮은 것."""
    cands = [dict(r) for r in con.execute(
        "SELECT * FROM candidates WHERE src_uuid=? AND kind IN ('결정','번복') AND status='행됨'", (uuid,))]
    if not cands:
        return None
    tg = trigrams(related)
    best = max(cands, key=lambda x: jaccard(tg, trigrams(json.loads(x["data"] or "{}").get("title", ""))))
    q = con.execute("SELECT notion_id, status FROM queue WHERE req_key=?", (best["req_key"],)).fetchone()
    if not q:
        return None
    pid = q["notion_id"] if q["status"] == "완료" else "@q:" + best["req_key"]
    return {"page_id": pid, "status": "유효", "display_id": None, "title": json.loads(best["data"] or "{}").get("title")}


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
        s = jaccard(tg, trigrams("%s %s" % (r["title"], p.get("내용", "") or p.get("다음 행동", ""))))
        if title:
            s = max(s, jaccard(tt, trigrams(_strip_prefix(c or {}, r["title"]))))
        if s > best[0]:
            best = (s, r)
    return best[1] if best[0] >= thr else None


def enqueue(con, c, key, op, db, target, props, content, cand_id, location_s, allowed_ids, source_text=None):
    """쓰기 직전 검사 → 대기열. 반환 상태."""
    from .check import allowed
    ok, props, content, flags, miss = check_payload(db, props, content, location_s, op, source_text)
    status = "대기"
    err = None
    if not ok:
        status, err = "검사 거부", "필수 칸 없음: " + ", ".join(miss)
    elif not target.startswith("@q:") and not allowed(target, allowed_ids):  # @q: 는 보낼 때 검사
        status, err = "대상 거부", "허용 목록 밖: %s" % target
    payload = {"props": props, "content": content}
    cur = con.execute("""INSERT OR IGNORE INTO queue(req_key,op,db,target,payload,status,last_error,cand_id,flags,created_at,updated_at)
      VALUES(?,?,?,?,?,?,?,?,?,?,?)""", (key, op, db, target, json.dumps(payload, ensure_ascii=False), status, err,
                                         cand_id, json.dumps(flags, ensure_ascii=False), now_iso(), now_iso()))
    return status if cur.rowcount else "중복 요청"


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


def _patch_paths(con, cand_key, paths):
    """아직 안 보낸 행이면 포착 경로를 고친다(보낸 뒤면 로그만)."""
    r = con.execute("SELECT id, payload, status FROM queue WHERE req_key=?", (cand_key,)).fetchone()
    if not r:
        return
    if r["status"] in ("대기", "검사 거부", "대상 거부"):
        pl = json.loads(r["payload"])
        pl["props"]["포착 경로"] = paths
        con.execute("UPDATE queue SET payload=? WHERE id=?", (json.dumps(pl, ensure_ascii=False), r["id"]))
    else:
        changelog(con, "포착 경로 추가(보낸 뒤)", r["id"], {"paths": paths})


def requestion_check(con, cand, thr=6.0):
    """허브 질문이 이미 있는 결정과 겹치면 '재질문 발생'(사후 감지, 막는 장치 아님)."""
    from ..search import bm25_rank
    from ..text import tokenize
    rows = [r for r in _copy_rows(con, "decision") if r["status"] in ("유효", "일부 대체")]
    if not rows:
        return None
    rank = bm25_rank(cand.get("quote", ""), [tokenize("%s %s" % (r["title"], json.loads(r["props"] or "{}").get("내용", ""))) for r in rows])
    if rank and rank[0][0] >= thr:
        return rows[rank[0][1]]
    return None


def plan_rows(con, c, allowed_ids):
    """대기 후보 → 대기열. 반환 dict(건수)."""
    stats = {"행": 0, "묶음": 0, "재질문": 0, "검사 거부": 0, "대상 거부": 0, "대기 관계": 0}
    cands = [dict(r) for r in con.execute("SELECT * FROM candidates WHERE status='대기' ORDER BY id")]
    for cand in cands:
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
            # 같은 원문 위치·같은 종류가 이미 행이 됐으면 하나로 묶는다
            # 단, 같은 경로(정산끼리)에서 나온 것은 한 메시지 안 여러 결정이므로 묶지 않는다
            dups = con.execute("""SELECT * FROM candidates WHERE id<>? AND src_uuid=? AND kind=? AND status='행됨'
              AND src_start<? AND src_end>?""", (cand["id"], cand["src_uuid"], cand["kind"], cand["src_end"] or 0, cand["src_start"] or 0)).fetchall()
            dup = next((d for d in dups if set(json.loads(d["paths"] or "[]")) != set(paths)), None)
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
            source = "즉시" if "rec" in paths else "정산"
            db, props = build_props(c, cand, data, paths, source)
            if data.get("_capture_only"):
                review(props, "%s 포착, 정산 미추출 — 원문 대조 필요" % paths[0])
            sim = similar(con, db, "%s %s" % (data.get("title", ""), data.get("content", "")), title=data.get("title"), c=c)
            same = sim and json.loads(sim["props"] or "{}").get("내용", "") == data.get("content")
            if same:
                con.execute("UPDATE candidates SET status='같은 행 있음', note=? WHERE id=?", (sim["page_id"], cand["id"]))
                continue
            if sim:
                review(props, "중복 의심: %s" % (sim.get("display_id") or sim["page_id"]))
            target, new_state = None, None
            if cand["kind"] in ("번복", "철회"):
                target = find_target(con, data.get("related"))
                if not target and data.get("_related_uuid"):
                    target = local_target(con, data["_related_uuid"], data.get("related") or "")
                if not target:
                    review(props, "번복·철회 대상 모호(%s)" % (data.get("related") or "-"))
                elif target["status"] in ("대체됨", "철회됨"):
                    review(props, "대상이 이미 %s — 쓰지 않음" % target["status"])
                    target = None
                else:
                    props["대체한 결정"] = [target["page_id"]]
            content = body_md(con, cand, paths)
            src = con.execute("SELECT text FROM messages WHERE uuid=?", (cand["src_uuid"],)).fetchone() if cand["src_uuid"] else None
            st = enqueue(con, c, cand["req_key"], "create", db, ds_of(c, db), props, content, cand["id"], loc, allowed_ids,
                         (src["text"] if src else "") + "\n" + (cand.get("proposal_quote") or ""))
            if target and st == "대기" and props.get("상태") == "유효":
                new_state = "철회됨" if cand["kind"] == "철회" else ("일부 대체" if data.get("partial") else "대체됨")
                if new_state == "일부 대체" and not (data.get("remaining_scope") or "").strip():
                    # 남은 범위 없이 옛 행을 '일부 대체'로 못 바꾼다 — 새 행만 쓰고 검토로
                    q = con.execute("SELECT payload FROM queue WHERE req_key=?", (cand["req_key"],)).fetchone()
                    pl = json.loads(q["payload"])
                    review(pl["props"], "일부 대체인데 남은 범위 없음 — 옛 행 상태 안 바꿈")
                    con.execute("UPDATE queue SET payload=? WHERE req_key=?", (json.dumps(pl, ensure_ascii=False), cand["req_key"]))
                    new_state = None
            if target and st == "대기" and props.get("상태") == "유효" and new_state:
                up = {"상태": new_state}
                if new_state == "일부 대체":
                    up["남은 범위"] = data.get("remaining_scope", "")
                enqueue(con, c, cand["req_key"] + ":old", "update", "decision", target["page_id"], up, None,
                        cand["id"], loc, allowed_ids)
            stats[st if st in stats else "행"] = stats.get(st if st in stats else "행", 0) + 1
            con.execute("UPDATE candidates SET status='행됨' WHERE id=?", (cand["id"],))
    return stats
