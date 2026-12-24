"""대화 없이 바뀐 설정 추적: ~/.claude 로컬 git(원격 없음) 자동 커밋 + 결정 DB '설정 변경' 행.

etckeeper 방식. 커밋 전에 바뀐 파일을 시크릿 패턴으로 검사해 걸린 파일은 커밋하지 않는다.
같은 세션·시각대(±window) 오너 결정이 있으면 관련 결정으로 잇고, 없으면 확인 필요("이유 기록 없음").
"""
from collections import Counter
import datetime
import json
import os
import subprocess

from . import log, now_iso
from .check import _SECRET_RX
from .db import meta_get, meta_set, tx

AUTO_SUBJECT = "설정 자동 기록 "

MARK = "# brain-record:"
GITIGNORE = MARK + """ ~/.claude 설정 추적. 허용 목록 방식 — 아래에 적은 것만 추적한다.
/*
!/.gitignore
!/settings.json
!/CLAUDE.md
!/review-notes.md
!/hooks/
!/skills/
!/rules/
# 훅 state·백업·작업자가 자주 쓰는 허용 목록은 제외
/hooks/state/
/hooks/**/*.bak*
/hooks/notion-allow-permanent.txt
/skills/_bak-*/
# claude.ai 동기화 스킬의 진행 표시 파일(자동으로 자주 바뀜 — 설정 변경 아님)
/skills/synced/**/.last-*
*.bak*
.DS_Store
# 시크릿류
*.pem
*.key
.env*
*credentials*
*secret*
"""


def git(d, *args, check=True):
    p = subprocess.run(["git", "-C", d] + list(args), capture_output=True,
                       encoding="utf-8", errors="surrogateescape", timeout=60)
    if check and p.returncode != 0:
        raise RuntimeError("git %s: %s" % (" ".join(args[:2]), p.stderr.strip()[:300]))
    return p.stdout


def is_repo(d):
    return os.path.isdir(os.path.join(d, ".git"))


def is_managed(d):
    """이 도구가 만든 저장소인가. 사용자가 따로 만든 저장소에는 추적 제외 규칙이 없어 대화 기록까지 커밋될 수 있다."""
    for p in (os.path.join(d, ".gitignore"), os.path.join(d, ".git", "info", "exclude")):
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                if f.readline().startswith(MARK):
                    return True
        except OSError:
            continue
    return False


def init_repo(d, author):
    """등록 스크립트가 부른다. 이미 있으면 아무것도 안 함.
    기존 .gitignore 가 있으면 그대로 두고 관리 규칙은 .git/info/exclude 에 둔다."""
    if is_repo(d):
        return False
    git(d, "init", "-q")
    own = os.path.join(d, ".gitignore")
    if os.path.lexists(own):
        target = os.path.join(d, ".git", "info", "exclude")
        os.makedirs(os.path.dirname(target), exist_ok=True)
    else:
        target = own
    with open(target, "w", encoding="utf-8") as f:
        f.write(GITIGNORE)
    autocommit(d, author, msg="설정 추적 시작(초기 스냅샷)")
    return True


def _secret_matches(text):
    return Counter((name, match.group()) for name, rx in _SECRET_RX for match in rx.finditer(text))


def _stage(d, f):
    """파일·링크 하나를 읽어, 시크릿 검사를 통과한 바이트만 객체로 쓰고 인덱스에 올린다.
    걸리면 그 파일의 인덱스 항목을 HEAD 상태로 되돌리고 True 를 돌려준다."""
    path = os.path.join(d, f)
    if os.path.islink(path):
        data, mode = os.fsencode(os.readlink(path)), "120000"
    else:
        with open(path, "rb") as fh:
            data = fh.read()
        mode = "100755" if os.stat(path).st_mode & 0o111 else "100644"
    after = _secret_matches(data.decode("utf-8", "surrogateescape"))
    if after:
        before = _secret_matches(git(d, "cat-file", "blob", "HEAD:" + f, check=False))
        # 기존 패턴과 여러 줄에 걸친 새 패턴을 구분한다.
        if after - before:
            git(d, "reset", "-q", "--", ":(literal)" + f)
            return True
    blob = subprocess.run(["git", "-C", d, "hash-object", "-w", "--stdin", "--path", f], input=data,
                          capture_output=True, timeout=60)
    if blob.returncode != 0:
        raise RuntimeError("git hash-object: %s" % blob.stderr.decode("utf-8", "replace").strip()[:300])
    git(d, "update-index", "--add", "--replace", "--cacheinfo", "%s,%s,%s" % (mode, blob.stdout.decode().strip(), f))
    return False


def autocommit(d, author, msg=None):
    """→ dict(commit, files, excluded) 또는 None(변경 없음)."""
    changed = git(d, "status", "--porcelain=v1", "-z", "--no-renames", "-uall").split("\0")
    paths = sorted({e[3:] for e in changed if e})
    live = [f for f in paths if os.path.islink(os.path.join(d, f)) or os.path.isfile(os.path.join(d, f))]
    # 사라졌거나 폴더로 바뀐 항목을 먼저 내려야 파일·링크와 폴더가 서로 바뀐 경우에도 올릴 수 있다.
    gone = [f for f in paths if f not in live]
    if gone:
        git(d, "update-index", "--force-remove", "--", *gone)
    excluded = [f for f in live if _stage(d, f)]
    entries = git(d, "diff", "--cached", "--no-renames", "--name-status", "-z").split("\0")
    files = entries[1::2] if entries[0] else []
    if not files:
        return {"commit": None, "files": [], "excluded": excluded} if excluded else None
    name, _, email = author.partition(" <")
    stat = git(d, "diff", "--cached", "--stat").strip().splitlines()
    git(d, "-c", "user.name=%s" % name, "-c", "user.email=%s" % email.rstrip(">"), "commit", "-q", "-m",
        msg or AUTO_SUBJECT + now_iso()[:16])
    h = git(d, "rev-parse", "HEAD").strip()
    return {"commit": h, "files": files, "excluded": excluded, "stat": stat[-1] if stat else ""}


def _window(con, t0, t1):
    """시각대 안의 ConfigChange 기록(세션)과 오너 결정 후보."""
    chg = [dict(r) for r in con.execute("SELECT * FROM config_changes WHERE ts>=? AND ts<=? AND commit_hash IS NULL",
                                        (t0, t1))]
    sessions = sorted({r["session_id"] for r in chg if r["session_id"]})
    q = "SELECT c.*, r.display_id AS did FROM candidates c LEFT JOIN records r ON r.record_key=c.req_key " \
        "WHERE c.kind IN ('결정','번복','철회') AND c.decider='오너' AND c.ts>=? AND c.ts<=?"
    decs = [dict(r) for r in con.execute(q, (t0, t1))]
    if sessions:  # 세션을 알면 같은 세션의 결정만(다른 세션 결정을 잘못 잇지 않게). 모르면 시각대만
        decs = [d for d in decs if d["session_id"] in sessions]
    return chg, sessions, decs


def run(con, c, allowed_ids):
    """정산 주기마다: 변경 있으면 커밋 + '설정 변경' 행(로컬 원본). → 결과 dict."""
    g = c["config_git"]
    d = g["dir"]
    if not is_repo(d):
        return {"skip": "설정 git 없음(등록 스크립트에서 초기화)"}
    if not is_managed(d):
        return {"skip": "사용자가 만든 git 저장소라 자동 커밋하지 않음"}
    current = autocommit(d, g["author"]) or {}
    excluded = current.get("excluded", [])
    if excluded:
        log(c, "설정 git 시크릿 의심으로 제외한 파일 %s" % json.dumps(excluded, ensure_ascii=False))
    result = {"commit": None, "excluded": excluded}
    head = current.get("commit") or git(d, "rev-parse", "--verify", "-q", "HEAD", check=False).strip()
    cursor = meta_get(con, "cfg_last_commit")
    if not head or head == cursor:
        return result
    revisions = head
    if cursor and git(d, "merge-base", cursor, head, check=False).strip() == cursor:
        revisions = cursor + ".." + head
    entries = git(d, "log", "--reverse", "--format=%H %ct", "--grep=^" + AUTO_SUBJECT, revisions, "--")
    for entry in entries.splitlines():
        commit, stamp = entry.split()
        key = "cfg:" + commit[:20]
        if con.execute("SELECT 1 FROM records WHERE record_key=?", (key,)).fetchone():
            continue
        r = current
        if commit != current.get("commit"):
            files = git(d, "diff-tree", "--root", "--no-renames", "--no-commit-id", "-r",
                        "--name-only", "-z", commit).split("\0")[:-1]
            stat = git(d, "show", "--format=", "--no-renames", "--stat", commit).strip().splitlines()
            r = {"commit": commit, "files": files, "excluded": [], "stat": stat[-1] if stat else ""}
        at = datetime.datetime.fromtimestamp(int(stamp), datetime.timezone.utc)
        with tx(con):
            if not con.execute("SELECT 1 FROM records WHERE record_key=?", (key,)).fetchone():
                result = _record(con, c, allowed_ids, r, at, key)
                result["excluded"] = excluded
            meta_set(con, "cfg_last_commit", commit)
    meta_set(con, "cfg_last_commit", head)
    return result


def _record(con, c, allowed_ids, r, at, key):
    from .rows import enqueue, review

    g = c["config_git"]
    w = datetime.timedelta(minutes=g["window_min"])
    t0 = (at - w).strftime("%Y-%m-%dT%H:%M:%S")
    t1 = at.strftime("%Y-%m-%dT%H:%M:%S.999Z")
    prev = meta_get(con, "cfg_last_commit_ts")
    if prev:
        t0 = min(prev, t0)
    chg, sessions, decs = _window(con, t0, t1)
    files = r["files"]
    title = (c.get("title_prefix") or "") + "설정 변경: " + ", ".join(files[:4]) + (" 외 %d" % (len(files) - 4) if len(files) > 4 else "")
    # 설정 변경은 사건이다 — 결정자·오너 근거 없이 '유효(전역)'로 만들지 않는다. 미확정·종류 '설정 변경'으로 남기고
    # 주입·recall 결정 목록에서 뺀다. 방침으로 지킬 것이면 brain-rec confirm(공통 유효 함수 rows.make_valid)으로 올린다.
    props = {"제목": title[:200], "종류": "설정 변경", "상태": "미확정", "축": "전역", "출처": "정산",
             "date:날짜:start": at.astimezone().date().isoformat(), "date:날짜:is_datetime": 0,
             "내용": "바뀐 파일: %s\n요약: %s\n커밋: %s (~/.claude 로컬 git)" % (", ".join(files), r.get("stat", ""), r["commit"][:10]),
             "근거": "커밋 %s · %s · 세션 %s" % (r["commit"][:10], t1[:16], ", ".join(s[:8] for s in sessions) or "기록 없음"),
             "기록 키": key, "포착 경로": ["정산"]}
    linked = [x for x in decs if x.get("did")]
    if linked:
        props["관련 결정"] = [x["did"] for x in linked[:10]]
    else:
        review(props, "이유 기록 없음 — 같은 시각대 오너 결정 없음", owner="허브",
               nxt="방침이면 brain-rec confirm(오너 인용 또는 결정자 허브), 사건뿐이면 그대로")
    body = "## 바뀐 파일\n" + "\n".join("- %s" % f for f in files)
    if r["excluded"]:
        body += "\n\n## 시크릿 의심으로 커밋에서 뺀 파일\n" + "\n".join("- %s" % f for f in r["excluded"])
        props["원문 생략"] = "__YES__"
        props["원문 생략 사유"] = "시크릿 의심 파일 커밋 제외: " + ", ".join(r["excluded"])
    body += "\n\n## ConfigChange 기록\n" + ("\n".join("- %s %s %s" % (x["ts"][:19], x["source"] or "", x["file_path"] or "") for x in chg) or "- 없음")
    st = enqueue(con, c, key, "create", "decision", c["notion"]["decision_ds"], props, body, None, allowed_ids)
    if st not in ("기록", "중복 요청"):
        raise RuntimeError("설정 변경 행 기록 실패: %s" % st)
    con.execute("UPDATE config_changes SET commit_hash=? WHERE ts>=? AND ts<=? AND commit_hash IS NULL", (r["commit"], t0, t1))
    meta_set(con, "cfg_last_commit_ts", max(prev or "", t1[:19]))
    return {"commit": r["commit"], "files": files, "excluded": r["excluded"], "queue": st, "linked": len(linked)}
