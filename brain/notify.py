"""새 정리 리포트 알림: 파일 mtime 만 본다(색인·무거운 import 없음)."""
import json
import os
import re

from . import DATA


def _dir():
    return os.path.join(DATA, "maintain")


def latest_report(base=None):
    """가장 최근 '정식' 리포트 (날짜, 경로, mtime, 결정 수). dry-run 리포트·없음 → None."""
    base = base or _dir()
    try:
        names = sorted((n for n in os.listdir(base) if re.match(r"^\d{4}-\d{2}-\d{2}$", n)), reverse=True)
    except OSError:
        return None
    for n in names:
        p = os.path.join(base, n, "report.md")
        try:
            with open(p, encoding="utf-8") as f:
                text = f.read()
            mt = int(os.stat(p).st_mtime)
        except OSError:
            continue
        if "(dry-run)" in text.split("\n", 1)[0]:
            continue
        return n, p, mt, len(re.findall(r"(?m)^\d+\. ", text))
    return None


def _acked(base):
    try:
        with open(os.path.join(base, "acked.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def message(base=None):
    base = base or _dir()
    r = latest_report(base)
    if not r or _acked(base).get(r[0]) == r[2]:
        return None
    return "· 새 정리 리포트(%s): 결정 %d개 — %s. 세션 첫 답에서 오너에게 먼저 알린다." % (r[0], r[3], r[1])


def ack(base=None):
    """최근 정식 리포트를 '확인함'으로 기록. 기록한 날짜 또는 None."""
    base = base or _dir()
    r = latest_report(base)
    if not r:
        return None
    a = _acked(base)
    a[r[0]] = r[2]
    with open(os.path.join(base, "acked.json"), "w", encoding="utf-8") as f:
        json.dump(a, f, ensure_ascii=False, indent=1)
    return r[0]
