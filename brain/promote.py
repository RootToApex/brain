"""feedback 메모리가 서로 다른 폴더 2곳 이상에 흩어진 묶음 → 규칙 제안 파일."""
import os

from . import DATA, load_config, short
from .dupes import find_groups, load_memory_docs
from .llm import LLMDisabled, require_llm_enabled, run_claude
from .record.check import mask_secrets

PROMPT = """아래는 서로 다른 폴더의 auto-memory 에 흩어진 '같은 종류의 피드백' 메모 %d개다.
사용자 전역 규칙(~/.claude/rules/*.md)에 넣을 **규칙 한 줄**과 **근거 요약(2문장 이내)**을 한국어로 써라.
새 사실을 지어내지 말고 메모에 있는 내용만 쓴다. 형식:
규칙: <한 줄>
근거: <요약>

%s"""


def groups_for_promote(min_dirs=2):
    docs = [d for d in load_memory_docs() if d["type"] == "feedback"]
    return [g for g in find_groups(docs, load_config()["dupe_jaccard"])
            if len({d["dir"] for d in g}) >= min_dirs]


def run(min_dirs=2, limit=20):
    require_llm_enabled()
    cfg = load_config()
    gs = groups_for_promote(min_dirs)
    L = ["# 규칙 승격 제안 (자동 생성 — 채택은 사람이. ~/.claude/rules/ 에는 쓰지 않았다)", "",
         "대상 묶음 %d개 중 %d개 처리" % (len(gs), min(len(gs), limit)), ""]
    for n, g in enumerate(gs[:limit], 1):
        parts = []
        try:
            for d in g:
                with open(d["path"], encoding="utf-8", errors="replace") as f:
                    parts.append("### %s (%s)\n%s" % (short(d["path"]), d["dir"], mask_secrets(f.read())[:1500]))
        except OSError:
            L.append("## %d. %s — 사라졌거나 읽을 수 없는 메모가 있어 건너뜀\n" % (n, g[0]["name"]))
            continue
        try:
            ans = run_claude(PROMPT % (len(g), "\n\n".join(parts)), cfg["claude_model"],
                             cfg["claude_timeout_sec"])
        except LLMDisabled:
            raise
        except Exception as e:  # noqa
            ans = "(LLM 실패: %s)" % e
        L.append("## %d. %s — 폴더 %s" % (n, g[0]["name"], ", ".join(sorted({d["dir"] for d in g}))))
        L.append(ans)
        L.append("")
        L.append("출처: " + "; ".join(short(d["path"]) for d in g))
        L.append("")
    with open(os.path.join(DATA, "rules-proposal.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return len(gs)
