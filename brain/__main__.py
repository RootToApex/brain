import argparse
import sys

from . import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brain", description="세컨드 브레인 CLI")
    sp = ap.add_subparsers(dest="cmd", required=True)
    ix = sp.add_parser("index", help="문서 색인 (data/index.json, chunks.jsonl, INDEX.md)")
    ix.add_argument("--embed", action="store_true", help="임베딩도 증분 갱신(ollama bge-m3)")
    s = sp.add_parser("search", help="하이브리드(BM25+임베딩 RRF) 검색")
    s.add_argument("--mode", choices=["bm25", "vec", "hybrid"], default="hybrid")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--axis")
    sp.add_parser("embed", help="청크 임베딩 증분 갱신 (data/vectors.f32)")
    ev = sp.add_parser("eval", help="검색 평가(recall@5·MRR) — data/eval_queries.json 재사용")
    ev.add_argument("--regen", action="store_true", help="평가 질문을 claude -p 로 새로 생성")
    sp.add_parser("dupes", help="메모리 중복 묶음")
    p = sp.add_parser("promote", help="폴더 간 feedback 중복 → 규칙 제안")
    p.add_argument("--min-dirs", type=int, default=2)
    p.add_argument("--limit", type=int, default=20)
    a = sp.add_parser("audit", help="문서 갱신 누락 검사")
    a.add_argument("--transcript")
    a.add_argument("--latest", action="store_true")
    a.add_argument("--since")
    a.add_argument("--max-items", type=int, default=40, help="판정할 항목 수 상한(비용 상한, 기본 40)")
    n = sp.add_parser("notify", help="새 정리 리포트가 있으면 한 줄 알림(없으면 무출력)")
    n.add_argument("--ack", action="store_true", help="최근 리포트를 '확인함'으로 기록")
    args = ap.parse_args(argv)

    if args.cmd == "index":
        from .indexer import build
        r = build(embed=args.embed)
        if r.get("skipped"):
            return 0  # 다른 index 가 실행 중 — 조용히 종료
        print("파일 %(files)d · 청크 %(chunks)d · INDEX.md %(index_md_lines)d줄 · %(sec).1fs" % r)
        if "embed" in r:
            print("임베딩 신규 %(new)d · 재사용 %(reused)d · %(dim)d차원 · %(sec).1fs" % r["embed"])
        if "embed_error" in r:
            print("임베딩 건너뜀: " + r["embed_error"])
    elif args.cmd == "search":
        from .search import fmt, search
        rs = search(args.query, args.k, args.axis, mode=args.mode)
        for r in rs:
            print(fmt(r))
        if not rs:
            print("(결과 없음)")
    elif args.cmd == "embed":
        from .embed import sync
        from .search import load_chunks
        from .indexer import index_lock
        with index_lock() as got:
            if not got:
                return 0
            r = sync(load_chunks(), log=print)
        print("임베딩 신규 %(new)d · 재사용 %(reused)d · %(dim)d차원 · %(sec).1fs" % r)
    elif args.cmd == "eval":
        from .evalset import evaluate
        t, n = evaluate(args.regen)
        print("질문 %d개\n%s" % (n, t))
    elif args.cmd == "dupes":
        from .dupes import run
        gs = run()
        print("묶음 %d개 → data/dupes.md" % len(gs))
    elif args.cmd == "promote":
        from .promote import run
        n = run(args.min_dirs, args.limit)
        print("대상 묶음 %d개 → data/rules-proposal.md" % n)
    elif args.cmd == "notify":
        from . import notify
        if args.ack:
            d = notify.ack()
            print("확인함: %s" % d if d else "(확인할 리포트 없음)")
        else:
            m = notify.message()
            if m:
                print(m)
    elif args.cmd == "audit":
        from .audit import latest_transcript, run
        t = args.transcript or (latest_transcript() if args.latest else None)
        if not t:
            ap.error("--transcript 또는 --latest 필요")
        return run(t, args.since, args.max_items)
    return 0


if __name__ == "__main__":
    sys.exit(main())
