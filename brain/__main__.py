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
    s.add_argument("--axis", help="축 거르기(기록 = 로컬 결정·할 일·지식 원본만)")
    s.add_argument("--source", choices=["docs", "conv"], default="docs", help="conv = 대화 원문(메시지 단위)")
    s.add_argument("--rerank", action="store_true", help="conv: 상위 20 을 haiku 로 재정렬(질문당 모델 1회)")
    s.add_argument("--plain", action="store_true", help="conv: 질문 넓히기 없이 --mode 그대로(주입 훅·시험용)")
    s.add_argument("--no-expand", action="store_true", help="conv: 질문 넓히기(haiku, 질문당 1회·캐시) 끔")
    s.add_argument("--ce", action="store_true", help="conv: 로컬 교차 재정렬(bge-reranker-v2-m3)도 쓴다 — 서버를 띄웠다 검색 뒤 내림(기본 꺼짐)")
    sp.add_parser("embed", help="청크 임베딩 증분 갱신 (data/vectors.f32)")
    rsv = sp.add_parser("reranker", help="로컬 교차 재정렬 서버(llama-server, bge-reranker-v2-m3) start|stop|status")
    rsv.add_argument("action", choices=["start", "stop", "status"])
    ci = sp.add_parser("conv-index", help="대화 원문 색인(메시지 단위 BM25). --embed 는 bge-m3(무거움)")
    ci.add_argument("--days", type=int, default=30, help="최근 N일(0 = 남아 있는 전부)")
    ci.add_argument("--embed", action="store_true", help="bge-m3 임베딩까지(오래 걸림)")
    ci.add_argument("--estimate", action="store_true", help="임베딩 조각 수·예상 시간만")
    ci.add_argument("--rate", type=float, default=5.0)
    t4 = sp.add_parser("t4", help="검색 시험(tests/t4_questions.json)")
    t4.add_argument("--modes", default="rg,bm25", help="rg,bm25,vec,hybrid,rerank,mq,ce,mqce")
    t4.add_argument("--qs", help="질문셋 경로(기본 tests/t4_questions.json, 새 검증 = tests/t4_holdout.json)")
    t4.add_argument("--no-all", action="store_true", help="bm25_all(남은 대화 전부 BM25 참고) 생략")
    t4.add_argument("--tag", default="", help="보고서 파일 이름 꼬리표")
    t4.add_argument("--no-cache", action="store_true", help="질문 넓히기 캐시를 안 쓰고 새로 받음(haiku 호출, 흔들림 측정)")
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
        if args.source == "conv":
            from . import conv
            if args.rerank:
                rs = conv.rerank(args.query, conv.search(args.query, max(args.k, 20), mode=args.mode))[:args.k]
            elif args.plain or args.mode != "hybrid":
                rs = conv.search(args.query, args.k, mode=args.mode)
            else:  # 기본: 질문 넓히기 → 혼합 검색 RRF. --ce 를 줄 때만 상위 40 교차 재정렬(서버는 검색 뒤 내림)
                rs = conv.deep_search(args.query, args.k, expand_q=not args.no_expand, ce=args.ce)
            for r in rs:
                print(conv.fmt(r))
        else:
            from .search import fmt, index_time, search
            rs = search(args.query, args.k, args.axis, mode=args.mode)
            print("(문서 색인 %s · 기록 줄은 행마다 갱신 시각)" % (index_time() or "?"))
            for r in rs:
                print(fmt(r))
        if not rs:
            print("(결과 없음)")
    elif args.cmd == "conv-index":
        from . import conv
        if not args.estimate:
            m = conv.build(days=args.days or None)
            print("대화 %(files)d개 파일 · 메시지 %(messages)d · 조각 %(pieces)d · %(sec).1fs · 색인 %(built_at)s" % m)
        e = conv.estimate(rate=args.rate)
        print("임베딩 필요 조각 %d / 전체 %d · 초당 %.1f 기준 약 %.0f분" % (e["need"], e["pieces"], e["rate"], e["sec"] / 60))
        if args.embed:
            r = conv.embed_sync(log=print)
            print("임베딩 신규 %(new)d · 재사용 %(reused)d · %(sec).1fs" % r)
    elif args.cmd == "reranker":
        from . import conv
        cfg = load_config()
        if args.action == "start":
            print("재정렬 서버 %s" % ("준비됨" if conv.ce_server_start(cfg) else "못 띄움(모델 파일·llama-server 확인)"))
        elif args.action == "stop":
            print("재정렬 서버 %s" % ("내림" if conv.ce_server_stop() else "떠 있지 않음"))
        else:
            print("재정렬 서버 %s · %s" % ("떠 있음" if conv.ce_alive(conv.ce_cfg(cfg)) else "꺼짐", conv.ce_cfg(cfg)["url"]))
    elif args.cmd == "t4":
        from . import t4
        rep, md = t4.run(modes=tuple(args.modes.split(",")), qpath=args.qs, with_all=not args.no_all, tag=args.tag, no_cache=args.no_cache)
        print(md)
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
