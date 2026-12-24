import argparse
import sys
import json

from . import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brain", description="세컨드 브레인 CLI")
    sp = ap.add_subparsers(dest="cmd", required=True)
    ix = sp.add_parser("index", help="문서 색인 (data/documents-<세대>/ 의 index.json, chunks.jsonl, INDEX.md)")
    ix.add_argument("--embed", action="store_true", help="임베딩도 증분 갱신(ollama bge-m3)")
    s = sp.add_parser("search", help="하이브리드(BM25+임베딩 RRF) 검색")
    s.add_argument("--mode", choices=["bm25", "vec", "hybrid"], default="hybrid")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument('--no-related', action='store_true')
    s.add_argument('--json', action='store_true')
    rel = sp.add_parser('related', help='결정·문서에서 관련 기록·문서·대화 이어 보기')
    rel.add_argument('seed')
    rel.add_argument('-k', type=int, default=6)
    rel.add_argument('--json', action='store_true')
    s.add_argument("--axis", help="축 거르기(기록 = 로컬 결정·할 일·지식 원본만)")
    s.add_argument("--include-closed", action="store_true", help="docs: 현재 DB에 보존된 비활성 기록·옛 본문도 검색")
    s.add_argument("--source", choices=["docs", "conv"], default="docs", help="conv = 대화 원문(메시지 단위)")
    s.add_argument("--plain", action="store_true", help="conv: --mode 그대로 검색(주입 훅·시험용)")
    s.add_argument("--ce", action="store_true", help="conv: 로컬 교차 재정렬(bge-reranker-v2-m3)도 쓴다 — 서버를 띄웠다 검색 뒤 내림(기본 꺼짐)")
    em = sp.add_parser("embed", help="문서·현재 기록 임베딩 증분 갱신")
    em.add_argument("--records-only", action="store_true", help="현재 기록 전용 저장소만 전체 대조·증분 변환")
    em.add_argument("--all", action="store_true", help="문서 v2 대기분을 16개 배치로 끝까지 변환")
    caudit = sp.add_parser("chunk-audit", help="허가된 문서의 잘림 읽기 전용 측정")
    caudit.add_argument("--json", action="store_true")
    caudit.add_argument('--split-version', type=int, choices=[1, 2], default=1)
    caudit.add_argument("--paths", nargs="+", help="읽기 허가된 문서 경로")
    caudit.add_argument("--store", nargs=2, metavar=("VECTORS", "MANIFEST"), help="비교할 기존 벡터·manifest 경로(읽기 전용)")
    rsv = sp.add_parser("reranker", help="로컬 교차 재정렬 서버(llama-server, bge-reranker-v2-m3) start|stop|status")
    rsv.add_argument("action", choices=["start", "stop", "status"])
    ci = sp.add_parser("conv-index", help="대화 원문 색인(메시지 단위 BM25). --embed 는 bge-m3(무거움)")
    ci.add_argument("--days", type=int, default=30, help="최근 N일(0 = 남아 있는 전부)")
    ci.add_argument("--embed", action="store_true", help="bge-m3 임베딩까지(오래 걸림)")
    ci.add_argument("--estimate", action="store_true", help="임베딩 조각 수·예상 시간만")
    ci.add_argument("--rate", type=float, default=5.0)
    ca = sp.add_parser("claude-app-docs", help="claude.ai 프로젝트·메모리를 Markdown 문서로 내보내기")
    ca.add_argument("export_dir")
    ca.add_argument("out_dir")
    t4 = sp.add_parser("t4", help="검색 시험(기본 조정셋과 보류셋 비교)")
    t4.add_argument("--modes", default="rg,bm25", help="rg,bm25,vec,hybrid,ce")
    t4.add_argument("--qs", help="지정한 질문셋만 평가")
    t4.add_argument("--no-all", action="store_true", help="bm25_all(남은 대화 전부 BM25 참고) 생략")
    t4.add_argument("--tag", default="", help="보고서 파일 이름 꼬리표")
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
    if args.cmd == "search" and args.source == "conv" and args.include_closed:
        ap.error("--include-closed는 docs 기록 검색에만 적용할 수 있습니다")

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
            if args.plain or args.mode != "hybrid":
                rs = conv.search(args.query, args.k, mode=args.mode)
            else:  # 기본: 혼합 검색 RRF. --ce 를 줄 때만 상위 40 교차 재정렬(서버는 검색 뒤 내림)
                rs = conv.deep_search(args.query, args.k, ce=args.ce)
            if not args.json:
                for r in rs:
                    print(conv.fmt(r))
        else:
            from .search import fmt, index_time, search
            rs = search(args.query, args.k, args.axis, mode=args.mode, include_closed=args.include_closed)
            if not args.no_related and not args.include_closed:
                try:
                    from .related import annotate
                    rs = annotate(rs)
                except Exception as error:
                    detail = " ".join(str(error).splitlines())
                    print("관련 보기 생략: %s · %s" % (type(error).__name__, detail), file=sys.stderr)
            if not args.json:
                print("(문서 색인 %s · 기록 줄은 행마다 갱신 시각)" % (index_time() or "?"))
                for r in rs:
                    print(fmt(r))
        if args.json:
            print(json.dumps(rs, ensure_ascii=False))
        else:
            if not rs:
                print("(결과 없음)")
            paths = list(dict.fromkeys(r['via'] for r in rs if r.get('via')))
            if args.mode == 'vec' and 'vec' in paths:
                from .related import SIMILARITY_THRESHOLD
                vectors = [r for r in rs if r.get('via') == 'vec']
                if args.source == 'conv':
                    from .conv import OWNER_BOOST
                    low = all(
                        r['score'] < SIMILARITY_THRESHOLD * (
                            OWNER_BOOST if r['role'] == 'user' and r.get('source') != 'claude_app' else 1.0)
                        for r in vectors
                    )
                else:
                    low = max(r['score'] for r in vectors) < SIMILARITY_THRESHOLD
                if low:
                    print("(유사도 낮음)")
            print("(via: %s)" % (", ".join(paths) or "없음"))
    elif args.cmd == 'related':
        from .related import related, fmt_related
        try:
            rs, reason = related(args.seed, args.k, return_reason=True)
        except ValueError as error:
            ap.error(str(error))
        print(json.dumps(dict(related=rs, reason=reason), ensure_ascii=False) if args.json else fmt_related(rs, reason))
    elif args.cmd == "claude-app-docs":
        from .claude_app import export_docs
        paths = export_docs(args.export_dir, args.out_dir)
        print("문서 %d개 · %s" % (len(paths), args.out_dir))
    elif args.cmd == "conv-index":
        from . import conv
        if not args.estimate:
            m = conv.build(days=args.days or None)
            print("대화 %(files)d개 파일 · 메시지 %(messages)d · 조각 %(pieces)d · %(sec).1fs · 색인 %(built_at)s" % m)
            if m.get("unreadable"):
                print("못 읽은 파일 %d개 — 이전 색인을 유지하고 다음 낮 갱신이 다시 읽는다" % m["unreadable"])
        e = conv.estimate(rate=args.rate)
        print("임베딩 필요 조각 %d / 전체 %d · 초당 %.1f 기준 약 %.0f분" % (e["need"], e["pieces"], e["rate"], e["sec"] / 60))
        if args.embed:
            r = conv.embed_sync(log=print)
            print("임베딩 신규 %(new)d · 재사용 %(reused)d · %(sec).1fs" % r)
    elif args.cmd == "reranker":
        from . import conv
        cfg = load_config()
        if args.action == "start":
            print("재정렬 서버 %s" % ("준비됨" if conv.ce_saved_server('start', cfg) else "못 띄움(모델 파일·llama-server 확인)"))
        elif args.action == "stop":
            print("재정렬 서버 %s" % ("종료 신호 보냄" if conv.ce_saved_server('stop', cfg)
                                      else "중단하지 않음(시작 기록의 프로세스 식별 또는 종료 권한 확인 실패)"))
        else:
            print("재정렬 서버 %s · %s" % ("떠 있음" if conv.ce_alive(conv.ce_cfg(cfg)) else "꺼짐", conv.ce_cfg(cfg)["url"]))
    elif args.cmd == "t4":
        from . import t4
        rep, md = t4.run(modes=tuple(args.modes.split(",")), qpath=args.qs, with_all=not args.no_all, tag=args.tag)
        print(md)
    elif args.cmd == "chunk-audit":
        from .chunk_audit import dry_run
        try:
            store = None
            if args.store:
                from .embed import load_store
                store = load_store(*args.store)
                if store is None:
                    raise ValueError("비교 저장소를 정상적으로 읽지 못함")
            result = dry_run(paths=args.paths, store=store, split_version=args.split_version)
        except (OSError, ValueError) as e:
            ap.error(str(e))
        print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
    elif args.cmd == "embed":
        from .embed import sync
        from .search import load_chunks
        from .indexer import index_lock
        cfg = load_config()
        if not args.records_only:
            with index_lock() as got:
                if not got:
                    return 0
                chunks = [c for c in load_chunks() if not c["path"].startswith("rec:")]
                if cfg.get('splitter_version', 1) == 2:
                    from .indexer import embed_documents
                    r = embed_documents(cfg, log=print, all_pending=args.all)
                else:
                    r = sync(chunks, cfg, log=print)
            print("임베딩 신규 %(new)d · 재사용 %(reused)d · %(dim)d차원 · %(sec).1fs" % r)
            if r.get('pending'):
                print('문서 미처리 고유 입력 %d · brain embed로 다음 회차' % r['pending'])
        from .record.vectors import options, sync_database
        if options(cfg)["vectors"]:
            r = sync_database(cfg, log=print)
            print("기록 %(chunks)d행 · 임베딩 신규 %(new)d · 재사용 %(reused)d · %(dim)d차원 · %(sec).1fs" % r)
    elif args.cmd == "eval":
        from .evalset import evaluate
        from .llm import BudgetBlocked
        try:
            t, n = evaluate(args.regen)
        except BudgetBlocked as e:
            ap.error(str(e))
        print("질문 %d개\n%s" % (n, t))
    elif args.cmd == "dupes":
        from .dupes import run
        gs = run()
        print("묶음 %d개 → data/dupes.md" % len(gs))
    elif args.cmd == "promote":
        from .llm import BudgetBlocked
        from .promote import run
        try:
            n = run(args.min_dirs, args.limit)
        except BudgetBlocked as e:
            ap.error(str(e))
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
        from .llm import LLM_DISABLED
        if not (args.transcript or args.latest):
            ap.error("--transcript 또는 --latest 필요")
        record = load_config().get("record", {})
        if not record.get("llm_extract", False):
            print(LLM_DISABLED, file=sys.stderr)
            return 0
        t = args.transcript or (latest_transcript(record=record) if args.latest else None)
        if not t:
            ap.error("최근 트랜스크립트를 찾지 못했습니다. --transcript로 직접 지정하세요.")
        return run(t, args.since, args.max_items)
    return 0


if __name__ == "__main__":
    sys.exit(main())
