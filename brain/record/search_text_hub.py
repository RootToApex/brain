"""허브 전용 실행 파일. 실제 DB·모델·재정렬 서버를 쓴다.

격리 사본 저장소의 루트에서 실행한다. 기본 결과에는 원문·생성문을 저장하지 않는다.
명시한 --review-out 접두어로만 sample/extra 검토 JSONL(0600)을 각각 새로 만든다.
prepare: 전체 dry-run + 자동 주입 풀에서 균등 100건 추출(고정 seed).
fill: 표본 100건과 명시한 추가 ID를 구분해 실제 채우고 사용량을 각각 남긴다.
compare: 같은 원문에서 context(전/후), search_text의 CE 점수를 표본 풀 전체에 대해 비교한다.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import sqlite3
import sys
from urllib.parse import quote

sys.path.insert(0, str(Path.cwd()))

from brain import load_config
from brain.record import cfg as record_cfg
from brain.record.db import connect
from brain.record.search_text import backfill, fingerprint, fresh, options
from brain.record.vectors import record_vector_rows


def write(path, value):
    # 원문, 인증 정보, 모델 prompt는 기록하지 않는다. ID/지문/사용량/점수만 저장한다.
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def pool(con):
    return {r['display_id']: r for r in record_vector_rows(con) if r['hook_eligible']}


def checked_selection(con, out):
    selected = json.loads((out / 'selection.json').read_text(encoding='utf-8'))
    current = pool(con)
    for did, expected in selected['fingerprints'].items():
        if did not in current or fingerprint(current[did]) != expected:
            raise ValueError('표본 추출 뒤 원문/상태 변경: ' + did + ' — 새 prepare 필요')
    return selected, current


def prepare(con, c, args):
    if (args.out / 'selection.json').exists():
        raise ValueError('기존 표본을 덮어쓰지 않는다. 기존 파일 또는 새 --out을 사용한다.')
    current = pool(con)
    if len(current) < args.sample:
        raise ValueError('자동 주입 풀 크기가 요청 표본보다 작다.')
    sample = random.Random(args.seed).sample(sorted(current), args.sample)
    missing = set(args.extra_ids) - set(current)
    if missing:
        raise ValueError('추가 ID가 자동 주입 대상에 없다: ' + ','.join(sorted(missing)))
    extra = [did for did in args.extra_ids if did not in sample]
    ids = list(dict.fromkeys(sample + extra))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / '전체_dry_run.json', backfill(con, c, dry_run=True))
    write(args.out / 'selection.json', dict(seed=args.seed, pool=len(current), sample=sample, extra=extra,
        ids=ids, fingerprints={did: fingerprint(current[did]) for did in ids}))
    print(json.dumps(dict(out=str(args.out), sample=len(sample), extra=len(extra), compare_rows=len(ids)), ensure_ascii=False))


def fill(con, c, args):
    selected, _ = checked_selection(con, args.out)
    c = dict(c, search_text=dict(options(c), enabled=True))
    review_paths = {}
    if args.review_out:
        for key in ('sample', 'extra'):
            if selected[key]:
                path = args.review_out.with_name(args.review_out.stem + '.' + key + '.jsonl')
                if path.exists():
                    raise ValueError('기존 검토 파일을 덮어쓰지 않는다: ' + str(path))
                review_paths[key] = str(path)
    rejection_counts = {}
    for key in ('sample', 'extra'):
        if not selected[key]:
            continue
        result = backfill(con, c, ids=selected[key], review_out=review_paths.get(key))
        for code, count in result['rejection_counts'].items():
            rejection_counts[code] = rejection_counts.get(code, 0) + count
        # 도중 실패해도 DB의 counters/usage_log는 남는다. 재개하면 최신 행은 건너뛴다.
        name = '%s_fill_%s.json' % (key, __import__('time').time_ns())
        write(args.out / name, result)
        if result.get('stopped') or result.get('oversized'):
            print(json.dumps(result, ensure_ascii=False))
            return 1
    print(json.dumps({'coverage': sum(fresh(r, r['props']) for did, r in pool(con).items() if did in selected['ids']),
                      'compare_rows': len(selected['ids']), 'rejection_counts': rejection_counts}, ensure_ascii=False))
    return 0


def score(query, documents, cfg, batch=16):
    from brain.record.inject_vec import _ce_scores
    result = []
    for start in range(0, len(documents), batch):
        docs = documents[start:start + batch]
        response = _ce_scores(query, docs, cfg, 120)
        scores = {int(item['index']): float(item['relevance_score']) for item in response['results']}
        if (len(response['results']) != len(docs) or set(scores) != set(range(len(docs)))
                or not all(math.isfinite(v) for v in scores.values())):
            raise ValueError('재정렬 응답 수/점수 오류')
        result.extend(scores[i] for i in range(len(docs)))
    return result


def compare(con, cfg, args):
    from brain.inject_eval import load_questions
    from brain.record.inject_vec import wide_document, wide_options
    selected, current = checked_selection(con, args.out)
    diagnostics = load_questions(str(args.diagnostics))
    wanted = set(args.question_ids)
    positive = [q for q in diagnostics if q['id'] in wanted]
    if {q['id'] for q in positive} != wanted:
        raise ValueError('요청한 진단 질문을 찾지 못했다.')
    negative = [q for q in load_questions(str(args.tuning))
                if q['label'] == 'negative' and q.get('intent') != 'history']
    if len(negative) != 10:
        raise ValueError('조정셋 일상 음성은 정확히 10건이어야 한다.')
    ids = selected['ids']
    rows = [current[did] for did in ids]
    before = copy.deepcopy(rows)
    for row in before:
        for key in ('검색 문장', '검색 문장 상태', '검색 문장 원문 지문'):
            row['props'].pop(key, None)
    labels = list(dict.fromkeys(['none'] + args.ce_axis_labels))
    documents = {}
    for name, document, pool_rows in (('before_context', 'context', before),
                                      ('after_context', 'context', rows),
                                      ('after_search_text', 'search_text', rows)):
        for label in labels:
            key = name if label == 'none' else name + '_' + label
            opt = dict(wide_options(cfg), ce_document=document, ce_max_chars=args.max_chars, ce_axis_label=label)
            documents[key] = [wide_document(r, opt, axis_hints=cfg.get('record', {}).get('axis_hints')) for r in pool_rows]
    report = dict(seed=selected['seed'], sample=len(selected['sample']), extra=selected['extra'], compare_rows=len(ids),
                  coverage=sum(fresh(r, r['props']) for r in rows), max_chars=args.max_chars,
                  ce_axis_labels=labels, questions=[])
    for q in positive + negative:
        scores = {mode: score(q['q'], docs, cfg) for mode, docs in documents.items()}
        target = {did: {mode: values[ids.index(did)] for mode, values in scores.items()}
                  for did in q['gold_any'] if did in ids}
        maxima = {mode: max(values) for mode, values in scores.items()}
        report['questions'].append(dict(id=q['id'], label=q['label'], target_scores=target,
            maxima=maxima, context_delta=maxima['after_context'] - maxima['before_context'],
            search_text_delta=maxima['after_search_text'] - maxima['before_context'],
            axis_label_deltas={name + '_' + label: maxima[name + '_' + label] - maxima[name]
                               for name in ('before_context', 'after_context', 'after_search_text')
                               for label in labels if label != 'none'},
            scores={mode: dict(zip(ids, values)) for mode, values in scores.items()}))
        write(args.out / 'CE_전후.json', report)  # 다음 질문에서 실패해도 앞 점수는 보존한다.
    print(json.dumps(dict(out=str(args.out / 'CE_전후.json'), coverage=report['coverage']), ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['prepare', 'fill', 'compare', 'build'])
    ap.add_argument('--db', required=True, help='허브가 준비한 실제 데이터 사본 DB(운영 DB 경로를 넣지 않는다)')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--sample', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1026)
    ap.add_argument('--extra-ids', nargs='*', default=[])
    ap.add_argument('--question-ids', nargs='*', default=[])
    ap.add_argument('--diagnostics', type=Path)
    ap.add_argument('--tuning', type=Path, default=Path('data/t4/evalset/tune40_v2.json'))
    ap.add_argument('--review-out', type=Path, help='허브 로컬 검토 파일 접두어(.sample/.extra.jsonl로 분리)')
    ap.add_argument('--max-chars', type=int, default=400)
    ap.add_argument('--ce-axis-labels', nargs='+', choices=['none', 'short', 'full'],
                    default=['none', 'short', 'full'])
    args = ap.parse_args(argv)
    db_path = Path(args.db).expanduser().resolve()
    if not db_path.is_file():
        ap.error('--db에는 이미 준비된 사본 DB 파일이 필요하다.')
    c = dict(record_cfg(), db=str(db_path))
    if args.action == 'fill':
        con = connect(c['db'])
    else:
        con = sqlite3.connect('file:' + quote(c['db']) + '?mode=ro', uri=True)
        con.row_factory = sqlite3.Row
    try:
        if args.action == 'prepare':
            prepare(con, c, args)
        elif args.action == 'fill':
            return fill(con, c, args)
        elif args.action == 'build':
            from brain.record.vectors import projection_config, sync_records
            c = dict(c, projection_vector_dir=str(args.out / 'projections-v3'))
            cfg = dict(load_config(), record=c)
            print(json.dumps(sync_records(con, projection_config(cfg)), ensure_ascii=False))
        else:
            if not args.diagnostics or not args.tuning or not args.question_ids:
                ap.error('compare에는 --diagnostics/--tuning/--question-ids가 필요하다.')
            compare(con, dict(load_config(), record=c), args)
    finally:
        con.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
