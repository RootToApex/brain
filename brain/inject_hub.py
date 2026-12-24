"""주입 후보 W가 쓰는 별도 벡터를 만들고(build), 관련 결정 주입에 걸리는 시간을 잰다(latency). 모델 서버를 스스로 켜지 않는다."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import time

from . import load_config
from .inject_eval import grid_settings, load_questions, percentile, setting_config, validate_setting
from .record import cfg as record_cfg
from .record.hooks import relevant
from .record.vectors import projection_config, sync_database


def measure(cfg, questions, repeat, *, embed_fn=None, post=None, clock=time.monotonic):
    """DB 연결·현재 풀·BM25·임베딩·CE·최종 선택을 포함한다. fake도 주입 가능."""
    samples = []
    for n in range(repeat):
        q = questions[n % len(questions)]
        start = clock()
        con = sqlite3.connect('file:%s?mode=ro' % os.path.expanduser(cfg['record']['db']), uri=True)
        try:
            con.row_factory = sqlite3.Row
            audit = {}
            hits = relevant(con, cfg['record'], q['q'], cfg=cfg, embed_fn=embed_fn, post=post, audit=audit,
                            clock=clock, deadline=start + min(1.0, cfg['record'].get('inject_deadline_sec', 1.0)))
        finally:
            con.close()
        samples.append(dict(id=q['id'], sec=clock() - start, ce_sec=audit.get('ce_sec'),
                            stage=audit.get('stage'), ids=[hit[0] for hit in hits],
                            fallback=audit.get('fallback'), ce_fallback=audit.get('ce_fallback'),
                            reason=audit.get('reason'), ce_reason=audit.get('ce_reason'),
                            pool_cache=audit.get('pool_cache')))
    values = [s['sec'] for s in samples]
    warm = values[1:]
    return dict(scope='실제 relevant: DB 연결부터 최종 선택까지; 프로세스 시작 제외, 요청 중 모델 로딩 대기 포함',
                count=len(samples), first_sec=values[0],
                p50=percentile(values, .5), p95=percentile(values, .95),
                warm_p50=percentile(warm, .5), warm_p95=percentile(warm, .95),
                ce_p50=percentile([s['ce_sec'] for s in samples if s['ce_sec'] is not None], .5),
                ce_p95=percentile([s['ce_sec'] for s in samples if s['ce_sec'] is not None], .95),
                fallback_count=sum(bool(s['fallback'] or s['ce_fallback']) for s in samples), samples=samples)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['build', 'latency'])
    ap.add_argument('--projection-dir', required=True)
    ap.add_argument('--config', help='후보 W의 설정 하나를 담은 JSON. latency에서 필요')
    ap.add_argument('--grid', help='후보 W의 설정 여러 개를 담은 JSON. 설정마다 --repeat번 잰다')
    ap.add_argument('--questions', help='latency용 조정 문항')
    ap.add_argument('--repeat', type=int, default=200)
    args = ap.parse_args(argv)
    cfg = dict(load_config(), record=record_cfg())
    cfg['record']['projection_vector_dir'] = args.projection_dir
    pcfg = projection_config(cfg)  # 동일한 full-v1 경로면 읽기/쓰기 전에 중단한다.
    if args.action == 'build':
        if cfg.get('embed', {}).get('model', 'bge-m3') != 'bge-m3':
            ap.error('허브 생성은 ollama bge-m3 설정 필요')
        result = sync_database(pcfg)
    else:
        if bool(args.config) == bool(args.grid) or not args.questions or args.repeat <= 0:
            ap.error('latency는 --config/--grid 중 하나, --questions, 양의 --repeat 필요')
        settings = grid_settings(json.loads(Path(args.grid).read_text())) if args.grid else \
                   [validate_setting(json.loads(Path(args.config).read_text()))]
        if any(s['candidate'] != 'W' for s in settings):
            ap.error('W 설정 필요')
        questions = load_questions(args.questions)
        result = dict(measurements=[dict(setting=s, **measure(setting_config(cfg, s), questions, args.repeat))
                                    for s in settings])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
