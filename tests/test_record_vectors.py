import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import json
import importlib.util
import io
from contextlib import redirect_stdout
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from brain import embed, search
from brain.record.db import SCHEMA
from tests.semantic_fixtures import SemanticFixture


class SearchTextTests(SemanticFixture, unittest.TestCase):
    def add(self, key='a', status='유효', body='현재 기록 본문', title='현재 기록 제목', db='decision'):
        super().add(key, status, body, title, db)
        # 실제 records처럼 props와 파생 열을 일치시킨다.
        props = {'제목': title, '상태': status, '종류': '결정', '내용': body}
        with self.con:
            self.con.execute('UPDATE records SET props=? WHERE page_id=?', (json.dumps(props), key))

    def test_contract_and_new_record_storage(self):
        from brain.record import extract, rows
        for schema in (extract.SCHEMA, extract.SCHEMA_SLIM, extract.SCHEMA_TS):
            item = schema['properties']['items']['items']
            self.assertIn('search_text', item['required'])
            self.assertEqual(item['properties']['search_text']['maxLength'], 600)
        for prompt in (extract.PROMPT, extract.PROMPT_SLIM, extract.PROMPT_TS):
            self.assertIn('search_text', prompt)
            self.assertIn('화살표', prompt)
        cand = dict(kind='지식', req_key='fake', axis='전역', quote='허브가 그림을 만든다.')
        data = dict(title='그림', content=cand['quote'], search_text=cand['quote'])
        _, props = rows.build_props(dict(search_text={'enabled': True}), cand, data, [])
        self.assertEqual(props['검색 문장'], cand['quote'])
        self.assertNotIn('검색 문장', rows.build_props({}, cand, data, [])[1])
        from brain.record import local, vectors
        data.update(symptom='그림이 없다.', cause='오너가 확인한다.', fix='허브가 그림을 만든다.')
        _, props = rows.build_props(dict(search_text={'enabled': True}), cand, data, [])
        with self.con:
            did, _ = local.create(self.con, 'knowledge', props)
        saved = vectors.project_row(local.get(self.con, did))
        from brain.record.search_text import fresh
        self.assertTrue(fresh(saved, saved['props']))

    def test_deterministic_validation(self):
        from brain.record.search_text import validate
        source = '허브가 그림 2개를 DEC-7에서 만든다. 오너가 확인한다.'
        self.assertTrue(validate(source, '허브가 그림 2개를 만든다.'))
        for bad in ('허브가 그림 3개를 만든다.', '허브가 DEC-8을 확인한다.',
                    'OpenAI가 그림을 만든다.', '철수가 그림을 만든다.',
                    '허브 = 그림', '허브 → 그림', '그림.', '가' * 601):
            with self.subTest(bad=bad):
                self.assertFalse(validate(source, bad))

    def test_paraphrase_allows_general_words_and_original_actors(self):
        from brain.record.search_text import rejection_reasons
        pairs = [
            ('허브 = 그림 제작, 오너 = 결과 확인',
             '허브가 이미지를 생성하고 오너가 산출물을 검토한다.'),
            ('허브가 그림을 만든다.', '허브는 그림을 제작하기로 결정했다.'),
            ('개발자가 오류를 고친다.', '개발자가 문제를 해결한다.'),
            ('허브가 그림을 만든다.', '허브가 이미지를 생성하는 방식을 선택한다.'),
            ('개발자가 오류를 고친다.', '개발자가 좋은 방법으로 문제를 해결한다.'),
            ('허브 = 배포 금지', '허브는 배포하지 않는다.'),
        ]
        for original, generated in pairs:
            with self.subTest(generated=generated):
                self.assertEqual(rejection_reasons(original, generated), [])

    def test_protected_facts_negation_and_actor_relations(self):
        from brain.record.search_text import rejection_reasons
        cases = [
            ('허브가 2개를 만든다.', '허브가 3개를 만든다.', 'NEW_NUMBER'),
            ('기준은 -3점이다.', '기준은 3점이다.', 'NEW_NUMBER'),
            ('2026-10-26에 배포한다.', '2026-26-10에 배포한다.', 'NEW_DATE'),
            ('DEC-7과 KNW-8을 검토한다.', 'DEC-8을 검토한다.', 'NEW_IDENTIFIER'),
            ('허브가 그림을 만든다.', 'OpenAI가 그림을 만든다.', 'NEW_IDENTIFIER'),
            ('허브가 그림을 만든다.', '철수가 그림을 만든다.', 'NEW_NAME'),
            ('허브가 그림을 만든다.', '오너가 그림을 책임진다.', 'SUBJECT_CHANGED'),
            ('오너가 도구를 사용한다.', '오너가 네이버를 사용한다.', 'NEW_NAME'),
            ('허브가 그림을 만든다.', '허브가 그림을 만들지 않는다.', 'NEGATION_CHANGED'),
            ('허브는 그림을 만들지 않는다.', '허브가 그림을 만든다.', 'NEGATION_CHANGED'),
            ('허브는 그림을 안만든다.', '허브가 그림을 만든다.', 'NEGATION_CHANGED'),
            ('허브 = 그림 제작, 오너 = 결과 확인',
             '오너가 그림을 만들고 허브가 결과를 확인한다.', 'SUBJECT_RELATION_CHANGED'),
            ('허브가 그림을 만든다. 오너가 결과를 확인한다.',
             '허브가 결과를 확인하고 오너가 그림을 만든다.', 'SUBJECT_RELATION_CHANGED'),
            ('허브가 그림을 만든다. 오너가 문서를 만든다.',
             '오너가 이미지를 제작하고 허브가 문서를 제작한다.', 'SUBJECT_RELATION_CHANGED'),
            ('허브는 그림을 만들지 않는다. 오너가 결과를 확인한다.',
             '허브가 그림을 만들고 오너는 결과를 확인하지 않는다.', 'NEGATION_CHANGED'),
        ]
        for original, generated, code in cases:
            with self.subTest(generated=generated):
                self.assertIn(code, {r['code'] for r in rejection_reasons(original, generated)})

    def test_rejection_details_and_opt_in_private_review(self):
        from brain.record import search_text
        from pathlib import Path
        self.add(body='허브가 그림을 만든다.', title='그림')
        c = dict(self.cfg['record'], search_text={'enabled': True})
        bad = '철수가 그림 99개를 만든다.'
        review = Path(self.tmp.name) / 'review.jsonl'
        model = {'items': [{'id': 'DEC-a', 'search_text': bad}]}
        with patch.object(search_text, 'guard_call'), patch.object(search_text, 'record_call'), \
             patch.object(search_text, 'quota', return_value=(True, '')), \
             patch.object(search_text, 'run_extract', return_value=(model, {})):
            result = search_text.backfill(self.con, c)
            self.assertEqual(result['rejected'], 1)
            self.assertEqual(result['rejection_counts']['NEW_NUMBER'], 1)
            detail = result['rejections'][0]
            self.assertEqual(detail['id'], 'DEC-a')
            self.assertIn('99', json.dumps(detail, ensure_ascii=False))
            self.assertNotIn(bad, json.dumps(result, ensure_ascii=False))
            self.assertFalse(review.exists())
            search_text.backfill(self.con, c, review_out=str(review))
        reviewed = json.loads(review.read_text())
        self.assertEqual(reviewed['generated'], bad)
        self.assertIn('허브가 그림을 만든다.', reviewed['source'])
        self.assertFalse(reviewed['accepted'])
        self.assertEqual(review.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            search_text.backfill(self.con, c, review_out=str(review))

    def test_review_is_not_created_for_dry_run_or_disabled(self):
        from brain.record import search_text
        from pathlib import Path
        self.add()
        review = Path(self.tmp.name) / 'review.jsonl'
        search_text.backfill(self.con, {}, dry_run=True, review_out=str(review))
        search_text.backfill(self.con, {}, review_out=str(review))
        self.assertFalse(review.exists())

    def test_hub_compare_defaults_to_tune40_v2(self):
        from brain.record import search_text_hub as hub
        from pathlib import Path
        self.add()
        # macOS의 /var → /private/var처럼 CLI가 정규화한 사본 경로도 허용한다.
        original = self.tmp.name
        alias = Path(original) / 'alias'
        alias.symlink_to(original, target_is_directory=True)
        with patch.object(hub, 'record_cfg', return_value=self.cfg['record']), \
             patch.object(hub, 'load_config', return_value=self.cfg), \
             patch.object(self.tmp, 'name', str(alias)), \
             patch.object(hub, 'compare') as compare:
            self.assertEqual(hub.main(['compare', '--db', str(alias / 'fixture.db'), '--out', original,
                                       '--diagnostics', 'fixture.json', '--question-ids', 'positive-a']), 0)
        self.assertEqual(str(compare.call_args.args[2].tuning), 'data/t4/evalset/tune40_v2.json')
        self.assertEqual(compare.call_args.args[1]['record']['db'], str(Path(original).resolve() / 'fixture.db'))

    def test_sqlite_guard_keeps_outside_paths_blocked(self):
        from tests.semantic_fixtures import ExternalAccess
        from pathlib import Path
        with self.assertRaises(ExternalAccess):
            sqlite3.connect('file:' + str(Path(self.tmp.name) / '..' / 'outside-fixture.db') + '?mode=ro', uri=True)

    def test_hub_compare_includes_axis_label_scores(self):
        from brain.record import search_text_hub as hub
        from pathlib import Path
        from types import SimpleNamespace
        self.add(body='허브가 그림을 만든다.', title='그림')
        args = SimpleNamespace(out=Path(self.tmp.name) / 'measure', sample=1, seed=17, extra_ids=[],
                               diagnostics=Path('synthetic.json'), tuning=Path('synthetic-tune.json'),
                               question_ids=['positive'], max_chars=400, ce_axis_labels=['none', 'short', 'full'])
        with redirect_stdout(io.StringIO()):
            hub.prepare(self.con, self.cfg['record'], args)
        positive = [dict(id='positive', label='positive', q='합성 질문', gold_any=['DEC-a'])]
        negative = [dict(id='negative-' + str(i), label='negative', q='합성 일상', gold_any=[]) for i in range(10)]
        with patch('brain.inject_eval.load_questions', side_effect=[positive, negative]), \
             patch.object(hub, 'score', return_value=[1.0]) as score, redirect_stdout(io.StringIO()):
            hub.compare(self.con, self.cfg, args)
        report = json.loads((args.out / 'CE_전후.json').read_text())
        self.assertEqual(report['ce_axis_labels'], ['none', 'short', 'full'])
        self.assertEqual(len(report['questions']), 11)
        self.assertEqual(len(report['questions'][0]['maxima']), 9)
        self.assertEqual(len(report['questions'][0]['axis_label_deltas']), 6)
        self.assertEqual(score.call_count, 99)

    def test_false_positives(self):
        from brain.record.search_text import rejection_reasons
        # 지어낸 최소 재현문이다.
        cases = [
            ('DEC-1', '허브', '허브 = 목록·지시문, 오너 = 이미지 생성',
             '허브가 목록과 지시문을 작성하고 오너가 이미지를 생성한다.'),
            ('DEC-2', '담당자', '담당자님에게 결과 전달', '담당자에게 결과를 전달한다.'),
            ('DEC-3', 'CPU·올리·옵션', 'CPU 옵션 올리기', 'CPU 옵션을 올리는 방법을 사용한다.'),
            ('DEC-4', 'codex', 'codex가 구현한다. 허브가 검토한다.', 'codex가 코드를 작성한다.'),
            ('KNW-5', '못', '허브는 배포를 못 한다. 오너가 확인한다.', '허브가 배포하지 못한다.'),
            ('KNW-6', '24', '24kHz 사용', '24kHz를 사용한다.'),
            ('DEC-7', '15시·값', '03-15 값 확인', '03-15시점의 값을 확인한다.'),
            ('DEC-8', '안·이유', 'B안 선택 이유', 'B안을 선택한 이유를 기록한다.'),
            ('DEC-9', '교체하', '모델 교체', '모델을 교체하는 방식을 사용한다.'),
            ('KNW-10', '1개·4개·8개', '사진 8·그림 4·빈 칸 1',
             '사진은 8개이고 그림은 4개이며 빈 칸은 1개이다.'),
            ('DEC-11', '0건', '새 경고 0', '새 경고는 0건이다.'),
            ('DEC-12', '남', '남은 범위: 오너가 확인한다.', '남은 범위는 오너가 확인한다.'),
            ('DEC-13', '정리', '허브가 기록을 정리한다.', '기록 정리는 허브가 한다.'),
        ]
        for did, token, original, generated in cases:
            with self.subTest(id=did, token=token):
                self.assertEqual(rejection_reasons(original, generated), [])
        for did in ('DEC-14', 'DEC-15', 'DEC-16'):
            text = '허브가 기록을 확인한다. ' * 4
            with self.subTest(id=did, token='TOO_MANY_SENTENCES'):
                self.assertEqual(rejection_reasons(text, text), [])

    def test_source_covers_title_current_body_and_remaining_scope(self):
        from brain.record.search_text import source
        row = dict(title='CPU', status='유효', props={'내용': 'codex가 구현한다.', '남은 범위': '담당자님 검토'})
        self.assertIn('담당자님 검토', source(row))
        row['status'] = '일부 대체'
        self.assertIn('담당자님 검토', source(row))
        self.assertNotIn('codex', source(row))

    def test_added_actors_and_missing_decider_stay_rejected(self):
        from brain.record.search_text import rejection_reasons
        cases = [
            ('DEC-17', '허브가 기록을 확인한다.', '사용자가 기록을 확인한다.', 'SUBJECT_CHANGED'),
            ('DEC-18', '오너가 모델 교체를 확정했다.', '모델 교체를 확정했다.', 'DECIDER_MISSING'),
            ('DEC-18', '오너가 모델 교체를 확정했다.', '허브가 모델 교체를 확정했다.', 'DECIDER_MISSING'),
            ('date-time', '03-15 값 확인', '15시에 값을 확인한다.', 'NEW_QUANTITY'),
            ('quantity', '그림 2개, 결과 3건', '그림 2건을 확인한다.', 'NEW_QUANTITY'),
        ]
        for did, original, generated, code in cases:
            with self.subTest(id=did):
                self.assertIn(code, {r['code'] for r in rejection_reasons(original, generated)})

    def test_axis_labels_are_deterministic_and_preserve_display(self):
        from brain.record.inject_vec import wide_document, wide_options
        from brain.record.vectors import projection_inputs
        from brain.inject_eval import validate_setting, grid_settings
        from pathlib import Path
        row = dict(title='이미지 분담', axis='backend', kind='결정', status='유효', props={'내용': '허브가 그림을 만든다.'})
        original = json.dumps(row, ensure_ascii=False)
        hints = {'backend': 'backend 서버(호출·모델)', '전역': '전역(공통 규칙)'}
        for mode, expected in (('none', ''), ('short', '[backend 서버]\n'), ('full', '[backend 서버(호출·모델)]\n')):
            cfg = {'record': {'axis_hints': hints, 'inject_w': {'ce_axis_label': mode}}}
            opt = dict(wide_options(cfg), ce_document='search_text', ce_max_chars=600)
            self.assertEqual(wide_document(row, opt, axis_hints=hints), expected + '허브가 그림을 만든다.')
            context = projection_inputs(row, ce_axis_label=mode, axis_hints=hints)['context']
            self.assertTrue(context.startswith(expected or 'backend\n'))
            opt['ce_document'] = 'context'
            self.assertEqual(wide_document(row, opt, axis_hints=hints), context)
            self.assertEqual(validate_setting({'candidate': 'W', 'ce_axis_label': mode})['ce_axis_label'], mode)
        self.assertEqual(json.dumps(row, ensure_ascii=False), original)
        for axis, hint, expected in (('전역', '전역(공통 규칙)', '[전역]'),
                                     ('미등록', '', '[미등록]')):
            row['axis'] = axis
            self.assertTrue(wide_document(row, dict(opt, ce_document='search_text', ce_axis_label='short'), axis_hints=hints).startswith(expected))
        with self.assertRaises(ValueError):
            validate_setting({'candidate': 'W', 'ce_axis_label': 'unknown'})
        grid = json.loads(Path(__file__).with_name('inject_grid_w_search_text_v3.json').read_text())
        settings = grid_settings(grid)
        self.assertEqual({s['ce_axis_label'] for s in settings}, {'none', 'short', 'full'})
        self.assertEqual({s['ce_document'] for s in settings}, {'context', 'search_text'})

    def test_hub_fill_review_paths_and_rejection_summary(self):
        from brain.record import search_text_hub as hub
        from pathlib import Path
        from types import SimpleNamespace
        self.add()
        args = SimpleNamespace(out=Path(self.tmp.name) / 'measure', sample=1, seed=17,
                               extra_ids=[], review_out=Path(self.tmp.name) / 'review.jsonl')
        c = self.cfg['record']
        with redirect_stdout(io.StringIO()):
            hub.prepare(self.con, c, args)
        output = io.StringIO()
        result = dict(rejection_counts={'NEW_NAME': 1}, rejections=[{'id': 'DEC-a', 'reasons': []}])
        with patch.object(hub, 'backfill', return_value=result) as backfill, redirect_stdout(output):
            self.assertEqual(hub.fill(self.con, c, args), 0)
        self.assertEqual(backfill.call_args.kwargs['review_out'], str(Path(self.tmp.name) / 'review.sample.jsonl'))
        self.assertEqual(json.loads(output.getvalue())['rejection_counts'], {'NEW_NAME': 1})
        saved = json.loads(next(args.out.glob('sample_fill_*.json')).read_text())
        self.assertEqual(saved['rejection_counts'], {'NEW_NAME': 1})

    def test_old_validation_version_is_not_reused(self):
        from brain.record import local, rows, search_text, vectors
        self.add(body='허브 = 그림 제작', title='그림')
        row = vectors.project_row(local.get(self.con, 'a'))
        old = search_text.properties(row, '허브가 이미지를 생성한다.')
        old.pop('검색 문장 검사판')
        row['props'].update(old)
        self.assertEqual(rows.search_sentence(row, row['props']), '허브 = 그림 제작')

    def test_missing_and_duplicate_have_row_reasons(self):
        from brain.record import search_text
        for i in range(3):
            self.add(str(i), title='그림', body='허브가 그림을 만든다.')
        model = {'items': [{'id': 'DEC-0', 'search_text': '허브가 그림을 만든다.'},
                           {'id': 'DEC-0', 'search_text': '허브가 그림을 만든다.'}]}
        with patch.object(search_text, 'guard_call'), patch.object(search_text, 'record_call'), \
             patch.object(search_text, 'quota', return_value=(True, '')), \
             patch.object(search_text, 'run_extract', return_value=(model, {})):
            result = search_text.backfill(self.con, dict(self.cfg['record'], search_text={'enabled': True}))
        self.assertEqual(result['rejected'], 3)
        self.assertEqual(result['rejection_counts'], {'DUPLICATE_ID': 1, 'MISSING_OUTPUT': 2})

    def test_partial_transition_invalidates_and_falls_back(self):
        from brain.record import local, rows, search_text, vectors
        from brain.record.inject_vec import wide_document
        self.add(body='허브가 그림을 만든다.', title='그림')
        row = vectors.project_row(local.get(self.con, 'a'))
        with self.con:
            local.update(self.con, 'a', search_text.properties(row, '허브가 그림을 만든다.'))
        fresh = vectors.project_row(local.get(self.con, 'a'))
        self.assertEqual(fresh['props']['검색 문장 상태'], '최신')
        self.assertEqual(rows.search_sentence(fresh, fresh['props']), '허브가 그림을 만든다.')
        self.add('b', body='오너가 확인한다.', title='확인')
        with self.con:
            state = rows.apply_transition(self.con, '번복', dict(partial=True, remaining_scope='오너가 확인한다.'),
                                          'b', local.get(self.con, 'a'), manual=True)
        self.assertEqual(state, '일부 대체')
        stale = vectors.project_row(local.get(self.con, 'a'))
        self.assertEqual(stale['props']['검색 문장 상태'], '갱신 필요')
        self.assertEqual(rows.search_sentence(stale, stale['props']), '남은 범위: 오너가 확인한다.')
        self.assertNotIn('허브가 그림을 만든다.', vectors.projection_inputs(stale)['context'])
        self.assertNotIn('허브가 그림을 만든다.', wide_document(stale, dict(ce_document='search_text', ce_max_chars=600)))
        self.assertEqual(json.loads(local.get(self.con, 'a')['props'])['내용'], '허브가 그림을 만든다.')

    def test_projection_and_ce_selection_preserve_display(self):
        from brain.record import local, rows, search_text, vectors
        from brain.record.inject_vec import wide_document
        self.add(body='허브 = 그림 제작', title='그림')
        row = vectors.project_row(local.get(self.con, 'a'))
        row['props'].update(search_text.properties(row, '허브가 그림을 제작한다.'))
        self.assertIn('허브가 그림을 제작한다.', vectors.projection_inputs(row)['context'])
        self.assertEqual(vectors.projection_inputs(row)['body'], '허브 = 그림 제작')
        self.assertEqual(wide_document(row, dict(ce_document='search_text', ce_max_chars=600)), '허브가 그림을 제작한다.')
        self.assertEqual(rows.shown_body(row, row['props']), '허브 = 그림 제작')
        from brain.inject_eval import validate_setting
        self.assertEqual(validate_setting({'candidate': 'W', 'ce_document': 'search_text'})['ce_document'], 'search_text')

    def test_backfill_dry_run_disabled_and_batches(self):
        from brain.record import search_text
        for i in range(3):
            self.add(str(i), title='그림', body='허브가 그림을 만든다.')
        c = dict(self.cfg['record'], search_text=dict(enabled=True, batch_size=2))
        calls = []
        def fake(prompt, schema, model, timeout):
            calls.append((prompt, model))
            payload = json.loads(prompt.split('\n입력:\n')[1])
            return {'items': [dict(id=x['id'], search_text='허브가 그림을 만든다.') for x in payload]}, {'cost': .01, 'in_tokens': 10, 'out_tokens': 5}
        with patch.object(search_text, 'run_extract', side_effect=fake), \
             patch.object(search_text, 'guard_call') as gate, \
             patch.object(search_text, 'record_call') as record:
            dry = search_text.backfill(self.con, c, dry_run=True)
            self.assertEqual(dry['targets'], 3)
            self.assertGreater(dry['input_chars'], 0)
            self.assertEqual(calls, [])
            gate.assert_not_called(); record.assert_not_called()
            self.assertTrue(search_text.backfill(self.con, dict(c, search_text={}))['disabled'])
            with patch.object(search_text, 'quota', return_value=(True, '')):
                result = search_text.backfill(self.con, c)
            self.assertEqual(result['accepted'], 3)
            self.assertEqual(len(calls), 2)
            self.assertEqual(gate.call_count, 2)
            self.assertEqual(record.call_count, 2)
            self.assertEqual(self.con.execute("SELECT n FROM counters WHERE key='extract_calls'").fetchone()[0], 2)

    def test_budget_denial_does_not_call_model(self):
        from brain.record import search_text
        from brain.record.claude import ClaudeError
        self.add()
        with patch.object(search_text, 'guard_call', side_effect=ClaudeError('사용량 예산', '상한')), \
             patch.object(search_text, 'quota', return_value=(True, '')), \
             patch.object(search_text, 'run_extract') as model:
            with self.assertRaises(ClaudeError):
                search_text.backfill(self.con, dict(self.cfg['record'], search_text={'enabled': True}))
            model.assert_not_called()

    def test_cli_dry_run_is_read_only_and_filters_ids(self):
        from brain.record import __main__ as cli
        import io
        from contextlib import redirect_stdout
        self.add()
        output = io.StringIO()
        with patch.object(cli, 'cfg', return_value=self.cfg['record']), \
             patch('brain.record.search_text.run_extract', side_effect=AssertionError('모델 금지')), \
             patch('brain.record.search_text.guard_call', side_effect=AssertionError('예산 조회 금지')), \
             redirect_stdout(output):
            self.assertEqual(cli.main(['search-text', '--dry-run', '--ids', 'DEC-a', '--limit', '1',
                                       '--review-out', os.path.join(self.tmp.name, 'dry-review.jsonl')]), 0)
        self.assertEqual(json.loads(output.getvalue())['ids'], ['DEC-a'])
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, 'dry-review.jsonl')))
        self.assertEqual(self.con.execute('SELECT COUNT(*) FROM counters').fetchone()[0], 0)

    def test_real_usage_gate_and_log_with_fake_model(self):
        from brain.record import search_text
        self.add(body='허브가 그림을 만든다.', title='그림')
        c = dict(self.cfg['record'], search_text={'enabled': True, 'hours': [0, 24]})
        def connect_fixture(path):
            self.assertEqual(path, c['db'])
            conn = sqlite3.connect(path, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn
        output = {'items': [{'id': 'DEC-a', 'search_text': '허브가 그림을 만든다.'}]}
        with patch('brain.record.db.connect', side_effect=connect_fixture), \
             patch('brain.record.usage.gate', return_value=(True, '시험')) as gate, \
             patch.object(search_text, 'run_extract', return_value=(output, {'in_tokens': 9, 'out_tokens': 4, 'cost': .01})):
            result = search_text.backfill(self.con, c)
        self.assertEqual(result['accepted'], 1)
        self.assertEqual(gate.call_count, 1)
        self.assertEqual(gate.call_args.args, (c,))
        self.assertTrue(callable(gate.call_args.kwargs['probe_fn']))
        self.assertEqual(self.con.execute('SELECT kind FROM usage_log').fetchone()[0], 'search-text')
        self.assertEqual(self.con.execute("SELECT n FROM counters WHERE key='search_text_in_tokens'").fetchone()[0], 9)

    def test_quota_length_limit_and_failed_call_accounting(self):
        from brain.record import search_text
        from brain.record.db import bump
        from brain.record import today
        self.add()
        c = dict(self.cfg['record'], search_text={'enabled': True, 'hours': [0, 24], 'nightly_calls': 1})
        with self.con:
            bump(self.con, today(), 'search_text_calls', 1)
        self.assertFalse(search_text.quota(self.con, c)[0])
        c['search_text']['nightly_calls'] = 99
        c['search_text']['weekly_calls'] = 1
        self.assertFalse(search_text.quota(self.con, c)[0])
        c['search_text']['weekly_calls'] = 99
        with patch.object(search_text, 'guard_call'), patch.object(search_text, 'record_call') as record, \
             patch.object(search_text, 'run_extract', side_effect=ValueError('가짜 실패')):
            with self.assertRaises(ValueError):
                search_text.backfill(self.con, c)
        self.assertFalse(record.call_args.kwargs['ok'])
        self.assertEqual(self.con.execute("SELECT n FROM counters WHERE key='extract_calls'").fetchone()[0], 1)
        c['search_text']['max_input_chars'] = 10
        oversized = search_text.backfill(self.con, c, dry_run=True)
        self.assertEqual(oversized['oversized'], ['DEC-a'])
        self.assertEqual(oversized['batches'], 0)

    def test_deleted_retracted_and_directly_changed_rows_fall_back(self):
        from brain.record import local, rows, search_text, vectors
        self.add(body='허브가 그림을 만든다.', title='그림')
        row = vectors.project_row(local.get(self.con, 'a'))
        with self.con:
            local.update(self.con, 'a', search_text.properties(row, '허브가 그림을 만든다.'))
        current = local.get(self.con, 'a')
        props = json.loads(current['props'])
        props['내용'] = '오너가 확인한다.'
        current['props'] = props
        self.assertEqual(rows.search_sentence(current, props), '오너가 확인한다.')
        with self.con:
            local.update(self.con, 'a', {'상태': '철회됨'})
        retired = local.get(self.con, 'a')
        self.assertEqual(json.loads(retired['props'])['검색 문장 상태'], '갱신 필요')
        self.assertIsNone(vectors.project_row(retired))

    def test_ids_sampling_rejections_and_concurrent_change(self):
        from brain.record import search_text, local
        for i in range(5):
            self.add(str(i), title='그림', body='허브가 그림을 만든다.')
        c = dict(self.cfg['record'], search_text={'enabled': True})
        one = search_text.backfill(self.con, c, dry_run=True, sample=2, seed=17)
        self.assertEqual(one['ids'], search_text.backfill(self.con, c, dry_run=True, sample=2, seed=17)['ids'])
        self.assertEqual(search_text.backfill(self.con, c, dry_run=True, ids=['DEC-0'])['ids'], ['DEC-0'])
        def fake(*args):
            with self.con:
                local.update(self.con, '0', {'내용': '오너가 확인한다.'})
            return {'items': [{'id': 'DEC-0', 'search_text': '허브가 그림을 만든다.'},
                              {'id': 'DEC-1', 'search_text': '철수가 그림 99개를 만든다.'}]}, {}
        with patch.object(search_text, 'guard_call'), patch.object(search_text, 'record_call'), \
             patch.object(search_text, 'quota', return_value=(True, '')), \
             patch.object(search_text, 'run_extract', side_effect=fake):
            result = search_text.backfill(self.con, c, ids=['DEC-0', 'DEC-1'])
        self.assertEqual(result['accepted'], 0)
        self.assertEqual(result['rejected'], 2)
        self.assertEqual(result['rejection_counts']['STALE_SOURCE'], 1)
        self.assertNotIn('검색 문장', json.loads(local.get(self.con, '1')['props']))


class ProjectionBackgroundTests(SemanticFixture, unittest.TestCase):
    def configure_w(self):
        self.cfg['record'].update(inject_candidate='W', projection_vector_dir=self.tmp.name + '/proj')

    def test_worker_syncs_both_current_stores_and_reuses_unchanged(self):
        from brain.record import vectors, worker
        self.configure_w()
        self.con.isolation_level = None  # 운영 db.connect와 같은 자동 커밋
        self.add()
        real_sync = vectors.sync_records
        def sync(con, cfg, **kwargs):
            return real_sync(con, cfg, embed_fn=self.fake, **kwargs)
        with patch('brain.load_config', return_value=self.cfg), patch.object(vectors, 'sync_records', side_effect=sync):
            result = {}; worker._sync_vectors(self.con, self.cfg['record'], result)
            self.assertGreater(result['record_projections']['new'], 0)
            self.calls.clear()
            repeated = {}; worker._sync_vectors(self.con, self.cfg['record'], repeated)
            self.assertEqual(self.calls, [])
            self.assertEqual(repeated['record_projections']['new'], 0)
            self.con.execute('UPDATE records SET title=?, props=?', ('바뀐 제목', json.dumps({'내용': '바뀐 본문'})))
            self.con.commit()
            changed = {}; worker._sync_vectors(self.con, self.cfg['record'], changed)
        rows = self.pool()[2]
        for cfg in (self.cfg, vectors.projection_config(self.cfg)):
            self.assertEqual(len(vectors.matching_rows(rows, vectors.load_record_store(cfg))), 1)
        self.assertGreater(changed['record_projections']['new'], 0)

    def test_worker_does_not_open_projection_path_when_w_is_off(self):
        from brain.record import vectors, worker
        for fields in (dict(inject_candidate='B'), dict(inject_candidate='W', inject_mode='bm25'),
                       dict(inject_candidate='W', vectors=False)):
            cfg = dict(self.cfg, record=dict(self.cfg['record'], **fields))
            with self.subTest(fields=fields), patch('brain.load_config', return_value=cfg), \
                 patch.object(vectors, 'sync_records', return_value={'new': 0}) as sync, \
                 patch.object(vectors, 'projection_config', side_effect=AssertionError('W 꺼짐')):
                result = {}; worker._sync_vectors(self.con, cfg['record'], result)
                self.assertNotIn('record_projections', result)
                self.assertNotIn('record_vectors_error', result)
                self.assertEqual(sync.call_count, 1 if cfg['record']['vectors'] else 0)

    def test_tick_shares_existing_budget_and_both_stores_converge(self):
        from brain.record import semantic, vectors
        self.configure_w()
        for i in range(20):
            self.add(str(i), title='제목 ' + str(i), body='본문 ' + str(i))
        for n in range(8):
            batches = []
            def fake(texts):
                batches.append(len(texts))
                return self.fake(texts)
            result = semantic.tick(self.cfg, messages=[], embed_fn=fake, now=1000 + n * 30,
                                   record_con=self.con, clock=lambda: 0.0)
            self.assertNotIn('error', result)
            self.assertIn('record_projections', result)
            self.assertLessEqual(result['model_calls'], 2)
            self.assertLessEqual(len(batches), 2)
            self.assertTrue(all(count <= 8 for count in batches))
            if n == 0:
                self.assertGreater(result['records']['pending'], 0)
                self.assertGreater(result['record_projections']['pending'], 0)
        rows = self.pool()[2]
        for cfg in (self.cfg, vectors.projection_config(self.cfg)):
            self.assertEqual(len(vectors.matching_rows(rows, vectors.load_record_store(cfg))), 20)
        self.calls.clear()
        result = semantic.tick(self.cfg, messages=[], embed_fn=self.fake, now=1211, record_con=self.con)
        self.assertEqual(result['reason'], 'interval')
        self.assertEqual(self.calls, [])

    def test_tick_w_off_and_pressure_skip_projection_sync(self):
        from brain.record import semantic, vectors
        self.add()
        for n, fields in enumerate((dict(inject_candidate='B'), dict(inject_candidate='W', inject_mode='bm25'),
                                    dict(inject_candidate='W', vectors=False))):
            cfg = dict(self.cfg, record=dict(self.cfg['record'], **fields))
            with self.subTest(fields=fields), \
                 patch.object(vectors, 'projection_config', side_effect=AssertionError('W 꺼짐')):
                result = semantic.tick(cfg, messages=[], embed_fn=self.fake, now=1000 + n * 30,
                                       record_con=self.con)
                self.assertNotIn('record_projections', result)
                self.assertNotIn('error', result)
        self.configure_w()
        with patch.object(vectors, 'sync_records', side_effect=AssertionError('열압력')) as sync:
            result = semantic.tick(self.cfg, messages=[], embed_fn=self.fake, now=1090,
                                   record_con=self.con, pressure=lambda: 'serious')
        sync.assert_not_called()
        self.assertEqual(result['thermal'], 'serious')

    def test_tick_projection_failure_preserves_published_generation_and_backoff(self):
        from pathlib import Path
        from brain.record import semantic, vectors
        self.configure_w()
        self.add()
        self.sync()
        pcfg = vectors.projection_config(self.cfg)
        vectors.sync_records(self.con, pcfg, embed_fn=self.fake)
        manifest = Path(vectors.store_paths(pcfg)[1])
        before = manifest.read_bytes()
        self.add('new', title='새 제목', body='새 본문')
        calls = []
        def fail_projection(texts):
            calls.append(texts)
            if len(calls) == 2:
                raise OSError('가짜 투영 장애')
            return self.fake(texts)
        result = semantic.tick(self.cfg, messages=[], embed_fn=fail_projection, now=1000,
                               record_con=self.con, clock=lambda: 0.0)
        self.assertEqual(result['error'], 'OSError')
        self.assertEqual(result['model_calls'], 2)
        self.assertGreater(result['retry_at'], 1000)
        self.assertEqual(manifest.read_bytes(), before)
        self.assertEqual(len(vectors.matching_rows(self.pool()[2], self.store())), 2)


class RecordVectorTests(unittest.TestCase):
    def test_corrupt_projection_mapping_is_not_reused_when_sync_rebuilds(self):
        from pathlib import Path
        from brain.record.vectors import projection_config, sync_records, load_record_store, store_paths
        self.add()
        self.cfg['record']['projection_vector_dir'] = self.tmp.name + '/proj'
        pcfg = projection_config(self.cfg)
        def fake(texts):
            return [[1, 0] if text == '제목' else [0, 1] for text in texts]
        sync_records(self.con, pcfg, embed_fn=fake)
        mp = Path(store_paths(pcfg)[1])
        manifest = json.loads(mp.read_text())
        manifest['hashes'][1] = manifest['hashes'][0]
        mp.write_text(json.dumps(manifest))
        self.assertIsNone(load_record_store(pcfg))
        self.assertEqual(sync_records(self.con, pcfg, embed_fn=fake)['new'], 3)
        self.assertEqual(list(load_record_store(pcfg)['vecs'][:2]), [1, 0])

    def test_projection_sync_tracks_title_axis_removal_and_manifest_corruption(self):
        from pathlib import Path
        from brain.record.vectors import projection_config, sync_records, load_record_store, store_paths
        self.add()
        self.cfg['record']['projection_vector_dir'] = self.tmp.name + '/proj'
        pcfg = projection_config(self.cfg)
        calls = []
        def fake(ts):
            calls.extend(ts)
            return [[1, 0] for _ in ts]
        sync_records(self.con, pcfg, embed_fn=fake)
        self.change(title='새 제목')
        self.assertEqual(sync_records(self.con, pcfg, embed_fn=fake)['new'], 2)
        self.change(axis='새 축')
        self.assertEqual(sync_records(self.con, pcfg, embed_fn=fake)['new'], 1)
        self.assertEqual(sync_records(self.con, pcfg, embed_fn=fake)['new'], 0)
        mp = Path(store_paths(pcfg)[1])
        manifest = json.loads(mp.read_text())
        manifest['hashes'][0] = 'mismatch'
        mp.write_text(json.dumps(manifest))
        self.assertIsNone(load_record_store(pcfg))
        sync_records(self.con, pcfg, embed_fn=fake)
        self.assertIsNotNone(load_record_store(pcfg))
        self.change(status='철회됨')
        self.assertEqual(sync_records(self.con, pcfg, embed_fn=fake)['removed'], 3)
        self.assertEqual(load_record_store(pcfg)['row_keys'], [])

    def test_projection_store_separates_hashes_and_repairs_current_body(self):
        from pathlib import Path
        from brain.record.vectors import (projection_config, load_record_store, matching_rows,
                                          record_vector_rows, repair_rows, sync_records, store_paths)
        self.add(); self.sync()
        original = Path(store_paths(self.cfg)[1]).read_bytes()
        self.cfg['record']['projection_vector_dir'] = self.tmp.name + '/proj'
        pcfg = projection_config(self.cfg)
        fake = lambda ts: [[1, 0] for _ in ts]
        sync_records(self.con, pcfg, embed_fn=fake)
        store = load_record_store(pcfg)
        self.assertEqual(store['input_version'], 'proj-v3-search-text')
        self.assertEqual(len(store['row_keys']), 3)
        self.change(props={'내용': '바뀐 본문'})
        rows = record_vector_rows(self.con)
        self.assertEqual(matching_rows(rows, store), [])
        calls = []
        def repair(ts):
            calls.extend(ts)
            return fake(ts)
        repaired = repair_rows(rows, pcfg, repair)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(matching_rows(rows, repaired)), 1)
        self.assertEqual(Path(store_paths(self.cfg)[1]).read_bytes(), original)
        with self.assertRaises(ValueError):
            projection_config(dict(self.cfg, record=dict(self.cfg['record'], projection_vector_dir=self.tmp.name)))

    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('brain.record.vectors'), '기록 현재 본문 저장소 구현 필요')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.con = sqlite3.connect(':memory:')
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)
        self.addCleanup(self.con.close)
        self.cfg = dict(recency_days=30, recency_boost=0, embed={'model': 'fake'}, record={'vectors': True, 'vector_dir': self.tmp.name})
        self.calls = []

    def add(self, key='a', db='decision', status='유효', props=None, kind='결정'):
        self.con.execute('INSERT INTO records(page_id,db,display_id,title,status,props,body,kind,updated_at) VALUES(?,?,?,?,?,?,?,?,?)',
                         (key, db, 'DEC-' + key, '제목', status, json.dumps(props or {'내용': '현재 본문'}), '원시 옛본문', kind, 'same'))
        self.con.commit()

    def change(self, key='a', **kw):
        for k, v in kw.items():
            self.con.execute('UPDATE records SET ' + k + '=? WHERE page_id=?', (json.dumps(v) if k == 'props' else v, key))
        self.con.commit()

    def sync(self):
        from brain.record.vectors import sync_records
        def fake(ts):
            self.calls.extend(ts)
            return [[1, 0] for _ in ts]
        return sync_records(self.con, self.cfg, embed_fn=fake)

    def rows(self):
        from brain.record.vectors import record_vector_rows
        return record_vector_rows(self.con, self.cfg)

    def test_targeted_repair_preserves_other_rows_cursor_and_pending(self):
        from brain.record.vectors import load_record_store, repair_rows, store_paths
        self.add(); self.add('b'); self.sync()
        self.change(props={'내용': '새 입력'})
        self.add('c', props={'내용': '등록 행'})
        self.add('d', props={'내용': '나중 행'})
        with open(store_paths(self.cfg)[1], encoding='utf-8') as f:
            manifest = json.load(f)
        pending_hashes = {r['page_id']: r['input_hash'] for r in self.rows()}
        manifest.update(cursor=17, pending=['a', 'c', 'd'],
                        pending_hashes=[pending_hashes[k] for k in ('a', 'c', 'd')])
        with open(store_paths(self.cfg)[1], 'w', encoding='utf-8') as f:
            json.dump(manifest, f)
        old = load_record_store(self.cfg)
        rows = [r for r in self.rows() if r['page_id'] in ('a', 'c')]
        calls = []
        def fake(texts):
            calls.extend(texts)
            return [[0, 1] for _ in texts]
        repaired = repair_rows(rows, self.cfg, fake, clock=lambda: 0.0, deadline=1.0)
        self.assertEqual(set(repaired['row_keys']), {'a', 'b', 'c'})
        self.assertEqual(repaired['cursor'], old['cursor'])
        self.assertEqual(repaired['pending'], ['d'])
        self.assertEqual(repaired['pending_hashes'], [pending_hashes['d']])
        self.assertEqual(len(calls), 2)
        self.assertEqual(repaired['hashes'][repaired['row_keys'].index('b')], old['hashes'][1])
        self.assertEqual(load_record_store(self.cfg)['generation'], repaired['generation'])
        with patch('brain.record.vectors.fcntl.flock', side_effect=BlockingIOError):
            self.assertIsNone(repair_rows(self.rows(), self.cfg, fake))
        self.assertEqual(len(calls), 2)

    def test_rec_repairs_only_registered_row_after_commit_and_failure_is_success(self):
        import argparse
        from brain.record import DEFAULTS, __main__ as cli
        from brain.record.db import connect
        from brain.record.vectors import load_record_store
        c = dict(DEFAULTS, **self.cfg['record'])
        c['db'] = os.path.join(self.tmp.name, 'rec.db')
        self.con = connect(c['db'])
        self.addCleanup(self.con.close)
        self.add('unrelated', props={'내용': '미처리 기존 행'})
        a = argparse.Namespace(kind='지식', title='등록 제목', content='등록 내용', evidence='합성 시험',
                               quote='', axis='미정', status=None, decider='허브', reason='', scope='',
                               alternatives='', next='', done='', related='', withdraw_reason='',
                               ktype='', remaining='', always=False, no_wake=True, session='S', message_uuid=None)
        opened = []

        def open_command_db(path):
            con = connect(path)
            self.addCleanup(con.close)
            opened.append(con)
            return con

        def fake(texts, cfg, timeout):
            self.assertFalse(opened[-1].in_transaction)
            self.assertGreater(timeout, 0)
            self.calls.extend(texts)
            return [[1, 0] for _ in texts]

        with patch.object(cli, 'connect', side_effect=open_command_db), \
             patch('brain.record.rows.last_owner', return_value=(None, None)), \
             patch('brain.record.send.allow_ids', return_value=set()), \
             patch('brain.load_config', return_value=self.cfg), \
             patch('brain.record.vectors.ollama_embed', side_effect=fake), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(cli.cmd_rec(a, c), 0)
            stored = load_record_store(self.cfg)
            self.assertIsNotNone(stored)
            self.assertEqual(len(stored['row_keys']), 1)
            self.assertNotIn('unrelated', stored['row_keys'])
            self.assertEqual(len(self.calls), 1)
            with patch('brain.record.vectors.repair_rows', side_effect=OSError('model_off')):
                a.title = '실패해도 등록'
                self.assertEqual(cli.cmd_rec(a, c), 0)
            c['vectors'] = False
            a.title = '벡터 끔'
            with patch('brain.load_config', side_effect=AssertionError('비활성 훅')) as load:
                self.assertEqual(cli.cmd_rec(a, c), 0)
                load.assert_not_called()
        self.assertEqual(self.con.execute('SELECT COUNT(*) FROM records').fetchone()[0], 4)
        for con in opened:
            with self.assertRaises(sqlite3.ProgrammingError):
                con.execute('SELECT 1')

    def test_empty_zero_dimension_store_accepts_first_1024_dimension_batch(self):
        from brain.record.vectors import load_record_store, sync_records
        self.assertEqual(self.sync()['dim'], 0)
        empty = load_record_store(self.cfg)
        self.assertEqual(empty['ids'], [])
        self.assertEqual(empty['row_keys'], [])
        self.assertEqual(empty['cursor'], 0)
        self.add()
        result = sync_records(self.con, self.cfg,
                              embed_fn=lambda ts: [[1] + [0] * 1023 for _ in ts])
        self.assertEqual(result['new'], 1)
        self.assertEqual(result['dim'], 1024)
        self.assertEqual(load_record_store(self.cfg)['dim'], 1024)
        self.change(props={'내용': '차원 불일치 확인'})
        with self.assertRaisesRegex(ValueError, '임베딩 차원 불일치'):
            self.sync()

    def test_common_defaults_use_temporary_paths(self):
        from pathlib import Path
        import brain
        from brain.record import DEFAULTS
        from brain.record.vectors import store_paths
        from brain import conv, embed
        temporary = Path(tempfile.gettempdir()).resolve()
        for path in (os.path.expanduser(DEFAULTS['vector_dir']),
                     DEFAULTS['semantic_dir'], brain.DATA, conv.CONV_DIR,
                     embed.VEC_PATH, embed.META_PATH, *store_paths({})):
            with self.subTest(path=path):
                self.assertTrue(Path(path).resolve().is_relative_to(temporary))

    def test_home_is_preserved(self):
        self.assertEqual(os.environ.get('HOME'), tests._home)
        self.assertEqual(os.path.realpath(os.path.expanduser('~')), tests.REAL_HOME)

    def test_explicit_vector_paths_are_preserved(self):
        from brain.record.vectors import store_paths
        self.assertEqual(store_paths(self.cfg),
                         (os.path.join(self.tmp.name, 'vectors.f32'),
                          os.path.join(self.tmp.name, 'manifest.json')))

    def test_protected_paths_allow_reads(self):
        for root in (tests.REAL_STATE, tests.REAL_DATA):
            with self.subTest(root=root), patch('tests._check_write') as check:
                tests._audit('open', (os.path.join(root, 'read-only'), 'r', os.O_RDONLY))
                check.assert_not_called()

    def test_real_home_and_data_writes_fail_before_touching_disk(self):
        from pathlib import Path
        from tests import REAL_DATA, REAL_STATE, RealPathWrite
        for root in (REAL_STATE, REAL_DATA):
            with self.subTest(root=root), self.assertRaises(RealPathWrite):
                Path(root, 'brain-test-must-not-be-created').write_text('blocked')

    def matches(self):
        from brain.record.vectors import load_record_store, matching_rows
        return matching_rows(self.rows(), load_record_store(self.cfg))

    def test_create_edit_and_identical_update_are_incremental(self):
        self.add()
        self.assertEqual(self.sync()['new'], 1)
        self.change(props={'내용': '수정'})
        self.assertEqual(self.sync()['new'], 1)
        self.change(status='미확정', props={'내용': '수정', '관계': '다른 행'})
        self.assertEqual(self.sync()['new'], 0)
        self.assertEqual(len(self.matches()), 1)
        from brain.record import worker
        with patch('brain.load_config', return_value=self.cfg), patch.object(embed, 'ollama_embed', side_effect=lambda ts, cfg: [[1, 0] for _ in ts]):
            result = {}
            worker._sync_vectors(self.con, self.cfg['record'], result)
            self.assertEqual(result['record_vectors']['new'], 0)
        self.con.commit()
        from brain.__main__ import main
        with patch('brain.__main__.load_config', return_value=self.cfg), patch('brain.record.vectors.sync_database', return_value=dict(chunks=1, new=0, reused=1, dim=2, sec=0)), patch('brain.indexer.index_lock', side_effect=AssertionError), redirect_stdout(io.StringIO()):
            self.assertEqual(main(['embed', '--records-only']), 0)

    def test_retire_delete_and_partial_replace_invalidate_immediately(self):
        from brain.record.rows import RETRACT_MARK
        self.add()
        self.sync()
        for status, props in [('철회됨', {'내용': '현재 본문'}), ('대체됨', {'내용': '현재 본문'}), ('유효', {'내용': '현재 본문', RETRACT_MARK: True}), ('일부 대체', {'내용': '현재 본문', '남은 범위': '새 범위'})]:
            self.change(status=status, props=props)
            self.assertEqual(self.matches(), [])
        self.sync()
        self.assertEqual(len(self.matches()), 1)
        self.con.execute('DELETE FROM records')
        self.con.commit()
        self.assertEqual(self.matches(), [])
        self.assertEqual(self.sync()['removed'], 1)

    def test_shared_hash_removes_only_retired_mapping(self):
        self.add()
        self.add('b')
        self.assertEqual(self.sync()['new'], 1)
        self.change(status='철회됨')
        self.assertEqual([r['page_id'] for r in self.matches()], ['b'])
        self.assertEqual(self.sync()['removed'], 1)

    def test_full_reconcile_catches_same_timestamp_and_missing_log(self):
        from brain.record.vectors import load_record_store
        self.add()
        self.sync()
        old = load_record_store(self.cfg)['cursor']
        self.change(props={'내용': '로그 없는 변경'})
        self.assertEqual(self.sync()['new'], 1)
        self.con.execute("INSERT INTO changelog(id,kind) VALUES(10,'synthetic')")
        self.con.commit()
        self.change(props={'내용': '또 변경'})
        with patch('brain.embed.save_store', side_effect=OSError('synthetic')):
            with self.assertRaises(OSError):
                self.sync()
        self.assertEqual(load_record_store(self.cfg)['cursor'], old)
        self.sync()
        self.assertEqual(load_record_store(self.cfg)['cursor'], 10)

    def test_hook_pool_and_general_pool_keep_existing_guards(self):
        self.add(status='미확정', props={'내용': '현재', '소급': 'yes'})
        self.add('b', kind='설정 변경', status='미확정')
        self.add('c', db='note', status='미확정', props={'내용': '현재', '소급': 'yes'})
        self.add('d', db='todo')
        rows = self.rows()
        self.assertEqual(len(rows), 3)
        self.assertEqual({r['page_id'] for r in rows if r['hook_eligible']}, {'c'})

    def test_semantic_input_has_no_display_id_or_old_scope(self):
        from brain.record.vectors import record_input
        self.add(props={'내용': '가' * 2100, '적용 범위': '범위', '남은 범위': '남음'})
        self.assertEqual(record_input(self.rows()[0]), '제목\n' + '가' * 2100 + '\n범위\n남음')
        self.change(status='일부 대체')
        self.assertEqual(record_input(self.rows()[0]), '제목\n남은 범위: 남음')

    def test_model_off_or_store_bad_preserves_latest_bm25(self):
        from brain import indexer
        from brain.record.vectors import store_paths
        self.add()
        self.sync()
        chunk = dict(path='rec:decision/a', axis='기록', start=0, end=0, heading='DEC-a 제목', mtime=0,
                     text='현재 본문', record=dict(id='DEC-a', raw_db='decision', status='유효', props={'내용': '현재 본문'}))
        with patch.object(search, 'load_chunks', return_value=[]), patch.object(indexer, 'record_chunks', return_value=[chunk]), patch.object(embed, 'load_store', return_value=None), patch.object(embed, 'query_vector', return_value=[1, 0]) as query:
            self.assertEqual(search.search('어휘가 다른 질문', cfg=self.cfg, mode='vec')[0]['via'], 'vec')
            self.assertEqual(query.call_count, 1)
            self.assertEqual(search.search('현재 본문', cfg=self.cfg, mode='vec', include_closed=True)[0]['via'], 'bm25')
            self.cfg['record']['vectors'] = False
            self.assertEqual(search.search('현재 본문', cfg=self.cfg, mode='vec')[0]['via'], 'bm25')
            self.cfg['record']['vectors'] = True
        self.change(props={'내용': '최신 검색어'})
        chunks = [dict(path='rec:decision/a', axis='기록', start=0, end=0, heading='DEC-a 제목', mtime=0, text='최신 검색어', record=dict(raw_db='decision', status='유효', props={'내용': '최신 검색어'}))]
        with patch.object(search, 'load_chunks', return_value=[]), patch.object(indexer, 'record_chunks', return_value=chunks), patch.object(embed, 'query_vector', return_value=None):
            for mode in ('vec', 'hybrid'):
                out = search.search('최신 검색어', cfg=self.cfg, mode=mode)
                self.assertEqual(out[0]['via'], 'bm25')
        vp, mp = store_paths(self.cfg)
        with open(mp, 'w') as f:
            f.write('{}')
        with patch.object(search, 'load_chunks', return_value=[]), patch.object(indexer, 'record_chunks', return_value=chunks), patch.object(embed, 'load_store', return_value=None), patch.object(embed, 'query_vector', side_effect=AssertionError):
            self.assertEqual(search.search('최신 검색어', cfg=self.cfg, mode='vec')[0]['via'], 'bm25')
        with patch.object(search, 'load_chunks', return_value=[]), patch.object(indexer, 'record_chunks', side_effect=sqlite3.OperationalError):
            with self.assertRaises(sqlite3.OperationalError):
                search.search('최신', cfg=self.cfg)
