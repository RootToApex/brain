"""셋째 묶음 회귀 시험. 시험 DB와 가짜 외부 호출만 사용한다."""
import contextlib
import io
import json
import os
import shutil
from pathlib import Path
import subprocess
from unittest import mock

import tests
from tests.test_record import Base, line, mkdec, write_tr

from brain import maintain, record
from brain.record import __main__ as cli
from brain.record import collect, importer, local, policy, review, rows, semantic, status, worker
from brain.record.db import meta_get, meta_set, stage_err
from brain.record.search_text import options as search_options


class TRecordR3(Base):
    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, 'cfg', return_value=self.c), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_12_unknown_recall_axis(self):
        code, out, err = self.cli('recall', 'ACMEA', '검색어')
        self.assertEqual(code, 2)
        self.assertIn('모르는 축', err)
        self.assertIn('ACMEA', err)
        for axis in ('ACME', '전역', '미정'):
            self.assertIn(axis, err)
            self.assertEqual(self.cli('recall', axis)[0], 0)
        self.assertNotIn('일치 없음', out)

    def test_14_invalid_segment_lists(self):
        with mock.patch.object(worker, 'acquire', side_effect=AssertionError('잘못된 목록은 잠그지 않음')):
            for command in ('unblock', 'reextract'):
                for spec in ('3-', 'a', '3-1-2', '3-1', '', '0', '1,,3'):
                    with self.subTest(command=command, spec=spec):
                        code, _, err = self.cli(command, spec, '--reason', '시험')
                        self.assertEqual(code, 2)
                        self.assertIn('1-3,5', err)
        self.assertEqual(cli._seg_ids('1-3, 5'), [1, 2, 3, 5])

    def test_15_deep_merge_and_effective_settings(self):
        conf = {'record': {'inject_mode': 'semantic', 'search_text': {'model': 'fixture'}}}
        with mock.patch.dict(os.environ, {'BRAIN_REC_CONFIG': ''}), \
                mock.patch.object(record, 'load_config', return_value=conf):
            before = json.loads(json.dumps(record.DEFAULTS))
            before.update(conf.get('record', {}))
            for key in ('db', 'lock', 'log', 'projects_glob', 'allowlist', 'approval_signals'):
                before[key] = os.path.expanduser(before[key])
            before['config_git']['dir'] = os.path.expanduser(before['config_git']['dir'])
            after = record.cfg()
            before['search_text'] = search_options(before)
            after['search_text'] = search_options(after)
            self.assertEqual(before, after)

        override = Path(self.tmp) / 'override.json'
        override.write_text(json.dumps({'backup': {'keep': {'week': 123}}, 'config_git': {'window_min': 20}}))
        with mock.patch.object(record, 'load_config', return_value={'record': {
                'backup': {'keep': {'day': 42}}, 'config_git': {'window_min': 10}}}), \
                mock.patch.dict(os.environ, {'BRAIN_REC_CONFIG': str(override)}):
            merged = record.cfg()
        self.assertEqual(merged['backup']['keep'], dict(record.DEFAULTS['backup']['keep'], day=42, week=123))
        self.assertEqual(merged['backup']['dir'], record.DEFAULTS['backup']['dir'])
        self.assertEqual(merged['config_git']['window_min'], 20)

    def record_owner_decision(self, quote):
        return self.cli('rec', '결정', '--axis', 'ACME', '--title', '새 결정', '--content', '새 방식',
                        '--evidence', '시험 근거', '--decider', '오너', '--quote', quote,
                        '--session', 'S1', '--message-uuid', 'owner', '--no-wake')

    def test_19_held_transition_in_rec_and_confirm(self):
        self.c['inject_mode'] = ''
        write_tr(self.tmp, 'S1.jsonl', [line('owner', 'user', '이렇게 하기로 결정')])
        self.collect_all()
        mkdec(self.con, 'DEC-1', {'제목': '확정할 결정', '상태': '미확정'})
        with mock.patch.object(rows, 'make_valid', return_value={'ok': True, 'moved': ('DEC-7', None)}) as make_valid:
            rec = self.record_owner_decision('이렇게 하기로 결정')
            confirm = self.cli('confirm', 'DEC-1', '--decider', '허브', '--evidence', '시험')
        self.assertEqual(make_valid.call_count, 2)
        for code, out, _ in (rec, confirm):
            self.assertEqual(code, 0)
            self.assertIn('옛 행 DEC-7 전이 보류', out)
            self.assertNotIn('→ None', out)

    def test_20_worker_lock_and_current_stage_failure(self):
        args = ('worker', '--no-sync', '--no-send', '--no-extract')
        with mock.patch.object(worker, 'acquire', side_effect=worker.Locked()):
            self.assertEqual(self.cli(*args)[0], 3)
        self.c.update(llm_extract=False, semantic_tick=False)
        stage_err(self.con, '지난 단계', '시험', '이전 회차 오류')
        self.con.execute("UPDATE worker_state SET last_err='2000-01-01T00:00:00.000Z'")
        with mock.patch('brain.record.cfggit.run', return_value={}), \
                mock.patch.object(collect, 'segment', return_value=0), \
                mock.patch.object(collect, 'collect', return_value=(0, 0, [])) as collect_rows:
            self.assertEqual(self.cli(*args)[0], 0)
            collect_rows.side_effect = RuntimeError('수집 실패')
            self.assertEqual(self.cli(*args)[0], 1)
            collect_rows.side_effect = None
            collect_rows.return_value = (0, 1, ['시험'])
            self.assertEqual(self.cli(*args)[0], 1)
        with mock.patch.object(worker, 'run', return_value={'rows': {'검사 거부': 1}}):
            self.assertEqual(self.cli(*args)[0], 1)

    def test_20_review_and_semantic_failure_codes(self):
        for result, expected in (({'error': '실패'}, 1), ({'pending': {'fail': 1}}, 1),
                                 ({'publish_queue': {'대상 거부': 1}}, 1),
                                 ({'skip': '작업자가 돌고 있음 — 이번 검토는 건너뜀(다음 실행에서)'}, 3),
                                 ({'skip': '구독 인증 아님 — 모델 호출 안 함'}, 1),
                                 ({'budget': '사용량 예산'}, 1), ({'skip': '전체 추출 꺼짐(설정)'}, 0), ({}, 0)):
            with self.subTest(review=result), mock.patch.object(review, 'run', return_value=result):
                self.assertEqual(self.cli('review')[0], expected)
        for result, expected in (({'error': 'TimeoutError'}, 1), ({'reason': 'locked'}, 3),
                                 ({'reason': 'interval'}, 0), ({'new': 1}, 0)):
            with self.subTest(semantic=result), mock.patch.object(semantic, 'tick', return_value=result):
                self.assertEqual(self.cli('semantic-tick')[0], expected)
        with mock.patch.object(review, 'run', side_effect=RuntimeError()):
            self.assertEqual(self.cli('review')[0], 1)

    def test_21_reclassify_reads_after_acquiring_lock(self):
        source = '<bash-stdout>출력</bash-stdout>'
        path = write_tr(self.tmp, 'S1.jsonl', [line('late', 'user', source)])
        lock = worker.acquire

        def acquire_after_collect(c):
            units = json.dumps([{'uuid': 'late', 'role': 'user'}])
            self.con.execute("INSERT INTO segments(id, session_id, units, context, status) VALUES(1,'S1',?,'[]','대기')", (units,))
            self.con.execute("INSERT INTO messages(uuid,file,line,session_id,role,text,seg_id) VALUES('late',?,0,'S1','user',?,1)",
                             (path, source))
            return lock(c)

        with mock.patch.object(worker, 'acquire', side_effect=acquire_after_collect):
            self.assertEqual(self.cli('reclassify', '--apply')[0], 0)
        self.assertEqual(self.con.execute("SELECT role FROM messages").fetchone()[0], 'shell')
        self.assertEqual(json.loads(self.con.execute("SELECT units FROM segments").fetchone()[0])[0]['role'], 'shell')

    def test_22_rec_ignores_non_object_transcript_lines(self):
        write_tr(self.tmp, 'S1.jsonl', ['[]\n', line('proposal', 'assistant', '시험 제안'), 'null\n',
                                       line('owner', 'user', '좋습니다'), '"문자열"\n'])
        got = rows.rec_proposal(self.con, self.c, 'S1', 'owner', 'proposal')
        self.assertEqual(got['uuid'], 'proposal')
        self.assertEqual(self.record_owner_decision('좋습니다')[0], 0)

    def test_22_context_skips_non_object_transcript_lines(self):
        path = write_tr(self.tmp, 'S1.jsonl', ['[]\n', line('owner', 'user', '좋습니다')])
        self.con.execute("INSERT INTO messages(uuid,file,line,session_id,role,text) VALUES('owner',?,3,'S1','user','좋습니다')",
                         (path,))
        mkdec(self.con, 'DEC-1', {'제목': '시험', '근거': '메시지 owner', '상태': '유효'})
        code, out, err = self.cli('context', 'DEC-1')
        self.assertEqual(code, 0)
        self.assertIn('좋습니다', out)
        self.assertEqual(err, '')

    def test_24_import_skips_rows_without_display_number(self):
        valid = {'url': 'https://example.test/' + '1' * 32, '표시 ID': '4', '제목': '보존'}
        invalid = {'url': 'https://example.test/' + '2' * 32, '표시 ID': '없음', '제목': '제외'}
        data = {'decision': ([invalid, valid], True), 'todo': ([], True), 'knowledge': ([], True)}
        keep, skipped, idmap = importer.plan(data)
        result = importer.apply(self.con, keep, idmap)
        self.assertEqual(result['rows'], 1)
        self.assertEqual(skipped['표시 ID 숫자 없음'], 1)
        self.assertEqual(local.get(self.con, 'DEC-4')['title'], '보존')
        self.assertTrue(importer.verify(self.con, data, keep, idmap)['ok'])

    def test_25_blog_collision_preserves_published_key(self):
        for folder in ('초안', '완성'):
            path = Path(self.tmp) / folder / '글.md'
            path.parent.mkdir()
            path.write_text(folder, encoding='utf-8')
        self.c['blog'] = {'enabled': True, 'globs': [os.path.join(self.tmp, '*', '*.md')]}
        meta_set(self.con, 'blog:글_page_id', 'published-page')
        meta_set(self.con, 'blog:글_src_hash', 'published-hash')
        with mock.patch('brain.record.usage.gate', return_value=(True, '시험')), \
                mock.patch.object(policy, 'owner_edited', return_value=(None, {})) as owner_edited, \
                mock.patch('brain.record.send.copy_upsert', side_effect=AssertionError('충돌한 사본 쓰기')):
            result = policy.run_all(self.con, self.c, [], [])
        owner_edited.assert_not_called()
        for marker in ('충돌', '초안', '완성'):
            self.assertIn(marker, result['blog:글']['error'])
        self.assertEqual(meta_get(self.con, 'blog:글_page_id'), 'published-page')
        self.assertEqual(meta_get(self.con, 'blog:글_src_hash'), 'published-hash')
        (Path(self.tmp) / '초안' / '글.md').unlink()
        self.assertEqual([(sp['key'], sp['record_key']) for sp in policy.pending(self.con, self.c)],
                         [('blog:글', 'blog:글')])

    def test_27_review_handles_null_time_and_file(self):
        self.con.execute("INSERT INTO captures(path, answer_text) VALUES('승인 신호', '확인')")
        self.con.execute("INSERT INTO segments(id, status) VALUES(17, '실패')")
        code, path, _ = self.cli('review', '--no-model')
        self.assertEqual(code, 0)
        report = Path(path.strip()).read_text(encoding='utf-8')
        self.assertIn('승인 신호', report)
        self.assertIn('구간 17', report)

    def test_28_wrappers_follow_links_and_keep_caller_directory(self):
        bin_dir = Path(record.ROOT).resolve() / 'bin'
        physical_link_dir = Path(self.tmp) / 'nested' / 'links'
        physical_link_dir.mkdir(parents=True)
        link_dir = Path(self.tmp) / 'links'
        # 호출 경로의 상위 폴더가 다른 깊이의 물리 경로를 가리키게 한다.
        link_dir.symlink_to(physical_link_dir, target_is_directory=True)
        relative_base = link_dir.resolve()
        for name, marker in (('brain-rec', 'semantic-tick'), ('rec', '--title'), ('recall', '--closed')):
            wrapper = bin_dir / name
            relative_link = link_dir / ('relative-' + name)
            relative_link.symlink_to(os.path.relpath(wrapper, relative_base))
            absolute_link = link_dir / ('absolute-' + name)
            absolute_link.symlink_to(wrapper)
            for path in (wrapper, relative_link, absolute_link):
                with self.subTest(path=path):
                    result = subprocess.run([str(path), '--help'], cwd=self.tmp, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(marker, result.stdout)
        fixture = Path(self.tmp) / 'fixture'
        fixture.mkdir()
        (fixture / 'messages.json').write_text('[]', encoding='utf-8')
        result = subprocess.run([str(bin_dir / 'brain-rec'), 'semantic-tick', '--fixture', 'fixture'],
                                cwd=self.tmp, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('pending', json.loads(result.stdout))

    def test_29_brain_cli_uses_own_root_and_caller_directory(self):
        wrapper = Path(record.ROOT).resolve() / 'bin' / 'brain'
        link = Path(self.tmp) / 'brain-link'
        link.symlink_to(wrapper)
        doc = Path(self.tmp) / 'rel.md'
        doc.write_text('# 문서\n', encoding='utf-8')
        for path in (wrapper, link):
            result = subprocess.run([str(path), 'chunk-audit', '--json', '--paths', 'rel.md'],
                                    cwd=self.tmp, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['files'], 1)
        # 사본의 래퍼는 사본의 모듈을 쓰고, 부른 폴더의 brain 폴더에 가려지지 않는다.
        copy = Path(self.tmp) / 'copy'
        (copy / 'bin').mkdir(parents=True)
        (copy / 'brain').mkdir()
        shutil.copy(wrapper, copy / 'bin' / 'brain')
        (copy / 'brain' / '__init__.py').write_text('')
        (copy / 'brain' / '__main__.py').write_text(
            'import os\ndef main():\n    print("copy", os.getcwd())\n    return 0\n')
        other = Path(self.tmp) / 'other'
        (other / 'brain').mkdir(parents=True)
        (other / 'brain' / '__init__.py').write_text('')
        (other / 'brain' / '__main__.py').write_text('def main():\n    print("WRONG")\n    return 0\n')
        (other / 'json.py').write_text('raise SystemExit("부른 폴더의 json.py 가 먼저 잡힘")\n')
        (copy / 'brain' / '__main__.py').write_text(
            'import json, os\ndef main():\n    print("copy", os.getcwd())\n    return 0\n')
        result = subprocess.run([str(copy / 'bin' / 'brain')], cwd=other, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split()[0], 'copy')
        self.assertEqual(os.path.realpath(result.stdout.split(None, 1)[1].strip()), os.path.realpath(other))

    def test_30_axis_change_and_shared_reason_parser(self):
        mkdec(self.con, 'DEC-1', {'제목': '검토 중', '상태': '미확정',
                                 '검토 사유': ' / 축 판정 안 됨 / 문서 확인 / '})
        self.assertEqual(self.cli('set-axis', 'DEC-1', 'ACME')[0], 0)
        self.assertEqual(rows.merge_reasons(' / 축 판정 안 됨 / 문서 확인 / ', '추가',
                                           drop_prefixes=('축 판정 안 됨',)), ['문서 확인', '추가'])
        self.assertEqual(local.props(local.get(self.con, 'DEC-1'))['검토 사유'], '문서 확인')

    def test_31_optional_warning_does_not_break_summary(self):
        with mock.patch.object(maintain, 'index_refresh_warning', side_effect=KeyError('embed')):
            lines = status.summary_lines(self.con, self.c, short=True)
        self.assertTrue(any('작업자:' in line for line in lines))
        self.assertTrue(any('문서 갱신' in line for line in lines))

    def test_32_base_uses_isolated_test_root(self):
        self.assertEqual(Path(self.tmp).parent, Path(tests.TEST_ROOT))
