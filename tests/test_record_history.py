"""결정 흐름: 임시 DB·원문만 사용하며 모델은 호출하지 않는다."""
import tests
import argparse
import io
import json
import os
from contextlib import redirect_stdout
from unittest import mock

from tests.test_record import Base, mkdec, line, write_tr
from tests.test_record_fix3_x import rec_ns, cand_row
from brain.record import __main__ as cli, local, rows


class HistoryTests(Base):
    def decision(self, did, title, status='유효', day='2026-10-01', **props):
        return mkdec(self.con, did, dict({'제목': title, '내용': title, '상태': status,
                     '축': 'ACME', 'date:날짜:start': day}, **props))

    def output(self, fn, **kw):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(fn(argparse.Namespace(**kw), self.c), 0)
        return out.getvalue()

    def history(self, seed):
        return self.output(cli.cmd_history, query=seed)

    def chain(self):
        self.decision('DEC-1', '앞 규칙', '대체됨', **{'대체된 결정': ['DEC-2']})
        self.decision('DEC-2', '가운데 규칙', '대체됨', day='2026-10-02',
                      **{'대체한 결정': ['DEC-1']})
        self.decision('DEC-3', '끝 규칙', day='2026-10-03', **{'대체한 결정': ['DEC-2']})

    def test_history_bidirectional_middle_seed(self):
        self.chain()
        text = self.history('DEC-2')
        self.assertLess(text.index('DEC-1'), text.index('DEC-2'))
        self.assertLess(text.index('DEC-2'), text.index('DEC-3'))
        self.assertIn('2026-10-01', text)
        self.assertIn('확정 관계 묶음', text)

    def test_history_keyword_expands_both_sides(self):
        self.chain()
        text = self.history('가운데')
        self.assertIn('앞 규칙', text)
        self.assertIn('끝 규칙', text)

    def test_history_partial_old_content_is_searchable(self):
        self.decision('DEC-1', '정책', '일부 대체', **{'내용': '특별한옛내용', '남은 범위': '서버'})
        self.assertIn('DEC-1', self.history('특별한옛내용'))

    def test_partial_and_pending(self):
        self.decision('DEC-1', '기존 정책', '일부 대체', **{'남은 범위': '서버만', '대체된 결정': ['DEC-2']})
        self.decision('DEC-2', '클라이언트 정책', day='2026-10-02', **{'대체한 결정': ['DEC-1']})
        self.decision('DEC-3', '바꾸자', '미확정', day='2026-10-03', **{'대체한 결정': ['DEC-2']})
        text = self.history('DEC-2')
        self.assertIn('서버만', text)
        self.assertIn('함께 유효', text)
        self.assertIn('바꾸자는 말 있음·미확정', text)
        self.assertIn('[미확정(오너 확인 전)]', text)
        self.assertIn('이유 미기록', text)

    def test_withdrawal_ends_without_current(self):
        self.decision('DEC-1', '옛 정책', '철회됨', **{'철회 근거': '사용 종료'})
        text = self.history('DEC-1')
        self.assertIn('[철회됨]', text)
        self.assertNotIn('현재 상태 · 묶음', text)
        self.assertIn('사용 종료', text)

    def test_history_single_pending_owner_confirmation(self):
        self.decision('DEC-1', '검토할 정책', '미확정')
        text = self.history('DEC-1')
        self.assertIn('[미확정(오너 확인 전)]', text)
        self.assertNotIn('지금 유효한 결정 없음', text)
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '미확정')

    def test_history_current_summary_only_for_confirmed_groups(self):
        self.decision('DEC-1', '기존 정책')
        self.decision('DEC-2', '변경 제안', '미확정', **{'대체한 결정': ['DEC-1']})
        self.assertNotIn('현재 상태 · 묶음', self.history('DEC-1'))
        local.update(self.con, 'DEC-1', {'대체된 결정': ['DEC-2']})
        self.assertIn('현재 상태 · 묶음 1: 유효: DEC-1', self.history('DEC-1'))
        local.update(self.con, 'DEC-1', {'상태': '대체됨'})
        text = self.history('DEC-1')
        self.assertIn('현재 상태 · 묶음 1: 미확정(오너 확인 전)', text)
        self.assertNotIn('지금 유효한 결정 없음', text)

    def test_history_row_dates_are_kst_minutes(self):
        self.decision('DEC-1', '원문 시각', **{'기록 키': 'kst'})
        cand_row(self.con, 'kst', None, {}, ts='2026-10-04T18:05:42Z')
        text = self.history('DEC-1')
        self.assertIn('- DEC-1 · 2026-10-05 03:05 [유효]', text)
        self.assertNotIn('2026-10-04T18:05:42Z', text)
        self.decision('DEC-2', '날짜만', day='2026-10-02')
        self.assertIn('- DEC-2 · 2026-10-02 [유효]', self.history('DEC-2'))
        local.update(self.con, 'DEC-2', {'date:날짜:start': None})
        self.assertIn('- DEC-2 · 시각 불명확', self.history('DEC-2'))

    def supersede_cli(self, *options):
        out = io.StringIO()
        with mock.patch.object(cli, 'cfg', return_value=self.c), redirect_stdout(out):
            result = cli.main(['supersede', 'DEC-1', '--by', 'DEC-2', '--reason', '클라이언트 변경', *options])
        return result, out.getvalue()

    def test_supersede_partial_relations_and_history(self):
        self.decision('DEC-1', '기존 정책')
        self.decision('DEC-2', '클라이언트 정책', day='2026-10-03')
        result, text = self.supersede_cli('--partial-remaining', '서버만')
        self.assertEqual(result, 0, text)
        old = local.get(self.con, 'DEC-1')
        self.assertEqual(old['status'], '일부 대체')
        p = json.loads(old['props'])
        self.assertEqual(p['남은 범위'], '서버만')
        self.assertEqual(p['대체 근거'], '클라이언트 변경')
        self.assertEqual(p['대체된 결정'], ['DEC-2'])
        self.assertEqual(json.loads(local.get(self.con, 'DEC-2')['props'])['대체한 결정'], ['DEC-1'])
        text = self.history('DEC-2')
        self.assertIn('남은 범위(유효): 서버만', text)
        self.assertIn('함께 유효: DEC-1 (남은 범위: 서버만), DEC-2', text)

    def test_supersede_partial_empty_rejected_without_changes(self):
        self.decision('DEC-1', '기존 정책')
        self.decision('DEC-2', '새 정책', day='2026-10-03')
        before = [local.get(self.con, did) for did in ('DEC-1', 'DEC-2')]
        for remaining in ('', '   '):
            with self.subTest(remaining=remaining):
                result, text = self.supersede_cli('--partial-remaining', remaining)
                self.assertEqual(result, 1, text)
                self.assertIn('남은 범위', text)
                self.assertEqual(before, [local.get(self.con, did) for did in ('DEC-1', 'DEC-2')])

    def test_supersede_partial_reverse_rejected(self):
        self.decision('DEC-1', '나중 정책', day='2026-10-05')
        self.decision('DEC-2', '과거 정책', day='2026-10-01')
        result, text = self.supersede_cli('--partial-remaining', '서버')
        self.assertEqual(result, 1, text)
        self.assertIn('뒤', text)
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '유효')
        self.assertNotIn('대체된 결정', json.loads(local.get(self.con, 'DEC-1')['props']))

    def test_supersede_partial_accumulates(self):
        self.decision('DEC-1', '기존 정책')
        self.decision('DEC-2', '클라이언트 정책', day='2026-10-03')
        self.decision('DEC-3', '서버 정책', day='2026-10-05')
        result, text = self.supersede_cli('--partial-remaining', '서버와 배치')
        self.assertEqual(result, 0, text)
        ok, text = rows.supersede(self.con, 'DEC-1', 'DEC-3', '서버 변경', partial_remaining='배치')
        self.assertTrue(ok, text)
        old = local.get(self.con, 'DEC-1')
        self.assertEqual(old['status'], '일부 대체')
        p = json.loads(old['props'])
        self.assertEqual(p['대체된 결정'], ['DEC-2', 'DEC-3'])
        self.assertEqual(p['남은 범위'], '배치')
        self.assertEqual(p['대체 근거'], '서버 변경')
        for did in ('DEC-2', 'DEC-3'):
            self.assertEqual(json.loads(local.get(self.con, did)['props'])['대체한 결정'], ['DEC-1'])

    def test_supersede_full_path_and_closed_rejection(self):
        self.decision('DEC-1', '기존 정책')
        self.decision('DEC-2', '새 정책', day='2026-10-03')
        result, text = self.supersede_cli()
        self.assertEqual(result, 0, text)
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '대체됨')
        for status in ('대체됨', '철회됨'):
            local.update(self.con, 'DEC-1', {'상태': status})
            result, text = self.supersede_cli('--partial-remaining', '서버')
            self.assertEqual(result, 1, text)
            self.assertIn('이미', text)
            self.assertEqual(local.get(self.con, 'DEC-1')['status'], status)

    def test_supersede_partial_unconfirmed_new_rejected(self):
        self.decision('DEC-1', '기존 정책')
        self.decision('DEC-2', '변경 제안', '미확정', day='2026-10-03')
        result, text = self.supersede_cli('--partial-remaining', '서버')
        self.assertEqual(result, 1, text)
        self.assertIn('유효한 결정만', text)
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '유효')

    def test_history_unlinked_closed_row_keeps_transition_reason(self):
        self.decision('DEC-1', '옛 정책', '대체됨', **{'대체 근거': '승인 후 정책 변경', '적용 범위': '서버'})
        text = self.history('DEC-1')
        for value in ('승인 후 정책 변경', '바뀌기 전', '바뀐 뒤', '서버'):
            self.assertIn(value, text)

    def test_withdrawal_candidate_is_not_current_policy(self):
        self.decision('DEC-1', '옛 정책', '철회됨', **{'대체된 결정': ['DEC-2']})
        self.decision('DEC-2', '철회 승인', day='2026-10-02', **{'대체한 결정': ['DEC-1'], '기록 키': 'withdraw'})
        cand_row(self.con, 'withdraw', None, {}, kind='철회')
        self.assertIn('지금 유효한 결정 없음', self.history('DEC-1'))

    def test_unknown_time_and_similarity_separate(self):
        self.decision('DEC-1', 'DB 정책')
        self.decision('DEC-2', 'DB 정책 제안', '미확정')
        local.update(self.con, 'DEC-1', {'date:날짜:start': None})
        text = self.history('DB 정책')
        self.assertIn('추정', text)
        self.assertIn('시각 불명확', text)

    def test_origin_candidate_time_precedes_record_date(self):
        self.decision('DEC-1', '나중', day='2026-10-01', **{'기록 키': 'later'})
        cand_row(self.con, 'later', None, {}, ts='2026-10-04T01:00:00Z')
        self.decision('DEC-2', '먼저', day='2026-10-02', **{'대체된 결정': ['DEC-1']})
        text = self.history('DEC-1')
        self.assertLess(text.index('DEC-2'), text.index('DEC-1'))
        self.assertIn('2026-10-04', text)

    def test_history_before_after_scope_decider_reason(self):
        self.chain()
        local.update(self.con, 'DEC-2', {'적용 범위': '서버', '결정자': ['오너'], '이유': '비용 감소'})
        local.update(self.con, 'DEC-1', {'대체 근거': '승인 원문'})
        text = self.history('DEC-1')
        for value in ('바뀌기 전', '바뀐 뒤', '서버', '오너', '비용 감소', '승인 원문'):
            self.assertIn(value, text)

    def test_recall_dates_previous_and_coeffective(self):
        self.chain()
        local.update(self.con, 'DEC-2', {'상태': '일부 대체', '남은 범위': '서버'})
        text = self.output(cli.cmd_recall, axis='ACME', words=[], note=False, kind='', all=False, closed=False, limit=40)
        self.assertIn('2026-10-03', text)
        self.assertIn('이전 2건 — history DEC-3', text)
        self.assertIn('함께 유효 — 확인 후보', text)
        self.assertNotIn('충돌', text)

    def test_context_byte_offsets_proposal_and_missing(self):
        raw = [line('p', 'assistant', '한글 제안 원문'), line('o', 'user', '승인합니다'), line('a', 'assistant', '후속 메시지')]
        path = write_tr(self.tmp, 'ctx.jsonl', raw)
        self.collect_all()
        self.decision('DEC-1', '승인', **{'기록 키': 'ctx'})
        cand_row(self.con, 'ctx', 'o', {}, sid='S1', a=1, b=4)
        self.con.execute("UPDATE candidates SET proposal_uuid='p',proposal_quote='한글 제안 원문' WHERE req_key='ctx'")
        anchor = self.con.execute("SELECT line FROM messages WHERE uuid='o'").fetchone()[0]
        self.assertEqual(anchor, len(raw[0].encode('utf-8')))
        text = self.output(cli.cmd_context, id='DEC-1', n=1, more=False)
        for value in ('한글 제안 원문', '승인합니다', '후속 메시지', '[1-4]', '승인 대상 제안', '#2'):
            self.assertIn(value, text)
        self.con.execute("UPDATE messages SET file=?", (path + '.missing',))
        self.assertIn('원문 없음', self.output(cli.cmd_context, id='DEC-1', n=1, more=True))

    def test_context_evidence_uuid_and_session_estimate(self):
        write_tr(self.tmp, 'ctx.jsonl', [line('owner', 'user', '원문')])
        self.collect_all()
        self.decision('DEC-1', '근거', **{'근거': '메시지 owner'})
        self.assertIn('원문', self.output(cli.cmd_context, id='DEC-1', n=0, more=False))
        local.update(self.con, 'DEC-1', {'근거': '세션 S1 · 2026-10-12'})
        self.assertIn('추정', self.output(cli.cmd_context, id='DEC-1', n=0, more=False))

    def test_context_raw_uuid_evidence(self):
        uuid = '00000000-0000-0000-0000-000000000001'
        write_tr(self.tmp, 'ctx.jsonl', [line(uuid, 'user', 'UUID로 찾은 원문')])
        self.collect_all()
        self.decision('DEC-1', '근거', **{'근거': uuid})
        self.assertIn('UUID로 찾은 원문', self.output(cli.cmd_context, id='DEC-1', n=0, more=False))

    def test_context_default_six_and_more(self):
        from brain.record.history import context
        write_tr(self.tmp, 'ctx.jsonl', [line('m%d' % i, 'user', '메시지%d' % i) for i in range(15)])
        self.collect_all()
        self.decision('DEC-1', '근거', **{'기록 키': 'ctx'})
        cand_row(self.con, 'ctx', 'm7', {}, sid='S1')
        row = local.get(self.con, 'DEC-1')
        self.assertEqual(context(self.con, row).count(' · 바이트 '), 13)
        self.assertEqual(context(self.con, row, more=True).count(' · 바이트 '), 15)

    def test_cli_history_context_and_rec_options(self):
        self.chain()
        with mock.patch.object(cli, 'cfg', return_value=self.c), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(['history', 'DEC-2']), 0)
            self.assertIn('끝 규칙', out.getvalue())
            self.assertEqual(cli.main(['context', 'DEC-2', '--n', '0', '--more']), 0)
            self.assertEqual(cli.main(['rec', '결정', '--title', '신규', '--content', '신규', '--evidence', '시험',
                                       '--axis', 'ACME', '--supersedes', 'DEC-3', '--partial-remaining', '서버', '--no-wake']), 0)

    def rec(self, **kw):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch('sys.stderr'):
            self.assertEqual(cli.cmd_rec(rec_ns(**kw), self.c), 0)
        return out.getvalue()

    def test_rec_supersedes_uses_confirmation_and_keeps_kind(self):
        self.decision('DEC-1', 'DB 정책')
        write_tr(self.tmp, 'S.jsonl', [line('owner', 'user', 'DB는 PostgreSQL로', ts='2026-10-12T01:00:00Z', sid='S')])
        self.collect_all()
        self.rec(title='새 DB', content='DB는 PostgreSQL로', quote='DB는 PostgreSQL로', decider='오너',
                 message_uuid='owner', supersedes='DEC-1', partial_remaining='읽기 서버')
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '일부 대체')
        self.assertEqual(local.get(self.con, 'DEC-2')['status'], '유효')
        self.assertEqual(self.con.execute("SELECT kind FROM candidates WHERE req_key=(SELECT record_key FROM records WHERE page_id='DEC-2')").fetchone()[0], '결정')

    def test_rec_supersedes_reverse_rejected(self):
        self.decision('DEC-1', '나중 결정', day='2026-10-20')
        write_tr(self.tmp, 'S.jsonl', [line('owner', 'user', '과거 결정', sid='S')])
        self.collect_all()
        self.rec(title='과거 결정', content='과거 결정', quote='과거 결정', decider='오너', message_uuid='owner', supersedes='DEC-1')
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '유효')
        self.assertEqual(local.get(self.con, 'DEC-2')['status'], '미확정')

    def test_rec_unconfirmed_does_not_transition(self):
        self.decision('DEC-1', 'DB 정책')
        self.rec(title='DB 변경 제안', content='DB', supersedes='DEC-1')
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '유효')
        self.assertIn('바꾸자는 말 있음·미확정', self.history('DEC-1'))

    def test_rec_full_supersedes_and_missing_target(self):
        self.decision('DEC-1', 'DB 정책')
        write_tr(self.tmp, 'S.jsonl', [line('owner', 'user', '새 DB 정책', sid='S')])
        self.collect_all()
        self.rec(title='새 DB 정책', content='새 DB 정책', quote='새 DB 정책', decider='오너', message_uuid='owner', supersedes='DEC-1')
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '대체됨')
        self.rec(title='대상 없음', content='새 DB 정책', quote='새 DB 정책', decider='오너', message_uuid='owner', supersedes='DEC-999')
        self.assertEqual(local.get(self.con, 'DEC-3')['status'], '미확정')

    def test_rec_suggestions_top_three_axis_global_only(self):
        for i in range(1, 6):
            self.decision('DEC-%d' % i, 'DB 정책 %d' % i, **{'축': '전역' if i == 1 else 'ACME'})
        self.decision('DEC-6', 'DB 정책 다른축', **{'축': 'backend'})
        self.decision('DEC-7', 'DB 정책 종료', '대체됨')
        text = self.rec(title='DB 정책 새로', content='DB 정책')
        self.assertIn('연결 후보', text)
        self.assertEqual(text.count('history DEC-'), 3)
        self.assertNotIn('history DEC-6', text)
        self.assertNotIn('history DEC-7', text)
        self.assertEqual(local.get(self.con, 'DEC-1')['status'], '유효')

    def test_rec_index_failure_still_records(self):
        with mock.patch('brain.search.bm25_rank', side_effect=OSError('색인 실패')):
            text = self.rec(title='DB 정책', content='DB 정책')
        self.assertIn('연결 확인 안 함', text)
        self.assertIsNotNone(local.get(self.con, 'DEC-1'))

    def test_new_queries_do_not_call_models_or_embeddings(self):
        self.chain()
        with mock.patch('brain.embed.query_vector') as query_vector, \
             mock.patch('brain.record.vectors.ollama_embed') as embed, \
             mock.patch('brain.record.claude.run_extract') as model:
            self.rec(title='DB 정책', content='DB 정책')
            self.history('가운데')
            self.output(cli.cmd_recall, axis='ACME', words=['규칙'], note=False, kind='', all=False, closed=False, limit=40)
        query_vector.assert_not_called()
        embed.assert_not_called()
        model.assert_not_called()
