import tests  # 기본 저장 경로 격리
from pathlib import Path
from unittest import mock

from brain import audit
from tests.test_record import Base

TOKEN = "gh" + "p_" + "A" * 36


class AuditChunk(Base):
    def test_search_chunk_is_cut_from_the_masked_whole_document(self):
        doc = Path(self.tmp) / "문서.md"
        doc.write_text("첫 줄\n비밀 %s 끝\n셋째 줄\n" % TOKEN, encoding="utf-8")
        corpus = audit.GrepCorpus({}, 36500, files=[str(doc)])
        cut = "A" * 30 + " 끝\n셋째 줄"  # 인덱스가 토큰 중간에서 잘라 둔 조각
        hit = dict(path=str(doc), start=2, end=3, heading="h", text=cut)
        with mock.patch.object(audit, "search", return_value=[hit]):
            parts, _, _, _ = audit.candidates({"content": "시험", "keywords": []}, corpus, [], {}, audit.acfg({}))
        joined = "\n".join(parts)
        self.assertNotIn("AAAAAAAA", joined)
        self.assertIn("셋째 줄", joined)

    def test_search_chunk_shows_the_part_that_was_found(self):
        doc = Path(self.tmp) / "문서.md"
        long_line = "앞 설명 " * 400 + "배포 포트는 9443 이다"  # 한 줄이 여러 조각으로 나뉜 문서의 뒤 조각
        doc.write_text("머리\n" + long_line + "\n", encoding="utf-8")
        corpus = audit.GrepCorpus({}, 36500, files=[str(doc)])
        self.assertIn("9443", corpus.masked_piece(str(doc), long_line[-60:]))
        doc.unlink()
        for path in ("rec:KNW-1", str(doc) + ".없음"):  # 파일이 아니거나 사라졌으면 조각 자체를 가린다
            self.assertNotIn(TOKEN, corpus.masked_piece(path, "본문 " + TOKEN))
        self.assertEqual(corpus.masked_piece("rec:KNW-1", "본문"), "본문")
