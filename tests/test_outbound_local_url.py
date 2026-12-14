import tests  # 기본 저장 경로 격리
import http.server
import threading
import unittest
from unittest import mock

from brain import conv, embed
from brain.record import inject_vec


class Handler(http.server.BaseHTTPRequestHandler):
    hits = []

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Handler.hits.append(self.path)
        if self.path == "/redirect":
            self.send_response(307)
            self.send_header("Location", "http://127.0.0.1:%d/landed" % self.server.server_port)
            self.end_headers()
            return
        body = b'{"embeddings": [[1.0, 0.0]], "ok": true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class LocalOnly(unittest.TestCase):
    def setUp(self):
        Handler.hits = []
        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = "http://127.0.0.1:%d" % self.server.server_port

    def test_loopback_hosts_are_accepted_and_others_rejected_by_string(self):
        for url in ("http://127.0.0.1:11434", "http://localhost:8091/x", "http://[::1]:8091"):
            self.assertTrue(embed.is_local_url(url), url)
        for url in ("http://example.com", "http://127.0.0.1.example.com", "http://localhost.example.com",
                    "http://0.0.0.0:11434", "http://127.0.0.1@example.com", "file:///etc/hosts", "", "http://"):
            self.assertFalse(embed.is_local_url(url), url)

    def test_remote_address_is_rejected_before_any_connection(self):
        with mock.patch.object(embed, "_LOCAL_OPENER") as opener:
            with self.assertRaises(ValueError):
                embed.local_json("http://example.com/api", {"input": ["본문"]})
            with self.assertRaises(ValueError):
                embed.ollama_embed(["본문"], {"embed": {"url": "http://example.com:11434"}})
            with self.assertRaises(ValueError):
                conv._http_json("http://192.0.2.1:8091/v1/rerank", {"query": "q"})
            with self.assertRaises(ValueError):
                inject_vec._ce_scores("질문", ["문서"], {"rerank": {"url": "http://example.com:8091"}}, 1)
        opener.open.assert_not_called()

    def test_redirect_is_refused_even_to_another_loopback_address(self):
        with self.assertRaises(ValueError):
            embed.local_json(self.base + "/redirect", {"input": ["본문"]}, timeout=5)
        self.assertEqual(Handler.hits, ["/redirect"])

    def test_embedding_and_rerank_work_against_loopback(self):
        vectors = embed.ollama_embed(["본문"], {"embed": {"url": self.base}}, timeout=5)
        self.assertEqual(len(vectors), 1)
        self.assertEqual(conv._http_json(self.base + "/ok", {"query": "q"}, timeout=5)["ok"], True)

    def test_reranker_is_not_started_for_a_remote_address(self):
        with mock.patch.object(conv.subprocess, "Popen") as popen:
            self.assertFalse(conv.ce_server_start({"rerank": {"url": "http://example.com:8091"}}))
        popen.assert_not_called()
