import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import web
from pipeline_control import PipelineCancelled, PipelineControl
from rag import ask


class PipelineControlTests(unittest.TestCase):
    def test_cancel_before_request_prevents_retrieval(self):
        control = PipelineControl()
        control.cancelled.set()
        with patch("rag.retrieve_context") as retrieve:
            with self.assertRaises(PipelineCancelled):
                ask(object(), "Какая частота?", control=control)
        retrieve.assert_not_called()

    def test_cancel_between_stages_stops_before_generation(self):
        control = PipelineControl()
        events = []

        def emit(event):
            events.append(event["stage"])
            if event["stage"] == "extractive_verification":
                control.cancelled.set()

        control.emit = emit
        with patch("rag.retrieve_context", return_value=[]), patch("rag.extract_evidence") as extract:
            with self.assertRaises(PipelineCancelled):
                ask(object(), "Объясни канал", control=control)
        extract.assert_not_called()
        self.assertEqual(events, ["analysis", "retrieval", "extractive_verification"])

    def test_expired_budget_stops_work(self):
        with self.assertRaises(PipelineCancelled):
            PipelineControl(timeout=-1).stage("analysis")


class StreamingAPITests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.searcher_patch = patch.object(web, "SEARCHER", object())
        self.searcher_patch.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.searcher_patch.stop()

    def connection(self):
        return HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)

    def test_ndjson_contains_actual_stages_and_final_result(self):
        def fake_ask(*args, control=None, **kwargs):
            control.stage("retrieval")
            control.stage("complete")
            return {"answer": "Проверенная цитата"}

        connection = self.connection()
        try:
            with patch("web.ask", side_effect=fake_ask):
                connection.request("POST", "/api/ask/stream", json.dumps({
                    "question": "Какая частота?", "request_id": "stream-test-1"}))
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                events = [json.loads(line) for line in response.read().decode().splitlines()]
            self.assertEqual([event["type"] for event in events], ["stage", "stage", "result"])
            self.assertEqual(events[-1]["result"]["answer"], "Проверенная цитата")
            self.assertGreaterEqual(events[-1]["result"]["first_verified_block_ms"], 0)
            self.assertNotIn("stream-test-1", web.ACTIVE_REQUESTS)
        finally:
            connection.close()

    def test_cancel_endpoint_prevents_final_result(self):
        entered, release = threading.Event(), threading.Event()

        def fake_ask(*args, control=None, **kwargs):
            control.stage("retrieval")
            entered.set()
            if not release.wait(5):
                raise AssertionError("cancel test timed out")
            control.stage("evidence_extraction")
            return {"answer": "must not be sent"}

        connection, cancellation = self.connection(), self.connection()
        try:
            with patch("web.ask", side_effect=fake_ask):
                connection.request("POST", "/api/ask/stream", json.dumps({
                    "question": "Какая частота?", "request_id": "cancel-test-1"}))
                response = connection.getresponse()
                self.assertTrue(entered.wait(3))
                cancellation.request("POST", "/api/cancel", json.dumps({"request_id": "cancel-test-1"}))
                self.assertTrue(json.loads(cancellation.getresponse().read())["cancelled"])
                release.set()
                events = [json.loads(line) for line in response.read().decode().splitlines()]
            self.assertEqual(events[-1]["type"], "cancelled")
            self.assertNotIn("result", [event["type"] for event in events])
        finally:
            release.set()
            connection.close()
            cancellation.close()

    def test_stream_error_does_not_send_unverified_result(self):
        connection = self.connection()
        try:
            with patch("web.ask", side_effect=RuntimeError("backend failure")):
                connection.request("POST", "/api/ask/stream", json.dumps({
                    "question": "Какая частота?", "request_id": "error-test-1"}))
                events = [json.loads(line) for line in connection.getresponse().read().decode().splitlines()]
            self.assertEqual([event["type"] for event in events], ["error"])
            self.assertNotIn("error-test-1", web.ACTIVE_REQUESTS)
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
