from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest
from unittest.mock import patch

from cancellable_inference import post_inference
from pipeline_control import PipelineCancelled, PipelineControl


class CancellableInferenceTests(unittest.TestCase):
    def setUp(self):
        self.started, self.release = threading.Event(), threading.Event()
        self.stall = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(self, *args): pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type', 'application/x-ndjson')
                self.send_header('Connection', 'close')
                self.end_headers()
                try:
                    self.wfile.write((json.dumps({'message': {'content': '{"ok":'}}) + '\n').encode())
                    self.wfile.flush()
                    owner.started.set()
                    if owner.stall:
                        owner.release.wait(5)
                    self.wfile.write((json.dumps({'message': {'content': ' true}'}, 'done': True, 'eval_count': 3}) + '\n').encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/api/chat'

    def tearDown(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def test_completed_ndjson_is_assembled_without_exposing_fragments(self):
        response = post_inference(self.url, {'model': 'test', 'messages': []}, 5, PipelineControl())
        self.assertEqual(json.loads(response.json()['message']['content']), {'ok': True})
        self.assertEqual(response.json()['eval_count'], 3)

    def test_cancel_interrupts_active_socket_read_before_server_finishes(self):
        self.stall = True
        control = PipelineControl()
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(post_inference, self.url, {'model': 'test'}, 5, control)
            try:
                self.assertTrue(self.started.wait(2))
                control.cancelled.set()
                with self.assertRaises(PipelineCancelled):
                    future.result(timeout=2)
            finally:
                self.release.set()

    def test_only_verified_blocks_precede_complete_event(self):
        from rag import ask
        events = []
        hit = {'id': 'a', 'text': 'Частота резервного канала составляет 50 МГц.', 'score': 8,
               'meta': {'source': 'a.txt', 'page': 1, 'section': ''}}
        with patch('rag.retrieve_context', return_value=[hit]):
            result = ask(object(), 'Какая частота резервного канала?', control=PipelineControl(events.append))
        blocks = [event for event in events if event['type'] == 'block']
        self.assertTrue(blocks)
        self.assertEqual(events[-1]['stage'], 'complete')
        self.assertGreater(result['verification']['checked'], 0)
        self.assertTrue(all('html' in block for block in blocks))


if __name__ == '__main__':
    unittest.main()
