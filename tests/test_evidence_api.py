from contextlib import ExitStack
import hashlib
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import config
import web
from check_offline import sha256_file


class EvidenceAPITests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.temp = self.stack.enter_context(tempfile.TemporaryDirectory())
        root = Path(self.temp)
        self.docs, self.index = root / 'docs', root / 'index'
        self.docs.mkdir(); (self.index / 'assets').mkdir(parents=True)
        original = self.docs / 'manual.txt'; original.write_text('Source quote', encoding='utf-8')
        self.asset = self.index / 'assets' / 'image.png'; self.asset.write_bytes(b'fixture image')
        record = {'id': 'image', 'page': 1, 'kind': 'document_image', 'path': 'image.png', 'sha256': sha256_file(self.asset)}
        self.document = {'source': 'manual.txt', 'sha256': sha256_file(original), 'pdf_layout': {'assets': [record]}}
        searcher = SimpleNamespace(_corpus_cache_id='snapshot', pos={'c': 0},
            chunks=[{'source': 'manual.txt', 'text': 'Source quote', 'page': 1}], documents=[self.document])
        self.stack.enter_context(patch.object(config, 'DOCS_DIR', self.docs))
        self.stack.enter_context(patch.object(config, 'INDEX_DIR', self.index))
        self.stack.enter_context(patch.object(web, 'SEARCHER', searcher))
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), web.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=3)
        self.stack.close()

    def get(self, path):
        connection = HTTPConnection('127.0.0.1', self.server.server_port, timeout=3)
        try:
            connection.request('GET', path); response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_asset_is_scope_and_hash_checked(self):
        url = '/api/evidence/asset?id=c&snapshot=snapshot&asset=image'
        self.assertEqual(self.get(url), (200, b'fixture image'))
        self.asset.write_bytes(b'tampered')
        self.assertEqual(self.get(url)[0], 400)
        self.assertEqual(self.get('/api/evidence?id=c&snapshot=old')[0], 409)

    def test_asset_traversal_and_active_content_are_rejected(self):
        asset = self.document['pdf_layout']['assets'][0]
        for path in ('../outside.png', 'active.html'):
            asset['path'] = path
            self.assertEqual(self.get('/api/evidence/asset?id=c&snapshot=snapshot&asset=image')[0], 400)

    def test_static_routes_are_allowlisted(self):
        self.assertEqual(self.get('/static/ui_store.js')[0], 200)
        self.assertEqual(self.get('/static/../config.py')[0], 404)


if __name__ == '__main__':
    unittest.main()
