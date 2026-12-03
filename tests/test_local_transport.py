import unittest
from unittest.mock import Mock, patch

from local_transport import local_session, validate_local_url


class LocalTransportTests(unittest.TestCase):
    def test_only_loopback_endpoints_are_allowed(self):
        for url in ("http://127.0.0.1:11434", "http://[::1]:11434", "http://localhost:11434"):
            validate_local_url(url)
        for url in ("https://example.com", "http://192.168.1.1", "http://127.0.0.1.evil.invalid",
                    "file:///etc/passwd", "http://user:password@localhost", "http://[broken"):
            with self.subTest(url=url), self.assertRaises(RuntimeError):
                validate_local_url(url)

    def test_remote_url_is_blocked_before_http_request(self):
        with local_session() as session, patch("requests.Session.request") as request:
            with self.assertRaises(RuntimeError):
                session.get("https://example.com")
            request.assert_not_called()
            self.assertFalse(session.trust_env)

    def test_redirect_is_never_followed(self):
        response = Mock(status_code=302)
        with local_session() as session, patch("requests.Session.request", return_value=response) as request:
            with self.assertRaises(RuntimeError):
                session.get("http://127.0.0.1:11434", allow_redirects=True)
            self.assertFalse(request.call_args.kwargs["allow_redirects"])
            response.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
