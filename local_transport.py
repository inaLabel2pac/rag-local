"""Loopback-only HTTP transport for inference; proxies and redirects are disabled."""
import ipaddress
import threading
from contextlib import nullcontext
from urllib.parse import urlparse

_INFERENCE_LOCK = threading.Lock()


def validate_local_url(url):
    try:
        parsed = urlparse(url)
        host = parsed.hostname
        if host == "localhost":
            local = True
        else:
            local = ipaddress.ip_address(host or "").is_loopback
        if (parsed.scheme not in {"http", "https"} or not local
                or parsed.username is not None or parsed.password is not None):
            raise ValueError("not a plain loopback URL")
        _ = parsed.port
    except (ValueError, TypeError) as error:
        raise RuntimeError("Запрещён нелокальный HTTP endpoint в автономном режиме") from error


def local_session():
    import requests

    class LoopbackSession(requests.Session):
        def request(self, method, url, **kwargs):
            validate_local_url(url)
            kwargs["allow_redirects"] = False
            heavy = urlparse(url).path in {"/api/chat", "/api/generate", "/api/embed", "/api/embeddings"}
            with _INFERENCE_LOCK if heavy else nullcontext():
                response = super().request(method, url, **kwargs)
            if 300 <= response.status_code < 400:
                response.close()
                raise RuntimeError("HTTP-перенаправления локального backend запрещены")
            return response

    session = LoopbackSession()
    session.trust_env = False
    return session
