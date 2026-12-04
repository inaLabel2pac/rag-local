"""Interruptible loopback HTTP inference. Unverified token fragments stay server-side."""
import http.client
import json
import queue
import socket
import threading
import time
from urllib.parse import urlparse

from local_transport import _INFERENCE_LOCK, validate_local_url


class JSONResponse:
    def __init__(self, status, data):
        self.status_code, self.data = status, data
        self.text = json.dumps(data, ensure_ascii=False)

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.text[:1000])


def post_inference(url, payload, timeout, control):
    validate_local_url(url)
    parsed = urlparse(url)
    deadline = min(control.deadline, time.monotonic() + timeout)
    acquired = False
    while not acquired:
        control.check()
        if time.monotonic() >= deadline:
            raise RuntimeError("Истёк бюджет ожидания inference")
        acquired = _INFERENCE_LOCK.acquire(timeout=.1)
    try:
        return _read_stream(parsed, payload, deadline, control)
    finally:
        _INFERENCE_LOCK.release()


def _read_stream(parsed, payload, deadline, control):
    connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(parsed.hostname, parsed.port, timeout=max(.1, deadline - time.monotonic()))
    outcome = queue.Queue(maxsize=1)
    active_socket = [None]
    body = {**payload, "stream": True}

    def worker():
        try:
            connection.connect()
            active_socket[0] = connection.sock
            control.check()
            connection.request("POST", parsed.path, body=json.dumps(body).encode("utf-8"),
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status >= 300:
                raw = response.read(65536)
                outcome.put((True, JSONResponse(response.status, {"error": raw.decode("utf-8", errors="replace")})))
                return
            fragments, generated, total, final = [], [], 0, None
            while True:
                control.check()
                line = response.readline(2 * 1024 * 1024 + 1)
                if not line:
                    break
                total += len(line)
                if total > 4 * 1024 * 1024:
                    raise RuntimeError("Inference stream превысил лимит 4 МБ")
                part = json.loads(line)
                if part.get("error"):
                    raise RuntimeError(str(part["error"]))
                fragments.append(str(part.get("message", {}).get("content", "")))
                generated.append(str(part.get("response", "")))
                if part.get("done"):
                    final = part
                    break
            if final is None:
                raise RuntimeError("Inference stream оборван без done; непроверенный текст не принимается")
            final = {**final, "message": {"role": "assistant", "content": "".join(fragments)},
                     "response": "".join(generated)}
            outcome.put((True, JSONResponse(response.status, final)))
        except BaseException as error:
            outcome.put((False, error))
        finally:
            connection.close()

    thread = threading.Thread(target=worker, daemon=True, name="rag-inference-stream")
    thread.start()
    try:
        while True:
            control.check()
            if time.monotonic() >= deadline:
                raise RuntimeError("Истёк бюджет активного inference")
            try:
                success, value = outcome.get(timeout=.1)
            except queue.Empty:
                continue
            if success:
                return value
            if isinstance(value, OSError):
                raise RuntimeError(f"Ошибка локального inference stream: {value}") from value
            raise value
    finally:
        # shutdown wakes a thread blocked in headers/readline; close alone may
        # wait on an HTTP buffered reader lock. Only this request's socket closes.
        sock = active_socket[0]
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        thread.join(timeout=1)
