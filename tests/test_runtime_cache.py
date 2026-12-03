import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import patch

from runtime_cache import SingleFlightLRU


class RuntimeCacheTests(unittest.TestCase):
    def test_batch_deduplicates_keys_and_preserves_input_order(self):
        cache = SingleFlightLRU(3)
        batches = []

        def compute(keys):
            batches.append(keys)
            return {key: key.upper() for key in keys}

        self.assertEqual(cache.get_many_or_compute(["a", "b", "a"], compute), ["A", "B", "A"])
        self.assertEqual(cache.get_many_or_compute(["b", "c"], compute), ["B", "C"])
        self.assertEqual(batches, [["a", "b"], ["c"]])

    def test_cache_is_lru_bounded_and_can_be_disabled(self):
        cache = SingleFlightLRU(2)
        for key in ("a", "b", "a", "c"):
            cache.get_or_compute(key, lambda: key)
        self.assertEqual(cache.info()["size"], 2)
        with self.assertRaises(RuntimeError):
            cache.get_or_compute("b", lambda: (_ for _ in ()).throw(RuntimeError("evicted")))
        cache.get_or_compute("a", lambda: "a", capacity=0)
        self.assertEqual(cache.info()["size"], 0)

    def test_failed_computation_is_not_cached(self):
        cache = SingleFlightLRU()
        with self.assertRaises(ValueError):
            cache.get_or_compute("a", lambda: (_ for _ in ()).throw(ValueError("bad")))
        self.assertEqual(cache.get_or_compute("a", lambda: "ok"), "ok")
        self.assertEqual(cache.info()["in_flight"], 0)

    def test_incomplete_or_nonmapping_batch_releases_all_waiters(self):
        for result in ({"a": 1}, ["a", "b"]):
            cache = SingleFlightLRU()
            with self.subTest(result=result), self.assertRaises(ValueError):
                cache.get_many_or_compute(["a", "b"], lambda keys: result)
            self.assertEqual(cache.info()["in_flight"], 0)
            self.assertEqual(cache.info()["size"], 0)
            self.assertEqual(cache.get_or_compute("a", lambda: 5), 5)

    def test_concurrent_requests_share_one_inflight_computation(self):
        cache = SingleFlightLRU()
        entered, release, waiting = threading.Event(), threading.Event(), threading.Event()
        calls = []

        class ObservedFuture(Future):
            def result(self, timeout=None):
                if not self.done():
                    waiting.set()
                return super().result(timeout)

        def compute():
            calls.append(1)
            entered.set()
            if not release.wait(3):
                raise RuntimeError("test timeout")
            return (1, 2)

        with patch("runtime_cache.Future", ObservedFuture), ThreadPoolExecutor(2) as executor:
            first = executor.submit(cache.get_or_compute, "key", compute)
            self.assertTrue(entered.wait(2))
            second = executor.submit(cache.get_or_compute, "key", compute)
            try:
                self.assertTrue(waiting.wait(2))
            finally:
                release.set()
            self.assertEqual(first.result(3), second.result(3))
        self.assertEqual(calls, [1])
        self.assertEqual(cache.info()["waits"], 1)

    def test_clear_prevents_old_inflight_value_from_repopulating_cache(self):
        cache = SingleFlightLRU()
        entered, release = threading.Event(), threading.Event()

        def old_compute():
            entered.set()
            if not release.wait(3):
                raise RuntimeError("test timeout")
            return "old"

        with ThreadPoolExecutor(1) as executor:
            first = executor.submit(cache.get_or_compute, "a", old_compute)
            try:
                self.assertTrue(entered.wait(2))
                cache.clear()
                self.assertEqual(cache.get_or_compute("a", lambda: "new"), "new")
            finally:
                release.set()
            self.assertEqual(first.result(3), "old")
        self.assertEqual(cache.get_or_compute("a", lambda: "bad"), "new")


if __name__ == "__main__":
    unittest.main()
