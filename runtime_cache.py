"""Bounded in-process LRU with single-flight batching; store immutable values only."""
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import Future
import threading


class SingleFlightLRU:
    def __init__(self, capacity=128):
        self._capacity = max(0, int(capacity))
        self._values = OrderedDict()
        self._pending = {}
        self._lock = threading.RLock()
        self._generation = 0
        self._hits = self._misses = self._waits = 0

    def clear(self):
        """New callers never join an old in-flight computation after invalidation."""
        with self._lock:
            self._values.clear()
            self._generation += 1
            self._hits = self._misses = self._waits = 0

    def info(self):
        with self._lock:
            return {"size": len(self._values), "capacity": self._capacity,
                    "hits": self._hits, "misses": self._misses,
                    "waits": self._waits, "in_flight": len(self._pending)}

    def get_or_compute(self, key, compute, capacity=None):
        return self.get_many_or_compute([key], lambda keys: {key: compute()}, capacity)[0]

    def get_many_or_compute(self, keys, compute, capacity=None):
        """Compute missing unique keys as one batch, sharing concurrent successes/errors."""
        keys = list(keys)
        values, futures, owned = {}, {}, []
        with self._lock:
            if capacity is not None:
                self._capacity = max(0, int(capacity))
            while len(self._values) > self._capacity:
                self._values.popitem(last=False)
            generation = self._generation
            for key in dict.fromkeys(keys):
                if key in self._values:
                    self._hits += 1
                    self._values.move_to_end(key)
                    values[key] = self._values[key]
                elif (generation, key) in self._pending:
                    self._waits += 1
                    futures[key] = self._pending[generation, key]
                else:
                    self._misses += 1
                    future = Future()
                    self._pending[generation, key] = future
                    futures[key] = future
                    owned.append(key)
        if owned:
            try:
                computed = compute(owned)
                if not isinstance(computed, Mapping) or set(computed) != set(owned):
                    raise ValueError("Cache computation returned an incomplete batch")
                computed = dict(computed)
            except BaseException as error:
                with self._lock:
                    for key in owned:
                        self._pending.pop((generation, key), None)
                        futures[key].set_exception(error)
                raise
            with self._lock:
                for key in owned:
                    if generation == self._generation and self._capacity:
                        self._values[key] = computed[key]
                        self._values.move_to_end(key)
                    self._pending.pop((generation, key), None)
                    futures[key].set_result(computed[key])
                while len(self._values) > self._capacity:
                    self._values.popitem(last=False)
        for key, future in futures.items():
            values[key] = future.result()
        return [values[key] for key in keys]
