"""CPU contract for the opt-in prefill burst wait; no native runtime required."""

import importlib.util
import os
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def load_scheduler():
    class BlockManager:
        def __init__(self, num_blocks, block_size, **kwargs):
            self.num_blocks = num_blocks

        def allocate_slots(self, count, **kwargs):
            return list(range((count + 15) // 16)), list(range(count))

    class RequestStatus:
        WAITING = "waiting"
        RUNNING = "running"

    modules = {
        "infinilm": types.ModuleType("infinilm"),
        "infinilm.llm": types.ModuleType("infinilm.llm"),
        "infinilm.llm.cache_manager": types.ModuleType("infinilm.llm.cache_manager"),
        "infinilm.llm.nsa_paged_owner": types.ModuleType("infinilm.llm.nsa_paged_owner"),
        "infinilm.llm.request": types.ModuleType("infinilm.llm.request"),
    }
    modules["infinilm.llm.cache_manager"].BlockManager = BlockManager
    modules["infinilm.llm.cache_manager"].MambaCacheManager = object
    modules["infinilm.llm.nsa_paged_owner"].OwnerClock = object
    modules["infinilm.llm.nsa_paged_owner"].capture_owner_batch = lambda *a: None
    modules["infinilm.llm.nsa_paged_owner"].claim_first = lambda *a: None
    modules["infinilm.llm.request"].InferenceRequest = object
    modules["infinilm.llm.request"].RequestStatus = RequestStatus
    path = Path(__file__).resolve().parents[2] / "python/infinilm/llm/scheduler.py"
    spec = importlib.util.spec_from_file_location("infinilm.llm.scheduler", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module.Scheduler, RequestStatus


class FakeRequest:
    def __init__(self, request_id, status):
        self.request_id = request_id
        self.status = status.WAITING
        self._paged_submitted = True
        self._paged_completion_state = None
        self.num_computed_tokens = 0
        self.num_local_cached_tokens = 0
        self.has_multimodal_inputs = False
        self.chunked_prefill_pending = False
        self.block_table = []
        self.sampling_params = types.SimpleNamespace(max_tokens=1)

    def is_finished(self):
        return False

    def get_prompt_length(self):
        return 4


class PrefillBatchWaitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Scheduler, cls.RequestStatus = load_scheduler()

    def make_scheduler(self, wait_ms):
        with patch.dict(os.environ, {"I7_ROUTE_B_PREFILL_BATCH_WAIT_MS": str(wait_ms)}):
            return self.Scheduler(
                max_batch_size=2,
                num_blocks=64,
                block_size=16,
                max_num_batched_tokens=32,
                enable_prefix_caching=False,
            )

    def test_default_does_not_wait(self):
        scheduler = self.make_scheduler(0)
        first = FakeRequest("first", self.RequestStatus)
        scheduler.waiting_queue.sync_q.put(first)
        get = scheduler.waiting_queue.sync_q.get
        def reject_timed_wait(*args, **kwargs):
            self.assertIsNone(kwargs.get("timeout"), "unexpected timed wait")
            return get(*args, **kwargs)
        with patch.object(scheduler.waiting_queue.sync_q, "get", side_effect=reject_timed_wait):
            output = scheduler.schedule()
        self.assertEqual(output.scheduled_requests, [first])

    def test_opt_in_collects_late_second_request(self):
        scheduler = self.make_scheduler(100)
        first = FakeRequest("first", self.RequestStatus)
        second = FakeRequest("second", self.RequestStatus)
        scheduler.waiting_queue.sync_q.put(first)
        producer = threading.Timer(0.005, scheduler.waiting_queue.sync_q.put, args=(second,))
        producer.start()
        try:
            output = scheduler.schedule()
        finally:
            producer.join()
        self.assertEqual(output.scheduled_requests, [first, second])
        self.assertEqual(set(scheduler._active_requests), {"first", "second"})

    def test_existing_decode_disables_wait(self):
        scheduler = self.make_scheduler(100)
        first = FakeRequest("first", self.RequestStatus)
        scheduler.waiting_queue.sync_q.put(first)
        get = scheduler.waiting_queue.sync_q.get
        def reject_timed_wait(*args, **kwargs):
            self.assertIsNone(kwargs.get("timeout"), "unexpected timed wait")
            return get(*args, **kwargs)
        with patch.object(scheduler.running_queue.sync_q, "empty", return_value=False), patch.object(
            scheduler.waiting_queue.sync_q, "get", side_effect=reject_timed_wait
        ):
            output = scheduler.schedule()
        self.assertEqual(output.scheduled_requests, [first])

    def test_wait_expires_without_second_request(self):
        scheduler = self.make_scheduler(5)
        first = FakeRequest("first", self.RequestStatus)
        scheduler.waiting_queue.sync_q.put(first)
        started = time.monotonic()
        output = scheduler.schedule()
        elapsed = time.monotonic() - started
        self.assertEqual(output.scheduled_requests, [first])
        self.assertLess(elapsed, 0.1)

    def test_whole_prefill_retry_does_not_wait(self):
        scheduler = self.make_scheduler(100)
        first = FakeRequest("retry", self.RequestStatus)
        scheduler._whole_prefill_retry = first
        get = scheduler.waiting_queue.sync_q.get
        def reject_timed_wait(*args, **kwargs):
            self.assertIsNone(kwargs.get("timeout"), "unexpected timed wait")
            return get(*args, **kwargs)
        with patch.object(scheduler.waiting_queue.sync_q, "get", side_effect=reject_timed_wait):
            output = scheduler.schedule()
        self.assertEqual(output.scheduled_requests, [first])

    def test_invalid_deadline_rejected(self):
        for value in ("-1", "nan", "inf"):
            with self.subTest(value=value), patch.dict(
                os.environ, {"I7_ROUTE_B_PREFILL_BATCH_WAIT_MS": value}
            ):
                with self.assertRaises(ValueError):
                    self.Scheduler()


if __name__ == "__main__":
    unittest.main()
