"""CPU tests for bounded MoE lookahead, stream ordering and teardown."""
from concurrent.futures import Future, ThreadPoolExecutor
import os
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from backend.weights import BankReader


SPANS = [(i, i + 1) for i in range(6)]


def make_reader(depth=None):
    bank = SimpleNamespace(parts=())
    with patch.dict(os.environ):
        if depth is None:
            os.environ.pop("MAGI2_T8_QUEUE_DEPTH", None)
        else:
            os.environ["MAGI2_T8_QUEUE_DEPTH"] = str(depth)
        return BankReader(bank, bank, "cpu", False)


def staged(span):
    # The fake tensors must each get a consumer record_stream call.
    return ([Mock()], [Mock()]), span


class BankQueueTests(unittest.TestCase):
    def setUp(self):
        current_stream = patch("torch.cuda.current_stream")
        self.consumer = current_stream.start().return_value
        self.addCleanup(current_stream.stop)

    def test_fifo_bound_and_stream_handoff(self):
        for setting, depth in ((None, 2), (1, 1), (2, 2), (999, 2)):
            for count in (1, 2, len(SPANS)):
                with self.subTest(setting=setting, count=count), make_reader(setting) as reader:
                    self.consumer.reset_mock()
                    spans = SPANS[:count]
                    submitted = []

                    def submit(fn, span):
                        submitted.append(span)
                        future = Future()
                        future.set_result(staged(span))
                        return future

                    reader.pool = SimpleNamespace(submit=submit)
                    for i, batch in enumerate(reader.batches(spans)):
                        self.assertEqual(submitted, spans[:i + depth + 1])
                        self.assertEqual(self.consumer.wait_event.call_args, call(spans[i]))
                        for group in batch:
                            group[0].record_stream.assert_called_once_with(self.consumer)
                    self.assertEqual(self.consumer.wait_event.call_count, count)
                    self.assertIsNone(reader._pending)
                    self.assertIsNone(reader._lookahead)

    def test_early_exit_cancels_tail_and_drains_inflight_head(self):
        started, release, finished = (threading.Event() for _ in range(3))
        calls = []

        def stage(span):
            calls.append(span)
            if span == SPANS[1]:
                started.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("Queue tail was not cancelled before draining")
                finished.set()
            return staged(span)

        with ThreadPoolExecutor(max_workers=1) as pool:
            with make_reader() as reader:
                reader.pool, reader._stage = pool, stage
                batches = reader.batches(SPANS)
                next(batches)
                self.assertTrue(started.wait(timeout=5))
                tail = reader._lookahead
                tail.add_done_callback(lambda f: release.set() if f.cancelled() else None)
                # Keep the generator alive. The context manager itself must drain it.
            self.assertTrue(tail.cancelled())
            self.assertTrue(finished.is_set())
            self.assertEqual(calls, SPANS[:2])
            self.assertIsNone(reader._pending)
            self.assertIsNone(reader._lookahead)
            batches.close()

    def test_stage_failure_propagates_and_cancels_unconsumed_work(self):
        first, broken, tail = Future(), Future(), Future()
        first.set_result(staged(SPANS[0]))
        broken.set_exception(OSError("failed expert read"))
        with make_reader() as reader:
            reader.pool = Mock()
            reader.pool.submit.side_effect = [first, broken, tail]
            batches = reader.batches(SPANS)
            next(batches)
            with self.assertRaisesRegex(OSError, "failed expert read"):
                next(batches)
            self.assertTrue(tail.cancelled())
            self.assertIsNone(reader._pending)
            self.assertIsNone(reader._lookahead)
            self.consumer.wait_event.assert_called_once_with(SPANS[0])

    def test_failed_second_submission_cancels_first(self):
        first = Future()
        with make_reader() as reader:
            reader.pool = Mock()
            reader.pool.submit.side_effect = [first, RuntimeError("pool stopped")]
            with self.assertRaisesRegex(RuntimeError, "pool stopped"):
                next(reader.batches(SPANS))
            self.assertTrue(first.cancelled())
            self.assertIsNone(reader._pending)

    def test_no_prefetch_or_empty_schedule_never_touches_a_stream(self):
        with make_reader() as reader:
            reader._transfer = lambda span: span
            self.assertEqual(list(reader.batches(SPANS)), SPANS)
            reader.pool = Mock()
            self.assertEqual(list(reader.batches([])), [])
            reader.pool.submit.assert_not_called()
        self.consumer.wait_event.assert_not_called()


if __name__ == "__main__":
    unittest.main()
