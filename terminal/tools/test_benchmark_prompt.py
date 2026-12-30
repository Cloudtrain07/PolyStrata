"""The benchmark's long prompt is cut when the model's context refuses it: four characters a token is a guess, and
the same text is more tokens for one tokenizer than for another. Each attempt must stop its own metrics watcher.
No server and no model are used.

    python -m unittest tools.test_benchmark_prompt
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import polystrata  # noqa: E402


def refused(code):
    return urllib.error.HTTPError("http://x/v1/chat/completions", code, "refused", None, None)


class LongPrompt(unittest.TestCase):
    def run_benchmark(self, answers):
        """benchmark() with a server that answers the long prompt's tries with `answers` in turn: an HTTP status
        that refuses it, or None for a run.  Returns (the prompts' lengths, what was printed)."""
        sent, left = [], list(answers)

        def run_once(srv, name, prompt, max_tokens):
            if name != "short":
                sent.append(len(prompt))
                code = left.pop(0)
                if code:
                    raise refused(code)
            return {"prompt": name}

        entry = {"id": "m", "backend": "b", "quantization": "q", "context": 32768}
        a = argparse.Namespace(model="m", port=None, api_key="", max_tokens=256, prompt_tokens=[24000], json=None)
        out = io.StringIO()
        with mock.patch.object(polystrata, "entry_of", lambda m: entry), \
                mock.patch.object(polystrata, "port_of", lambda e, p: 1), \
                mock.patch.object(polystrata, "Server", mock.Mock()), \
                mock.patch.object(polystrata, "run_once", run_once), contextlib.redirect_stdout(out):
            polystrata.benchmark(a)
        return sent, out.getvalue()

    def test_a_prompt_that_fits_is_sent_once(self):
        sent, out = self.run_benchmark([None])
        self.assertEqual(len(sent), 1)
        self.assertNotIn("does not fit", out)

    def test_a_refused_prompt_is_cut(self):
        sent, out = self.run_benchmark([400, 400, None])
        self.assertEqual(len(sent), 3)
        self.assertGreater(sent[0], sent[1])
        self.assertGreater(sent[1], sent[2])
        self.assertAlmostEqual(sent[2] / sent[0], 0.9, places=2)
        self.assertIn("the 24000-token prompt does not fit the context: trying 95% of it", out)

    def test_another_error_is_not_tried_again(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.run_benchmark([500])

    def test_it_gives_up_at_85_percent(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.run_benchmark([400, 400, 400, 400])


class BenchmarkWatch(unittest.TestCase):
    """Run real Watch threads against stubbed HTTP calls, including across benchmark retries."""

    def setUp(self):
        self.srv = mock.Mock(base="http://x", key="")
        self.watches = []
        self.overlap = False
        self.sampled = threading.Event()
        self.hardware = {"gpu_mem_used": 2**30, "cpu": 25}
        watch_type = polystrata.Watch

        def track(base, key):
            if self.watches and self.watches[-1].is_alive():
                self.overlap = True
            watch = watch_type(base, key)
            self.watches.append(watch)
            return watch

        def metrics(base, path, body, key, **kwargs):
            self.sampled.set()
            return 200, {"hardware": self.hardware, "requests": [{"output_tokens": 1}]}

        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(mock.patch.object(polystrata, "Watch", track))
        patches.enter_context(mock.patch.object(polystrata.terminal, "api", metrics))
        self.urlopen = patches.enter_context(mock.patch.object(urllib.request, "urlopen"))

    def tearDown(self):
        # Even a failing regression must not leave a poller running after the mocks go away.
        for watch in self.watches:
            watch.stop.set()
            if watch.ident is not None:
                watch.join()

    def assertStopped(self, count):
        self.assertEqual(len(self.watches), count)
        self.assertFalse(self.overlap, "previous Watch still running at retry")
        for watch in self.watches:
            self.assertIsNotNone(watch.ident)
            self.assertFalse(watch.is_alive())

    def test_success_keeps_the_hardware_sample(self):
        def reply(req, timeout):
            self.assertTrue(self.sampled.wait(5))
            return io.BytesIO(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n')

        self.urlopen.side_effect = reply
        row = polystrata.run_once(self.srv, "short", "prompt", 1)
        self.assertStopped(1)
        self.assertEqual((row["vram_peak_gib"], row["cpu_util_mean"], row["output_tokens"]), (1, 25, 1))
        self.assertIsNotNone(row["ttft_s"])

    def test_bad_hardware_sample_does_not_hide_http_error(self):
        self.hardware = "unavailable"
        error = refused(400)

        def reject(req, timeout):
            self.assertTrue(self.sampled.wait(5))
            raise error

        self.urlopen.side_effect = reject
        with self.assertRaises(urllib.error.HTTPError) as raised:
            polystrata.run_once(self.srv, "long", "prompt", 1)
        self.assertIs(raised.exception, error)
        self.assertStopped(1)

    def test_network_error(self):
        error = urllib.error.URLError("unreachable")
        self.urlopen.side_effect = error
        with self.assertRaises(urllib.error.URLError) as raised:
            polystrata.run_once(self.srv, "short", "prompt", 1)
        self.assertIs(raised.exception, error)
        self.assertStopped(1)

    def test_bad_sse(self):
        self.urlopen.return_value = io.BytesIO(b"data: {broken\n")
        with self.assertRaises(json.JSONDecodeError):
            polystrata.run_once(self.srv, "short", "prompt", 1)
        self.assertStopped(1)

    def benchmark(self, *answers):
        entry = {"id": "m", "backend": "b", "quantization": "q", "context": 32768}
        a = argparse.Namespace(model="m", port=1, api_key="", max_tokens=1, prompt_tokens=[2000], json=None)
        self.urlopen.side_effect = [io.BytesIO(), *answers]  # the short prompt succeeds first
        with mock.patch.object(polystrata, "entry_of", return_value=entry), \
                mock.patch.object(polystrata, "Server", return_value=self.srv), contextlib.redirect_stdout(io.StringIO()):
            return polystrata.benchmark(a)

    def test_refused_then_success(self):
        self.assertEqual(self.benchmark(refused(400), io.BytesIO()), 0)
        self.assertStopped(3)

    def test_all_long_prompts_refused(self):
        errors = [refused(400) for _ in range(4)]
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self.benchmark(*errors)
        self.assertIs(raised.exception, errors[-1])
        self.assertStopped(5)


if __name__ == "__main__":
    unittest.main()
