"""Regression tests for PolyStrata poly.19 server/control fixes (#1350, #1351, #1388)."""
from __future__ import annotations

import hashlib
import hmac
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend as F  # noqa: E402
from serve import server as S  # noqa: E402
from strata_control import readiness as R  # noqa: E402


class TestIssue1388EffortMessage(unittest.TestCase):
    def test_qwen4_invalid_effort_mentions_xhigh(self):
        prev_family = F._FAMILY
        prev_effort = dict(F.EFFORT)
        try:
            F.use_family("qwen4")
            with self.assertRaises(ValueError) as ctx:
                F.effort_kwargs("bogus")
            self.assertIn("xhigh", str(ctx.exception))
            self.assertIn("none, low, medium, high or xhigh", str(ctx.exception))
        finally:
            F._FAMILY = prev_family
            F.EFFORT.clear()
            F.EFFORT.update(prev_effort)


class TestIssue1350ReadinessSwitchOnRequest(unittest.TestCase):
    def _run_verify(self, switch_on_request: bool, live_model_id: str):
        cfg_obj = {"model_name": "startup-model", "api_key": "secret-key"}
        if switch_on_request:
            cfg_obj["switch_on_request"] = True
        raw = json.dumps(cfg_obj).encode("utf-8")
        inst_id = "inst-1"
        att = hashlib.sha256(b"attestation-test").hexdigest()
        ready = {
            "instance_id": inst_id,
            "api_url": "http://127.0.0.1:8095",
            "bound_host": "127.0.0.1",
            "bound_port": 8095,
            "model_id": "startup-model",
            "model_state": "ready",
        }
        probed = []

        def fake_request(host, port, method, path, key, timeout, payload=None):
            if path == "/v1/telemetry":
                return {
                    "instance": {"id": inst_id, "launch_attestation": att},
                    "model": {"id": live_model_id, "loaded": True},
                }
            if path == "/v1/chat/completions":
                probed.append(payload)
                return {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 1},
                }
            raise AssertionError(f"unexpected path {path}")

        with mock.patch.object(R, "_request", side_effect=fake_request):
            res = R.verify(ready, raw, expected_host="127.0.0.1",
                           expected_instance=inst_id, expected_attestation=att, timeout=5.0)
        return res, probed

    def test_switch_on_request_accepts_switched_model_and_probes_live_id(self):
        res, probed = self._run_verify(switch_on_request=True, live_model_id="switched-model")
        self.assertTrue(res["generation_ready"])
        self.assertEqual(probed[0]["model"], "switched-model")

    def test_static_config_still_rejects_model_mismatch(self):
        with self.assertRaises(R.ReadinessError) as ctx:
            self._run_verify(switch_on_request=False, live_model_id="switched-model")
        self.assertEqual(str(ctx.exception), "probe_model_mismatch")


class TestIssue1351FailedSwitchDoesNotReloadUnloadedModel(unittest.TestCase):
    def test_failed_switch_from_unloaded_engine_does_not_restart(self):
        class StubEngine:
            def __init__(self, is_alive: bool):
                self._alive = is_alive
                self.unloaded = not is_alive
                self.restarted = 0
                self.unloaded_calls = 0

            def alive(self):
                return self._alive

            def unload(self):
                self.unloaded_calls += 1
                self._alive = False
                self.unloaded = True

            def restart(self):
                self.restarted += 1
                self._alive = True
                self.unloaded = False

        svc = S.Service.__new__(S.Service)
        svc.fifo = S.threading.Lock()
        svc.status_lock = S.threading.Lock()
        svc.status = {"busy": False, "queued": 0}
        svc.live_reqs = set()
        svc.switch_wait_s = 1.0
        svc.memory_debug = False
        svc.engine = StubEngine(is_alive=False)
        svc.vision = None
        svc.model = "old-model"

        target = {"id": "broken-model", "config": "/tmp/broken.json"}
        fake_cfg = {"model_name": "broken-model"}
        fake_settings = {"memory_debug": False}

        with mock.patch.object(svc, "model_config", return_value=(fake_cfg, fake_settings, object(), object())), \
             mock.patch.object(S, "with_component_engine", side_effect=lambda c: c), \
             mock.patch.object(S, "apply_vision_defaults", side_effect=lambda c: c), \
             mock.patch.object(S, "start_model", side_effect=RuntimeError("boom")):
            with self.assertRaises(S.SwitchFailed) as ctx:
                svc._switch_to(target)
        self.assertEqual(svc.engine.restarted, 0)
        self.assertIn("no model is loaded", str(ctx.exception))

    def test_failed_switch_from_loaded_engine_still_restarts(self):
        class StubEngine:
            def __init__(self):
                self._alive = True
                self.unloaded = False
                self.restarted = 0

            def alive(self):
                return self._alive

            def unload(self):
                self._alive = False
                self.unloaded = True

            def restart(self):
                self.restarted += 1
                self._alive = True
                self.unloaded = False

        svc = S.Service.__new__(S.Service)
        svc.fifo = S.threading.Lock()
        svc.status_lock = S.threading.Lock()
        svc.status = {"busy": False, "queued": 0}
        svc.live_reqs = set()
        svc.switch_wait_s = 1.0
        svc.memory_debug = False
        svc.engine = StubEngine()
        svc.vision = None
        svc.model = "old-model"

        target = {"id": "broken-model", "config": "/tmp/broken.json"}
        with mock.patch.object(svc, "model_config", return_value=({"model_name": "broken-model"}, {"memory_debug": False}, object(), object())), \
             mock.patch.object(S, "with_component_engine", side_effect=lambda c: c), \
             mock.patch.object(S, "apply_vision_defaults", side_effect=lambda c: c), \
             mock.patch.object(S, "start_model", side_effect=RuntimeError("boom")):
            with self.assertRaises(S.SwitchFailed) as ctx:
                svc._switch_to(target)
        self.assertEqual(svc.engine.restarted, 1)
        self.assertIn("is loaded again", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
