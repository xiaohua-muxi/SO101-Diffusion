"""Offline regression tests. No LeRobot, Torch, camera or serial access."""
import importlib.util
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab_execute"))
import diffusion_lab as lab


class Clock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 0.0001)


class Future:
    def __init__(self, value, clock, delay=0):
        self.value, self.clock = value, clock
        self.ready = clock.now + delay

    def done(self):
        return self.clock.now >= self.ready

    def result(self):
        self.clock.now = max(self.clock.now, self.ready)
        return self.value


class Bus:
    def __init__(self, clock, *, fail=False, block=0):
        self.clock, self.fail, self.block = clock, fail, block
        self.writes, self.completed = [], []

    def sync_write(self, *args, **kwargs):
        self.writes.append(self.clock.now)
        self.clock.now += self.block
        self.completed.append(self.clock.now)
        if self.fail:
            raise OSError("simulated partial write")


class RuntimeTests(unittest.TestCase):
    def live(self, *, mode="probe", fail=False, block=0, read_block=0, gap=0.5, infer_delay=0.05):
        clock = Clock()
        bus = Bus(clock, fail=fail, block=block)
        holds = []
        report = dict(commands=0, plans=0, max_chunk_first_arm_gap=0,
                      write_attempted=False, chunks_ended_stale=0, chunks_played_in_full=0,
                      steps_previewed=0, max_observed_excursion=dict.fromkeys(lab.JOINTS, 0.0))
        args = SimpleNamespace(mode=mode, model=ROOT, port="COM10", top=1, wrist=0)
        pose = (0.0,) * 6
        actions = [[gap] * 6 for _ in range(8)]

        def sample(*_):
            frames = {r: (None, clock.now) for r in ("top", "wrist")}
            return frames, pose, clock.now, clock.now

        def read(*_):
            clock.now += read_block
            return pose

        def predictor(*_):
            return actions, 50.0

        class Executor:
            def __init__(self, **_):
                pass

            def submit(self, fn, *values):
                return Future(fn(*values), clock, infer_delay if fn is predictor else 0)

            def shutdown(self, **_):
                pass

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            for name, value in {
                "time": clock, "ThreadPoolExecutor": Executor,
                "bus_connect": lambda *_: bus, "verify_position_mode": lambda *_: None,
                "read_joints": read, "key_stop": lambda *_: None,
                "hold": lambda *_: holds.append(True),
                "camera_pair": lambda *_: sample()[0],
            }.items():
                stack.enter_context(patch.object(lab, name, value))
            stack.enter_context(patch.object(lab.sh, "open_cameras", return_value={}))
            stack.enter_context(patch.object(lab.sh, "sample", sample))
            stack.enter_context(patch.object(lab.sh, "save_images", return_value=None))
            stack.enter_context(patch.dict(lab.STAGES, {mode: 0.8}))
            stack.enter_context(patch("builtins.input", return_value="START " + mode.upper()))
            with patch.object(lab.TrialMotionGuard, "check_following", autospec=True) as follow:
                try:
                    outcome = lab.run_live(args, {}, pose, ((-180,) * 6, (180,) * 6),
                                           {"start_id": "X", "layout_id": "X"}, Path(folder), report,
                                           predictor_factory=lambda *_: predictor)
                except (lab.StopTrial, OSError) as error:
                    outcome = str(error)
                follow_calls = follow.call_count
        return outcome, bus, report, holds, follow_calls

    def test_prediction_never_writes_or_holds(self):
        outcome, bus, report, holds, _ = self.live(mode="predict")
        self.assertEqual(outcome, "time_limit")
        self.assertGreater(report["steps_previewed"], 0)
        self.assertEqual(bus.writes, [])
        self.assertEqual(holds, [])

    def test_blocking_write_cannot_cause_catchup_burst(self):
        _, bus, report, holds, _ = self.live(block=0.09)
        self.assertGreater(report["commands"], 1)
        for completed, next_write in zip(bus.completed, bus.writes[1:]):
            self.assertGreaterEqual(next_write - completed + 1e-9, lab.TICK)
        self.assertEqual(holds, [True])

    def test_failed_write_still_attempts_hold(self):
        outcome, bus, report, holds, _ = self.live(fail=True)
        self.assertIn("simulated partial write", outcome)
        self.assertTrue(report["write_attempted"])
        self.assertEqual(report["commands"], 0)
        self.assertEqual(len(bus.writes), 1)
        self.assertEqual(holds, [True])

    def test_probe_checks_following_while_waiting_for_next_plan(self):
        _, _, report, _, follow_calls = self.live(infer_delay=0.3)
        self.assertGreater(report["commands"], 0)
        # observe() checks once per command; additional checks must come from waits.
        self.assertGreater(follow_calls, report["commands"])

    def test_expired_plans_are_not_sent(self):
        _, bus, report, holds, _ = self.live(infer_delay=0.43)
        self.assertGreater(report["chunks_ended_stale"], 0)
        self.assertEqual(bus.writes, [])
        self.assertEqual(holds, [])

    def test_slow_position_read_prevents_motion(self):
        outcome, bus, _, _, _ = self.live(read_block=0.23)
        self.assertEqual(outcome, "PRE_WRITE_DATA_STALE")
        self.assertEqual(bus.writes, [])

    def test_initial_gap_rejected_before_write(self):
        outcome, bus, _, holds, _ = self.live(gap=13)
        self.assertIn("INITIAL_ACTION_GAP", outcome)
        self.assertEqual(bus.writes, [])
        self.assertEqual(holds, [])

    def test_following_guard_unchanged_stall_and_progress(self):
        guard = lab.TrialMotionGuard()
        q, target = (0,) * 6, (2,) * 5 + (0,)
        guard.check_following(0, target, q)
        with self.assertRaisesRegex(lab.StopTrial, "ACTUATOR_NOT_FOLLOWING"):
            guard.check_following(1.25, target, q)
        guard = lab.TrialMotionGuard()
        guard.check_following(0, target, q)
        guard.check_following(1.2, target, (0.35,) * 5 + (0,))
        guard.check_following(1.3, target, (0.35,) * 5 + (0,))

    def test_freshness_each_source(self):
        lab.check_write_freshness(1, .9, .7, .9, .42)
        for read, plan, image in ((.7, .7, .9), (.9, .5, .9), (.9, .7, .7)):
            with self.assertRaisesRegex(lab.StopTrial, "PRE_WRITE_DATA_STALE"):
                lab.check_write_freshness(1, read, plan, image, .42)

    def test_act_model_rejected_by_diffusion_validation(self):
        cfg = lab.sh.read_json(ROOT / "model_metadata" / "config.json")
        cfg["type"] = "act"
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.json").write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "Expected Diffusion"):
                lab.sh.validate_inputs(Path(folder), Path(folder) / "missing_calibration.json")

    def test_packaged_leader_selected_before_external_fallback(self):
        args = SimpleNamespace(calibration=lab.sh.CAL, port="COM10", leader_port="COM11")
        calls = []
        fake = SimpleNamespace(leader_reset=lambda cfg: calls.append(cfg))
        loader = SimpleNamespace(exec_module=lambda module: None)
        with patch.object(lab.importlib.util, "spec_from_file_location", return_value=SimpleNamespace(loader=loader)) as spec, \
             patch.object(lab.importlib.util, "module_from_spec", return_value=fake):
            lab.leader_fallback(args, (0,) * 6)
        self.assertEqual(Path(spec.call_args.args[1]), ROOT / "ACT_real_robot_test_20261118" / "act_lab.py")
        self.assertEqual(calls[0]["follower_port"], "COM10")

    def test_state_audit_read_only(self):
        class ReadBus:
            apply_drive_mode = False
            def sync_read(self, register, *, normalize, num_retry):
                return dict.fromkeys(lab.JOINTS, 0 if normalize else 2048)
            def sync_write(self, *_args, **_kwargs):
                raise AssertionError("Audit must never write")
        cal = {j: {"id": i, "range_min": 0, "range_max": 4095} for i, j in enumerate(lab.JOINTS, 1)}
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(out=Path(folder), port="COM10", calibration=Path(folder) / "cal.json")
            args.calibration.write_text(json.dumps(cal))
            with patch.object(lab, "bus_connect", return_value=ReadBus()):
                self.assertEqual(lab.state_audit(args), 0)
            report = json.loads(next(Path(folder).glob("state_audit_*.json")).read_text())
            self.assertEqual(len(report["samples"]), 3)
            self.assertFalse(report["write_attempted"])

    def test_state_audit_invalid_calibration_fails_before_connection(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(out=Path(folder), port="COM10", calibration=Path(folder) / "cal.json")
            args.calibration.write_text("{}")
            with patch.object(lab, "bus_connect") as connect:
                self.assertEqual(lab.state_audit(args), 1)
                connect.assert_not_called()
            report = json.loads(next(Path(folder).glob("state_audit_*.json")).read_text())
            self.assertIn("error", report)
            self.assertFalse(report["write_attempted"])


if __name__ == "__main__":
    unittest.main()
