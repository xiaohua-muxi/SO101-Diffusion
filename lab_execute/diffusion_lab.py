"""Supervised deployment of the SO-101 70-demo Diffusion Policy on Windows."""

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import lab_shadow as sh


HERE = Path(__file__).resolve().parent
JOINTS = sh.JOINTS
TICK = 1 / sh.FPS
SEED = 2311
SEED_7500 = 2324
SEED_S1_PICK_PLACE_10000 = 2332
FIRST_ARM_GAP = 12.0
FIRST_GRIP_GAP = 30.0
MAX_LIVE_ARM_GAP = 30.0
MAX_LIVE_GRIP_GAP = 45.0
STEP_LIMIT = (0.75,) * 5 + (2.0,)
# Keep small changes between commands, but allow the setpoint enough lead
# over measured position to avoid pinning it inside a servo's deadband.
MEASURED_LEAD = (2.0,) * 5 + (4.0,)
TRACK_LIMIT = (6.0,) * 5 + (12.0,)
# Give the elbow room to engage on the observed S1/O_LEFT startup while
# retaining one degree of margin to the independent following-error stop.
S1_ELBOW_LEAD = 5.0
# The S1 approach requested about five degrees of wrist travel while the
# encoder held still under the generic two-degree command lead.
S1_WRIST_LEAD = 5.0
OBS_TIMEOUT = 0.22
PLAN_MAX_AGE = 0.42     # From the newer of the two observations.
PLAN_TIMEOUT = 0.55
PREFETCH_AFTER = 3
NO_DEPARTURE_S = 8.0
NO_DEPARTURE_DEG = 3.0
START_JOIN_EXCURSION_DEG = 15.0
EXECUTOR_VERSION = "20261127-reviewed-r1"
AVAILABLE_CHECKPOINTS = (7500, 10000)
RESET_STEP = (0.25,) * 5 + (1.0,)
# Match the existing ACT reset ramp, rather than the smaller policy-trial lead.
# The near-start entry gate and calibrated/demonstration limits still apply.
RESET_LEAD = (10.0,) * 5 + (20.0,)
RESET_ENTRY_LIMIT = (12.0,) * 5 + (15.0,)
RESET_TOLERANCE = (2.0,) * 6
DIFFUSION_RESET_TOLERANCE = (2.0, 2.0, 2.0, 3.0, 2.0, 2.0)
RESET_TIMEOUT = 12.0
RESET_STALL_S = 1.5
RESET_PROGRESS = (0.25,) * 5 + (0.75,)
RESET_GOAL_READBACK_TOL = (0.20,) * 5 + (0.50,)
RETURN_MATCH = 1.5
RETURN_STAGE = 6.0
RETURN_STAGE_MAX = 8.0
RETURN_MAIN_MAX = 24.0
RETURN_WRIST_MAX = 12.0
RETURN_GRIP_MAX = 10.0
STAGES = {"predict": 8, "probe": 5, "lift": 45, "full": 90}


class StopTrial(Exception):
    pass


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def finite(values):
    values = tuple(float(x) for x in values)
    if len(values) != len(JOINTS) or not all(math.isfinite(x) for x in values):
        raise StopTrial("NONFINITE_OR_WRONG_JOINT_ORDER")
    return values


def read_reference(model, episode, calibration):
    import pyarrow.dataset as ds

    root = Path(sh.read_json(model / "train_config.json")["dataset"]["root"])
    split = sh.read_json(model.parents[2] / "episode_split.json")
    if episode not in split["train_episodes"]:
        raise ValueError(f"Episode {episode} is not in this run's training split.")
    with (root.parent / "collection_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        labels = {int(row["global_episode"]): row for row in csv.DictReader(file)}
    label = labels[episode]
    if label["status"] != "accepted" or label["usable"] != "1":
        raise ValueError("The selected episode is not an accepted usable demonstration.")
    frames = ds.dataset(root / "data", format="parquet").to_table(
        columns=["frame_index", sh.STATE], filter=ds.field("episode_index") == episode
    )
    candidates = [row[sh.STATE] for row in frames.to_pylist() if row["frame_index"] == 0]
    if len(candidates) != 1:
        raise ValueError(f"Expected one frame 0 for episode {episode}.")
    start = finite(candidates[0])
    stats = sh.read_json(root / "meta" / "stats.json")
    lower, upper = [], []
    for i, j in enumerate(JOINTS):
        cal = calibration[j]
        half = (cal["range_max"] - cal["range_min"]) * 180 / 4095
        lo_hw, hi_hw = (0.0, 100.0) if j == "gripper" else (-half, half)
        lo = max(lo_hw, min(stats[f]["min"][i] for f in (sh.STATE, "action")))
        hi = min(hi_hw, max(stats[f]["max"][i] for f in (sh.STATE, "action")))
        if not all(map(math.isfinite, (lo, hi))) or not lo < hi:
            raise ValueError(f"Invalid command envelope for {j}.")
        lower.append(lo)
        upper.append(hi)
    return label, start, (tuple(lower), tuple(upper))


def print_pose(tag, values):
    print(tag + ": " + ", ".join(f"{j}={v:.2f}" for j, v in zip(JOINTS, values)), flush=True)


def bus_connect(stack, port, calibration):
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    bus = FeetechMotorsBus(
        port=port,
        motors={j: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES)
                for i, j in enumerate(JOINTS, 1)},
        calibration={j: MotorCalibration(**calibration[j]) for j in JOINTS},
    )

    def disconnect():
        if bus.is_connected:
            bus.disconnect(disable_torque=False)

    stack.callback(disconnect)
    bus.connect()
    stored = bus.read_calibration()
    if set(stored) != set(JOINTS) or any(
        getattr(stored[j], k) != calibration[j][k]
        for j in JOINTS for k in ("id", "range_min", "range_max", "homing_offset")
    ):
        raise StopTrial("CALIBRATION_MISMATCH: no calibration changes made")
    return bus


def verify_position_mode(bus):
    for register, value in (("Operating_Mode", 0), ("Torque_Enable", 1)):
        observed = bus.sync_read(register, normalize=False, num_retry=0)
        if set(observed) != set(JOINTS) or any(observed[j] != value for j in JOINTS):
            raise StopTrial(f"ARM_NOT_READY: {register}={observed}; use the lab's Leader setup")


def read_joints(bus, calibration):
    raw = bus.sync_read("Present_Position", normalize=False, num_retry=0)
    if set(raw) != set(JOINTS):
        raise StopTrial("MISSING_JOINT_READ")
    joints = []
    for j in JOINTS:
        low, high = calibration[j]["range_min"], calibration[j]["range_max"]
        count = raw[j]
        if not low - 2 <= count <= high + 2:
            raise StopTrial(f"RAW_POSITION_OUTSIDE_CALIBRATION: {j}={count}")
        if j == "gripper":
            fraction = 100 * (min(high, max(low, count)) - low) / (high - low)
            joints.append(100 - fraction if bus.apply_drive_mode and calibration[j]["drive_mode"] else fraction)
        else:
            joints.append((count - (low + high) / 2) * 360 / 4095)
    return finite(joints)


def hold(bus, calibration):
    verify_position_mode(bus)
    raw = bus.sync_read("Present_Position", normalize=False, num_retry=0)
    if set(raw) != set(JOINTS) or any(
        not calibration[j]["range_min"] <= raw[j] <= calibration[j]["range_max"] for j in JOINTS
    ):
        raise StopTrial("Cannot verify raw positions for hold.")
    bus.sync_write("Goal_Position", raw, normalize=False, num_retry=0)
    goal = bus.sync_read("Goal_Position", normalize=False, num_retry=0)
    if goal != raw:
        raise StopTrial(f"Hold goal readback mismatch: {goal}")


def state_audit(args):
    """Collect sequential legacy/native samples; never choose a conversion or write a goal."""
    path = args.out.resolve() / f"state_audit_{stamp()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"version": EXECUTOR_VERSION, "port": args.port,
              "calibration": str(args.calibration.resolve()), "write_attempted": False,
              "note": "Sequential reads, not the same encoder sample. Keep the arm stationary.",
              "samples": []}
    try:
        calibration = sh.read_json(args.calibration)
        if set(calibration) != set(JOINTS) or any(
            calibration[j]["id"] != i
            or not 0 <= calibration[j]["range_min"] < calibration[j]["range_max"] <= 4095
            for i, j in enumerate(JOINTS, 1)
        ):
            raise ValueError("Unexpected follower calibration; no audit device opened.")
        with ExitStack() as stack:
            bus = bus_connect(stack, args.port, calibration)
            for _ in range(3):
                started = time.perf_counter()
                legacy = read_joints(bus, calibration)
                native = bus.sync_read("Present_Position", normalize=True, num_retry=0)
                if set(native) != set(JOINTS):
                    raise StopTrial("MISSING_JOINT_READ")
                native = finite(native[j] for j in JOINTS)
                report["samples"].append({
                    "legacy": dict(zip(JOINTS, legacy)), "native": dict(zip(JOINTS, native)),
                    "native_minus_legacy": dict(zip(JOINTS, (a-b for a, b in zip(native, legacy)))),
                    "read_duration_s": time.perf_counter() - started,
                })
    except (OSError, ValueError, RuntimeError, KeyError, StopTrial) as error:
        report["error"] = f"{type(error).__name__}: {error}"
    write_json(path, report)
    print(f"STATE_AUDIT_REPORT: {path}", flush=True)
    return int("error" in report)


def check_write_freshness(now, read_started, plan_time, last_seen_pair, plan_max_age):
    # Include time spent blocked in the position read and later register checks.
    if (now - read_started > OBS_TIMEOUT or now - plan_time > plan_max_age
            or now - last_seen_pair > OBS_TIMEOUT):
        raise StopTrial("PRE_WRITE_DATA_STALE")


def key_stop(mode):
    import msvcrt

    while msvcrt.kbhit():
        key = msvcrt.getwch().lower()
        if key in ("\x00", "\xe0"):
            if msvcrt.kbhit():
                msvcrt.getwch()
            continue
        if key in (" ", "q", "\x1b"):
            return "operator_stop"
        if (mode, key) in (("lift", "l"), ("full", "d")):
            return "operator_observed_lift" if mode == "lift" else "operator_observed_completion"
    return None


def require_start(current, reference, mode, *, verified_reset=False, tolerance=RESET_TOLERANCE):
    gaps = tuple(abs(a - b) for a, b in zip(current, reference))
    print_pose("START_POSE_GAPS", gaps)
    if verified_reset:
        for joint, gap, limit in zip(JOINTS, gaps, tolerance):
            if gap > limit:
                unit = "%-points" if joint == "gripper" else "deg"
                raise StopTrial(f"START_POSE_DRIFT: {joint} gap={gap:.2f} {unit}, limit={limit:.2f}")
    if mode != "predict" and (max(gaps[:5]) > 8 or gaps[-1] > 12):
        raise StopTrial("START_POSE_MISMATCH: compare with the selected demonstration; use Leader to return")


def validate_gap(raw, q, first=False):
    gaps = tuple(abs(a - b) for a, b in zip(raw, q))
    arm, grip = (FIRST_ARM_GAP, FIRST_GRIP_GAP) if first else (MAX_LIVE_ARM_GAP, MAX_LIVE_GRIP_GAP)
    if max(gaps[:5]) > arm or gaps[-1] > grip:
        tag = "INITIAL_ACTION_GAP" if first else "POLICY_TARGET_TOO_FAR"
        raise StopTrial(f"{tag}: arm={max(gaps[:5]):.2f} deg, gripper={gaps[-1]:.2f} %-points")
    return max(gaps[:5]), gaps[-1]


def limit_command(candidate, measured, last, bounds, probe_origin=None, *, steps=STEP_LIMIT, lead=MEASURED_LEAD):
    q, last, candidate = map(finite, (measured, last, candidate))
    out = []
    for i, (j, x, old, want) in enumerate(zip(JOINTS, q, last, candidate)):
        allowed_min, allowed_max = bounds[0][i], bounds[1][i]
        if probe_origin is not None:
            excursion = 12 if j == "gripper" else 10
            allowed_min = max(allowed_min, probe_origin[i] - excursion)
            allowed_max = min(allowed_max, probe_origin[i] + excursion)
        slack = 1.5 if j == "gripper" else 0.6
        if not allowed_min - slack <= x <= allowed_max + slack:
            raise StopTrial(f"MEASURED_OUTSIDE_ENVELOPE: {j}={x:.2f}")
        step = steps[i]
        lo = max(allowed_min, x - lead[i], old - step)
        hi = min(allowed_max, x + lead[i], old + step)
        if lo > hi:
            raise StopTrial(f"LIMIT_OR_TRACKING_CONFLICT: {j} measured={x:.2f}, last={old:.2f}")
        out.append(min(hi, max(lo, want)))
    return tuple(out)


def camera_pair(cameras, previous):
    pair = {}
    for role, cam in cameras.items():
        with cam.frame_lock:
            pair[role] = (cam.latest_frame, cam.latest_timestamp)
    now = time.perf_counter()
    if not all(frame is not None and ts is not None and 0 <= now-ts <= 0.100
               and (previous is None or ts > previous[role][1]) for role, (frame, ts) in pair.items()):
        return None
    if abs(pair["top"][1] - pair["wrist"][1]) > 0.065:
        return None
    if any(frame.shape != (480, 640, 3) or str(frame.dtype) != "uint8" for frame, _ in pair.values()):
        raise StopTrial("CAMERA_FRAME_SHAPE_CHANGED")
    return pair


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_servo_status(bus):
    joints = ("shoulder_lift", "elbow_flex", "wrist_flex")
    registers = (
        "Status", "Torque_Enable", "Operating_Mode", "Moving",
        "Present_Position", "Goal_Position", "Present_Velocity",
        "Present_Voltage", "Present_Temperature", "Present_Current", "Present_Load",
        "P_Coefficient", "I_Coefficient", "D_Coefficient", "CW_Dead_Zone", "CCW_Dead_Zone",
        "Max_Torque_Limit", "Torque_Limit", "Protection_Current", "Overload_Torque",
    )
    readings, errors = {}, {}
    for register in registers:
        try:
            values = bus.sync_read(register, list(joints), normalize=False, num_retry=0)
            if set(values) != set(joints):
                raise ValueError(f"expected {joints}, got {tuple(values)}")
            readings[register] = values
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            errors[register] = str(error)
    return readings, errors


def servo_status(args):
    """Read the follower without opening cameras or loading a policy."""
    print("SERVO_STATUS_READ_ONLY: no position, torque, or calibration writes.", flush=True)
    path = args.out.resolve() / f"servo_status_{stamp()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"version": EXECUTOR_VERSION, "port": args.port, "state": "idle_snapshot"}
    try:
        calibration = sh.read_json(args.calibration)
        with ExitStack() as stack:
            bus = bus_connect(stack, args.port, calibration)
            readings, errors = read_servo_status(bus)
        report.update(raw_registers=readings, read_errors=errors)
        print("ELBOW_STATUS: " + " ".join(f"{name}={values['elbow_flex']}" for name, values in readings.items()), flush=True)
        if errors:
            print("SERVO_READ_ERRORS: " + ", ".join(errors), file=sys.stderr, flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, StopTrial) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        print(f"ERROR: {report['error']}", file=sys.stderr, flush=True)
    write_json(path, report)
    print(f"SERVO_STATUS_REPORT: {path}", flush=True)
    return int(bool(report.get("error") or report.get("read_errors")))


def reset_gaps(q, target):
    return tuple(abs(a - b) for a, b in zip(q, target))


def check_reset_entry(q, target):
    gaps = reset_gaps(q, target)
    print_pose("AUTO_RESET_GAPS", gaps)
    if any(gap > limit for gap, limit in zip(gaps, RESET_ENTRY_LIMIT)):
        raise StopTrial("AUTO_RESET_TOO_FAR: use Leader to move back near the Diffusion reference")


def staged_return(args, q, reference, bounds):
    """Pick one short return target on the latest compatible measured trace."""
    lower, upper = bounds
    envelope = (RETURN_MAIN_MAX,) * 3 + (RETURN_WRIST_MAX,) * 2 + (RETURN_GRIP_MAX,)
    if any(gap > limit for gap, limit in zip(reset_gaps(q, reference), envelope)):
        raise StopTrial("AUTO_RESET_TOO_FAR: outside the staged return area; use Leader")
    folders = sorted((p for p in args.out.iterdir() if p.name.startswith(("lift_", "full_", "probe_"))),
                     key=lambda p: p.name.split("_", 1)[1], reverse=True)
    for folder in folders:
        try:
            summary = sh.read_json(folder / "summary.json")
            if summary.get("commands", 0) < 2:
                continue
            if (summary.get("port") != args.port or summary.get("episode") != args.episode
                    or not summary.get("reference") or
                    max(reset_gaps(summary["reference"], reference)) > 0.01):
                continue
            if summary.get("hold") != "goal_readback_verified":
                break
            with (folder / "actions.csv").open(encoding="utf-8-sig", newline="") as stream:
                path = [finite(float(row["measured_" + j]) for j in JOINTS)
                        for row in csv.DictReader(stream) if row["sent"] == "1"]
        except (OSError, ValueError, KeyError):
            break
        if (not path or any(g > gate for g, gate in zip(reset_gaps(path[0], reference), RESET_ENTRY_LIMIT))):
            break
        # Discard untrusted traces, including large sample jumps or a wide workspace excursion.
        if any(any(g > limit for g, limit in zip(reset_gaps(p, reference), envelope))
               or any(not lo <= value <= hi for lo, value, hi in zip(lower, p, upper))
               for p in path) or any(max(reset_gaps(a, b)) > 2.0 for a, b in zip(path, path[1:])):
            break
        index = min(range(len(path)), key=lambda i: sum(g*g for g in reset_gaps(q, path[i])))
        if max(reset_gaps(q, path[index])) > RETURN_MATCH:
            break
        distance_home = max(reset_gaps(q, reference)[:5])
        for earlier in range(index - 1, -1, -1):
            target = path[earlier]
            gaps = reset_gaps(q, target)
            if (RETURN_STAGE <= max(gaps[:5]) <= RETURN_STAGE_MAX
                    and gaps[-1] <= 2.0
                    and max(reset_gaps(target, reference)[:5]) <= distance_home - 3.0
                    and return_segment_matches(q, target, path[earlier:index+1])):
                return target, folder.name
        break
    raise StopTrial("AUTO_RESET_NO_MATCHED_TRACE: use Leader; no return motion sent")


def return_segment_matches(start, target, samples):
    """Reject shortcuts across corners; require the line to stay near the recorded trace."""
    delta = tuple(b - a for a, b in zip(start, target))
    n = math.ceil(max(map(abs, delta)) / 0.5)
    return all(any(max(reset_gaps(tuple(a + b * i / n for a, b in zip(start, delta)), sample))
                   <= RETURN_MATCH for sample in samples)
               for i in range(n + 1))


def reverses_arm_step(jump, travel):
    return abs(jump) >= 6.0 and abs(travel) >= 1.0 and jump * travel < 0


def grasp_plan_start(plan, last_goal, measured, previous, tail):
    """Skip a repeated prefix only when an existing action fits the issued pose."""
    if previous is None or tail is None:
        return 0
    travel = tuple(tail[i] - previous[i] for i in range(3))
    head = plan[0]
    reversals = tuple(i for i in range(3) if reverses_arm_step(head[i] - tail[i], travel[i]))
    plan_travel = tuple(plan[-1][i] - head[i] for i in range(3))
    # At startup a new plan can replay the old prefix even while the last
    # command still trails the model's previous, unexecuted target.
    rewinds = {i: math.copysign(1, plan_travel[i]) for i in (1, 2)
               if abs(plan_travel[i]) >= 3.0 and abs(head[i] - last_goal[i]) >= 2.0
               and (head[i] - last_goal[i]) * plan_travel[i] < 0}
    if not reversals and not rewinds:
        return 0
    if any(i in rewinds and travel[i] * rewinds[i] < 0 for i in reversals):
        return 0
    directions = {**rewinds, **{i: math.copysign(1, travel[i]) for i in reversals}}

    # A gripper transition belongs to its original action sequence. Also keep
    # at least two actions so that a join retains some forward motion.
    grip_floor = grip_ceiling = head[-1]
    best_offset = 0
    best_error = sum((head[i] - last_goal[i]) ** 2 for i in range(5))
    for offset in range(1, len(plan) - 1):
        action = plan[offset]
        grip_floor = min(grip_floor, action[-1])
        grip_ceiling = max(grip_ceiling, action[-1])
        if grip_ceiling - grip_floor > STEP_LIMIT[-1]:
            break
        next_action = plan[offset + 1]
        if any((next_action[i] - action[i]) * direction <= 0 for i, direction in directions.items()):
            continue
        if any(reverses_arm_step(action[i] - last_goal[i], travel[i]) for i in range(3)):
            continue
        if any((action[i] - last_goal[i]) * direction < -STEP_LIMIT[i] for i, direction in directions.items()):
            continue
        if max(abs(action[i] - measured[i]) for i in range(5)) > FIRST_ARM_GAP:
            continue
        error = sum((action[i] - last_goal[i]) ** 2 for i in range(5))
        if error + STEP_LIMIT[0] ** 2 < best_error:
            best_offset, best_error = offset, error
    return best_offset


class TrialMotionGuard:
    """Stop for sustained command without encoder motion, with optional seam checks."""

    def __init__(self, *, stop_on_plan_reversal=True):
        self.plan = None
        self.tail = self.previous = None
        self.issued = deque(maxlen=5) if stop_on_plan_reversal else None
        self.reversals = {i: deque() for i in range(3)} if stop_on_plan_reversal else {}
        self.follow = {}

    def observe(self, now, plan, candidate, bounded, q):
        if self.issued is not None and self.plan != plan and len(self.issued) >= 2:
            first, last = self.issued[0], self.issued[-1]
            for i, events in self.reversals.items():
                travel = last[i] - first[i]
                desired_change = candidate[i] - last[i]
                next_step = bounded[i] - last[i]
                # Count a reversal only when the command would actually turn
                # the joint back against the recent issued direction.
                if (reverses_arm_step(desired_change, travel)
                        and abs(next_step) >= STEP_LIMIT[i] / 2 and next_step * travel < 0):
                    events.append(now)
                while events and now - events[0] > 1.5:
                    events.popleft()
                if len(events) >= 3:
                    raise StopTrial(f"REPEATED_PLAN_REVERSAL: {JOINTS[i]}")
        self.check_following(now, bounded, q)
        self.previous, self.tail, self.plan = self.tail or candidate, candidate, plan
        if self.issued is not None:
            self.issued.append(bounded)

    def check_following(self, now, bounded, q):
        for i in range(5):
            demand = bounded[i] - q[i]
            if abs(demand) < 1.75:
                self.follow.pop(i, None)
                continue
            direction = math.copysign(1, demand)
            old_direction, old_q, since = self.follow.setdefault(i, (direction, q[i], now))
            if direction != old_direction or (q[i] - old_q) * direction >= 0.35:
                self.follow[i] = (direction, q[i], now)
            elif now - since >= 1.25:
                raise StopTrial(f"ACTUATOR_NOT_FOLLOWING: {JOINTS[i]} measured={q[i]:.2f} "
                                f"requested={bounded[i]:.2f}")


def capture_reset_feedback(bus, report, elapsed, present, sent):
    goal = bus.sync_read("Goal_Position", normalize=True, num_retry=0)
    if set(goal) != set(JOINTS):
        raise StopTrial("RESET_GOAL_READBACK_MISSING")
    goal = finite(goal[j] for j in JOINTS)
    report["reset_feedback"].append({"elapsed_s": round(elapsed, 3), "present": present,
                                     "last_command": sent, "goal_readback": goal})
    errors = reset_gaps(goal, sent)
    if any(gap > tol for gap, tol in zip(errors, RESET_GOAL_READBACK_TOL)):
        joint = max(range(len(JOINTS)), key=lambda i: errors[i] / RESET_GOAL_READBACK_TOL[i])
        raise StopTrial(f"RESET_GOAL_NOT_APPLIED: {JOINTS[joint]} sent={sent[joint]:.2f} "
                        f"goal_readback={goal[joint]:.2f} present={present[joint]:.2f}")
    return goal


def capture_live_goal_feedback(bus, report, elapsed, present, sent):
    sample = {
        "elapsed_s": round(elapsed, 3),
        "commands": report["commands"],
        "present": dict(zip(JOINTS, present)),
        "last_command": dict(zip(JOINTS, sent)),
    }
    try:
        goal = bus.sync_read("Goal_Position", normalize=True, num_retry=0)
        if set(goal) != set(JOINTS):
            raise StopTrial("LIVE_GOAL_READBACK_MISSING")
        goal = finite(goal[j] for j in JOINTS)
        sample["goal_readback"] = dict(zip(JOINTS, goal))
        sample["goal_minus_command"] = dict(zip(JOINTS, (a - b for a, b in zip(goal, sent))))
    except (OSError, RuntimeError, ValueError, StopTrial) as error:
        sample["error"] = f"{type(error).__name__}: {error}"
    report.setdefault("live_goal_feedback", []).append(sample)


def run_auto_reset(args, calibration, reference, bounds, report):
    tolerance = getattr(args, "reset_tolerance", RESET_TOLERANCE)
    with ExitStack() as stack:
        print_pose("AUTO_RESET_TARGET_DIFFUSION", reference)
        bus = bus_connect(stack, args.port, calibration)
        read = lambda: read_joints(bus, calibration)
        initial = read()
        report["reset_initial"] = initial
        report["reset_final"] = initial
        print_pose("AUTO_RESET_CURRENT", initial)
        distant = any(g > limit for g, limit in zip(reset_gaps(initial, reference), RESET_ENTRY_LIMIT))
        target, trace = staged_return(args, initial, reference, bounds) if distant else (reference, None)
        report["reset_stage_target"], report["reset_trace"] = target, trace
        check_reset_entry(initial, target)
        verify_position_mode(bus)
        if all(gap <= limit for gap, limit in zip(reset_gaps(initial, reference), tolerance)):
            time.sleep(0.25)
            if key_stop("reset"):
                return "operator_stop"
            settled = read()
            report["reset_final"] = settled
            if all(gap <= limit for gap, limit in zip(reset_gaps(settled, reference), tolerance)):
                print("Already within reset tolerance; no position commands needed.")
                return "reset_ok"
            check_reset_entry(settled, target)
        print("Clear the return path, including cube and obstacle. Keep the independent stop accessible.")
        if trace:
            print(f"AUTO_RESET_TRACE: {trace}; one return segment only.")
            print_pose("AUTO_RESET_SEGMENT_TARGET", target)
        print("Space / Q / Esc cancel motion. This is not collision avoidance.")
        if input("Type RESET to move slowly: ").strip().upper() not in (
            {"RESET", "RESET STEP"} if trace else {"RESET"}
        ):
            print("AUTO_RESET_CANCELLED: confirmation did not match; no motion sent.")
            return "cancelled"
        verify_position_mode(bus)
        q = last = read()
        if trace and max(reset_gaps(q, initial)) > 0.5:
            raise StopTrial("AUTO_RESET_POSE_CHANGED: select A again to check current position")
        check_reset_entry(q, target)
        start = time.perf_counter()
        report["reset_feedback"] = []
        report["reset_lead_limits"] = RESET_LEAD
        lower, upper = bounds
        if any(not lo <= value <= hi for lo, value, hi in zip(lower, target, upper)):
            raise StopTrial("RESET_REFERENCE_OUTSIDE_COMMAND_ENVELOPE")
        near_since = None
        watch = {}
        next_sample = start
        try:
            while time.perf_counter() - start < RESET_TIMEOUT:
                tick = time.perf_counter()
                if key_stop("reset"):
                    return "operator_stop"
                present = read()
                if max(reset_gaps(present, q)[:5]) > 5:
                    raise StopTrial("RESET_JOINT_READ_DISCONTINUITY")
                q = present
                report["reset_final"] = q
                for j, excursion in zip(JOINTS, reset_gaps(q, initial)):
                    report["max_observed_excursion"][j] = max(report["max_observed_excursion"][j], excursion)
                errors = reset_gaps(q, target)
                if any(g > limit + 3 for g, limit in zip(errors, RESET_ENTRY_LIMIT)):
                    raise StopTrial("RESET_LEFT_NEAR_START_RANGE")
                if trace and max(reset_gaps(q, initial)) > RETURN_STAGE_MAX + 1:
                    raise StopTrial("RESET_SEGMENT_EXCURSION_EXCEEDED")
                if report["commands"] and tick >= next_sample:
                    capture_reset_feedback(bus, report, tick - start, q, last)
                    next_sample = tick + 0.35
                for i, error in enumerate(errors):
                    # Only call it a stall once the ramp has actually reached the target
                    # or its permitted lead, and then waited for real encoder progress.
                    demand = abs(last[i] - q[i])
                    if error <= tolerance[i] or demand < min(error, RESET_LEAD[i]) - RESET_STEP[i]:
                        watch.pop(i, None)
                        continue
                    best, since = watch.setdefault(i, (error, tick))
                    if best - error >= RESET_PROGRESS[i]:
                        watch[i] = error, tick
                    elif tick - since >= RESET_STALL_S:
                        goal = capture_reset_feedback(bus, report, tick - start, q, last)
                        raise StopTrial(f"RESET_STALLED: {JOINTS[i]} target={target[i]:.2f} "
                                        f"goal_readback={goal[i]:.2f} present={q[i]:.2f}")
                if (trace or last == target) and all(gap <= limit for gap, limit in zip(errors, tolerance)):
                    if near_since is None:
                        near_since = tick
                    if tick - near_since >= 0.25:
                        if trace:
                            return "reset_segment_ok"
                        verify_position_mode(bus)
                        final = read()
                        capture_reset_feedback(bus, report, time.perf_counter() - start, final, last)
                        report["reset_final"] = final
                        if key_stop("reset"):
                            return "operator_stop"
                        # Goal readback is already checked against the command above.
                        # Compare the measured pose to the same reference as the start gate.
                        if any(gap > limit for gap, limit in zip(reset_gaps(final, reference), tolerance)):
                            return "reset_final_mismatch"
                        # Keep the reset goal already written and verified. Replacing it with
                        # the measured pose here can remove the correction and let the joint drift.
                        report["hold"] = "reset_target_readback_verified"
                        return "reset_ok"
                else:
                    near_since = None
                limited = limit_command(target, q, last, bounds, steps=RESET_STEP, lead=RESET_LEAD)
                if key_stop("reset"):
                    return "operator_stop"
                report["write_attempted"] = True
                bus.sync_write("Goal_Position", dict(zip(JOINTS, limited)), normalize=True, num_retry=0)
                last = limited
                report["commands"] += 1
                time.sleep(max(0.0, tick + TICK - time.perf_counter()))
            return "reset_timeout"
        finally:
            if report["write_attempted"] and report["hold"] != "reset_target_readback_verified":
                try:
                    hold(bus, calibration)
                    report["hold"] = "goal_readback_verified"
                    report["reset_final"] = read()
                except (Exception, KeyboardInterrupt) as error:
                    report["hold"] = f"unverified: {error}"
                    print("HOLD_NOT_VERIFIED: use the lab's independent stop if needed.", file=sys.stderr)


def collect_result(mode):
    if mode not in ("lift", "full"):
        return None
    print("\nRecord what actually happened; stop keys and timeout do not imply success.")
    result = {}
    keys = ["assisted", "grasped", "lifted_clear", "unintended_contact"]
    if mode == "full":
        keys += ["placed_inside_g", "released", "returned_to_start"]
    for key in keys:
        try:
            ans = input(f"{key} [y/n, Enter=unknown]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        result[key] = True if ans == "y" else False if ans == "n" else None
    return result


def run_live(args, calibration, reference, bounds, label, out, report, *,
             predictor_factory=sh.make_predictor, chunk_frames=sh.CHUNK,
             prefetch_after=PREFETCH_AFTER, plan_max_age=PLAN_MAX_AGE, seed=SEED,
             lead_limits=MEASURED_LEAD, after_departure_seed=None):
    span = STAGES[args.mode]
    motion = args.mode != "predict"
    diffusion_pick_place = args.mode in ("lift", "full") and not getattr(args, "act70", False)
    align_grasp = (diffusion_pick_place
                   and (label["start_id"], label["layout_id"]) == ("S1", "O_LEFT"))
    verified_reset = getattr(args, "require_verified_reset", False) and motion
    tolerance = getattr(args, "reset_tolerance", RESET_TOLERANCE)
    report["inference_seed"] = seed
    if after_departure_seed is not None:
        report["after_departure_seed"] = after_departure_seed
        report["seed_switch"] = None
    if align_grasp:
        report["grasp_plan_joins"] = []
    if motion:
        report["command_lead_limits"] = dict(zip(JOINTS, lead_limits))
        report["stop_on_plan_reversal"] = not diffusion_pick_place
    runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="so101-policy")
    try:
        # Initialize CUDA and warm up on the inference worker, while no motion is authorized.
        predictor = runner.submit(predictor_factory, args.model).result()
        with ExitStack() as stack:
            file = stack.enter_context((out / "actions.csv").open("w", encoding="utf-8-sig", newline=""))
            plans_file = stack.enter_context((out / "plans.csv").open("w", encoding="utf-8-sig", newline=""))
            writer = csv.writer(file)
            writer.writerow(["elapsed_s", "plan", "offset", "plan_age_ms", "infer_ms", "sent",
                             *(f"{p}_{j}" for p in ("measured", "candidate", "bounded") for j in JOINTS)])
            plans_writer = csv.writer(plans_file)
            plans_writer.writerow(["plan", "offset", "first_seen_s", "infer_ms",
                                   *(f"candidate_{j}" for j in JOINTS)])
            cameras = sh.open_cameras(stack, args.top, args.wrist)
            bus = bus_connect(stack, args.port, calibration)
            read = lambda: read_joints(bus, calibration)
            previous = sh.sample(cameras, read)
            time.sleep(TICK)
            latest = sh.sample(cameras, read, previous[0])
            sh.save_images(out, "start", latest[0])
            print_pose("CURRENT", latest[1])
            require_start(latest[1], reference, args.mode, verified_reset=verified_reset, tolerance=tolerance)
            runner.submit(predictor, (previous, latest), seed).result()

            if motion:
                verify_position_mode(bus)
                print(f"STAGE={args.mode}, LIMIT={span}s, LAYOUT={label['start_id']}/{label['layout_id']}.")
                print_pose("COMMAND_LEAD_LIMITS", lead_limits)
                print("Stop keys: Space / Q / Esc. Keep the independent stop accessible.")
                if args.mode == "lift":
                    print("L: stop after the cube is independently lifted clear of the table.")
                if args.mode == "full":
                    print("D: stop after release inside G and the arm has retreated.")
                phrase = "START " + args.mode.upper()
                if input(f"Confirm clear workspace and observer at the stop; type {phrase}: ").strip() != phrase:
                    return "cancelled"
                for _ in range(3):
                    print("Arming in 3 s..." if _ == 0 else f"{3 - _}...", flush=True)
                    until = time.perf_counter() + 1
                    while time.perf_counter() < until:
                        if key_stop(args.mode):
                            return "cancelled"
                        time.sleep(0.02)
                verify_position_mode(bus)

            # Refresh both observations after any operator-held pause.
            previous = sh.sample(cameras, read)
            time.sleep(TICK)
            latest = sh.sample(cameras, read, previous[0])
            require_start(latest[1], reference, args.mode, verified_reset=verified_reset, tolerance=tolerance)
            t0 = time.perf_counter()
            next_tick = t0
            current_pair = latest[0]
            last_seen_pair = latest[3]
            last_q = last_sent = origin = latest[1]
            next_hw_check = t0 + 1
            plan_id, next_plan_id, offset, plan = 0, 0, 0, None
            plan_start_offset = 0
            pending = None
            plan_wait_from = t0
            active_seed = seed
            plan_seed = seed
            future = runner.submit(predictor, (previous, latest), active_seed)
            submitted = t0
            inference_duration = chunk_frames * TICK
            input_time = latest[3]
            armed = False
            motion_guard = TrialMotionGuard(stop_on_plan_reversal=not diffusion_pick_place)
            next_progress = t0
            try:
                while True:
                    stop = key_stop(args.mode)
                    if stop:
                        return stop
                    now = time.perf_counter()
                    if now - t0 >= span:
                        return "time_limit"
                    if now < next_tick:
                        time.sleep(min(0.004, next_tick - now))
                        continue
                    # No catch-up burst: a delayed tick never causes multiple writes.
                    next_tick = now + TICK
                    read_started = time.perf_counter()
                    q = read()
                    if max(abs(a-b) for a, b in zip(q[:5], last_q[:5])) > 10:
                        raise StopTrial("JOINT_READ_DISCONTINUITY")
                    last_q = q
                    for i, j in enumerate(JOINTS):
                        report["max_observed_excursion"][j] = max(
                            report["max_observed_excursion"][j], abs(q[i] - origin[i]))
                    primary_departure = max(report["max_observed_excursion"][j] for j in JOINTS[:3])
                    if args.mode in ("lift", "full") and now - t0 >= NO_DEPARTURE_S and primary_departure < NO_DEPARTURE_DEG:
                        raise StopTrial(f"NO_ARM_DEPARTURE: max shoulder/elbow excursion {primary_departure:.2f} deg")
                    if armed and any(abs(a-b) > m for a, b, m in zip(q, last_sent, TRACK_LIMIT)):
                        raise StopTrial("MEASURED_TRACKING_ERROR")
                    pair = camera_pair(cameras, current_pair)
                    now = time.perf_counter()
                    if pair is not None:
                        current_pair, last_seen_pair = pair, now
                        previous, latest = latest, (pair, q, now, now)
                    if now - last_seen_pair > OBS_TIMEOUT:
                        raise StopTrial("CAMERA_STALE")
                    if motion and now >= next_hw_check:
                        verify_position_mode(bus)
                        if armed and not getattr(args, "act70", False):
                            # Snapshot the last motion command before cleanup can overwrite the goal.
                            capture_live_goal_feedback(bus, report, now - t0, q, last_sent)
                        next_hw_check = now + 1

                    if future is not None:
                        if time.perf_counter() - submitted > PLAN_TIMEOUT:
                            raise StopTrial("INFERENCE_TIMEOUT")
                        if future.done():
                            result, infer_ms = future.result()
                            inference_duration = time.perf_counter() - submitted
                            if len(result) != chunk_frames:
                                raise StopTrial("WRONG_CHUNK_LENGTH")
                            valid = tuple(finite(a) for a in result)
                            next_plan_id += 1
                            pending = (next_plan_id, valid, input_time, infer_ms)
                            for i, action in enumerate(valid):
                                plans_writer.writerow([next_plan_id, i, round(input_time-t0, 4),
                                                       round(infer_ms, 1), *action])
                            future = None
                            report["plans"] = next_plan_id

                    # Register reads and result logging above may have blocked.
                    now = time.perf_counter()
                    # A new plan never replaces the unconsumed tail of a fresh plan.
                    if plan is not None and (offset >= chunk_frames or now - plan_time > plan_max_age):
                        if offset < chunk_frames:
                            report["chunks_ended_stale"] += 1
                        plan = None
                        plan_wait_from = now
                    if plan is None and pending is not None:
                        plan_id, candidate_plan, plan_time, infer_ms = pending
                        pending = None
                        if now - plan_time <= plan_max_age - TICK:
                            plan, offset = candidate_plan, 0
                            plan_seed = active_seed
                            first_gap, grip_gap = validate_gap(plan[0], q, first=not armed) if motion else (
                                max(abs(a-b) for a, b in zip(plan[0][:5], q[:5])), abs(plan[0][-1] - q[-1]))
                            if (align_grasp and armed
                                    and (after_departure_seed is not None or primary_departure <= START_JOIN_EXCURSION_DEG)):
                                offset = grasp_plan_start(plan, last_sent, q, motion_guard.previous, motion_guard.tail)
                                if offset:
                                    report["grasp_plan_joins"].append({
                                        "plan": plan_id, "start_offset": offset,
                                        "seed": plan_seed,
                                        "raw_head_arm_gap": first_gap,
                                        "used_head_arm_gap": max(abs(a-b) for a, b in zip(plan[offset][:5], q[:5])),
                                    })
                            plan_start_offset = offset
                            report["max_chunk_first_arm_gap"] = max(report["max_chunk_first_arm_gap"], first_gap)
                            if not armed and report["steps_previewed"] == 0:
                                print(f"FIRST_TARGET_GAP: arm={first_gap:.2f} deg, gripper={grip_gap:.2f} %-points", flush=True)
                                startup = tuple(plan[-1][i] - q[i] for i in (0, 1, 2))
                                report["first_plan_tail_delta_deg"] = dict(zip(JOINTS[:3], startup))
                                print("FIRST_PLAN_TAIL_DELTA: " + ", ".join(
                                    f"{j}={a:+.2f} deg" for j, a in zip(JOINTS[:3], startup)), flush=True)
                        else:
                            report["chunks_ended_stale"] += 1
                            report["last_rejected_plan"] = {
                                "plan": plan_id, "age_ms": round((now - plan_time) * 1000, 1),
                                "inference_ms": round(infer_ms, 1),
                            }
                    prefetch = plan is None or offset >= prefetch_after
                    if align_grasp and plan is not None:
                        usable_time = min((chunk_frames - offset) * TICK, plan_max_age - (now - plan_time))
                        prefetch = usable_time <= inference_duration + TICK
                    if (future is None and pending is None and prefetch
                            and latest[3] > input_time and 0 < latest[3] - previous[3] <= 0.085):
                        submitted, input_time = time.perf_counter(), latest[3]
                        if (after_departure_seed is not None and active_seed != after_departure_seed
                                and sh.s1_departed_start(latest[1], origin)):
                            active_seed = after_departure_seed
                            report["seed_switch"] = {"elapsed_s": round(now - t0, 3),
                                                     "plan": next_plan_id + 1, "measured": latest[1]}
                        future = runner.submit(predictor, (previous, latest), active_seed)

                    if plan is None:
                        if motion and armed:
                            motion_guard.check_following(now, last_sent, q)
                        if now - plan_wait_from > PLAN_TIMEOUT:
                            report["plan_wait"] = {
                                "wait_ms": round((now - plan_wait_from) * 1000, 1),
                                "last_completed_plan": next_plan_id,
                                "inference_in_flight": future is not None,
                                "observation_age_ms": round((now - latest[3]) * 1000, 1),
                                "observation_spacing_ms": round((latest[3] - previous[3]) * 1000, 1),
                            }
                            raise StopTrial("NO_FRESH_ACTION_PLAN")
                        continue
                    age = time.perf_counter() - plan_time
                    candidate = plan[offset]
                    if motion:
                        validate_gap(candidate, q)
                    limited = limit_command(candidate, q, last_sent if motion else q, bounds,
                                            origin if args.mode == "probe" else None, lead=lead_limits)
                    stop = key_stop(args.mode)
                    if stop:
                        return stop
                    tick_before_write = time.perf_counter()
                    if tick_before_write - t0 >= span:
                        return "time_limit"
                    check_write_freshness(tick_before_write, read_started, plan_time,
                                          last_seen_pair, plan_max_age)
                    age = tick_before_write - plan_time
                    if motion:
                        motion_guard.observe(tick_before_write, plan_id, candidate, limited, q)
                        # Mark the write attempt before the SDK call so cleanup also runs after a partial/failed write.
                        armed = True
                        report["write_attempted"] = True
                        bus.sync_write("Goal_Position", dict(zip(JOINTS, limited)), normalize=True, num_retry=0)
                        # Schedule from completion too: a blocking SDK write cannot
                        # make the next command fire immediately on return.
                        next_tick = max(next_tick, time.perf_counter() + TICK)
                        last_sent = limited
                        report["commands"] += 1
                    writer.writerow([round(tick_before_write-t0, 4), plan_id, offset, round(age*1000, 1),
                                     round(infer_ms, 1), int(motion), *q, *candidate, *limited])
                    report["steps_previewed"] += int(not motion)
                    if offset == chunk_frames - 1 and plan_start_offset == 0:
                        report["chunks_played_in_full"] += 1
                    offset += 1
                    if tick_before_write >= next_progress:
                        file.flush()
                        plans_file.flush()
                        print(f"{tick_before_write-t0:.1f}s plan={plan_id} sent={report['commands']} "
                              f"age={age*1000:.0f}ms gripper={q[-1]:.1f}% target={candidate[-1]:.1f}%", flush=True)
                        next_progress = tick_before_write + 1
            finally:
                # Only motion modes with a write attempt may send a hold. Never change torque here.
                if armed:
                    try:
                        hold(bus, calibration)
                        report["hold"] = "goal_readback_verified"
                        print("HOLD_GOAL_READBACK_OK: torque unchanged.", flush=True)
                    except (Exception, KeyboardInterrupt) as warning:
                        report["hold"] = f"unverified: {warning}"
                        print("HOLD_NOT_VERIFIED: use the lab's independent stop if needed.", file=sys.stderr)
                    if not getattr(args, "act70", False):
                        # Keep the last observation used by the loop, even when a camera has stalled.
                        frames, pose, _, observed_at = latest
                        report["end_frame_pose"] = dict(zip(JOINTS, pose))
                        report["end_frame_elapsed_s"] = observed_at - t0
                        try:
                            sh.save_images(out, "end", frames)
                        except (OSError, ValueError, RuntimeError) as warning:
                            report["end_frame_error"] = str(warning)
    finally:
        # The worker only touches CUDA/model memory. It never owns the arm or cameras.
        runner.shutdown(wait=False, cancel_futures=True)


def leader_fallback(args, reference):
    old_path = sh.PROJECT.parent / "ACT_real_robot_test_20261118" / "act_lab.py"
    local = HERE.parent / "ACT_real_robot_test_20261118" / "act_lab.py"
    path = local if local.is_file() else old_path
    if not path.is_file():
        raise FileNotFoundError(f"Leader mode needs the existing act_lab.py: {path}")
    if args.calibration.resolve() != sh.CAL.resolve():
        raise ValueError("Leader fallback uses the default follower calibration only.")
    spec = importlib.util.spec_from_file_location("existing_act_lab", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    print_pose("DIFFUSION_REFERENCE_TO_MATCH", reference)
    print("本轮回位以这行 DIFFUSION_REFERENCE_TO_MATCH 为准。")
    old.leader_reset({"follower_port": args.port, "leader_port": args.leader_port, "fps": sh.FPS})
    return 0


def validate_devices(top, wrist, port, leader_port):
    if min(top, wrist) < 0 or top == wrist:
        raise ValueError("Top and wrist indices must be distinct non-negative integers.")
    if any(not p.startswith("COM") or not p[3:].isdigit() or int(p[3:]) < 1 for p in (port, leader_port)):
        raise ValueError("Use Windows serial names such as COM10 and COM11.")
    if port == leader_port:
        raise ValueError("Follower and Leader must have different serial ports.")


def original_checkpoint(step):
    if step not in AVAILABLE_CHECKPOINTS:
        raise ValueError(f"Expected a checkpoint from {AVAILABLE_CHECKPOINTS}.")
    path = sh.default_model().parents[1] / f"{step:06d}" / "pretrained_model"
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint {step} missing: {path}")
    return path.resolve()


def is_original_7500(model):
    tested_model = sh.default_model().parents[1] / "007500" / "pretrained_model"
    return model == tested_model.resolve()


def diffusion_seed(model, episode):
    if is_original_7500(model):
        return SEED_7500
    if episode == 0 and model == sh.default_model().resolve():
        return SEED_S1_PICK_PLACE_10000
    return SEED


def diffusion_lead_limits(model, mode, label):
    full_checkpoint = model == sh.default_model().resolve()
    if (mode in ("lift", "full") and (is_original_7500(model) or full_checkpoint)
            and (label["start_id"], label["layout_id"]) == ("S1", "O_LEFT")):
        wrist_lead = S1_WRIST_LEAD if full_checkpoint else MEASURED_LEAD[3]
        return MEASURED_LEAD[:2] + (S1_ELBOW_LEAD, wrist_lead) + MEASURED_LEAD[4:]
    return MEASURED_LEAD


def interactive_menu(args):
    if sys.platform != "win32" or not sys.stdin.isatty():
        raise ValueError("Open start.cmd in an interactive Windows console.")
    choices = {"1": "verify", "2": "view", "3": "predict", "4": "servo-status", "5": "lift",
               "6": "full", "A": "reset", "L": "leader"}
    motion_choices = {"5", "6", "A", "L"}
    tested_prediction = reset_ready = False
    args.require_verified_reset = True
    while True:
        layout = "S1 / O_LEFT → G" if args.episode == 0 else f"参考回合 {args.episode}"
        print(f"\nSO-101 DIFFUSION | {layout} | {EXECUTOR_VERSION}")
        print(f"顶视 {args.top}  腕部 {args.wrist}  从臂 {args.port}  主臂 {args.leader_port}")
        seed = diffusion_seed(args.model, args.episode)
        schedule = f"{seed} -> {SEED} after departure" if seed == SEED_S1_PICK_PLACE_10000 else str(seed)
        print(f"CHECKPOINT={args.model.parent.name}  INFERENCE_SEED={schedule}")
        print("1 校验文件    2 预览相机    3 只读推理    4 只读电机状态")
        print("5 独立抓起    6 完整抓放    A 慢速复位    L 主臂遥操作")
        print("C 更改设备/回合    M 切换现有 Diffusion 权重    0 退出")
        print(f"相机 {'已确认' if args.views_confirmed else '待确认'}  "
              f"推理 {'已检查' if tested_prediction else '待检查'}  "
              f"复位 {'已通过' if reset_ready else '待确认'}")
        pick = ""
        try:
            pick = input("选择: ").strip().upper()
            if pick == "0":
                return 0
            if pick == "M":
                value = input("输入 7500 或 10000，直接回车取消: ").strip()
                if value:
                    model = original_checkpoint(int(value))
                    if model != args.model:
                        args.model = model
                        tested_prediction = reset_ready = False
                continue
            if pick == "C":
                top = int(input(f"顶视相机 [{args.top}]: ").strip() or args.top)
                wrist = int(input(f"腕部相机 [{args.wrist}]: ").strip() or args.wrist)
                port = (input(f"从臂串口 [{args.port}]: ").strip() or args.port).upper()
                leader = (input(f"主臂串口 [{args.leader_port}]: ").strip() or args.leader_port).upper()
                episode = int(input(f"参考回合 [{args.episode}]: ").strip() or args.episode)
                validate_devices(top, wrist, port, leader)
                args.views_confirmed = False
                tested_prediction = reset_ready = False
                args.top, args.wrist, args.port, args.leader_port, args.episode = top, wrist, port, leader, episode
                continue
            if pick not in choices:
                print("请输入菜单中的选项。")
                continue
            mode = choices[pick]
            if mode in STAGES and not args.views_confirmed:
                print("当前会话尚未确认相机。先选 2 打开并核对两张图。")
                continue
            if pick in {"5", "6"} and not tested_prediction:
                print("先用 3 检查当前权重的只读推理。")
                continue
            if pick in {"5", "6"} and not reset_ready:
                print("先用 A 确认 AUTO_RESET_OK，再恢复并核对方块和障碍物的试验布局。")
                continue
            if pick in motion_choices:
                reset_ready = False
            if pick in {"5", "6"}:
                print(f"请核对方块、障碍物和目标区已恢复到试验布局（{layout}）。")
            if mode in ("view", "predict"):
                tested_prediction = False
            if mode == "view":
                args.views_confirmed = False
            args.mode = mode
            args.last_report = {}
            status = execute(args)
            report = args.last_report
            if mode == "view":
                if status == 0:
                    args.views_confirmed = input("看过图片且角色对应正确？[y/N]: ").strip().lower() == "y"
            elif mode == "predict":
                tested_prediction = (status == 0 and report.get("steps_previewed", 0) > 0
                                     and report.get("write_attempted") is False)
            elif mode == "reset":
                reset_ready = status == 0 and report.get("stop_reason") == "reset_ok"
            elif mode == "lift" and status == 0 and report.get("autonomous_success") is True:
                print("抓起验证通过。需要另跑一轮时，请用 L 放下方块并回位，再按 A 复位。")
            if pick in motion_choices and status != 0:
                reset_ready = False
                print("动作或复位遇到异常。请现场负责人检查后再操作。")
        except EOFError:
            return 0
        except KeyboardInterrupt:
            print("\n已取消当前操作。")
            if pick in motion_choices:
                reset_ready = False
        except (OSError, ValueError, KeyError, RuntimeError, StopTrial) as error:
            print(f"ERROR: {error}", file=sys.stderr, flush=True)
            if pick in motion_choices:
                reset_ready = False


def execute(args):
    if args.mode == "state-audit":
        return state_audit(args)
    if args.mode == "servo-status":
        return servo_status(args)
    if args.mode == "view":
        status = sh.main(["view", "--top", str(args.top), "--wrist", str(args.wrist), "--out", str(args.out)])
        return status or 0
    act70 = getattr(args, "act70", False)
    if act70:
        import act70_policy
        act70_policy.verify_model(args.model)
    calibration = sh.validate_inputs(sh.default_model() if act70 else args.model, args.calibration)
    label, reference, bounds = read_reference(args.model, args.episode, calibration)
    print(f"EXECUTOR_VERSION: {EXECUTOR_VERSION}\nMODEL: {args.model}\nTRAINING_REFERENCE: {label['episode_id']} (episode {args.episode}, frame 0)")
    if not act70:
        seed = diffusion_seed(args.model, args.episode)
        after_departure_seed = SEED if seed == SEED_S1_PICK_PLACE_10000 else None
        print(f"INFERENCE_SEED: {seed}")
        if after_departure_seed is not None:
            print(f"SEED_AFTER_S1_DEPARTURE: {after_departure_seed}")
    print_pose("REFERENCE_START", reference)
    print_pose("COMMAND_MIN", bounds[0])
    print_pose("COMMAND_MAX", bounds[1])
    if args.mode == "verify":
        print("LOCAL_INPUTS_OK: cameras and motors were not opened.")
        return 0
    if args.mode in STAGES and not args.views_confirmed:
        raise ValueError("Run view and confirm the two camera roles before adding --views-confirmed.")
    if sys.platform != "win32" or not sys.stdin.isatty():
        raise ValueError("Use an interactive Windows PowerShell for the live modes.")
    if args.mode == "leader":
        return leader_fallback(args, reference)
    out = args.out.resolve() / f"{args.mode}_{stamp()}"
    out.mkdir(parents=True)
    print(f"OUTPUT: {out}", flush=True)
    report = {"version": EXECUTOR_VERSION, "mode": args.mode, "stop_reason": None, "error": None, "model": str(args.model),
              "policy_type": "act70" if act70 else "diffusion", "action_chunk": act70_policy.CHUNK if act70 else sh.CHUNK,
              "top": args.top, "wrist": args.wrist, "port": args.port, "episode": args.episode,
              "layout": f"{label['start_id']}/{label['layout_id']}", "reference": reference,
              "commands": 0, "plans": 0, "max_chunk_first_arm_gap": 0, "write_attempted": False,
              "chunks_ended_stale": 0, "chunks_played_in_full": 0, "steps_previewed": 0,
              "max_observed_excursion": dict.fromkeys(JOINTS, 0.0),
              "hold": "not_required", "operator_result": None, "autonomous_success": None}
    try:
        if args.mode == "reset":
            report["stop_reason"] = run_auto_reset(args, calibration, reference, bounds, report)
            final = report.get("reset_final")
            tolerance = getattr(args, "reset_tolerance", RESET_TOLERANCE)
            if final is not None:
                print_pose("AUTO_RESET_FINAL", final)
                print_pose("AUTO_RESET_FINAL_GAPS", reset_gaps(final, reference))
            if (report["stop_reason"] == "reset_ok" and final is not None
                    and all(gap <= tol for gap, tol in zip(reset_gaps(final, reference), tolerance))
                    and not report["hold"].startswith("unverified")):
                print("AUTO_RESET_OK: measured positions match the reference pose.")
            elif (report["stop_reason"] == "reset_segment_ok" and final is not None
                    and all(gap <= tol for gap, tol in zip(reset_gaps(final, report["reset_stage_target"]), tolerance))
                  and not report["hold"].startswith("unverified")):
                print("AUTO_RESET_SEGMENT_OK: check the path is clear and select A again to continue.")
            elif report["stop_reason"] == "cancelled":
                print("AUTO_RESET_CANCELLED: no reset motion sent.")
            else:
                if report["stop_reason"] == "reset_ok":
                    report["stop_reason"] = "reset_final_mismatch"
                elif report["stop_reason"] == "reset_segment_ok":
                    report["stop_reason"] = "reset_final_mismatch"
                print("AUTO_RESET_INCOMPLETE: inspect the final readings before starting another mode.")
        elif act70:
            # As in the old ACT control path, consume all 30 actions per chunk when they remain fresh.
            # Refresh near the end using recent observations, while keeping the existing stop guards.
            report["stop_reason"] = run_live(
                args, calibration, reference, bounds, label, out, report,
                predictor_factory=act70_policy.make_predictor, chunk_frames=act70_policy.CHUNK,
                prefetch_after=act70_policy.CHUNK-3, plan_max_age=1.20,
            )
        else:
            report["stop_reason"] = run_live(
                args, calibration, reference, bounds, label, out, report,
                seed=seed, lead_limits=diffusion_lead_limits(args.model, args.mode, label),
                after_departure_seed=after_departure_seed,
            )
    except KeyboardInterrupt:
        report["stop_reason"] = "keyboard_interrupt"
    except Exception as exc:
        report["stop_reason"], report["error"] = "guard_or_fault", f"{type(exc).__name__}: {exc}"
    finally:
        write_json(out / "summary.json", report)
    print(f"STOP_REASON: {report['stop_reason']}; MOTION_COMMANDS: {report['commands']}", flush=True)
    if report["error"]:
        print(f"ERROR: {report['error']}", file=sys.stderr, flush=True)
        if report["error"].startswith("StopTrial: ACTUATOR_NOT_FOLLOWING:"):
            feedback = report.get("live_goal_feedback", [])
            if feedback and "goal_readback" in feedback[-1]:
                sample = feedback[-1]
                joint = report["error"].split(": ", 2)[-1].split()[0]
                print(f"LAST_LIVE_GOAL: {joint} at {sample['elapsed_s']:.3f}s "
                      f"sent={sample['last_command'][joint]:.2f} "
                      f"readback={sample['goal_readback'][joint]:.2f} "
                      f"present={sample['present'][joint]:.2f}", flush=True)
    if report["commands"] and report["hold"] == "goal_readback_verified":
        result = collect_result(args.mode)
        report["operator_result"] = result
        if args.mode in ("lift", "full") and result:
            criteria = ("grasped", "lifted_clear")
            if args.mode == "full":
                criteria += ("placed_inside_g", "released")
            stop = "operator_observed_lift" if args.mode == "lift" else "operator_observed_completion"
            observed = all(result.get(k) is True for k in criteria)
            unaided = result.get("assisted") is False and result.get("unintended_contact") is False
            report["autonomous_success"] = bool(observed and unaided and report["stop_reason"] == stop)
        write_json(out / "summary.json", report)
    print(f"SUMMARY: {out / 'summary.json'}", flush=True)
    args.last_report = report
    return int(report["error"] is not None or report["hold"].startswith("unverified")
               or report["stop_reason"] in ("reset_timeout", "reset_final_mismatch"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "This CLI runs Diffusion only. ACT70 is an internal adapter, not a supported CLI mode. "
        "The archived ACT60 entry is ACT_real_robot_test_20261118/act_lab.py; see CHANGE_REPORT_zh.md."))
    parser.add_argument("mode", choices=("menu", "verify", "view", "reset", "leader", "servo-status", "state-audit", *STAGES),
                        nargs="?", default="menu")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--model", type=Path)
    weights.add_argument("--checkpoint", type=int, choices=AVAILABLE_CHECKPOINTS)
    parser.add_argument("--calibration", type=Path, default=sh.CAL)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--top", type=int, default=1)
    parser.add_argument("--wrist", type=int, default=0)
    parser.add_argument("--port", default="COM10", type=str.upper)
    parser.add_argument("--leader-port", default="COM11", type=str.upper)
    parser.add_argument("--views-confirmed", action="store_true")
    args = parser.parse_args(argv)
    args.reset_tolerance = DIFFUSION_RESET_TOLERANCE
    args.model = ((args.model or sh.default_model()).resolve() if args.checkpoint is None
                  else original_checkpoint(args.checkpoint))
    sh.offline_environment()
    validate_devices(args.top, args.wrist, args.port, args.leader_port)
    return interactive_menu(args) if args.mode == "menu" else execute(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, StopTrial) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
