"""SO-101 live observation and Diffusion Policy diagnostics. No actuator commands."""

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = Path.home() / "Documents/ChatGPT/safe vla/SO101_ACT_obstacle_layout_70"
REL_MODEL = Path("diffusion_runs/train_20261125_085328_007086/checkpoints/010000/pretrained_model")
CAL = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/hjx_follower_arm.json"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
VIEWS = ("top", "wrist")
STATE = "observation.state"
IMAGE = "observation.images."
FPS, CHUNK, DENOISE = 30, 8, 10
FRAME_BUDGET_MS = 1000 / FPS
CHUNK_BUDGET_MS = CHUNK * FRAME_BUDGET_MS


def s1_departed_start(measured, origin):
    """Confirm shoulder and elbow have both advanced out of the S1 start pose."""
    return measured[1] - origin[1] >= 30.0 and origin[2] - measured[2] >= 22.0


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def default_model():
    for root in (HERE.parent, PROJECT):
        model = root / REL_MODEL
        if model.is_dir():
            return model
    return PROJECT / REL_MODEL


def validate_inputs(model, calibration):
    model = model.resolve()
    cfg = read_json(model / "config.json")
    shape = {k: f["shape"] for k, f in cfg["input_features"].items()}
    expected = {STATE: [6], **{IMAGE + v: [3, 480, 640] for v in VIEWS}}
    if (cfg["type"], cfg["n_obs_steps"], cfg["n_action_steps"], cfg["noise_scheduler_type"]) != ("diffusion", 2, CHUNK, "DDPM"):
        raise ValueError("Expected Diffusion Policy with two observations, 8 actions and the DDPM scheduler.")
    if (shape != expected or cfg["output_features"]["action"]["shape"] != [6]
            or cfg["pretrained_backbone_weights"] is not None
            or cfg["num_train_timesteps"] < DENOISE):
        raise ValueError("Model input/action shape or weights settings differ from this experiment.")
    weights = model / "model.safetensors"
    if not weights.is_file() or weights.stat().st_size < 1024:
        raise FileNotFoundError(f"Model weights missing or incomplete: {weights}")
    for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for processor in read_json(model / filename)["steps"]:
            name = processor.get("state_file")
            if name and not (model / name).is_file():
                raise FileNotFoundError(model / name)
    train = read_json(model / "train_config.json")
    info = read_json(Path(train["dataset"]["root"]) / "meta" / "info.json")
    names = [j + ".pos" for j in JOINTS]
    if info["fps"] != FPS or any(info["features"][k]["names"] != names for k in (STATE, "action")):
        raise ValueError("Dataset joint order or FPS does not match the live diagnostic.")
    cal = read_json(calibration)
    if set(cal) != set(JOINTS) or any(
        cal[j]["id"] != i or not 0 <= cal[j]["range_min"] < cal[j]["range_max"] <= 4095
        for i, j in enumerate(JOINTS, 1)
    ):
        raise ValueError(f"Unexpected follower calibration: {calibration}")
    return cal


def open_cameras(stack, top, wrist):
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    result = {}
    for role, index in zip(VIEWS, (top, wrist)):
        cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=index, width=640, height=480,
                                             fps=FPS, color_mode="rgb", backend=700))
        cam.connect()
        stack.callback(cam.disconnect)
        result[role] = cam
    return result


def latest_pair(cameras, after=None):
    """Return fresh RGB frames with host receipt times, not hardware exposure timestamps."""
    deadline = time.perf_counter() + 0.7
    while time.perf_counter() < deadline:
        pair = {}
        for role, cam in cameras.items():
            with cam.frame_lock:
                pair[role] = (cam.latest_frame, cam.latest_timestamp)
        now = time.perf_counter()
        if all(frame is not None and ts is not None and 0 <= now-ts <= 0.100
               and (after is None or ts > after[role][1]) for role, (frame, ts) in pair.items()):
            skew = abs(pair["top"][1] - pair["wrist"][1])
            if skew <= 0.065:
                for role, (frame, _) in pair.items():
                    if frame.shape != (480, 640, 3) or str(frame.dtype) != "uint8":
                        raise ValueError(f"Unexpected RGB shape/dtype from {role}: {frame.shape} {frame.dtype}")
                return pair
        time.sleep(0.002)
    raise TimeoutError("No fresh top/wrist pair. Recheck camera indices, USB bandwidth and the 640x480 / 30 FPS settings.")


def follower_reader(stack, port, calibration):
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    bus = FeetechMotorsBus(
        port=port,
        motors={j: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES)
                for i, j in enumerate(JOINTS, 1)},
        calibration={j: MotorCalibration(**calibration[j]) for j in JOINTS},
    )

    def close_serial_only():
        if bus.is_connected:
            bus.disconnect(disable_torque=False)

    stack.callback(close_serial_only)
    bus.connect()
    actual = bus.read_calibration()
    if set(actual) != set(JOINTS) or any(
        getattr(actual[j], k) != calibration[j][k]
        for j in JOINTS for k in ("id", "range_min", "range_max", "homing_offset")
    ):
        raise RuntimeError("Follower calibration differs from the local collection calibration; check the arm and COM port. No calibration was written.")

    def read_positions():
        positions = bus.sync_read("Present_Position", normalize=True, num_retry=1)
        if set(positions) != set(JOINTS):
            raise RuntimeError("Follower did not return all six joint positions.")
        result = [float(positions[j]) for j in JOINTS]
        if not all(map(math.isfinite, result)):
            raise RuntimeError("Follower returned a non-finite position.")
        return result

    return read_positions


def sample(cameras, read_positions, after=None):
    frames = latest_pair(cameras, after)
    read_started = time.perf_counter()
    q = read_positions()
    read_ended = time.perf_counter()
    if read_ended - min(ts for _, ts in frames.values()) > 0.150:
        raise TimeoutError("Joint read and camera results are too far apart for this diagnostic.")
    return frames, q, read_started, read_ended


def offline_environment():
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "WANDB_MODE": "disabled", "DO_NOT_TRACK": "1",
    })


def make_predictor(model):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this Python environment.")
    config = PreTrainedConfig.from_pretrained(str(model), local_files_only=True)
    config.num_inference_steps = DENOISE
    policy = DiffusionPolicy.from_pretrained(str(model), config=config, local_files_only=True, strict=True)
    pre, post = make_pre_post_processors(config, pretrained_path=str(model))

    def predict(samples, seed):
        torch.manual_seed(seed)
        with torch.inference_mode():
            batch = []
            for frames, q, _, _ in samples:
                obs = {IMAGE + v: torch.from_numpy(frames[v][0].copy()).permute(2, 0, 1).float() / 255.0
                       for v in VIEWS}
                obs[STATE] = torch.tensor(q, dtype=torch.float32)
                batch.append(pre(obs))
            history = {k: torch.stack([x[k] for x in batch], dim=1) for k in (STATE, *(IMAGE+v for v in VIEWS))}
            torch.cuda.synchronize()
            start = time.perf_counter()
            normalized = policy.predict_action_chunk(history)
            torch.cuda.synchronize()
            end = time.perf_counter()
            if tuple(normalized.shape) != (1, CHUNK, len(JOINTS)):
                raise RuntimeError(f"Unexpected model output shape: {normalized.shape}")
            action = post(normalized[0]).detach().float().cpu()
            if tuple(action.shape) != (CHUNK, len(JOINTS)) or not torch.isfinite(action).all().item():
                raise RuntimeError("Invalid denormalized action chunk.")
            return action.tolist(), (end-start)*1000

    return predict


def save_images(out, prefix, frames):
    from PIL import Image

    for role, (frame, _) in frames.items():
        Image.fromarray(frame, mode="RGB").save(out / f"{prefix}_{role}.jpg", quality=86)


def timing_stats(values):
    if not values:
        return None
    return {
        "count": len(values), "median_ms": statistics.median(values), "max_ms": max(values),
        "p95_ms": statistics.quantiles(values, n=100, method="inclusive")[94] if len(values) >= 2 else None,
    }


def summarize(rows):
    steady = rows[1:]
    return {
        "completed_chunks": len(rows),
        "first_acquire_to_prediction_ms": rows[0]["acquire_to_prediction_ms"] if rows else None,
        "scheduled_interval_ms": CHUNK_BUDGET_MS,
        "steady_policy": timing_stats([r["policy_ms"] for r in steady]),
        "steady_acquire_to_prediction": timing_stats([r["acquire_to_prediction_ms"] for r in steady]),
        "steady_chunk_plus_logging": timing_stats([r["chunk_plus_logging_ms"] for r in steady]),
        "steady_over_interval_count": sum(r["chunk_plus_logging_ms"] > CHUNK_BUDGET_MS for r in steady),
        "observed_chunk_period": timing_stats([r["since_previous_chunk_ms"] for r in steady]),
        "observation_spacing_measured": timing_stats([r["observation_spacing_ms"] for r in rows]),
        "camera_host_arrival_skew": timing_stats([r["camera_skew_ms"] for r in rows]),
        "max_first_action_arm_difference_deg": max((r["first_action_arm_delta_deg"] for r in rows), default=None),
        "max_observed_between_sample_arm_change_deg": max((r["measured_arm_change_deg"] for r in rows), default=None),
        "gripper_prediction_range": [min(r["gripper_min"] for r in rows), max(r["gripper_max"] for r in rows)] if rows else None,
    }


def log_chunks(out, cameras, read_positions, predict, args, rows):
    stat_fields = [
        "chunk", "pose", "start_s", "since_previous_chunk_ms", "acquire_ms", "observation_spacing_ms",
        "top_frame_gap_ms", "wrist_frame_gap_ms", "camera_skew_ms", "older_image_age_at_prediction_ms",
        "policy_ms", "acquire_to_prediction_ms", "chunk_plus_logging_ms",
        "gripper_present", "gripper_first", "gripper_min", "gripper_max", "first_action_arm_delta_deg",
        "measured_arm_change_deg", *(f"previous_{j}" for j in JOINTS), *(f"present_{j}" for j in JOINTS),
    ]
    action_fields = ["chunk", "offset_frame", "nominal_offset_ms", *(f"pred_{j}" for j in JOINTS)]
    origin = time.perf_counter()
    last_start = None
    with (out / "chunks.csv").open("w", encoding="utf-8-sig", newline="") as stats_file, \
         (out / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as predictions_file:
        stats, predictions = csv.DictWriter(stats_file, stat_fields), csv.DictWriter(predictions_file, action_fields)
        stats.writeheader()
        predictions.writeheader()
        for i in range(args.chunks):
            start = time.perf_counter()
            previous = sample(cameras, read_positions)
            # Await a new image from both cameras and aim for one 30 Hz interval.
            time.sleep(max(0.0, previous[3] + 1/FPS - time.perf_counter()))
            current = sample(cameras, read_positions, previous[0])
            acquired = time.perf_counter()
            action, policy_ms = predict((previous, current), args.seed + i)
            predicted = time.perf_counter()
            skew = max(abs(s[0]["top"][1] - s[0]["wrist"][1]) for s in (previous, current))
            state0, state1 = previous[1], current[1]
            row = {
                "chunk": i, "pose": args.pose, "start_s": start-origin,
                "since_previous_chunk_ms": None if last_start is None else (start-last_start)*1000,
                "acquire_ms": (acquired-start)*1000, "observation_spacing_ms": (current[3]-previous[3])*1000,
                "top_frame_gap_ms": (current[0]["top"][1]-previous[0]["top"][1])*1000,
                "wrist_frame_gap_ms": (current[0]["wrist"][1]-previous[0]["wrist"][1])*1000,
                "camera_skew_ms": skew*1000,
                "older_image_age_at_prediction_ms": (predicted-min(ts for _, ts in current[0].values()))*1000,
                "policy_ms": policy_ms, "acquire_to_prediction_ms": (predicted-start)*1000,
                "gripper_present": state1[-1], "gripper_first": action[0][-1],
                "gripper_min": min(a[-1] for a in action), "gripper_max": max(a[-1] for a in action),
                "first_action_arm_delta_deg": max(abs(a-b) for a, b in zip(state1[:-1], action[0][:-1])),
                "measured_arm_change_deg": max(abs(a-b) for a, b in zip(state0[:-1], state1[:-1])),
                **{f"previous_{j}": v for j, v in zip(JOINTS, state0)},
                **{f"present_{j}": v for j, v in zip(JOINTS, state1)},
            }
            for k, values in enumerate(action):
                predictions.writerow({"chunk": i, "offset_frame": k, "nominal_offset_ms": k*FRAME_BUDGET_MS,
                                      **{f"pred_{j}": v for j, v in zip(JOINTS, values)}})
            predictions_file.flush()
            if i in (0, args.chunks-1) or i % 5 == 0:
                save_images(out, f"chunk_{i:03d}", current[0])
            row["chunk_plus_logging_ms"] = (time.perf_counter()-start)*1000
            stats.writerow(row)
            stats_file.flush()
            rows.append(row)
            last_start = start
            print(f"CHUNK {i+1}/{args.chunks}: policy {policy_ms:.1f} ms, "
                  f"observe+predict {row['acquire_to_prediction_ms']:.1f} ms, "
                  f"gripper observed={row['gripper_present']:.1f} candidate-first={row['gripper_first']:.1f}", flush=True)
            if i+1 < args.chunks:
                time.sleep(max(0.0, start + CHUNK/FPS - time.perf_counter()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "smoke", "ports", "view", "shadow"))
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--calibration", type=Path, default=CAL)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--top", type=int, default=1)
    parser.add_argument("--wrist", type=int, default=0)
    parser.add_argument("--port", default="COM10")
    parser.add_argument("--pose", choices=("start", "pre_grasp", "carry", "goal"), default="start")
    parser.add_argument("--chunks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2311)
    parser.add_argument("--views-confirmed", action="store_true", help="Top and wrist roles confirmed with view mode.")
    args = parser.parse_args(argv)
    offline_environment()
    if args.mode == "ports":
        from serial.tools.list_ports import comports
        for port in sorted(comports()):
            print(f"{port.device}: {port.description}")
        return
    if args.mode == "verify":
        validate_inputs(args.model, args.calibration)
        print(f"MODEL: {args.model.resolve()}\nCALIBRATION: {args.calibration.resolve()}\nLOCAL_INPUTS_OK")
        return
    if args.mode == "smoke":
        validate_inputs(args.model, args.calibration)
        import numpy as np

        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fake = ({v: (fake_frame, 0.0) for v in VIEWS}, [0.0]*len(JOINTS), 0.0, 0.0)
        predict = make_predictor(args.model.resolve())
        actions, _ = predict((fake, fake), args.seed)
        print(f"MODEL_SMOKE_OK: {len(actions)} finite actions, no physical devices opened.")
        return
    if min(args.top, args.wrist) < 0 or args.top == args.wrist:
        parser.error("Top and wrist must be different non-negative camera indices.")
    if args.mode == "shadow" and not args.views_confirmed:
        parser.error("Run view first, confirm the two images, then add --views-confirmed.")
    if not 1 <= args.chunks <= 90:
        parser.error("--chunks must be between 1 and 90.")
    if args.mode == "shadow":
        args.model = args.model.resolve()
        calibration = validate_inputs(args.model, args.calibration)
        print("OBSERVATION ONLY. No goal-position, torque or calibration writes.", flush=True)
        predict = make_predictor(args.model)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.out.resolve() / f"{args.mode}_{args.pose}_{stamp}"
    out.mkdir(parents=True)
    print(f"OUTPUT: {out}", flush=True)
    rows = []
    status, failure = "complete", None
    try:
        with ExitStack() as stack:
            cameras = open_cameras(stack, args.top, args.wrist)
            if args.mode == "view":
                save_images(out, "preview", latest_pair(cameras))
            else:
                read_positions = follower_reader(stack, args.port, calibration)
                log_chunks(out, cameras, read_positions, predict, args, rows)
    except KeyboardInterrupt:
        status, failure = "interrupted", "Stopped by operator (Ctrl+C)."
    except Exception as exc:
        status, failure = "error", f"{type(exc).__name__}: {exc}"
    finally:
        report = {"status": status, "error": failure, "mode": args.mode, "pose_label": args.pose,
                  "commanded_actions": False, "fps_target": FPS, "denoise_steps": DENOISE, "n_action_steps": CHUNK,
                  "seed": args.seed, "top": args.top, "wrist": args.wrist, "port": args.port,
                  "model": str(args.model), **summarize(rows)}
        (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SUMMARY: {out / 'summary.json'}", flush=True)
    if failure:
        print(f"{status.upper()}: {failure}", file=sys.stderr)
        return 130 if status == "interrupted" else 1
    print("CAMERA_PREVIEW_OK" if args.mode == "view" else "LAB_SHADOW_LOG_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
