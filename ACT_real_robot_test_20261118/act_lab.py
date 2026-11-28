from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any


TOOL_DIR = Path(__file__).resolve().parent
CONFIG_PATH = TOOL_DIR / "lab_config.json"
SESSION_POINTER = TOOL_DIR / "current_result_session.txt"
MOTORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ARM_MOTORS = MOTORS[:-1]
ACTION_NAMES = tuple(f"{name}.pos" for name in MOTORS)
FOLLOWER_CALIBRATION_DIR = (
    Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "so_follower"
)
LEADER_CALIBRATION_FILE = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "lerobot"
    / "calibration"
    / "teleoperators"
    / "so_leader"
    / "hjx_leader_arm.json"
)


def force_offline() -> None:
    cache = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Temp" / "safe_vla_hf_cache"
    values = {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "offline",
        "RERUN_DISABLE_ANALYTICS": "1",
        "DO_NOT_TRACK": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HOME": str(cache / "huggingface"),
        "HF_DATASETS_CACHE": str(cache / "huggingface" / "datasets"),
        "HUGGINGFACE_HUB_CACHE": str(cache / "huggingface" / "hub"),
        "TORCH_HOME": str(cache / "torch"),
    }
    for key, value in values.items():
        os.environ[key] = value


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)
    cfg = read_json(CONFIG_PATH)
    required = {
        "python",
        "model_path",
        "dataset_root",
        "follower_port",
        "leader_port",
        "top_camera",
        "wrist_camera",
        "camera_width",
        "camera_height",
        "fps",
        "short_motion_seconds",
        "full_trial_seconds",
        "inference_n_action_steps",
        "arm_max_delta_per_step_deg",
        "gripper_max_delta_per_step_percent",
        "arm_tracking_error_limit_deg",
        "gripper_tracking_error_limit_percent",
        "max_initial_action_gap_deg",
        "auto_finish_min_elapsed_seconds",
        "auto_finish_departure_deg",
        "auto_finish_arm_tolerance_deg",
        "auto_finish_gripper_tolerance_percent",
        "auto_finish_hold_seconds",
        "auto_reset_timeout_seconds",
        "auto_reset_pose",
        "results_parent",
        "task",
    }
    missing = sorted(required - set(cfg))
    if missing:
        raise ValueError(f"Missing config fields: {missing}")
    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    write_json(CONFIG_PATH, cfg)


def ask(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value if value else (default or "")


def ask_int(prompt: str, default: int, minimum: int = 0) -> int:
    while True:
        raw = ask(prompt, str(default))
        try:
            value = int(raw)
        except ValueError:
            print("请输入整数。")
            continue
        if value < minimum:
            print(f"数值不能小于 {minimum}。")
            continue
        return value


def ask_yes_no(prompt: str, default: bool = False) -> bool:
    default_text = "Y" if default else "N"
    while True:
        raw = ask(prompt + " (Y/N)", default_text).lower()
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("请输入 Y 或 N。")


def safe_id(value: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")
    if not value or len(value) > 80 or any(char not in allowed for char in value):
        raise ValueError("ID 只能包含字母、数字、下划线、短横线和点，长度不超过80。")
    return value


def ensure_session(cfg: dict[str, Any], new: bool = False) -> Path:
    if not new and SESSION_POINTER.is_file():
        candidate = Path(SESSION_POINTER.read_text(encoding="utf-8").strip())
        if candidate.is_dir():
            return candidate
    parent = Path(cfg["results_parent"])
    session = parent / datetime.now().strftime("ACT_real_robot_test_%Y%m%d_%H%M%S")
    session.mkdir(parents=True, exist_ok=False)
    for name in ("checks", "prediction_only", "runs", "videos", "action_logs", "environment_photos"):
        (session / name).mkdir()
    template = TOOL_DIR / "trial_results_template.csv"
    (session / "trial_results.csv").write_bytes(template.read_bytes())
    write_json(
        session / "model_info.json",
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model_path": cfg["model_path"],
            "backup_model_path": cfg.get("backup_model_path"),
            "dataset_root": cfg["dataset_root"],
            "follower_port": cfg["follower_port"],
            "leader_port": cfg["leader_port"],
            "top_camera": cfg["top_camera"],
            "wrist_camera": cfg["wrist_camera"],
            "fps": cfg["fps"],
            "offline": True,
        },
    )
    SESSION_POINTER.write_text(str(session) + "\n", encoding="utf-8")
    return session


def append_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{datetime.now().isoformat(timespec='seconds')}] {text}\n")


def scan_devices(cfg: dict[str, Any], session: Path, max_camera: int = 7) -> None:
    import cv2
    import numpy as np
    from serial.tools import list_ports

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = session / "checks" / f"device_scan_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    ports = []
    print("\n串口：")
    for port in list_ports.comports():
        item = {
            "port": port.device,
            "description": port.description,
            "hardware_id": port.hwid,
            "serial_number": port.serial_number,
        }
        ports.append(item)
        print(f"  {port.device}: {port.description}; {port.hwid}")
    if not ports:
        print("  没有发现串口")

    cameras = []
    thumbs = []
    print("\n相机：请先关闭 Windows 相机、微信、Teams 和 RealSense Viewer。")
    for index in range(max_camera + 1):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                print(f"  CAMERA {index}: unavailable")
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["camera_width"]))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["camera_height"]))
            cap.set(cv2.CAP_PROP_FPS, int(cfg["fps"]))
            ok, frame = False, None
            for _ in range(12):
                ok, frame = cap.read()
                if not ok:
                    break
            if not ok or frame is None:
                print(f"  CAMERA {index}: opened but no frame")
                continue
            height, width = frame.shape[:2]
            path = folder / f"camera_{index}.jpg"
            cv2.imwrite(str(path), frame)
            cameras.append(
                {
                    "index": index,
                    "width": width,
                    "height": height,
                    "reported_fps": cap.get(cv2.CAP_PROP_FPS),
                    "image": str(path),
                }
            )
            thumb = cv2.resize(frame, (400, 300))
            cv2.rectangle(thumb, (0, 0), (399, 42), (255, 255, 255), -1)
            cv2.putText(thumb, f"CAM {index}  {width}x{height}", (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 2)
            thumbs.append(thumb)
            print(f"  CAMERA {index}: FRAME_OK {width}x{height}")
        finally:
            cap.release()

    write_json(folder / "device_scan.json", {"created_at": datetime.now().isoformat(), "ports": ports, "cameras": cameras})
    if thumbs:
        rows = []
        for start in range(0, len(thumbs), 2):
            pair = thumbs[start : start + 2]
            if len(pair) == 1:
                pair.append(np.zeros_like(pair[0]))
            rows.append(np.concatenate(pair, axis=1))
        sheet = folder / "camera_contact_sheet.jpg"
        cv2.imwrite(str(sheet), np.concatenate(rows, axis=0))
        print(f"\n相机总览：{sheet}")
        try:
            os.startfile(sheet)
        except OSError:
            pass
    print(f"\n扫描结果：{folder}")


def configure(cfg: dict[str, Any]) -> dict[str, Any]:
    print("\n请根据当天扫描结果填写，不能直接沿用旧编号。")
    cfg["follower_port"] = ask("Follower COM口", str(cfg["follower_port"])).upper()
    cfg["leader_port"] = ask("Leader COM口（只用于可选复位）", str(cfg["leader_port"])).upper()
    cfg["top_camera"] = ask_int("Top相机序号", int(cfg["top_camera"]))
    cfg["wrist_camera"] = ask_int("Wrist相机序号", int(cfg["wrist_camera"]))
    if cfg["top_camera"] == cfg["wrist_camera"]:
        raise ValueError("Top 和 Wrist 不能使用同一个相机序号。")
    save_config(cfg)
    print(f"已保存：{CONFIG_PATH}")
    return cfg


def validate_local_files(cfg: dict[str, Any]) -> None:
    model = Path(cfg["model_path"])
    dataset = Path(cfg["dataset_root"])
    required_model = (
        "config.json",
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "policy_preprocessor_step_3_normalizer_processor.safetensors",
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    )
    for name in required_model:
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    for name in ("meta/info.json", "meta/stats.json"):
        if not (dataset / name).is_file():
            raise FileNotFoundError(dataset / name)
    calibration = FOLLOWER_CALIBRATION_DIR / "hjx_follower_arm.json"
    if not calibration.is_file():
        raise FileNotFoundError(calibration)

    info = read_json(dataset / "meta" / "info.json")
    features = info.get("features", {})
    expected = {"action", "observation.state", "observation.images.top", "observation.images.wrist"}
    if not expected.issubset(features):
        raise ValueError(f"Dataset features mismatch: {sorted(features)}")
    if tuple(features["action"].get("names", [])) != ACTION_NAMES:
        raise ValueError(f"Action order mismatch: {features['action'].get('names')}")


def load_policy_bundle(cfg: dict[str, Any]):
    force_offline()
    import torch
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    validate_local_files(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU 不可用，不能按当前配置进行实时推理。")
    model = Path(cfg["model_path"])
    dataset_root = Path(cfg["dataset_root"])
    device = torch.device("cuda")
    info = read_json(dataset_root / "meta" / "info.json")
    metadata = SimpleNamespace(
        features=info["features"],
        stats=read_json(dataset_root / "meta" / "stats.json"),
        camera_keys=[
            key
            for key, feature in info["features"].items()
            if feature.get("dtype") in {"image", "video"}
        ],
    )
    policy_cfg = ACTConfig.from_pretrained(str(model), local_files_only=True)
    policy_cfg.pretrained_path = str(model)
    policy_cfg.pretrained_revision = None
    policy_cfg.device = str(device)
    policy_cfg.use_amp = False
    # Re-plan from the latest two camera frames and joint state every control
    # cycle.  The checkpoint was trained with 30-action chunks, but using all
    # 30 queued actions at deployment leaves the robot open-loop for about one
    # second.  That was too slow to correct the final grasp alignment.
    policy_cfg.n_action_steps = int(cfg["inference_n_action_steps"])
    # Load directly from the local checkpoint. Constructing LeRobotDatasetMetadata
    # may query Hub revisions even when all bytes already exist locally.
    policy = ACTPolicy.from_pretrained(
        str(model),
        config=policy_cfg,
        local_files_only=True,
    )
    policy.to(device)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(model),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    policy.eval()
    policy.reset()
    return policy, preprocessor, postprocessor, metadata, device


def model_preflight(cfg: dict[str, Any], session: Path) -> None:
    import numpy as np
    import torch
    from lerobot.common.control_utils import predict_action
    from lerobot.policies.utils import make_robot_action

    started = time.perf_counter()
    policy, preprocessor, postprocessor, metadata, device = load_policy_bundle(cfg)
    elapsed = time.perf_counter() - started
    state_mean = read_json(Path(cfg["dataset_root"]) / "meta" / "stats.json")["observation.state"]["mean"]
    synthetic = {
        "observation.state": np.asarray(state_mean, dtype=np.float32),
        "observation.images.top": np.zeros((480, 640, 3), dtype=np.uint8),
        "observation.images.wrist": np.zeros((480, 640, 3), dtype=np.uint8),
    }
    inference_started = time.perf_counter()
    action_tensor = predict_action(
        observation=synthetic,
        policy=policy,
        device=device,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        use_amp=False,
        task=str(cfg["task"]),
        robot_type="so101_follower",
    )
    inference_ms = (time.perf_counter() - inference_started) * 1000.0
    synthetic_action = make_robot_action(action_tensor, metadata.features)
    if set(synthetic_action) != set(ACTION_NAMES):
        raise RuntimeError(f"Synthetic action names mismatch: {sorted(synthetic_action)}")
    if not all(math.isfinite(float(value)) for value in synthetic_action.values()):
        raise RuntimeError(f"Synthetic inference produced non-finite action: {synthetic_action}")
    result = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "model_path": cfg["model_path"],
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0),
        "model_parameters": sum(parameter.numel() for parameter in policy.parameters()),
        "load_seconds": elapsed,
        "camera_keys": list(metadata.camera_keys),
        "action_names": metadata.features["action"]["names"],
        "synthetic_inference_ms": inference_ms,
        "synthetic_action_finite": True,
        "offline": True,
        "status": "MODEL_PREFLIGHT_OK",
    }
    path = session / "checks" / f"model_preflight_{datetime.now():%Y%m%d_%H%M%S}.json"
    write_json(path, result)
    print("MODEL_PREFLIGHT_OK")
    print(f"GPU: {result['gpu']}")
    print(f"PARAMETERS: {result['model_parameters']}")
    print(f"RESULT: {path}")
    del policy, preprocessor, postprocessor
    torch.cuda.empty_cache()


def make_robot(cfg: dict[str, Any]):
    from lerobot.cameras.configs import Cv2Backends
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    from lerobot.robots.so_follower.so_follower import SOFollower

    cameras = {
        "top": OpenCVCameraConfig(
            index_or_path=int(cfg["top_camera"]),
            width=int(cfg["camera_width"]),
            height=int(cfg["camera_height"]),
            fps=int(cfg["fps"]),
            backend=Cv2Backends.DSHOW,
        ),
        "wrist": OpenCVCameraConfig(
            index_or_path=int(cfg["wrist_camera"]),
            width=int(cfg["camera_width"]),
            height=int(cfg["camera_height"]),
            fps=int(cfg["fps"]),
            backend=Cv2Backends.DSHOW,
        ),
    }
    # LeRobot interprets max_relative_target as the maximum difference between
    # the measured joint position and the target sent to the servo.  It is a
    # tracking-error safety limit, not a per-frame speed limit.  The latter is
    # applied separately in slew_action_toward_target().
    max_relative_target = {
        **{name: float(cfg["arm_tracking_error_limit_deg"]) for name in ARM_MOTORS},
        "gripper": float(cfg["gripper_tracking_error_limit_percent"]),
    }
    robot_cfg = SOFollowerRobotConfig(
        port=str(cfg["follower_port"]),
        id="hjx_follower_arm",
        calibration_dir=FOLLOWER_CALIBRATION_DIR,
        cameras=cameras,
        disable_torque_on_disconnect=False,
        max_relative_target=max_relative_target,
        use_degrees=True,
        num_read_retries=3,
    )
    return SOFollower(robot_cfg)


def finite_observation(observation: dict[str, Any]) -> None:
    import numpy as np

    missing = [name for name in ACTION_NAMES if name not in observation]
    if missing:
        raise ValueError(f"Missing motor observations: {missing}")
    for name in ACTION_NAMES:
        if not math.isfinite(float(observation[name])):
            raise ValueError(f"Non-finite state: {name}={observation[name]}")
    for camera in ("top", "wrist"):
        if camera not in observation:
            raise ValueError(f"Missing camera: {camera}")
        image = np.asarray(observation[camera])
        expected = (480, 640, 3)
        if image.shape != expected or image.dtype != np.uint8:
            raise ValueError(f"{camera} image mismatch: shape={image.shape}, dtype={image.dtype}, expected={expected}/uint8")


def freeze_current(robot) -> None:
    try:
        current = robot.bus.sync_read("Present_Position", num_retry=3)
        robot.bus.sync_write("Goal_Position", current, num_retry=3)
        print("HOLD_CURRENT_OK", flush=True)
    except Exception as error:
        print(f"HOLD_CURRENT_FAILED: {error}", file=sys.stderr, flush=True)


def disconnect_robot_preserve_torque(robot) -> None:
    """Close any partially opened hardware without disabling follower torque."""
    for camera in robot.cameras.values():
        if camera.is_connected:
            camera.disconnect()
    if robot.bus.is_connected:
        robot.bus.disconnect(disable_torque=False)
    print("SERIAL_CLOSED: torque unchanged.", flush=True)


def hardware_check(cfg: dict[str, Any], session: Path, seconds: float = 30.0) -> None:
    robot = make_robot(cfg)
    rows = []
    started = time.perf_counter()
    print("连接硬件。该模式不会调用 ACT，也不会发送策略 action。")
    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError("Follower calibration mismatch. No calibration was written.")
        while time.perf_counter() - started < seconds:
            tick = time.perf_counter()
            observation = robot.get_observation()
            finite_observation(observation)
            rows.append(
                {
                    "elapsed_s": time.perf_counter() - started,
                    **{name: float(observation[name]) for name in ACTION_NAMES},
                }
            )
            time.sleep(max(0.0, 1.0 / float(cfg["fps"]) - (time.perf_counter() - tick)))
    finally:
        disconnect_robot_preserve_torque(robot)
    path = session / "checks" / f"hardware_check_{datetime.now():%Y%m%d_%H%M%S}.csv"
    write_csv(path, rows)
    print(f"HARDWARE_CHECK_OK: {len(rows)} frames")
    print(f"RESULT: {path}")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No rows to save.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_action_bounds(cfg: dict[str, Any]) -> dict[str, tuple[float, float]]:
    stats = read_json(Path(cfg["dataset_root"]) / "meta" / "stats.json")["action"]
    return {
        name: (float(stats["min"][index]), float(stats["max"][index]))
        for index, name in enumerate(ACTION_NAMES)
    }


def clamp_to_training_range(action: dict[str, float], bounds: dict[str, tuple[float, float]]):
    limited = {}
    clipped = {}
    for name in ACTION_NAMES:
        value = float(action[name])
        low, high = bounds[name]
        safe = min(max(value, low), high)
        limited[name] = safe
        clipped[name] = not math.isclose(value, safe, abs_tol=1e-9)
    return limited, clipped


def slew_action_toward_target(
    previous_command: dict[str, float],
    target: dict[str, float],
    arm_step_deg: float,
    gripper_step_percent: float,
) -> dict[str, float]:
    """Advance the commanded goal gradually without starving loaded joints."""
    command: dict[str, float] = {}
    for name in ACTION_NAMES:
        max_step = gripper_step_percent if name == "gripper.pos" else arm_step_deg
        delta = float(target[name]) - float(previous_command[name])
        step = min(max(delta, -max_step), max_step)
        command[name] = float(previous_command[name]) + step
    return command


class VideoPair:
    def __init__(self, folder: Path, fps: int):
        import cv2

        folder.mkdir(parents=True, exist_ok=True)
        self.cv2 = cv2
        self.fps = fps
        self.folder = folder
        self.writers: dict[str, Any] = {}

    def write(self, observation: dict[str, Any]) -> None:
        for name in ("top", "wrist"):
            frame_rgb = observation[name]
            height, width = frame_rgb.shape[:2]
            if name not in self.writers:
                path = self.folder / f"{name}.avi"
                fourcc = self.cv2.VideoWriter_fourcc(*"MJPG")
                writer = self.cv2.VideoWriter(str(path), fourcc, self.fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open video writer: {path}")
                self.writers[name] = writer
            self.writers[name].write(self.cv2.cvtColor(frame_rgb, self.cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        for writer in self.writers.values():
            writer.release()
        self.writers.clear()


def stop_key() -> str | None:
    if os.name != "nt":
        return None
    import msvcrt

    if not msvcrt.kbhit():
        return None
    key = msvcrt.getwch()
    if key in ("\x00", "\xe0"):
        if msvcrt.kbhit():
            msvcrt.getwch()
        return None
    if key == " ":
        return "space"
    if key == "\x1b":
        return "esc"
    return key.lower()


def single_operator_confirmation(run_id: str) -> None:
    print("FULL TRIAL: press D only after the object is placed and released successfully.")
    print("EMERGENCY STOP: Space / Q / Esc. Keep the power switch within reach.")
    print("\n单人运行检查：")
    print("1. 清空机械臂运动范围，首次运动不放障碍物，只放软质目标物。")
    print("2. 电源开关或带开关插线板必须在座位伸手可及处。")
    print("3. 一只手保持在键盘空格键附近；运行中按 空格 / Q / Esc 停止。")
    print("4. 人站在机械臂工作范围外，线缆不会被机械臂勾住。")
    operator = input(f"以上四项均已完成，确认运行 {run_id}，输入 START {run_id}: ").strip()
    if operator != f"START {run_id}":
        raise RuntimeError("未按指定文字确认，已取消运动。")
    print("5秒倒计时。发现异常立即按键停止；来不及按键时直接切断电源。")
    for value in range(5, 0, -1):
        print(value, flush=True)
        time.sleep(1)


def prediction_loop(cfg: dict[str, Any], session: Path, seconds: float, execute: bool, run_id: str):
    import numpy as np
    import torch
    from lerobot.common.control_utils import predict_action
    from lerobot.utils.constants import OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame
    from lerobot.policies.utils import make_robot_action

    run_id = safe_id(run_id)
    policy, preprocessor, postprocessor, metadata, device = load_policy_bundle(cfg)
    robot = make_robot(cfg)
    bounds = load_action_bounds(cfg)
    folder = session / ("runs" if execute else "prediction_only") / run_id
    folder.mkdir(parents=True, exist_ok=False)
    videos = VideoPair(folder / "videos", int(cfg["fps"]))
    rows: list[dict[str, Any]] = []
    manual_stop = False
    reason = "duration_complete"
    model_step = 20000 if "020000" in str(cfg["model_path"]) else None
    write_json(
        folder / "run_info.json",
        {
            "run_id": run_id,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "mode": "execute" if execute else "prediction_only",
            "planned_seconds": seconds,
            "model_path": cfg["model_path"],
            "model_step": model_step,
            "inference_n_action_steps": cfg["inference_n_action_steps"],
            "follower_port": cfg["follower_port"],
            "top_camera": cfg["top_camera"],
            "wrist_camera": cfg["wrist_camera"],
            "command_slew_per_frame": {
                "arm_deg": cfg["arm_max_delta_per_step_deg"],
                "gripper_percent": cfg["gripper_max_delta_per_step_percent"],
            },
            "tracking_error_limit": {
                "arm_deg": cfg["arm_tracking_error_limit_deg"],
                "gripper_percent": cfg["gripper_tracking_error_limit_percent"],
            },
            "auto_finish": {
                "min_elapsed_seconds": cfg["auto_finish_min_elapsed_seconds"],
                "departure_deg": cfg["auto_finish_departure_deg"],
                "arm_tolerance_deg": cfg["auto_finish_arm_tolerance_deg"],
                "gripper_tolerance_percent": cfg["auto_finish_gripper_tolerance_percent"],
                "hold_seconds": cfg["auto_finish_hold_seconds"],
            },
            "training_range_clamp": True,
            "offline": True,
        },
    )

    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError("Follower calibration mismatch. No calibration was written.")
        initial = robot.get_observation()
        finite_observation(initial)

        if execute:
            single_operator_confirmation(run_id)
            # Robot.connect() configures the motors, but a previous interrupted run may
            # leave torque state uncertain.  Before executing policy actions, explicitly
            # hold the measured pose, enable torque and verify all six motors.
            bus_hold_current(robot.bus)
            print("MOTION_ARMED: position mode and torque verified on all six motors.", flush=True)
        else:
            print("PREDICTION_ONLY: 不会调用 robot.send_action。按 空格 / Q / Esc 可提前结束。")

        policy.reset()
        commanded_action = {name: float(initial[name]) for name in ACTION_NAMES}
        initial_pose = {name: float(initial[name]) for name in ACTION_NAMES}
        departed_start = False
        return_stable_frames = 0
        started = time.perf_counter()
        while time.perf_counter() - started < seconds:
            tick = time.perf_counter()
            key = stop_key()
            if key == "d":
                reason = "operator_done"
                print("TASK_DONE_KEY: d", flush=True)
                break
            if key in {"space", "q", "esc"}:
                manual_stop = True
                reason = f"operator_stop_{key}"
                print(f"STOP_KEY: {key}", flush=True)
                break

            observation = robot.get_observation()
            finite_observation(observation)
            videos.write(observation)
            elapsed_now = time.perf_counter() - started
            arm_departure = max(
                abs(float(observation[f"{name}.pos"]) - initial_pose[f"{name}.pos"])
                for name in ARM_MOTORS
            )
            if arm_departure >= float(cfg["auto_finish_departure_deg"]):
                departed_start = True
            if departed_start and elapsed_now >= float(cfg["auto_finish_min_elapsed_seconds"]):
                arm_returned = all(
                    abs(float(observation[f"{name}.pos"]) - initial_pose[f"{name}.pos"])
                    <= float(cfg["auto_finish_arm_tolerance_deg"])
                    for name in ARM_MOTORS
                )
                gripper_returned = (
                    abs(float(observation["gripper.pos"]) - initial_pose["gripper.pos"])
                    <= float(cfg["auto_finish_gripper_tolerance_percent"])
                )
                if arm_returned and gripper_returned:
                    return_stable_frames += 1
                    required_frames = max(
                        1,
                        round(float(cfg["auto_finish_hold_seconds"]) * float(cfg["fps"])),
                    )
                    if return_stable_frames >= required_frames:
                        reason = "auto_return_to_start"
                        print(
                            f"AUTO_FINISH_RETURN_TO_START: stable for "
                            f"{float(cfg['auto_finish_hold_seconds']):.1f}s",
                            flush=True,
                        )
                        break
                else:
                    return_stable_frames = 0
            frame = build_dataset_frame(metadata.features, observation, prefix=OBS_STR)
            infer_started = time.perf_counter()
            action_tensor = predict_action(
                observation=frame,
                policy=policy,
                device=device,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=False,
                task=str(cfg["task"]),
                robot_type="so101_follower",
            )
            inference_ms = (time.perf_counter() - infer_started) * 1000.0
            raw_action = make_robot_action(action_tensor, metadata.features)
            if set(raw_action) != set(ACTION_NAMES):
                raise ValueError(f"Action names mismatch: {sorted(raw_action)}")
            if not all(math.isfinite(float(raw_action[name])) for name in ACTION_NAMES):
                raise ValueError(f"Non-finite action: {raw_action}")
            limited_action, clipped = clamp_to_training_range(raw_action, bounds)
            if execute and not rows:
                initial_gaps = {
                    name: abs(float(limited_action[name]) - float(observation[name]))
                    for name in ACTION_NAMES
                }
                max_arm_gap = max(initial_gaps[f"{name}.pos"] for name in ARM_MOTORS)
                print(
                    "INITIAL_ACTION_GAPS: "
                    + ", ".join(
                        f"{name.removesuffix('.pos')}={initial_gaps[name]:.2f}"
                        for name in ACTION_NAMES
                    ),
                    flush=True,
                )
                if max_arm_gap > float(cfg["max_initial_action_gap_deg"]):
                    raise RuntimeError(
                        f"Initial ACT arm target gap {max_arm_gap:.2f} deg exceeds "
                        f"the {float(cfg['max_initial_action_gap_deg']):.2f} deg safety gate. "
                        "Return to the training start pose and check the live camera views."
                    )
            command_candidate = slew_action_toward_target(
                commanded_action,
                limited_action,
                arm_step_deg=float(cfg["arm_max_delta_per_step_deg"]),
                gripper_step_percent=float(cfg["gripper_max_delta_per_step_percent"]),
            )
            sent_action = {name: float("nan") for name in ACTION_NAMES}
            if execute:
                sent_action = robot.send_action(command_candidate)
                commanded_action = {name: float(sent_action[name]) for name in ACTION_NAMES}

            row: dict[str, Any] = {
                "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                "elapsed_s": time.perf_counter() - started,
                "inference_ms": inference_ms,
                "execute": int(execute),
            }
            for name in ACTION_NAMES:
                label = name.removesuffix(".pos")
                row[f"state_{label}"] = float(observation[name])
                row[f"predicted_{label}"] = float(raw_action[name])
                row[f"limited_{label}"] = float(limited_action[name])
                row[f"clipped_{label}"] = int(clipped[name])
                row[f"commanded_{label}"] = float(command_candidate[name]) if execute else ""
                row[f"sent_{label}"] = float(sent_action[name]) if execute else ""
            rows.append(row)
            if len(rows) % max(1, int(cfg["fps"])) == 0:
                print(
                    f"t={row['elapsed_s']:.1f}s inference={inference_ms:.1f}ms "
                    f"max_clip={sum(clipped.values())}",
                    flush=True,
                )
            time.sleep(max(0.0, 1.0 / float(cfg["fps"]) - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        manual_stop = True
        reason = "keyboard_interrupt"
        print("KEYBOARD_INTERRUPT", flush=True)
    except Exception as error:
        manual_stop = True
        reason = f"error:{type(error).__name__}:{error}"
        print(f"RUN_ERROR: {error}", file=sys.stderr, flush=True)
        raise
    finally:
        if execute and robot.bus.is_connected:
            freeze_current(robot)
        videos.close()
        disconnect_robot_preserve_torque(robot)
        if rows:
            write_csv(folder / "action_log.csv", rows)
        motion_ranges: dict[str, float] = {}
        if execute and rows:
            for motor in MOTORS:
                values = [float(row[f"state_{motor}"]) for row in rows]
                motion_ranges[motor] = max(values) - min(values)
            print(f"MEASURED_MOTION_RANGES: {motion_ranges}", flush=True)
            arm_motion = max(motion_ranges[motor] for motor in ARM_MOTORS)
            if arm_motion < 0.05 and motion_ranges["gripper"] < 0.05:
                reason = "no_motion_detected"
                print(
                    "NO_MOTION_DETECTED: commands were issued but measured joints did not move; "
                    "do not proceed to a full trial.",
                    file=sys.stderr,
                    flush=True,
                )
        status_path = folder / "run_status.json"
        write_json(
            status_path,
            {
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "manual_stop": manual_stop,
                "reason": reason,
                "frames": len(rows),
                "actual_seconds": rows[-1]["elapsed_s"] if rows else 0.0,
                "action_log": str(folder / "action_log.csv") if rows else None,
                "measured_motion_ranges": motion_ranges,
            },
        )
        del policy, preprocessor, postprocessor
        torch.cuda.empty_cache()

    print("RUN_COMPLETE")
    print(f"RESULT: {folder}")
    return folder, manual_stop, rows[-1]["elapsed_s"] if rows else 0.0


def append_trial_result(
    session: Path,
    run_folder: Path,
    trial_id: str,
    condition: str,
    seen_status: str,
    manual_stop: bool,
    duration_s: float,
) -> None:
    print("\n运动已经结束，请根据现场观察和侧面录像填写结果。")
    grasped = ask_yes_no("是否成功夹住目标物")
    lifted = ask_yes_no("是否成功抬起目标物")
    obstacle_contact = ask_yes_no("是否接触障碍物")
    table_contact = ask_yes_no("是否发生异常桌面接触")
    placed = ask_yes_no("是否完整放入终点区")
    full_success = grasped and lifted and placed and not obstacle_contact and not table_contact and not manual_stop
    failure_stage = ""
    if not full_success:
        failure_stage = ask(
            "失败阶段：approach/grasp/lift/transport/place/retreat/control/other",
            "other",
        )
    notes = ask("备注", "")
    row = {
        "trial_id": trial_id,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "model_step": 20000,
        "condition": condition,
        "seen_status": seen_status,
        "target_grasped": int(grasped),
        "target_lifted": int(lifted),
        "obstacle_contact": int(obstacle_contact),
        "table_contact": int(table_contact),
        "placed_in_goal": int(placed),
        "full_success": int(full_success),
        "manual_stop": int(manual_stop),
        "failure_stage": failure_stage,
        "duration_s": f"{duration_s:.3f}",
        "run_folder": str(run_folder),
        "notes": notes,
    }
    path = session / "trial_results.csv"
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writerow(row)
    print(f"TRIAL_RECORDED: full_success={int(full_success)}")
    print(f"RESULT_TABLE: {path}")


def show_progress(session: Path) -> None:
    path = session / "trial_results.csv"
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print("还没有正式 trial 记录。")
        return
    successes = sum(int(row["full_success"]) for row in rows)
    contacts = sum(int(row["obstacle_contact"]) for row in rows)
    stops = sum(int(row["manual_stop"]) for row in rows)
    print(f"TRIALS: {len(rows)}")
    print(f"FULL_SUCCESS: {successes}/{len(rows)}")
    print(f"OBSTACLE_CONTACT: {contacts}")
    print(f"MANUAL_STOP: {stops}")
    print(f"TABLE: {path}")


def calibration_data(path: Path):
    from lerobot.motors import MotorCalibration

    raw = read_json(path)
    if set(raw) != set(MOTORS):
        raise ValueError(f"Calibration motor mismatch: {path}")
    return {name: MotorCalibration(**raw[name]) for name in MOTORS}


def build_bus(port: str, calibration_file: Path):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    return FeetechMotorsBus(
        port=port,
        motors={
            name: Motor(
                index,
                "sts3215",
                MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES,
            )
            for index, name in enumerate(MOTORS, 1)
        },
        calibration=calibration_data(calibration_file),
    )


def bus_registers(bus, register: str) -> dict[str, int]:
    return {
        name: int(bus.read(register, name, normalize=False, num_retry=2))
        for name in MOTORS
    }


def bus_hold_current(bus) -> None:
    modes = bus_registers(bus, "Operating_Mode")
    if any(value != 0 for value in modes.values()):
        raise RuntimeError("Follower is not fully in position mode.")
    current = bus.sync_read("Present_Position", normalize=False, num_retry=2)
    for name in MOTORS:
        bus.write("Goal_Position", name, int(current[name]), normalize=False, num_retry=2)
    bus.enable_torque(motors=list(MOTORS), num_retry=2)
    if any(value != 1 for value in bus_registers(bus, "Torque_Enable").values()):
        raise RuntimeError("Follower torque enable incomplete.")


def leader_reset(cfg: dict[str, Any]) -> None:
    follower_cal = FOLLOWER_CALIBRATION_DIR / "hjx_follower_arm.json"
    if not follower_cal.is_file():
        raise FileNotFoundError(follower_cal)
    if not LEADER_CALIBRATION_FILE.is_file():
        raise FileNotFoundError(LEADER_CALIBRATION_FILE)
    if str(cfg["follower_port"]).casefold() == str(cfg["leader_port"]).casefold():
        raise ValueError("Leader and Follower ports must differ.")

    follower = build_bus(str(cfg["follower_port"]), follower_cal)
    leader = build_bus(str(cfg["leader_port"]), LEADER_CALIBRATION_FILE)
    following = False
    print("\n可选复位：T=开始一比一跟随，P=暂停并定住，Q=退出并保持从臂力矩。")
    print("开始前让主臂和从臂姿态大致对齐。")
    print("S01-L01现有ACT暖启动目标（示教episode 0约2.5秒处）：")
    print(
        "  shoulder_pan=-3.65, shoulder_lift=-108.48, elbow_flex=87.56, "
        "wrist_flex=67.65, wrist_roll=28.79, gripper=1.51"
    )
    print("用于验证现有模型能否从已起步状态继续执行；建议各关节控制在目标±3度内。")
    try:
        follower.connect()
        leader.connect()
        if not follower.is_calibrated or not leader.is_calibrated:
            raise RuntimeError("Leader/Follower calibration mismatch; nothing was rewritten.")
        last_report = 0.0
        while True:
            tick = time.perf_counter()
            key = stop_key()
            if key == "q" or key == "esc":
                break
            if key == "t":
                bus_hold_current(follower)
                leader.disable_torque(motors=list(MOTORS), num_retry=2)
                following = True
                print("FOLLOWING_1_TO_1: P=暂停，Q=退出。")
            elif key in {"p", "space"}:
                following = False
                bus_hold_current(follower)
                print("PAUSED_AND_HOLDING")
            if following:
                target = leader.sync_read("Present_Position", normalize=True, num_retry=2)
                follower.sync_write("Goal_Position", target, normalize=True, num_retry=2)
            if time.perf_counter() - last_report >= 0.5:
                present = follower.sync_read("Present_Position", normalize=True, num_retry=2)
                print(
                    "FOLLOWER_POSE: "
                    + ", ".join(f"{name}={float(present[name]):.2f}" for name in MOTORS),
                    flush=True,
                )
                last_report = time.perf_counter()
            time.sleep(max(0.0, 1.0 / float(cfg["fps"]) - (time.perf_counter() - tick)))
    finally:
        if follower.is_connected:
            try:
                bus_hold_current(follower)
            except Exception as error:
                print(f"FOLLOWER_HOLD_FAILED: {error}", file=sys.stderr)
        if leader.is_connected:
            try:
                leader.disconnect(disable_torque=False)
            except Exception as error:
                print(f"LEADER_DISCONNECT_FAILED: {error}", file=sys.stderr)
        if follower.is_connected:
            try:
                follower.disconnect(disable_torque=False)
            except Exception as error:
                print(f"FOLLOWER_DISCONNECT_FAILED: {error}", file=sys.stderr)
        print("RESET_EXIT: follower torque unchanged.")


def auto_reset_to_training_start(cfg: dict[str, Any]) -> None:
    """Move slowly to the recorded episode-0 start pose without the Leader arm."""
    follower_cal = FOLLOWER_CALIBRATION_DIR / "hjx_follower_arm.json"
    if not follower_cal.is_file():
        raise FileNotFoundError(follower_cal)
    target = {name: float(cfg["auto_reset_pose"][name]) for name in MOTORS}
    follower = build_bus(str(cfg["follower_port"]), follower_cal)
    print("\nAUTO_RESET_TARGET (recorded episode 0, frame 0):")
    print("  " + ", ".join(f"{name}={target[name]:.2f}" for name in MOTORS))
    print("Remove obstacles and loose objects from the arm path.")
    print("Keep one hand at Space/Q/Esc; cut power if keyboard stop is too late.")
    if input("Type RESET to move slowly to this start pose: ").strip() != "RESET":
        print("AUTO_RESET_CANCELLED")
        return

    completed = False
    started = time.perf_counter()
    try:
        follower.connect()
        bus_hold_current(follower)
        present = follower.sync_read("Present_Position", normalize=True, num_retry=2)
        command = {name: float(present[name]) for name in MOTORS}
        while time.perf_counter() - started < float(cfg["auto_reset_timeout_seconds"]):
            tick = time.perf_counter()
            key = stop_key()
            if key in {"space", "q", "esc"}:
                print(f"AUTO_RESET_STOP_KEY: {key}")
                break
            present = follower.sync_read("Present_Position", normalize=True, num_retry=2)
            errors = {name: target[name] - float(present[name]) for name in MOTORS}
            if all(
                abs(errors[name])
                <= (
                    float(cfg["auto_reset_gripper_tolerance_percent"])
                    if name == "gripper"
                    else float(cfg["auto_reset_arm_tolerance_deg"])
                )
                for name in MOTORS
            ):
                completed = True
                break
            for name in MOTORS:
                step_limit = 1.0 if name == "gripper" else 0.25
                tracking_limit = (
                    float(cfg["gripper_tracking_error_limit_percent"])
                    if name == "gripper"
                    else float(cfg["arm_tracking_error_limit_deg"])
                )
                delta = target[name] - command[name]
                command[name] += min(max(delta, -step_limit), step_limit)
                command[name] = min(
                    max(command[name], float(present[name]) - tracking_limit),
                    float(present[name]) + tracking_limit,
                )
            follower.sync_write("Goal_Position", command, normalize=True, num_retry=2)
            time.sleep(max(0.0, 1.0 / float(cfg["fps"]) - (time.perf_counter() - tick)))
        final = follower.sync_read("Present_Position", normalize=True, num_retry=2)
        print("AUTO_RESET_FINAL: " + ", ".join(f"{name}={float(final[name]):.2f}" for name in MOTORS))
        print("AUTO_RESET_OK" if completed else "AUTO_RESET_INCOMPLETE")
    finally:
        if follower.is_connected:
            try:
                bus_hold_current(follower)
            finally:
                follower.disconnect(disable_torque=False)
        print("AUTO_RESET_EXIT: follower torque unchanged.")


def reset_pose_menu(cfg: dict[str, Any]) -> None:
    print("A = automatic slow reset to the recorded training start (recommended)")
    print("L = use Leader 1-to-1 adjustment")
    mode = input("Reset mode [A]: ").strip().lower() or "a"
    if mode == "a":
        auto_reset_to_training_start(cfg)
    elif mode == "l":
        leader_reset(cfg)
    else:
        print("RESET_CANCELLED")


def print_menu(session: Path) -> None:
    print("\nSO-101 ACT REAL-ROBOT TEST - SINGLE OPERATOR MENU")
    print(f"RESULT SESSION: {session}")
    print("1. 扫描串口和相机")
    print("2. 填写当天端口和相机序号")
    print("3. 本地模型预检（无硬件、无联网）")
    print("4. 硬件检查30秒（不下发策略action）")
    print("5. Reset to training start (automatic slow reset or Leader)")
    print("6. Prediction-only 30秒（机械臂不执行模型action）")
    print("7. 低速短时运动5秒（单人安全确认）")
    print("8. 正式trial（单人安全确认并填写结果）")
    print("9. 查看当前测试进度")
    print("10. 新建结果session")
    print("0. 退出")


def menu() -> None:
    cfg = load_config()
    session = ensure_session(cfg)
    while True:
        print_menu(session)
        choice = input("Choose: ").strip()
        try:
            if choice == "0":
                print(f"RESULT SESSION: {session}")
                return
            if choice == "1":
                scan_devices(cfg, session)
            elif choice == "2":
                cfg = configure(cfg)
                write_json(session / "model_info.json", {**read_json(session / "model_info.json"), **cfg})
            elif choice == "3":
                model_preflight(cfg, session)
            elif choice == "4":
                hardware_check(cfg, session, 30.0)
            elif choice == "5":
                reset_pose_menu(cfg)
            elif choice == "6":
                run_id = f"predict_{datetime.now():%Y%m%d_%H%M%S}"
                prediction_loop(cfg, session, 30.0, False, run_id)
            elif choice == "7":
                run_id = f"short_motion_{datetime.now():%Y%m%d_%H%M%S}"
                prediction_loop(cfg, session, float(cfg["short_motion_seconds"]), True, run_id)
            elif choice == "8":
                trial_id = safe_id(ask("Trial ID，例如 T001"))
                condition = safe_id(ask("条件，例如 S01-L02 或 NEW-L02-A"))
                seen_status = ask("类别：train/validation/new/blind_spot", "train")
                if seen_status not in {"train", "validation", "new", "blind_spot", "no_obstacle"}:
                    raise ValueError("seen_status 必须是 train/validation/new/blind_spot/no_obstacle。")
                run_folder, manual_stop, duration = prediction_loop(
                    cfg,
                    session,
                    float(cfg["full_trial_seconds"]),
                    True,
                    trial_id,
                )
                append_trial_result(session, run_folder, trial_id, condition, seen_status, manual_stop, duration)
            elif choice == "9":
                show_progress(session)
            elif choice == "10":
                session = ensure_session(cfg, new=True)
                print(f"NEW RESULT SESSION: {session}")
            else:
                print("无效选项。")
        except (KeyboardInterrupt, EOFError):
            print("\n操作已取消。")
        except Exception as error:
            print(f"ERROR: {error}", file=sys.stderr)
            append_text(session / "run_log.txt", f"ERROR {type(error).__name__}: {error}")


def self_test() -> None:
    cfg = load_config()
    assert safe_id("T001") == "T001"
    bounds = {name: (-1.0, 1.0) for name in ACTION_NAMES}
    source = {name: 2.0 for name in ACTION_NAMES}
    limited, clipped = clamp_to_training_range(source, bounds)
    assert all(value == 1.0 for value in limited.values())
    assert all(clipped.values())
    assert int(cfg["fps"]) > 0
    print("SELF_TEST_OK")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SO-101 ACT single-operator real-robot test tool")
    parser.add_argument("command", choices=("menu", "self-test"), nargs="?", default="menu")
    return parser.parse_args()


def main() -> int:
    force_offline()
    args = parse_args()
    if args.command == "self-test":
        self_test()
    else:
        menu()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
