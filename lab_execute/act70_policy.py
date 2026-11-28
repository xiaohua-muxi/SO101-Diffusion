"""Local ACT policy loading for the 70-episode SO-101 cube setup."""
from pathlib import Path
import time

import lab_shadow as sh


CHUNK = 30
FIRST_JOINTS = tuple(j + ".pos" for j in sh.JOINTS)


def verify_model(model):
    model = model.resolve()
    cfg = sh.read_json(model / "config.json")
    train = sh.read_json(model / "train_config.json")
    if (cfg["type"], cfg["chunk_size"], cfg["n_action_steps"], cfg["n_obs_steps"]) != ("act", CHUNK, CHUNK, 1):
        raise ValueError("Expected an ACT70 model with a 30-frame action chunk.")
    if cfg.get("pretrained_backbone_weights") is not None or cfg.get("temporal_ensemble_coeff") is not None:
        raise ValueError("Expected an ACT70 checkpoint using local weights and plain action chunks.")
    expected = {sh.STATE: [6], **{sh.IMAGE + v: [3, 480, 640] for v in sh.VIEWS}}
    if ({k: v["shape"] for k, v in cfg["input_features"].items()} != expected
            or cfg["output_features"]["action"]["shape"] != [6]):
        raise ValueError("ACT70 model inputs or action shape do not match the robot.")
    root = Path(train["dataset"]["root"]).resolve()
    expected_root = Path(sh.read_json(sh.default_model() / "train_config.json")["dataset"]["root"]).resolve()
    if root != expected_root:
        raise ValueError("This ACT checkpoint was not trained on the current 70-episode cube dataset.")
    info = sh.read_json(root / "meta" / "info.json")
    if info["fps"] != sh.FPS or any(tuple(info["features"][k]["names"]) != FIRST_JOINTS
                                   for k in (sh.STATE, "action")):
        raise ValueError("Unexpected ACT70 joint order or recording rate.")
    if (model / "model.safetensors").stat().st_size < 1024:
        raise ValueError("Missing or incomplete ACT70 weights.")
    for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for processor in sh.read_json(model / filename)["steps"]:
            sidecar = processor.get("state_file")
            if sidecar and not (model / sidecar).is_file():
                raise FileNotFoundError(model / sidecar)


def find_reviewable_model(project):
    # START_ACT70_OFFLINE.ps1 writes the comparison next to its training run, only on completion.
    for batch in sorted((project / "act70_runs").glob("offline_*"), reverse=True):
        report = batch / "offline_comparison.json"
        if not report.is_file():
            continue
        try:
            samples = sh.read_json(report)
            if not isinstance(samples, list) or not any(isinstance(row, dict) and row.get("model") == "act70"
                                                        for row in samples):
                continue
            train, = batch.glob("train_*")
            steps = int(train.name.rsplit("_", 1)[-1])
            candidate = train / "checkpoints" / f"{steps:06d}" / "pretrained_model"
            verify_model(candidate)
            return candidate, report
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None, None


def make_predictor(model, *, device="cuda"):
    import torch
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the ACT70 control loop.")
    cfg = ACTConfig.from_pretrained(str(model), local_files_only=True)
    cfg.device = device
    policy = ACTPolicy.from_pretrained(str(model), config=cfg, local_files_only=True, strict=True).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=str(model),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    @torch.inference_mode()
    def predict(obs, _):
        tick = time.perf_counter()
        frames, q = obs[-1][:2]
        inputs = {sh.IMAGE + role: torch.from_numpy(frames[role][0].copy()).permute(2, 0, 1).float() / 255
                  for role in sh.VIEWS}
        inputs[sh.STATE] = torch.tensor(q, dtype=torch.float32)
        actions = post(policy.predict_action_chunk(pre(inputs))[0]).detach().float().cpu()
        if actions.shape != (CHUNK, len(sh.JOINTS)) or not torch.isfinite(actions).all().item():
            raise RuntimeError(f"Invalid ACT70 action chunk: {tuple(actions.shape)}")
        return actions.tolist(), (time.perf_counter() - tick) * 1000

    return predict
