"""Rebuild either frozen pitch-feedback Actor from the course checkpoint."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from expert.runtime import ROOT as EXPERT_ROOT
from q1_soccer.models import VisionPolicy


TEACHER_SHA256 = "66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e"
VARIANTS = {
    "feedback-pitch-less": (
        0.9819061279296875, 0.9819061279296875,
        "a1c6758beaa4b14a10bb3dd12ebe2e0c24c418fb6a451cc71fa5a9adfa8da598",
    ),
    "pitch-component-rate-up": (
        0.9881286025047302, 1.011871337890625,
        "f1302f9d2053e4e6001fad2c52ba6479fdfc0f0cf93e0e902849522da041344e",
    ),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="feedback-pitch-less")
    args = parser.parse_args()
    if sha256(args.teacher) != TEACHER_SHA256:
        parser.error("Supply the course model_17800.pth checkpoint.")

    config = yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())
    policy = VisionPolicy(config, args.teacher)
    tilt_gain, rate_gain, expected_digest = VARIANTS[args.variant]
    with torch.no_grad():
        gain = torch.ones(79)
        gain[0] = tilt_gain
        gain[4] = rate_gain
        policy.encoder[0].weight.reshape(-1, 50, 79).mul_(gain)
        policy.decoder[0].weight[:, :79].mul_(gain)
    actor = policy.state_dict()
    tensors = hashlib.sha256()
    for name, value in actor.items():
        tensors.update(name.encode())
        tensors.update(value.contiguous().numpy().tobytes())
    if tensors.hexdigest() != expected_digest:
        raise RuntimeError("Rebuilt weights differ from the graded Actor.")

    # PyTorch includes the archive basename in its serialized bytes.
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        raw = Path(tmp) / f"{args.variant}.pt"
        torch.save(actor, raw)
        packaged = Path(tmp) / "actor.pt"
        torch.save({
            "format": "primebot_supermimic_soccer_v1",
            "actor": actor,
            "teacher_sha256": TEACHER_SHA256,
            "source_actor_sha256": sha256(raw),
        }, packaged)
        packaged.replace(args.output)
    print(f"{sha256(args.output)}  {args.output}")


if __name__ == "__main__":
    main()
