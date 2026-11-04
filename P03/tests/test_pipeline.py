"""Recorrido completo con un LFW sintético diminuto (sin red). Requiere T0–T5 completas."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import LFW_FOLDER, make_manifest, read_manifest

ROOT = Path(__file__).resolve().parents[1]


def fake_lfw(base, persons=24, seed=0):
    rng = np.random.default_rng(seed)
    for p in range(persons):
        name = f"Persona_{chr(65 + p % 26)}{p:02d}"
        color = rng.integers(0, 255, 3)
        folder = base / LFW_FOLDER / name
        folder.mkdir(parents=True)
        for k in range(4 + p % 3):
            pixels = np.clip(color + rng.normal(0, 25, (250, 250, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(folder / f"{name}_{k + 1:04d}.jpg")


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def test_manifest_disjoint_identities(tmp_path):
    fake_lfw(tmp_path)
    record = make_manifest(tmp_path, tmp_path / "m.json", persons=(4, 5), max_eval_images=3)
    assert read_manifest(tmp_path / "m.json") == record
    assert len({i.rsplit("_", 1)[0] for i in record["test"]}) == 5


def test_full_pipeline(tmp_path):
    fake_lfw(tmp_path)
    manifest, features = tmp_path / "m.json", tmp_path / "f.pt"
    run("prepare_data.py", "--data", tmp_path, "--output", manifest, "--persons", 4, 5)
    run("extract_features.py", "--data", tmp_path, "--manifest", manifest, "--size", 64, "--backbone", "resnet18",
        "--out", features, "--no-pretrained", "--device", "cpu", "--batch-size", 16)
    common = ["--features", features, "--manifest", manifest, "--epochs", 2, "--p", 4, "--k", 4]
    run("train.py", "--loss", "triplet", "--out", tmp_path / "triplet", *common)
    run("train.py", "--loss", "arcface", "--out", tmp_path / "arcface", *common)
    models = [f"triplet={tmp_path / 'triplet/best.pt'}", f"arcface={tmp_path / 'arcface/best.pt'}"]
    run("evaluate.py", "--features", features, "--manifest", manifest, "--split", "val",
        "--out", tmp_path / "eval", "--models", *models)
    rows = list(csv.DictReader(open(tmp_path / "eval/comparison.csv", encoding="utf-8")))
    assert [r["modelo"] for r in rows] == ["extractor", "triplet", "arcface"]
    for name in ("triplet", "arcface"):
        summary = json.loads((tmp_path / name / "summary.json").read_text(encoding="utf-8"))
        assert summary["selected_epoch"] in (1, 2)
    probe = read_manifest(manifest)["val"][1]
    run("analyze.py", "--data", tmp_path, "--features", features, "--manifest", manifest, "--split", "val",
        "--out", tmp_path / "an", "--identities", 3, "--probes", probe, "--models", *models)
    assert (tmp_path / "an/retrieval_arcface.png").is_file()
