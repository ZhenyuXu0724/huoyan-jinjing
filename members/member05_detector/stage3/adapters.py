"""Locked Stage 3 detector shared by the CLI and local camera bench."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from vision import ASSETS, Encoders, configure, sha256
from methods import Reference, classify

MODEL_ID = "stage3-20261202"
MODEL_CONFIG = {MODEL_ID: {"label": "YOLOv8n + MobileSAM · 模板与轮廓核验"}}
REFERENCE_COUNTS = {str(i): 2 for i in range(1, 6)}
CLASSES = json.loads((ROOT.parents[2] / "shared/catalogue.json").read_bytes())["classes"]


class InputError(ValueError):
    pass


class Detector:
    kind = "objects"
    version = "original_v4_20261202/mobilesam-agreement+IoS"

    def __init__(self):
        cache = ASSETS / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
        os.environ.setdefault("MPLCONFIGDIR", str(cache))
        configure()
        from ultralytics import YOLO
        lock = json.loads((ROOT / "count_candidate.json").read_bytes())
        config = json.loads((ROOT / "freeze.json").read_bytes())
        self.backend, self.verifier, self.dedup, self.edge = lock["settings"]
        bank = ASSETS / "mobilesam_reference.npz"
        weights = ASSETS / "best.pt"
        for path, digest in ((ROOT / "freeze.json", lock["freeze_sha256"]),
                             (bank, config["backends"]["mobilesam"]["sha256"]),
                             (weights, "6669be04c689e210a1593ae825ae5190cfc8cfb986ce964031c2a249a5e87abe")):
            if sha256(path) != digest:
                raise ValueError(f"Model checksum mismatch: {path.name}")
        self.detector = YOLO(str(weights), task="detect")
        self.bank = Reference.load(bank)
        self.encoders = Encoders((self.backend,))

    def predict(self, raw):
        start = perf_counter()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
        if image is None:
            raise InputError("无法解码照片。")
        with threadpool_limits(limits=4, user_api="blas"):
            result = self.detector.predict(image, imgsz=640, conf=.5, iou=.7, max_det=300,
                                           device="cpu", verbose=False)[0].boxes
            boxes = result.xyxy.numpy()
            case = dict(boxes=boxes, ids=result.cls.numpy().astype(np.int32),
                        scores=result.conf.numpy(), **self.encoders.describe(image, boxes))
            objects = classify(case, self.backend, self.bank.normalized(case), self.verifier, self.dedup, self.edge)
        counts = [0]*6
        for obj in objects:
            counts[obj["class_id"]] += 1
        return dict(kind=self.kind, version=self.version, width=image.shape[1], height=image.shape[0],
                    counts=counts, objects=objects, score_type="original_yolo_detection_confidence",
                    processing_ms=round((perf_counter()-start)*1000, 2))


def load_adapter(model_id):
    if model_id != MODEL_ID:
        raise ValueError(model_id)
    return Detector()


def runtime_settings():
    import torch
    return {"device":"cpu", "batch_size":1, "torch_threads":torch.get_num_threads()}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    print(json.dumps(Detector().predict(parser.parse_args().image.read_bytes()), ensure_ascii=False))
