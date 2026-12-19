# -*- coding: utf-8 -*-
"""IS-Net foreground segmentation using ONNX Runtime on CUDA.

The model is the Apache-2.0 isnet-general-use ONNX release distributed by the
rembg project. This file intentionally does not download or redistribute model
weights; set ISNET_MODEL to the local ONNX path.

Usage:
    segmenter = IsNetSegmenter("/path/isnet-general-use.onnx")
    mask = segmenter.segment(bgr_uint8)        # HxW uint8
    segmenter.cache_mask_bytes(raw_jpeg, sha, cache_dir)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

MODEL_PATH = Path(os.environ.get("ISNET_MODEL", "models/isnet-general-use.onnx"))
INPUT_SIZE = int(os.environ.get("ISNET_INPUT_SIZE", "1024"))
MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
STD = np.array([1.0, 1.0, 1.0], dtype=np.float32)


class IsNetSegmenter:
    def __init__(self, model_path: Optional[str] = None):
        import onnxruntime as ort

        path = str(model_path or MODEL_PATH)
        if not Path(path).is_file():
            raise RuntimeError("segmentation model missing: " + path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            path,
            sess_options=so,
            providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        )
        providers = self.session.get_providers()
        if not providers or providers[0] != "CUDAExecutionProvider":
            raise RuntimeError("segmentation CUDA provider inactive: " + repr(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.model_path = path
        self.providers = providers

    def segment(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            return None
        h, w = bgr.shape[:2]
        x = cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        x = (x - MEAN) / STD
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        x = np.ascontiguousarray(x)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        pred = np.asarray(out[0, 0], dtype=np.float32)
        lo = float(pred.min())
        hi = float(pred.max())
        if hi - lo < 1e-8:
            return np.zeros((h, w), dtype=np.uint8)
        pred = (pred - lo) / (hi - lo)
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(pred * 255.0, 0, 255).astype(np.uint8)

    def segment_bytes(self, raw: bytes) -> Optional[np.ndarray]:
        im = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return None
        return self.segment(im)

    def cache_mask_bytes(self, raw: bytes, sha: str, cache_dir: Path) -> Optional[Path]:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        p = cache_dir / (sha + "_mask.png")
        if p.exists():
            return p
        mask = self.segment_bytes(raw)
        if mask is None:
            return None
        ok, enc = cv2.imencode(".png", mask)
        if not ok:
            return None
        tmp = p.with_name(p.name + ".tmp-" + str(os.getpid()))
        tmp.write_bytes(enc.tobytes())
        tmp.replace(p)
        return p
