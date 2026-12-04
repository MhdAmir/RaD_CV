#!/usr/bin/env python3
"""
Build a dynamic-batch (1..MAX) TensorRT engine from an existing Ultralytics ONNX export, with a
small host-RAM footprint.

Why: `YOLO("yolo11m.pt").export(format="engine", dynamic=True, batch=8)` peaked at ~8.8 GB RSS on
this 10 GB laptop and got OOM-killed (taking VS Code with it). This script skips PyTorch entirely,
lowers the builder optimisation level and caps the workspace. Run it inside a memory cap so a
failure can only kill this process:

    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=2G \
        .venv/bin/python tools/build_dyn_engine.py yolo11m

Input : models/<model>.fp16.onnx (written by the Ultralytics export; dynamic batch/height/width)
Output: models/<model>_fp16_640_dyn8.engine, with the Ultralytics metadata header so AutoBackend loads it.
"""
import argparse
import json
import time
from pathlib import Path

import tensorrt as trt

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="e.g. yolo11m")
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opt-level", type=int, default=2, help="builder optimisation level (TRT default 3)")
    ap.add_argument("--workspace-gb", type=float, default=1.0)
    args = ap.parse_args()

    onnx_path = MODEL_DIR / f"{args.model}.fp16.onnx"
    out_path = MODEL_DIR / f"{args.model}_fp16_{args.imgsz}_dyn{args.max_batch}.engine"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_gb * 2**30))
    config.builder_optimization_level = args.opt_level
    profile = builder.create_optimization_profile()
    inp = network.get_input(0)
    s = args.imgsz
    profile.set_shape(inp.name, (1, 3, s, s), (args.max_batch, 3, s, s), (args.max_batch, 3, s, s))
    config.add_optimization_profile(profile)

    t0 = time.time()
    print(f"building {out_path.name} (opt level {args.opt_level}, workspace {args.workspace_gb} GB) ...", flush=True)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise SystemExit("build failed")

    meta = {
        "description": f"Ultralytics {args.model.upper()} model trained on coco.yaml",
        "author": "Ultralytics", "stride": 32, "task": "detect", "batch": args.max_batch,
        "imgsz": [s, s], "names": {str(i): n for i, n in enumerate(COCO)}, "channels": 3,
        "args": {"batch": args.max_batch, "dynamic": True, "half": True}, "end2end": False,
    }
    m = json.dumps(meta).encode()
    with open(out_path, "wb") as f:
        f.write(len(m).to_bytes(4, "little"))
        f.write(m)
        f.write(blob)
    print(f"done {out_path.name}: {out_path.stat().st_size / 2**20:.1f} MiB in {time.time() - t0:.0f} s")


COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"]

if __name__ == "__main__":
    main()
