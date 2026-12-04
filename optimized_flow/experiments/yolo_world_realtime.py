"""YOLO-World open-vocabulary detection, real-time (webcam/RTSP) or on a video file.

YOLO-World lets you define the classes to detect at runtime via free-text
prompts instead of being locked to a fixed label set (like COCO's 80 classes).

Usage:
    python experiments/yolo_world_realtime.py --source 0 --classes "person,phone,backpack"
    python experiments/yolo_world_realtime.py --source C:\\cctv-dev-temp\\stairs_people.mp4 --classes "person,helmet"
    python experiments/yolo_world_realtime.py --source rtsp://... --classes "person" --save out.mp4

Press 'q' to quit the display window.
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Real-time YOLO-World open-vocabulary detection")
    p.add_argument("--source", default="0",
                    help="Webcam index (e.g. 0), video file path, or RTSP/HTTP stream URL")
    p.add_argument("--model", default=str(Path(__file__).resolve().parent.parent / "models" / "yolov8s-world.pt"),
                    help="YOLO-World checkpoint (yolov8s-world.pt / yolov8m-world.pt / yolov8l-world.pt / "
                         "yolov8s-worldv2.pt / yolov8m-worldv2.pt / yolov8l-worldv2.pt). "
                         "Downloaded automatically on first run.")
    p.add_argument("--classes", required=True,
                    help="Comma-separated list of classes to detect, e.g. 'person,phone,knife'")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    p.add_argument("--device", default=None, help="cuda:0 / cpu (auto-detected if omitted)")
    p.add_argument("--save", default=None, help="Optional path to save annotated output video")
    p.add_argument("--no-display", action="store_true", help="Disable live preview window")
    return p.parse_args()


def resolve_source(source: str):
    # numeric strings -> webcam index
    if source.isdigit():
        return int(source)
    return source


def main():
    args = parse_args()
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not classes:
        raise SystemExit("--classes must contain at least one class name")

    print(f"Loading {args.model} ...")
    model = YOLO(args.model)
    model.set_classes(classes)
    print(f"Open-vocabulary classes set to: {classes}")

    source = resolve_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps_in, (width, height))
        print(f"Saving annotated output to {args.save}")

    device = args.device
    frame_count = 0
    t_start = time.time()
    fps_smoothed = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.time()
            results = model.predict(
                frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=device,
                verbose=False,
            )
            dt = time.time() - t0
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps_smoothed = inst_fps if frame_count == 0 else (0.9 * fps_smoothed + 0.1 * inst_fps)

            annotated = results[0].plot()
            cv2.putText(
                annotated, f"FPS: {fps_smoothed:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
            )

            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("YOLO-World", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    print(f"Processed {frame_count} frames in {elapsed:.1f}s "
          f"(avg {frame_count / elapsed:.1f} FPS)" if elapsed > 0 else "")


if __name__ == "__main__":
    main()
