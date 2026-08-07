"""Print and enforce the reviewed Phase 2 OpenCV/model runtime."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import platform
from pathlib import Path

import cv2
import numpy as np

EXPECTED_OPENCV = "4.13.0.92"
EXPECTED_CV2 = "4.13.0"
EXPECTED_NUMPY = "2.3.5"
EXPECTED_MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
    ),
}
EXPECTED_MACOS_X86_DYLIBS = {
    "libaom.3.13.1.dylib",
    "libavif.16.3.0.dylib",
    "libdav1d.7.dylib",
    "libvmaf.3.dylib",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / ".local" / "models",
    )
    parser.add_argument("--require-models", action="store_true")
    args = parser.parse_args()

    opencv_distribution = importlib.metadata.distribution("opencv-python-headless")
    if opencv_distribution.version != EXPECTED_OPENCV:
        raise SystemExit(f"Unexpected OpenCV distribution: {opencv_distribution.version}")
    if cv2.__version__ != EXPECTED_CV2:
        raise SystemExit(f"Unexpected cv2 runtime: {cv2.__version__}")
    if np.__version__ != EXPECTED_NUMPY:
        raise SystemExit(f"Unexpected NumPy runtime: {np.__version__}")

    providers = importlib.metadata.packages_distributions().get("cv2", [])
    if providers != ["opencv-python-headless"]:
        raise SystemExit(f"Conflicting cv2 distributions are installed: {providers}")
    if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
        raise SystemExit("OpenCV runtime lacks YuNet/SFace APIs")

    build = cv2.getBuildInformation()
    if "Non-free algorithms:         NO" not in build:
        raise SystemExit("OpenCV reports an unexpected non-free algorithm configuration")
    if "FFMPEG:                      NO" not in build:
        raise SystemExit("OpenCV unexpectedly enables an unaudited FFmpeg runtime")
    if platform.system() == "Darwin" and platform.machine() == "x86_64":
        dylib_dir = Path(cv2.__file__).resolve().parent / ".dylibs"
        bundled = {path.name for path in dylib_dir.iterdir()} if dylib_dir.exists() else set()
        if bundled != EXPECTED_MACOS_X86_DYLIBS:
            raise SystemExit(f"Unexpected OpenCV bundled libraries: {sorted(bundled)}")
        if any("x264" in name or "x265" in name for name in bundled):
            raise SystemExit("OpenCV bundles an unapproved GPL codec library")
        numpy_dylibs = Path(np.__file__).resolve().parent / ".dylibs"
        if numpy_dylibs.exists() and any(numpy_dylibs.iterdir()):
            raise SystemExit("NumPy unexpectedly bundles unaudited native libraries")

    print(f"opencv-python-headless: {opencv_distribution.version}")
    print(f"cv2 runtime: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")
    for filename, expected in EXPECTED_MODELS.items():
        path = args.model_dir / filename
        if not path.is_file():
            if args.require_models:
                raise SystemExit(f"Reviewed model is missing: {path}")
            print(f"{filename}: NOT INSTALLED")
            continue
        actual = _sha256(path)
        if actual != expected:
            raise SystemExit(f"Model checksum mismatch: {path}")
        print(f"{filename}: {actual}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
