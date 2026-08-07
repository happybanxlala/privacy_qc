from __future__ import annotations

import importlib.metadata
from pathlib import Path

import cv2
import numpy as np


def test_exact_reviewed_identity_runtime_is_installed() -> None:
    assert importlib.metadata.version("opencv-python-headless") == "4.13.0.92"
    assert cv2.__version__ == "4.13.0"
    assert np.__version__ == "2.3.5"
    assert hasattr(cv2, "FaceDetectorYN")
    assert hasattr(cv2, "FaceRecognizerSF")
    assert "Non-free algorithms:         NO" in cv2.getBuildInformation()
    assert "FFMPEG:                      NO" in cv2.getBuildInformation()


def test_macos_opencv_wheel_has_only_reviewed_native_libraries() -> None:
    bundled_dir = Path(cv2.__file__).resolve().parent / ".dylibs"
    bundled_names = {path.name for path in bundled_dir.iterdir()}

    assert bundled_names == {
        "libaom.3.13.1.dylib",
        "libavif.16.3.0.dylib",
        "libdav1d.7.dylib",
        "libvmaf.3.dylib",
    }
    assert not any("x264" in name or "x265" in name for name in bundled_names)
