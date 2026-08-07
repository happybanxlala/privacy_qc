from __future__ import annotations

from pathlib import Path

import av
from av._core import library_meta


def test_pyav_uses_reviewed_lgpl_ffmpeg_build() -> None:
    configurations = {metadata["configuration"] for metadata in library_meta.values()}
    licenses = {metadata["license"] for metadata in library_meta.values()}

    assert av.__version__ == "18.0.0"
    assert av.ffmpeg_version_info == "8.1.2"
    assert len(configurations) == 1
    configuration = configurations.pop()
    assert "--disable-gpl" in configuration
    assert "--disable-nonfree" in configuration
    assert "--disable-network" in configuration
    assert "--enable-gpl" not in configuration
    assert "--enable-nonfree" not in configuration
    assert licenses == {"LGPL version 2.1 or later"}


def test_pyav_does_not_bundle_unapproved_gpl_codec_libraries() -> None:
    bundled_dir = Path(av.__file__).resolve().parent / ".dylibs"
    bundled_names = {path.name for path in bundled_dir.iterdir()} if bundled_dir.exists() else set()

    assert not any(name.startswith("libx264") for name in bundled_names)
    assert not any(name.startswith("libx265") for name in bundled_names)
