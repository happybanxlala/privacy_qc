"""Print and enforce the Phase 1 PyAV/FFmpeg runtime licensing gate."""

from __future__ import annotations

from pathlib import Path

import av
from av._core import library_meta


def main() -> int:
    configurations = {metadata["configuration"] for metadata in library_meta.values()}
    licenses = {metadata["license"] for metadata in library_meta.values()}
    if len(configurations) != 1 or len(licenses) != 1:
        raise SystemExit("FFmpeg libraries report inconsistent build metadata")

    configuration = configurations.pop()
    license_name = licenses.pop()
    forbidden_flags = ("--enable-gpl", "--enable-nonfree")
    if any(flag in configuration for flag in forbidden_flags):
        raise SystemExit("GPL or nonfree FFmpeg configuration is not approved")
    if "LGPL" not in license_name:
        raise SystemExit(f"Unexpected FFmpeg license: {license_name}")

    package_dir = Path(av.__file__).resolve().parent
    bundled_dir = package_dir / ".dylibs"
    forbidden_bundles = ("libx264", "libx265")
    if bundled_dir.exists() and any(
        path.name.startswith(forbidden_bundles) for path in bundled_dir.iterdir()
    ):
        raise SystemExit("PyAV artifact bundles unapproved GPL codec libraries")

    print(f"PyAV: {av.__version__}")
    print(f"FFmpeg: {av.ffmpeg_version_info}")
    print(f"FFmpeg license: {license_name}")
    print(f"FFmpeg configuration: {configuration}")
    for name, metadata in sorted(library_meta.items()):
        version = ".".join(str(part) for part in metadata["version"])
        print(f"{name}: {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
