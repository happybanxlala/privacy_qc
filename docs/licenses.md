# Dependency and Model Licensing Manifest

This is the canonical licensing manifest for Python Privacy QC. Dependency changes
must update this document. Version entries are project constraints until a lock file
or release manifest records an exact resolved environment.

## Approved components through Phase 4

| Component | Version | Code license | Model license | Model source | Commercial-use status | Notes / implications |
| --- | --- | --- | --- | --- | --- | --- |
| setuptools | `>=68` (build only) | MIT | N/A | N/A | Permissive | Packaging backend; not a runtime dependency. |
| PyAV | `==18.0.0` | BSD-3-Clause | N/A | N/A | Permissive code; linked-library terms apply separately | Direct runtime dependency, built from the official source distribution rather than installed from a PyPI wheel. Requires Python >=3.11. |
| FFmpeg libraries | `8.1.2` | LGPL-2.1-or-later for the selected build | N/A | N/A | Approved LGPL configuration | Locally source-built shared libraries used by PyAV. GPL, nonfree, network, and external autodetection are disabled. See the binary audit below. |
| NumPy | `==2.3.5` | BSD-3-Clause; compatible vendored notices | N/A | N/A | Permissive | Direct runtime dependency because Phase 2 validates and compares arrays. The reviewed macOS x86-64 wheel uses Apple Accelerate and bundles no `.dylibs`. |
| opencv-python-headless | `==4.13.0.92` | wheel scripts MIT; OpenCV Apache-2.0; bundled-library terms below | N/A | N/A | Approved for commercial use subject to notices | Sole `cv2` provider and smallest package containing `FaceDetectorYN` and `FaceRecognizerSF`; no contrib package or second OpenCV package is installed. |
| YuNet | `face_detection_yunet_2023mar.onnx` | Demo/code MIT | MIT | OpenCV Zoo tag `4.10.0` | Permissive; commercial use allowed | Exact unquantized detector weight, obtained only by explicit setup and not committed. |
| SFace | `face_recognition_sface_2021dec.onnx` | Demo/code Apache-2.0 | Apache-2.0 | OpenCV Zoo tag `4.10.0` | Permissive; commercial use allowed subject to Apache notice/patent terms | Exact unquantized MobileFaceNet/SFace weight, obtained only by explicit setup and not committed. |
| PyYAML | `>=6.0.2,<7` | MIT | N/A | N/A | Permissive | Configuration is parsed locally with `safe_load`. |
| pytest | `>=8.3,<9` (development only) | MIT | N/A | N/A | Permissive | Test runner; excluded from runtime installation. |
| Ruff | `>=0.9,<1` (development only) | MIT | N/A | N/A | Permissive | Linter and formatter; excluded from runtime installation. |

Development-only transitive packages are resolved by the installer and do not enter
the runtime package metadata. No dependency with ambiguous licensing may be added
merely through a transitive path. A future environment lock or release artifact must
capture and review its own exact resolution rather than relying on the observation
below.

### Observed Phase 2 validation environment

The Intel macOS/Python 3.13.14 validation environment resolved the following packages.
This table records the environment reviewed during Phase 2; `uv.lock` is the canonical
Python resolution.

| Component | Resolved version | Relationship | Code license | Commercial-use status | Notes / implications |
| --- | --- | --- | --- | --- | --- |
| PyYAML | 6.0.3 | Direct runtime | MIT | Permissive | No dependencies. |
| PyAV | 18.0.0 | Direct runtime | BSD-3-Clause | Permissive code | Official sdist SHA-256 `4ef7e72c3d3a872584a1215173b16e0226811037f40dcdbf75992631098df1ba`; source-built against the reviewed FFmpeg libraries below. |
| FFmpeg | 8.1.2 | Native runtime libraries linked by PyAV | LGPL-2.1-or-later | Approved LGPL configuration | Official source tarball SHA-256 `464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c`. |
| NumPy | 2.3.5 | Direct runtime and OpenCV requirement | BSD-3-Clause | Permissive | PyPI macOS 14+ CPython 3.13 x86-64 wheel SHA-256 `afaffc4393205524af9dfa400fa250143a6c3bc646c08c9f5e25a9f4b4d6a903`; actual native extensions link Apple Accelerate and system libraries only. |
| opencv-python-headless | 4.13.0.92 (`cv2` 4.13.0) | Direct runtime | MIT packaging / Apache-2.0 OpenCV / permissive bundled libraries | Approved with redistribution notice caveat below | PyPI CPython ABI3 macOS 14+ x86-64 wheel SHA-256 `3e0a6f0a37994ec6ce5f59e936be21d5d6384a4556f2d2da9c2f9c5dc948394c`. |
| pytest | 8.4.2 | Direct development | MIT | Permissive | Test environment only. |
| Ruff | 0.16.2 | Direct development | MIT | Permissive | Development tool only. |
| iniconfig | 2.3.0 | pytest transitive | MIT | Permissive | Development test environment only. |
| packaging | 26.3 | pytest transitive | Apache-2.0 OR BSD-2-Clause | Permissive | Development test environment only. |
| pluggy | 1.6.0 | pytest transitive | MIT | Permissive | Development test environment only. |
| Pygments | 2.20.0 | pytest transitive | BSD-2-Clause | Permissive | Development test environment only. |
| Cython | 3.2.9 | PyAV isolated build dependency | Apache-2.0 | Permissive | Build-time only; PyAV declares `>=3.1.0,<4`. |
| setuptools | 83.0.0 | PyAV isolated build dependency | MIT | Permissive | Build-time resolution; PyAV declares `>=77.0`. |

uv 0.12.2 (Apache-2.0 OR MIT) created the Python 3.13.14 environment and resolved the
committed `uv.lock`; it is installation tooling rather than a runtime dependency.

### Phase 2 OpenCV wheel and native binary audit

The selected Python distribution is exactly
`opencv_python_headless-4.13.0.92-cp37-abi3-macosx_14_0_x86_64.whl` from PyPI:

```text
https://files.pythonhosted.org/packages/2d/1e/6f9e38005a6f7f22af785df42a43139d0e20f169eb5787ce8be37ee7fcc9/opencv_python_headless-4.13.0.92-cp37-abi3-macosx_14_0_x86_64.whl
SHA-256 3e0a6f0a37994ec6ce5f59e936be21d5d6384a4556f2d2da9c2f9c5dc948394c
```

The wheel's packaging scripts are MIT and the included OpenCV binary is Apache-2.0.
The corresponding sources are `opencv/opencv-python` tag `4.13.0.92` and
`opencv/opencv` tag `4.13.0`; the binary reports version-control identity
`4.13.0-1-gb4c5ec4042`.
`FaceDetectorYN` and `FaceRecognizerSF` are in the main OpenCV package, so contrib is
not required. The headless flavor avoids Qt and an additional OpenCV package, although
the macOS binary still uses system Cocoa/AVFoundation frameworks. Build information
reports non-free algorithms `NO`, FFmpeg `NO`, and AVFoundation `YES`.
Apple system frameworks and `libSystem`/`libc++` are dynamically referenced platform
components and are not redistributed in the wheel.

Direct wheel extraction and `otool -L` inspection found only these bundled dylibs:

| Bundled library | Exact artifact version | License | Finding |
| --- | --- | --- | --- |
| libaom | `3.13.1` | BSD-2-Clause | Permissive AV1 implementation; notice is bundled. |
| libavif | `16.3.0` | BSD-2-Clause | Permissive; notice is bundled. |
| dav1d | ABI `7` | BSD-2-Clause | Permissive; notice is bundled. |
| libvmaf | `3.0.0` | BSD-2-Clause-Patent | Permissive with an express patent grant; see caveat below. |

There is no FFmpeg, x264, x265, Qt, or other third-party dylib in this exact wheel.
Accordingly it does not replace or dynamically load the project's separately audited
PyAV/FFmpeg libraries. The earlier Python-3.13-compatible 4.11.0.86 macOS wheel was
rejected after extraction because it bundled a large FFmpeg dependency graph including
`libx264.164.dylib` and `libx265.215.dylib`.

The 4.13 wheel's `LICENSE-3RD-PARTY.txt` includes the aom, libavif, and dav1d terms but
does not name its bundled `libvmaf.3.dylib`. That omission is recorded rather than
hidden. The actual dylib identifies version 3.0.0, and the immutable upstream
`Netflix/vmaf` tag `v3.0.0` supplies the BSD-2-Clause-Patent license. This resolves use
and commercial-use terms for local installation. Anyone redistributing the wheel must
supplement the wheel notices with the VMAF copyright, license conditions, disclaimer,
and patent text; this source repository redistributes neither wheel nor dylib.

The exact NumPy wheel metadata and contents were also inspected. Its main license is
BSD-3-Clause, with compatible MIT/Zlib/other notices for included source. Although its
generic license file documents possible OpenBLAS/LAPACK/GCC-runtime bundles, the exact
macOS x86-64 wheel contains no `numpy/.dylibs`; its linalg extension links Apple
Accelerate, `libc++`, and `libSystem`. OpenCV declares only NumPy as a Python dependency,
and NumPy adds no Python runtime dependency. No unexpected Python transitive package
entered `uv.lock`.

### Phase 2 model artifact audit

Models are not repository binaries and are never downloaded by `privacy-qc compare` or
pytest. `scripts/fetch_face_models.sh` performs an explicit HTTPS fetch into ignored
`.local/models/`, verifies the fixed SHA-256, and refuses an existing mismatched file.
Both URLs are pinned to immutable OpenCV Zoo release tag `4.10.0`; no latest-version or
alternate/quantized fallback exists.

| Component | Exact filename | Exact URL | SHA-256 | Code/demo license | Weight license | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| YuNet | `face_detection_yunet_2023mar.onnx` | `https://media.githubusercontent.com/media/opencv/opencv_zoo/4.10.0/models/face_detection_yunet/face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | MIT | MIT (directory license explicitly covers all files) | Approved |
| SFace | `face_recognition_sface_2021dec.onnx` | `https://media.githubusercontent.com/media/opencv/opencv_zoo/4.10.0/models/face_recognition_sface/face_recognition_sface_2021dec.onnx` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | Apache-2.0 | Apache-2.0 (directory license explicitly covers all files) | Approved |

The corresponding Git LFS pointer object IDs equal these SHA-256 values. YuNet is the
unquantized fixed-input `2023mar` model selected for OpenCV 4.x compatibility; the newer
`2026may` model targets the OpenCV 5 ONNX Runtime engine and is intentionally not
substituted. SFace is the unquantized MobileFaceNet instance using SFace loss and the
official five-landmark alignment path. Commercial use and redistribution are permitted
by MIT/Apache-2.0 if their notice conditions are followed. Model quality, biometric and
privacy law, and third-party image/data rights remain separate operational obligations;
no training dataset is installed or redistributed here.

### Phase 2 fixture licensing

`fixtures/phase2/synthetic_identity.png` is a project-requested, AI-generated original
depicting a fictional adult, created specifically for these tests with no source photo.
All other Phase 2 images are deterministic mechanical derivatives or original blank/
invalid data created by `scripts/generate_phase2_fixtures.py`. No external dataset,
production image, or third-party photograph is redistributed. Full provenance and the
generation constraints are in `fixtures/phase2/README.md`.

### Phase 3 runtime and fixture review

Phase 3 adds no Python dependency, native binary, model, dataset, or network service.
It reuses the exact reviewed PyAV/FFmpeg, NumPy, OpenCV, YuNet, SFace, PyYAML, model
paths, and model checksums above. JSON and CSV output use the Python standard library;
candidate PNG screenshots use the already-reviewed OpenCV runtime.

`fixtures/phase3/clear_frame_100.nut` is a deterministic mechanical derivative of the
project-owned fictional Phase 2 portrait. Frames 0–99 and 101–200 are strongly blurred;
frame 100 is clear. The fixture uses the same reviewed LGPL-only FFV1/NUT encoder path
as Phase 1. No new source image, external dataset, model artifact, codec library, or
license entered the project. Full regeneration and provenance details are in
`fixtures/phase3/README.md`.

### Phase 4 runtime and fixture review

Phase 4 adds no Python dependency, transitive dependency, native binary, model,
dataset, codec, or network service. Temporal calculations and JSON/CSV serialization
use the Python standard library. Contact sheets use the already reviewed PyAV decoder,
NumPy arrays, and OpenCV PNG encoder. The rendering read performs no face or identity
inference and validates authoritative frame index, PTS, time base, presentation time,
and dimensions against Phase 1 evidence.

`fixtures/phase4/clear_frames_2.nut`, `clear_frames_3.nut`,
`clear_frames_5.nut`, and `hard_cut_clear_at_100.nut` are deterministic mechanical
derivatives of the project-owned fictional Phase 2 portrait. They use the reviewed
local LGPL-only FFV1/NUT encoder path. No external media, source image, training data,
model, or new licence entered the project. Exact construction and regeneration details
are in `fixtures/phase4/README.md`.

### PyAV and FFmpeg binary audit

PyAV's BSD-3-Clause code license and the license of libraries it loads are separate.
The selected artifact is built from `av-18.0.0.tar.gz`; the PyPI macOS Intel wheel is
not approved. Direct inspection of that rejected wheel showed bundled `.dylibs`
including `libx264.165.dylib` and `libx265.216.dylib`, even though its FFmpeg metadata
reported LGPLv3 and omitted `--enable-gpl`. FFmpeg's own compliance guidance identifies
x264 as a GPL library, so the wheel does not meet this project's permissive/LGPL-first
binary policy.

The adopted artifact links dynamically to libraries produced by
`scripts/build_lgpl_ffmpeg.sh`. PyAV reports the exact configuration:

```text
--prefix=<checkout>/.local/ffmpeg-8.1.2
--disable-static --enable-shared --disable-programs --disable-doc --disable-debug
--disable-autodetect --disable-network --disable-gpl --disable-nonfree
--disable-x86asm --enable-pic
```

There is no `--enable-gpl`, `--enable-nonfree`, or `--enable-version3`. Each loaded
library reports `LGPL version 2.1 or later`. With external autodetection disabled, the
build contains no bundled or linked x264, x265, or other optional external codec
library. `otool -L` confirms that PyAV's extension loads the project-local shared
libraries rather than an unrelated system/Homebrew FFmpeg. The FFmpeg libraries link
only to each other, macOS `libSystem`, and the system CoreFoundation, CoreVideo, and
CoreMedia frameworks; there are no optional third-party codec dylibs:

| Library | Runtime version |
| --- | --- |
| libavcodec | 62.28.102 |
| libavdevice | 62.3.102 |
| libavfilter | 11.14.102 |
| libavformat | 62.12.102 |
| libavutil | 60.26.102 |
| libswresample | 6.3.102 |
| libswscale | 9.5.102 |

The FFmpeg source build works on the observed Intel macOS host with Apple Clang 17.
`--disable-x86asm` avoids an undeclared NASM dependency at a performance cost, without
affecting frame-accounting correctness. PyAV publishes a macOS 11+ x86-64 ABI3 wheel,
but that wheel is intentionally not used. The same source path is intended for Apple
Silicon and must be audited on that target before distributing a binary.

No FFmpeg or PyAV binary is redistributed by this source repository. A future binary
distribution must provide the exact corresponding FFmpeg source and notices and comply
with LGPL relinking and reverse-engineering requirements. Codec patent obligations are
jurisdiction- and use-dependent and are not resolved by the software license review.

No model binary is committed. No dataset, telemetry client, remote logger, or cloud SDK
is installed. Phase 4 operational processing remains local.

## Future roadmap components — NOT INSTALLED THROUGH PHASE 4

The following names are roadmap context only. They are not dependencies, integrations,
or approved selections. Licensing must be verified from the exact source, artifact,
version, and build configuration before introduction.

| Component | Version | Code license | Model license | Model source | Commercial-use status | Notes / implications |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR / permissive detector | Not installed | TBD — verify before introduction | TBD — verify before introduction | TBD — verify before introduction | TBD | Candidate family only; exact implementation and weights are undecided. |
| ByteTrack | Not installed | TBD — verify before introduction | N/A | N/A | TBD | Candidate only. |
| ONNX Runtime | Not installed | TBD — verify before introduction | N/A | N/A | TBD | Candidate runtime only. |

## Prohibited without explicit approval

The following must not be introduced without explicit approval and a completed license
review:

- Ultralytics packages or assets
- InsightFace pretrained models
- AGPL dependencies
- model weights with unclear licensing
- datasets with unclear licensing
- pretrained assets with unclear licensing
