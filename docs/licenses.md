# Dependency and Model Licensing Manifest

This is the canonical licensing manifest for Python Privacy QC. Dependency changes
must update this document. Version entries are project constraints until a lock file
or release manifest records an exact resolved environment.

## Phase 0 components

| Component | Version | Code license | Model license | Model source | Commercial-use status | Notes / implications |
| --- | --- | --- | --- | --- | --- | --- |
| setuptools | `>=68` (build only) | MIT | N/A | N/A | Permissive | Packaging backend; not a runtime dependency. |
| PyYAML | `>=6.0.2,<7` | MIT | N/A | N/A | Permissive | Only runtime dependency; configuration is parsed locally with `safe_load`. |
| pytest | `>=8.3,<9` (development only) | MIT | N/A | N/A | Permissive | Test runner; excluded from runtime installation. |
| Ruff | `>=0.9,<1` (development only) | MIT | N/A | N/A | Permissive | Linter and formatter; excluded from runtime installation. |

Development-only transitive packages are resolved by the installer and do not enter
the runtime package metadata. No dependency with ambiguous licensing may be added
merely through a transitive path. A future environment lock or release artifact must
capture and review its own exact resolution rather than relying on the observation
below.

### Observed Phase 0 validation environment

The initial macOS/Python 3.9 validation environment resolved the following packages.
This table records what was actually reviewed during Phase 0; it is not a lock file.

| Component | Resolved version | Relationship | Code license | Commercial-use status | Notes / implications |
| --- | --- | --- | --- | --- | --- |
| PyYAML | 6.0.3 | Direct runtime | MIT | Permissive | No dependencies. |
| pytest | 8.4.2 | Direct development | MIT | Permissive | Test environment only. |
| Ruff | 0.16.2 | Direct development | MIT | Permissive | Development tool only. |
| exceptiongroup | 1.3.1 | pytest transitive on Python 3.9 | MIT; bundled standard-library portions carry PSF-2.0 notice | Permissive | Development test environment only. |
| iniconfig | 2.1.0 | pytest transitive | MIT | Permissive | Development test environment only. |
| packaging | 26.3 | pytest transitive | Apache-2.0 OR BSD-2-Clause | Permissive | Development test environment only. |
| pluggy | 1.6.0 | pytest transitive | MIT | Permissive | Development test environment only. |
| Pygments | 2.20.0 | pytest transitive | BSD-2-Clause | Permissive | Development test environment only. |
| tomli | 2.4.1 | pytest transitive on Python 3.9 | MIT | Permissive | Development test environment only. |
| typing_extensions | 4.16.0 | exceptiongroup transitive | PSF-2.0 | Permissive | Development test environment only. |

pip 26.0.1 (MIT) was used as environment installation tooling; it is not declared as
a project dependency. The virtual environment's bootstrap setuptools distribution is
also not a project dependency: PEP 517 creates an isolated build environment satisfying
the separately declared `setuptools>=68` build requirement.

No model, model weight, dataset, pretrained asset, AI runtime, computer-vision runtime,
telemetry client, remote logger, or cloud SDK is installed in Phase 0.

## Future roadmap components — NOT INSTALLED IN PHASE 0

The following names are roadmap context only. They are not dependencies, integrations,
or approved selections. Licensing must be verified from the exact source, artifact,
version, and build configuration before introduction.

| Component | Version | Code license | Model license | Model source | Commercial-use status | Notes / implications |
| --- | --- | --- | --- | --- | --- | --- |
| PyAV + FFmpeg | Not installed | TBD — verify before introduction | N/A | N/A | TBD | Verify PyAV and the exact FFmpeg build; roadmap anticipates an LGPL-compatible FFmpeg configuration. |
| OpenCV | Not installed | TBD — verify before introduction | N/A | N/A | TBD | Candidate only. |
| YuNet | Not installed | TBD — verify before introduction | TBD — verify before introduction | TBD — verify before introduction | TBD | Candidate model only. |
| SFace | Not installed | TBD — verify before introduction | TBD — verify before introduction | TBD — verify before introduction | TBD | Candidate model only. |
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
