from __future__ import annotations

import io

from privacy_qc.logging import configure_logging


def test_logging_setup_writes_to_local_stream() -> None:
    stream = io.StringIO()
    logger = configure_logging(stream=stream)

    logger.info("foundation ready")

    assert "INFO privacy_qc: foundation ready" in stream.getvalue()
