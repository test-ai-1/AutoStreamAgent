from __future__ import annotations

import logging


logger = logging.getLogger(__name__)


def mock_lead_capture(name: str, email: str, platform: str) -> str:
    message = f"Lead captured successfully: {name}, {email}, {platform}"
    print(message)
    logger.info(message)
    return message
