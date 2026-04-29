"""
Central logging configuration for DocuBot Pro.

Every module calls get_logger(__name__) to obtain its logger.
Two handlers are attached once per logger name:

  File handler  — INFO and above → docubot.log (rotating, 3 × 100 KB)
                  Keeps a persistent, readable audit trail of every query,
                  retrieval decision, confidence gate outcome, and LLM call.

  Console handler — WARNING and above only
                  Keeps the terminal clean during normal use; errors still
                  surface immediately.

Log levels used across the codebase
-------------------------------------
  DEBUG   Internal scoring details (TF-IDF values, token counts)
  INFO    Normal operations: query received, chunks retrieved, answer sent
  WARNING Guardrail triggered: low confidence, refusal, fallback invoked
  ERROR   Recoverable failures: LLM API error, file read failure
  CRITICAL Unrecoverable failures (currently unused)
"""

import logging
import logging.handlers
import os

_LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docubot.log")
_FILE_FORMAT = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
_CONSOLE_FORMAT = "[%(levelname)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger with file and console handlers attached.
    Safe to call multiple times — handlers are only added once.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.DEBUG)  # capture everything; handlers filter

    # --- File handler: INFO+ ---
    fh = logging.handlers.RotatingFileHandler(
        _LOG_FILE,
        maxBytes=100_000,   # ~100 KB per file
        backupCount=3,      # keep docubot.log, docubot.log.1, docubot.log.2
        encoding="utf-8",
    )
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(_FILE_FORMAT, _DATE_FORMAT))
    logger.addHandler(fh)

    # --- Console handler: WARNING+ ---
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    logger.addHandler(ch)

    return logger
