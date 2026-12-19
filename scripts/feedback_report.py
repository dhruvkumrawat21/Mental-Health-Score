"""Prints anonymized feedback counts by target type and reason (no user IDs, emails, or text)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.database import SessionLocal  # noqa: E402
from services.feedback_service import build_feedback_report  # noqa: E402


def main() -> None:
    with SessionLocal() as db:
        report = build_feedback_report(db)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
