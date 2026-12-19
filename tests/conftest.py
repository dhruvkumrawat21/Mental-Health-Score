import atexit
import os
import shutil
import tempfile
from pathlib import Path

_TEST_DB_DIR = tempfile.mkdtemp(prefix="mw_test_")
_TEST_DB_PATH = str(Path(_TEST_DB_DIR) / "test_wellness.db")

# Force isolated test environment before any application module is imported
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB_PATH}"
os.environ["GEMINI_API_KEY"] = ""
os.environ["APP_ENV"] = "test"
os.environ["APP_API_KEY"] = "test-admin-key"


def _cleanup_test_db() -> None:
    try:
        from core.database import engine

        engine.dispose()
    except Exception:
        pass
    shutil.rmtree(_TEST_DB_DIR, ignore_errors=True)


atexit.register(_cleanup_test_db)
