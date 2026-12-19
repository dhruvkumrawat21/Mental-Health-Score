import atexit
import os
import shutil
import tempfile
from pathlib import Path

import pytest

_TEST_DB_DIR = tempfile.mkdtemp(prefix="mw_test_")
_TEST_DB_PATH = str(Path(_TEST_DB_DIR) / "test_wellness.db")
_TEST_CHECKPOINT_PATH = str(Path(_TEST_DB_DIR) / "test_checkpoints.db")

# Force isolated test environment before any application module is imported
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB_PATH}"
os.environ["CHECKPOINT_DB_PATH"] = _TEST_CHECKPOINT_PATH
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


@pytest.fixture(scope="session", autouse=True)
def _init_test_db():
    from core.database import run_migrations

    run_migrations()


@pytest.fixture(scope="session")
def shared_shap_service():
    from services.shap_explainer import ShapExplainerService

    return ShapExplainerService()


@pytest.fixture(scope="session")
def shared_model(shared_shap_service):
    return shared_shap_service.pipeline


@pytest.fixture(scope="session")
def shared_rag_advisor():
    from services.rag_advisor import RagAdvisorService

    return RagAdvisorService()
