import os
import pytest


@pytest.fixture
def api_key():
    """Return API key from env, skip if not set."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        pytest.skip("OPENROUTER_API_KEY not set")
    return key
