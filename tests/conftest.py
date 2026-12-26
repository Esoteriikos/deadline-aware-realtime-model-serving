import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("DARS_RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow: set DARS_RUN_SLOW=1 to run model and simulator tests")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
