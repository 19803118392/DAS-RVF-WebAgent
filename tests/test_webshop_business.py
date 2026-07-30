import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "ragen" / "evaluation" / "webshop_business.py"
SPEC = importlib.util.spec_from_file_location("webshop_business", SCRIPT)
business = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(business)
classify_failure = business.classify_failure


def test_failure_classifier_detects_format_error():
    history = [{"state": "page", "manager_invalid_action": True, "actions": []}]
    assert classify_failure(history, success=False, timeout=False) == "format_error"


def test_failure_classifier_detects_search_loop():
    history = [
        {"actions": ["search[phone]"]},
        {"actions": ["search[phone]"]},
    ]
    assert classify_failure(history, success=False, timeout=True) == "search_loop"


def test_failure_classifier_returns_none_for_success():
    assert classify_failure([], success=True, timeout=False) is None


def test_failure_classifier_detects_missing_attribute_before_purchase():
    history = [
        {"state": "Product page\nSize: small, large", "actions": ["click[item-123]"]},
        {"state": "Product page\nSize: small, large", "actions": ["click[buy now]"]},
    ]
    assert classify_failure(history, success=False, timeout=False) == "attribute_missing"
