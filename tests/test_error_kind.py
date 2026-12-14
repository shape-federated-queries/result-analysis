from scripts.extract import _error_kind


def test_error_kinds() -> None:
    endpoint_timeout = (
        "Error: Invalid SPARQL endpoint response from http://localhost:9039/sparql (HTTP status 429):\n"
        '{"exception": "Operation timed out. Last operation: Query planning"}'
    )
    errors = {
        "FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory": "out-of-memory",
        endpoint_timeout: "timeout",
        "Error: Invalid SPARQL endpoint response from http://n1:8890/sparql (HTTP status 502)": "testbed",
        "TypeError: fetch failed": "testbed",
        "timeout after 120 s": "timeout",
        "Transform object stack overflowed": "stack-overflow",
        "Error: something else": "other",
    }
    assert {error: _error_kind(error) for error in errors} == errors
