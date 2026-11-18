import pytest


@pytest.mark.slow
def test_slow_marker_is_registered_and_opt_in():
    # Excluded by the default `-m 'not slow'`; runs with `pytest -m slow`.
    assert True
