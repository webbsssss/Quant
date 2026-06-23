import pytest

# Streamlit's app-testing harness renders the script headlessly so we can
# assert it loads without raising, regardless of whether artifacts exist.
appstest = pytest.importorskip("streamlit.testing.v1")


def test_dashboard_app_renders_without_exception():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("dashboard_app.py", default_timeout=90)
    at.run()
    assert at.exception is None or len(at.exception) == 0
