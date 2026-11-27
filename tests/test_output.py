"""Tests for the user-facing output helpers (utils/output.py)."""

from gausspyplus.utils.output import format_warning, make_pretty_header


def test_make_pretty_header():
    """The header is framed by lines of equals signs matching its length."""
    assert make_pretty_header("title") == "\n=====\ntitle\n====="


def test_format_warning_writes_to_stderr(capsys):
    """The custom warning formatter (installed as warnings.showwarning) writes
    the warning category and message to stderr. It is called directly here
    because the test runner replaces the warning hook during test runs."""
    format_warning("message", UserWarning, "file.py", 1)

    #  the category and message are preceded by a highlighted WARNING label
    #  (ANSI color codes separate the label from the rest of the line)
    captured = capsys.readouterr().err
    assert "WARNING:" in captured
    assert "UserWarning: message" in captured
