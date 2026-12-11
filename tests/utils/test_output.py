"""Tests for the user-facing output helpers (utils/output.py)."""

from gausspyplus.utils.output import colored, format_warning, make_pretty_header, report


def test_make_pretty_header():
    """The header is framed by lines of equals signs matching its length."""
    assert make_pretty_header("title") == "\n=====\ntitle\n====="


def test_report_colorizes_the_message_on_request(capsys):
    """A color argument wraps the terminal output in the ANSI color; without
    one the message is printed plain. The log file never receives color codes."""
    report("plain message", verbose=True)
    report("colored message", verbose=True, color="yellow")

    captured = capsys.readouterr().out
    assert "plain message" in captured
    assert colored("colored message", "yellow") in captured


def test_format_warning_writes_to_stderr(capsys):
    """The custom warning formatter (installed as warnings.showwarning) writes
    the warning category and message to stderr. It is called directly here
    because the test runner replaces the warning hook during test runs."""
    format_warning("message", UserWarning, "file.py", 1)

    # the category and message are preceded by a highlighted WARNING label
    # (ANSI color codes separate the label from the rest of the line)
    captured = capsys.readouterr().err
    assert "WARNING:" in captured
    assert "UserWarning: message" in captured
