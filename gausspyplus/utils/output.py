import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

# ANSI terminal colors used by the diagnostic output
_ANSI_COLORS: dict[str, str] = {
    "green": "\033[92m",
    "yellow": "\033[93m",
}
_ANSI_RESET = "\033[0m"


def colored(text: str, color: Literal["green", "yellow"]) -> str:
    """Wrap text in an ANSI terminal color."""
    return f"{_ANSI_COLORS[color]}{text}{_ANSI_RESET}"


def set_up_logger(parent_dirname: str | Path, filename: str, method: str = "g+_decomposition") -> logging.Logger:
    # setting up logger
    now = datetime.now()
    date_string = f"{now.year}{str(now.month).zfill(2)}{str(now.day).zfill(2)}-{str(now.hour).zfill(2)}{str(now.minute).zfill(2)}{str(now.second).zfill(2)}"

    dirname = Path(parent_dirname) / "gpy_log"
    dirname.mkdir(parents=True, exist_ok=True)
    filename = Path(filename).stem

    logname = dirname / f"{date_string}_{method}_{filename}.log"
    logging.basicConfig(
        filename=logname,
        filemode="a",
        format="%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        level=logging.DEBUG,
    )

    return logging.getLogger(__name__)


def make_pretty_header(string: str) -> str:
    """Return a nicely formatted heading."""
    line = "=" * len(string)
    return f"\n{line}\n{string}\n{line}"


def report(
    message: str,
    task: Literal["save"] | None = None,
    verbose: bool = True,
    logger: logging.Logger | None = None,
    end: str | None = None,
    color: Literal["green", "yellow"] | None = None,
) -> None:
    """Diagnostic messages.

    The message is printed to the terminal, optionally prefixed and colored
    according to the task and color arguments; if a logger is given, the
    plain message is also written to the log file.
    """
    note_prefix = {"save": "SAVED FILE: ", None: ""}
    stdout_format = {
        "save": lambda msg: f"{colored(note_prefix['save'], 'green')}{msg}",
        None: lambda msg: msg,
    }

    if logger:
        logger.info(f"{note_prefix[task]} {message}")
    if verbose:
        message = stdout_format[task](message)
        if color is not None:
            message = colored(message, color)
        print(message, end=end)


def format_warning(message, category, filename, lineno, file=None, line=None):
    sys.stderr.write(f"\n{colored('WARNING:', 'yellow')} {category.__name__}: {message}\n")
