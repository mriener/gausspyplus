"""Tests for the configuration file generator and parser (definitions/config_file.py)."""

import configparser

import pytest
from astropy import units as u

from gausspyplus.decomposition.decompose import GaussPyDecompose
from gausspyplus.definitions.config_file import make

DEFAULT_FILENAME = "gausspy+.ini"
HEADER_COMMENT = "# Configuration file for GaussPy+"
SECTION_NAMES = ["training", "preparation", "decomposition", "spatial fitting"]


def _read_config_file(path):
    config = configparser.ConfigParser()
    config.read(path)
    return config


def _write_config_file(path, default_entries="", section_entries=""):
    """Write a minimal configuration file with a DEFAULT and a decomposition section."""
    path.write_text(f"[DEFAULT]\n{default_entries}\n[decomposition]\n{section_entries}\n")


def test_make_writes_essential_keywords_only(tmp_path):
    """The generated file contains one section per pipeline stage plus the DEFAULT
    section, but only the parameters flagged as essential."""
    make(output_directory=tmp_path)

    assert (tmp_path / DEFAULT_FILENAME).exists()
    config = _read_config_file(tmp_path / DEFAULT_FILENAME)
    #  the special DEFAULT section is not listed among the regular sections
    assert config.sections() == SECTION_NAMES
    assert config["DEFAULT"]["snr"] == "3.0"
    #  min_fwhm is an optional parameter and is omitted in the default mode
    assert "min_fwhm" not in (tmp_path / DEFAULT_FILENAME).read_text()


def test_make_all_keywords_includes_optional_keywords(tmp_path):
    """With all_keywords=True the generated file also contains the optional
    parameters, such as min_fwhm."""
    make(all_keywords=True, output_directory=tmp_path)

    config = _read_config_file(tmp_path / DEFAULT_FILENAME)
    assert config["DEFAULT"]["min_fwhm"] == "1.0"


def test_make_omits_descriptions(tmp_path):
    """With description=False the generated file contains no parameter
    descriptions; a custom filename is honored."""
    make(description=False, output_directory=tmp_path, filename="custom.ini")

    text = (tmp_path / "custom.ini").read_text()
    comment_lines = [line for line in text.splitlines() if line.startswith("#")]
    assert comment_lines == [HEADER_COMMENT]


def test_make_defaults_to_working_directory(tmp_path, monkeypatch):
    """Without an output directory the file is written to the working directory."""
    monkeypatch.chdir(tmp_path)

    make()

    assert (tmp_path / DEFAULT_FILENAME).exists()


def test_make_describes_parameters(tmp_path):
    """With description=True each parameter is preceded by its description."""
    make(output_directory=tmp_path)

    text = (tmp_path / DEFAULT_FILENAME).read_text()
    assert "# Required minimum signal-to-noise ratio for data peak." in text


def test_generated_config_file_round_trip(tmp_path):
    """A stage constructed from a generated full configuration file carries the
    dataclass defaults: the generator and the parser agree on every value format."""
    make(all_keywords=True, output_directory=tmp_path)

    stage = GaussPyDecompose(config_file=tmp_path / DEFAULT_FILENAME)

    #  float from the DEFAULT section (read through the requested section)
    assert stage.snr == 3.0
    #  bool from the decomposition section
    assert stage.save_initial_guesses is False
    #  parameters without a default are written as None and parse back to None
    assert stage.alpha1 is None
    #  vel_unit is the one parameter that cannot round-trip through
    #  ast.literal_eval and is converted to an astropy unit instead
    assert stage.vel_unit == u.km / u.s


def test_vel_unit_parsed_as_astropy_unit(tmp_path):
    """The vel_unit parameter is parsed as an astropy unit, not a string."""
    config_file = tmp_path / "config.ini"
    _write_config_file(config_file, default_entries="vel_unit = u.km / u.s")

    stage = GaussPyDecompose(config_file=config_file)

    assert stage.vel_unit == u.km / u.s


def test_unparseable_parameter_raises_parse_error(tmp_path):
    """A parameter value that is not a valid literal and not a unit raises an
    error naming the offending parameter."""
    config_file = tmp_path / "config.ini"
    _write_config_file(config_file, default_entries="snr = u.km / u.s")

    with pytest.raises(Exception, match="Could not parse parameter snr"):
        GaussPyDecompose(config_file=config_file)


@pytest.mark.xfail(
    reason="a syntactically invalid parameter value makes ast.literal_eval raise "
    "SyntaxError, which the parser does not catch, so the intended error message "
    "naming the parameter is never shown",
    strict=True,
)
def test_invalid_syntax_value_raises_parse_error(tmp_path):
    """A parameter value with invalid syntax raises the parse error naming the
    offending parameter."""
    config_file = tmp_path / "config.ini"
    _write_config_file(config_file, default_entries="snr = [1,2")

    with pytest.raises(Exception, match="Could not parse parameter snr"):
        GaussPyDecompose(config_file=config_file)
