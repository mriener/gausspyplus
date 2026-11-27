"""Tests for the BaseChecks mixin (definitions/checks.py)."""

import pytest

from gausspyplus.definitions.checks import BaseChecks
from gausspyplus.definitions.exceptions import AttributeIsNoneException


class _Host(BaseChecks):
    """Minimal settings host exercising the mixin methods."""

    def __init__(self, first=None, second=None):
        self.first = first
        self.second = second


def test_set_attribute_if_none():
    """An unset attribute is set to the given fallback value; an already-set
    attribute is left untouched."""
    host = _Host()
    host.set_attribute_if_none("first", 1.5)
    assert host.first == 1.5
    host.set_attribute_if_none("first", 2.5)
    assert host.first == 1.5


def test_set_attribute_if_none_warns():
    """Setting an unset attribute with show_warning=True emits a warning naming
    the attribute and its fallback value."""
    with pytest.warns(UserWarning, match="No value for 'first' supplied. Setting first=1.5."):
        _Host().set_attribute_if_none("first", 1.5, show_warning=True)


def test_raise_exception_if_attribute_is_none():
    """An unset attribute raises an exception with the standard message; a set
    attribute does not raise."""
    message = "You need to specify the 'first' parameter."
    with pytest.raises(AttributeIsNoneException, match=message):
        _Host().raise_exception_if_attribute_is_none("first")
    _Host(first=1.0).raise_exception_if_attribute_is_none("first")


def test_raise_exception_if_attribute_is_none_custom_message():
    """A custom error message replaces the standard message."""
    with pytest.raises(AttributeIsNoneException, match="custom message"):
        _Host().raise_exception_if_attribute_is_none("first", error_message="custom message")


def test_raise_exception_if_all_attributes_are_none_or_false():
    """The exception is raised when every listed attribute is None or false, and
    names all listed parameters; a single truthy attribute is enough to pass."""
    message = "You need to set at least one of the following parameters: first, second"
    with pytest.raises(AttributeIsNoneException, match=message):
        _Host().raise_exception_if_all_attributes_are_none_or_false(["first", "second"])
    with pytest.raises(AttributeIsNoneException, match=message):
        _Host(first=False, second=False).raise_exception_if_all_attributes_are_none_or_false(["first", "second"])
    _Host(second=1.0).raise_exception_if_all_attributes_are_none_or_false(["first", "second"])
