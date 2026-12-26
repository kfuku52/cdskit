import pytest

from cdskit.cliutil import CdskitArgumentParser


@pytest.fixture
def parser():
    parser = CdskitArgumentParser()
    parser.add_argument("--new", action="append")
    parser.add_deprecated_alias("--old", "--new")
    parser.add_argument("items", nargs="*")
    return parser


def test_end_of_options_keeps_aliases_literal_and_silent(parser, capsys):
    items = ["--old=value", "--old", "other", "--new=a=b", "--", "--old=last"]

    args = parser.parse_args(["--", *items])

    assert args.new is None
    assert args.items == items
    assert capsys.readouterr().err == ""


def test_aliases_before_end_of_options_keep_values_and_warn_once(parser, capsys):
    args = parser.parse_args(
        ["--old", "first", "--new=--", "--old=a=b", "--old=", "--", "--old=last"]
    )

    assert args.new == ["first", "--", "a=b", ""]
    assert args.items == ["--old=last"]
    assert (
        capsys.readouterr().err == "Warning: --old is deprecated; use --new instead.\n"
    )
