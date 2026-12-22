"""Numbers for the manuscript as LaTeX macros (reports/papers/README.md, "Numbers in the text").

The text writes ``\\aucNbackTwoBZeroBBaseline{}`` instead of a typed number; the pipeline
writes the macro's value to numbers.tex. Rules, from the papers kit:

- names are letters only (a LaTeX rule): no digits, underscores or hyphens
- whole numbers are integers and get a thousands separator (1,234)
- every other number is formatted by the caller, as a string: floats are refused, because
  the number of decimal places is a decision for the paper
- values may carry LaTeX, e.g. "$p < .001$"
"""

from collections.abc import Iterable
from numbers import Integral
from pathlib import Path
import re

_NAME = re.compile(r"^[A-Za-z]+$")
_DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()


def macro_name(*parts) -> str:
    """A letters-only camelCase name from arbitrary parts.

    Digits become words and anything else that isn't a letter separates words:
    macro_name("auc", "nback", "2b-0b", "Year 2") == "aucNbackTwoBZeroBYearTwo".
    The first part keeps its case (a lowercase prefix such as "auc" or "n").
    """
    words = []
    for i, part in enumerate(parts):
        text = re.sub(r"\d", lambda m: " " + _DIGITS[int(m.group())] + " ", str(part))
        tokens = [t for t in re.split(r"[^A-Za-z]+", text) if t]
        if i == 0 and tokens:
            words.append(tokens[0] + "".join(t[:1].upper() + t[1:] for t in tokens[1:]))
        else:
            words.extend(t[:1].upper() + t[1:] for t in tokens)
    name = "".join(words)
    if not _NAME.match(name):
        raise ValueError(f"cannot make a macro name from {parts!r}")
    return name


def format_value(value) -> str:
    """Integers get thousands separators; strings pass through; anything else is refused."""
    if isinstance(value, bool):
        raise TypeError("booleans are not numbers for the text; pass a string")
    if isinstance(value, Integral):
        return f"{int(value):,}"
    if isinstance(value, str):
        return value
    raise TypeError(
        f"{value!r} ({type(value).__name__}): format non-integer numbers yourself, "
        'e.g. f"{x:.2f}"'
    )


def latex_macros(
    values: dict, descriptions: dict | None = None, header: Iterable[str] = ()
) -> str:
    """The text of a numbers.tex file: one \\newcommand per value, with optional comments."""
    descriptions = descriptions or {}
    lines = [f"% {h}" for h in header]
    for name, value in values.items():
        if not _NAME.match(name):
            raise ValueError(f"macro name {name!r} must contain letters only")
        if name in descriptions:
            lines.append(f"% {descriptions[name]}")
        lines.append(f"\\newcommand{{\\{name}}}{{{format_value(value)}}}")
    return "\n".join(lines) + "\n"


def write_latex_macros(values: dict, path, descriptions: dict | None = None, header=()) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(latex_macros(values, descriptions, header))
    return path


class Macros:
    """An ordered set of macros with descriptions; refuses a name used twice."""

    def __init__(self):
        self.values: dict[str, str | int] = {}
        self.descriptions: dict[str, str] = {}

    def add(self, parts, value, description: str) -> str:
        name = macro_name(*parts)
        if name in self.values:
            raise ValueError(f"macro \\{name} defined twice (from {parts!r})")
        format_value(value)  # fail here, at the source, rather than on writing
        self.values[name] = value
        self.descriptions[name] = f"\\{name}: {description}"
        return name

    def write(self, path, header=()) -> Path:
        return write_latex_macros(self.values, path, self.descriptions, header)
