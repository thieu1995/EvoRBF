"""Run every shipped example on local scikit-learn datasets."""

from pathlib import Path
import runpy

import pytest


EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").rglob("exam_*.py"))


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda path: path.stem)
def test_example(script, capsys):
    runpy.run_path(str(script), run_name="__main__")
    output = capsys.readouterr().out
    assert "Test " in output
    assert "nan" not in output.lower()
