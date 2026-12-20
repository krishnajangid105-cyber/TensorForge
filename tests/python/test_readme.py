import contextlib
import io
import re
from pathlib import Path

import pytest

README = (Path(__file__).resolve().parents[2] / "README.md").read_text()
BLOCKS = re.findall(r"```python\n(.*?)```", README, re.S)
EXPECTED_OUTPUT = [
    ["[[2.0, 4.0], [6.0, 8.0]]", "True (2, 2)"],
    ["'fused_matmul': 2", "'reshape': 1", "/ 16 correct"],
]


def test_readme_has_the_expected_python_examples():
    assert len(BLOCKS) == len(EXPECTED_OUTPUT)


@pytest.mark.parametrize("index", range(len(EXPECTED_OUTPUT)))
def test_readme_python_examples_run_and_print_what_they_claim(index):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(BLOCKS[index], f"README python block {index}", "exec"), {})
    for fragment in EXPECTED_OUTPUT[index]:
        assert fragment in out.getvalue(), (fragment, out.getvalue())
