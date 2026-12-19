"""requirements.txt and requirements-test.txt both pin versions; if they ever disagree, CI would test something other than what runs."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_LINE = re.compile(r"^([A-Za-z0-9_.-]+)(\[[^\]]*\])?==([^\s#]+)\s*$")


def pins(name: str) -> dict[str, str]:
    out = {}
    for raw in (ROOT / name).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            raise AssertionError(f"{name}: not an exact pin (name==version): {line!r}")
        out[m.group(1).lower().replace("_", "-")] = m.group(3)
    return out


class RequirementsTests(unittest.TestCase):
    def test_every_line_is_an_exact_pin(self):
        self.assertTrue(pins("requirements.txt"))
        self.assertTrue(pins("requirements-test.txt"))

    def test_the_test_requirements_are_a_subset_with_the_same_versions(self):
        runtime, test = pins("requirements.txt"), pins("requirements-test.txt")
        for name, version in test.items():
            with self.subTest(package=name):
                self.assertIn(name, runtime)
                self.assertEqual(version, runtime[name])


if __name__ == "__main__":
    unittest.main()
