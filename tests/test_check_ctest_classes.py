"""Check the engine's CTest classification against fixture inventories."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_ctest_classes as checker


class CTestClassesTest(unittest.TestCase):
    def check_inventory(self, listing: str, *registered: str) -> tuple[int, str]:
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as fixture:
            build = Path(fixture)
            classes = build / "ctest_classes.txt"
            classes.write_text(listing, encoding="utf-8")
            inventory = json.dumps({"tests": [{"name": name} for name in registered]})
            with (
                patch.object(checker, "CLASSES", classes),
                patch.object(checker.sys, "argv", [str(checker.__file__), fixture, "cuda"]),
                patch.object(checker.subprocess, "check_output", return_value=inventory),
                contextlib.redirect_stdout(output),
            ):
                return checker.main(), output.getvalue()

    def test_registered_proxygen_test_is_classified(self) -> None:
        status, output = self.check_inventory("host api\nhost serve_held proxygen\n", "api", "serve_held")
        self.assertEqual(status, 0, output)

    def test_absent_proxygen_test_is_allowed(self) -> None:
        status, output = self.check_inventory("host api\nhost serve_held proxygen\n", "api")
        self.assertEqual(status, 0, output)

    def test_registered_test_without_a_class_is_refused(self) -> None:
        status, output = self.check_inventory("host api\n", "api", "serve_held")
        self.assertEqual(status, 1, output)
        self.assertIn("Unclassified CTests", output)
        self.assertIn("serve_held", output)

    def test_too_many_fields_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.check_inventory("host api\nhost serve_held hip extra\n", "api")

    def test_unknown_marker_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.check_inventory("host api\nhost serve_held unknown\n", "api")


if __name__ == "__main__":
    unittest.main()
