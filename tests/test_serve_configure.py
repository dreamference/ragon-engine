#!/usr/bin/env python3
"""Exercise the CUDA build's HTTP dependency checks without compiling the engine."""

from pathlib import Path
import subprocess
import tempfile
import unittest

TESTS = Path(__file__).resolve().parent


class ServeConfigureTest(unittest.TestCase):
    def configure(self, mini_http: bool = False, sodium_present: bool = False):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        package = root / "proxygen"
        package.mkdir()
        (package / "proxygen-config.cmake").write_text(
            "include(CMakeFindDependencyMacro)\n"
            "find_dependency(fizz CONFIG PATHS \"${CMAKE_CURRENT_LIST_DIR}\" NO_DEFAULT_PATH)\n"
            "add_library(proxygen::proxygenhttpserver INTERFACE IMPORTED)\n"
            "add_library(Folly::folly_init_init INTERFACE IMPORTED)\n",
            encoding="utf-8",
        )
        # Two levels, as the installed packages have them: proxygen, then fizz, then Sodium.
        (package / "fizz-config.cmake").write_text(
            "include(CMakeFindDependencyMacro)\n"
            "find_dependency(Sodium CONFIG PATHS \"${CMAKE_CURRENT_LIST_DIR}\" NO_DEFAULT_PATH)\n",
            encoding="utf-8",
        )
        if sodium_present:
            (package / "SodiumConfig.cmake").touch()
        build = root / "build"
        run = subprocess.run(
            ["cmake", "-S", str(TESTS.parent), "-B", str(build), "-G", "Unix Makefiles",
             "-DRAGON_BACKEND=cuda", "-DCMAKE_CUDA_COMPILER=nvcc",
             f"-DCMAKE_PROJECT_ragon_engine_INCLUDE={TESTS / 'ctest_classes_backends.cmake'}",
             f"-DRAGON_PROXYGEN_PREFIX={root}", f"-Dproxygen_DIR={package}",
             f"-DRAGON_SERVE_MINI_HTTP={'ON' if mini_http else 'OFF'}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        return build, run

    def test_incomplete_proxygen_stops_configuration(self):
        _, run = self.configure()
        self.assertNotEqual(run.returncode, 0, run.stdout)
        self.assertIn("ragon-serve", run.stdout)
        self.assertIn("dependency Sodium could not be found", " ".join(run.stdout.split()))

    def test_complete_proxygen_configures_serve(self):
        self.assert_serve_target(*self.configure(sodium_present=True))

    def test_mini_http_configures_serve_without_proxygen(self):
        self.assert_serve_target(*self.configure(mini_http=True))

    def assert_serve_target(self, build, run):
        self.assertEqual(run.returncode, 0, run.stdout)
        targets = subprocess.check_output(
            ["cmake", "--build", str(build), "--target", "help"], text=True, timeout=30,
        )
        self.assertIn("... ragon-serve", targets.splitlines())


if __name__ == "__main__":
    unittest.main(verbosity=2)
