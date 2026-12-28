"""Compile the link with the read-only subject accessor provided by OpenSSL 4."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


class Certificate(unittest.TestCase):
    def test_read_only_subject(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "subject.hpp"
            header.write_text("""#include <openssl/ssl.h>
#include <openssl/x509.h>
inline const X509_NAME* read_subject(X509* cert) { return X509_get_subject_name(cert); }
#define X509_get_subject_name read_subject
""")
            flags = subprocess.check_output(["pkg-config", "--cflags", "openssl"], text=True)
            subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-fsyntax-only",
                            *shlex.split(flags), "-include", str(header), "-I", str(root / "src"),
                            str(root / "src/link/secure.cpp")], check=True)


if __name__ == "__main__":
    unittest.main()
