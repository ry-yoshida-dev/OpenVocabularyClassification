import subprocess
import sys

BACKEND_MODULES: tuple[str, ...] = (
    "transformers",
    "image_encoding",
    "open_vocabulary_classification.backends",
)


def test_package_import_loads_no_backend() -> None:
    script: str = (
        "import sys\n"
        + "import open_vocabulary_classification\n"
        + f"print(','.join(name for name in {BACKEND_MODULES!r} if name in sys.modules))\n"
    )
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert completed.stdout.strip() == ""
