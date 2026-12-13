"""Bank marketing term-deposit prediction."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bankml")
except PackageNotFoundError:  # source tree without an install
    __version__ = "0.0.0"

__all__ = ["__version__"]
