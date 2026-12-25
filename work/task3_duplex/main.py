from pathlib import Path

from shredrestore.runner import run

from .solver import solve


if __name__ == "__main__":
    run(Path(__file__), solve)
