from pathlib import Path

from shredrestore.runner import run

from .export import export
from .solver import solve


def main(argv=None):
    run(Path(__file__), solve, argv, export=export)


if __name__ == "__main__":
    main()
