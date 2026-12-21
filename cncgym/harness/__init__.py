"""CNC Gym harness: run agents, grade packages, aggregate the board.

Entry point: main(argv) with argv starting at the subcommand (run, grade, board).
"""
__version__ = "0.1.0"


def main(argv=None) -> int:
    from .commands import main as _main
    return _main(argv)
