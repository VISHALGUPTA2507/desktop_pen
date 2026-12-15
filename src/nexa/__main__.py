"""CLI entrypoint for launching NEXA via `python -m nexa`."""

from __future__ import annotations

from nexa.app import run_app


def main() -> int:
    """Launch the NEXA desktop application."""
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
