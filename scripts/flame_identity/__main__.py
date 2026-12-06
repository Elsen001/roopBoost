"""Allow ``python -m scripts.flame_identity`` to behave like the CLI."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
