"""Allow running the CLI via ``python -m neuron_id``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
