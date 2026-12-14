"""Allow ``python -m plecta``: the same as the ``plecta`` command (``plecta.predict.main``)."""

from plecta.predict import main

if __name__ == "__main__":
    raise SystemExit(main())
