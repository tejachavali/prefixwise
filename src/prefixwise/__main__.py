from .cli import main

if __name__ == "__main__":  # (not when a worker process imports it: prefixwise.intake_pool)
    raise SystemExit(main())
