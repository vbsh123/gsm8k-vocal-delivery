"""Compatibility entry point for the flipped_heldout run queue."""

from run_queues.flipped_heldout import (
    BUDGET_RUNS as BUDGET_RUNS,
    REFERENCE as REFERENCE,
    RUNS as RUNS,
    SIZES as SIZES,
    STYLES as STYLES,
    main as main,
    prepare as prepare,
)

if __name__ == "__main__":
    main()
