"""Compatibility entry point for the flipped_budget run queue."""

from run_queues.flipped_budget import (
    BANKS as BANKS,
    CARRIER as CARRIER,
    OUTPUTS as OUTPUTS,
    QUEUES as QUEUES,
    RUNS as RUNS,
    WAV_HASHES as WAV_HASHES,
    carrier as carrier,
    main as main,
    prepare as prepare,
    reuse_scorer_cache as reuse_scorer_cache,
)

if __name__ == "__main__":
    main()
