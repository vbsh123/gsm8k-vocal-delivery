"""Written BBH tracking shuffled objects three objects."""
from .written import CHOICE as INSTRUCTION, REVISION, bbh_bank, written, choice_score

BUDGET = 512
TASK = "tracking_shuffled_objects_three_objects"
CHECKSUM = "546cc7bf10c6a01a6a4c17ae28a4966485f21f29fd5d111f37858ec78e354f6b"


def examples(cache):
    return bbh_bank(cache, TASK, CHECKSUM)


def prompts(item):
    return written(item, INSTRUCTION)


def score(cache, bank, rows):
    return choice_score(TASK, cache, bank, rows)


if __name__ == "__main__":
    from ..workflow import main
    main("tracking_shuffled_objects_three_objects")
