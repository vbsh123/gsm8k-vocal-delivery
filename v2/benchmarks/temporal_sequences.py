"""Written BBH temporal sequences."""
from .written import CHOICE as INSTRUCTION, REVISION, bbh_bank, written, choice_score

BUDGET = 512
TASK = "temporal_sequences"
CHECKSUM = "92a1189faaa84aacc4c405aaa13f13f48c2992eb884772eedb622505252baef5"


def examples(cache):
    return bbh_bank(cache, TASK, CHECKSUM)


def prompts(item):
    return written(item, INSTRUCTION)


def score(cache, bank, rows):
    return choice_score(TASK, cache, bank, rows)


if __name__ == "__main__":
    from ..workflow import main
    main("temporal_sequences")
