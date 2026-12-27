"""Written BBH multistep arithmetic two."""
from .gsm8k import score
from .written import ARITHMETIC as INSTRUCTION, REVISION, bbh_bank, written

BUDGET = 512
TASK = "multistep_arithmetic_two"
CHECKSUM = "c9d5a6433c9b78256422a15c78463949c8bec8d85607aa28b52d7234ad4a8595"


def examples(cache):
    return bbh_bank(cache, TASK, CHECKSUM)


def prompts(item):
    return written(item, INSTRUCTION)


if __name__ == "__main__":
    from ..workflow import main
    main("bbh_multistep")
