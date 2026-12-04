import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import diffa_terrified_pilot as pilot


def test_eval_cohort_is_paired_and_disjoint():
    bank = {f"q{i}": {} for i in range(140)}
    excluded = list(bank)[:120]
    rows = pilot.choose("ifeval", bank, excluded)
    assert len({q for q, _ in rows}) == 20
    assert not set(excluded).intersection(q for q, _ in rows)
    assert rows == pilot.choose("ifeval", dict(reversed(list(bank.items()))), excluded)
    rows = pilot.choose("pbif", bank, [])
    assert len({q for q, _ in rows}) == 20
    assert (
        sum(s == "tau+1" for _, s in rows) == sum(s == "tau-1" for _, s in rows) == 10
    )


def test_saved_control_requires_exact_prompt_carrier_and_model():
    from v2.flipped_budget import WAV_HASHES
    from v2.experiment import row_id

    r = dict(question_id="q", style="sad", order="", prompt="written")
    with TemporaryDirectory() as tmp, patch.object(pilot, "NATURAL", Path(tmp)):
        run = Path(tmp) / "ifeval"
        (run / "natural/answers").mkdir(parents=True)
        path = run / "natural/answers" / (row_id(r) + ".json")
        assert pilot.saved_natural("ifeval", r, {}, "hash") is None
        (run / "model.json").write_text("{}")
        path.write_text(
            json.dumps(
                dict(
                    plan_sha256="hash",
                    record=dict(r, clip="id"),
                    audio_sha256=WAV_HASHES["sad"],
                    response="text",
                    response_tokens=1,
                )
            )
        )
        assert pilot.saved_natural("ifeval", r, {}, "hash")["response"] == "text"
        try:
            pilot.saved_natural("ifeval", dict(r, prompt="different"), {}, "hash")
        except ValueError:
            pass
        else:
            raise AssertionError("Reused a control from a different written prompt")
