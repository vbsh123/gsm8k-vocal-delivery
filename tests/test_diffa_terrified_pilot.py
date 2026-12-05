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


def test_partial_report_scores_paired_arms_before_target_without_finishing_run():
    from contextlib import redirect_stdout
    from io import StringIO
    from types import SimpleNamespace

    with (
        TemporaryDirectory() as tmp,
        patch.object(pilot, "OUT", Path(tmp) / "pilot"),
        patch.object(pilot, "NATURAL", Path(tmp) / "natural"),
    ):
        out = pilot.OUT / "pbif"
        out.mkdir(parents=True)
        (out / "plan.json").write_text(
            json.dumps({"bank": {"first": {}, "second": {}}})
        )
        for q, arm, response in [
            ("first", "native", "0"),
            ("first", "das", "1"),
            ("first", "loreft", "0"),
            ("second", "native", "1"),
            ("second", "das", "0"),
        ]:
            path = out / "answers" / arm / (q + ".json")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(
                json.dumps(
                    dict(
                        record=dict(question_id=q, order="tau+1", style="neutral"),
                        arm=arm,
                        response=response,
                    )
                )
            )

        def score(cache, bank, rows):
            assert not cache.is_relative_to(out)
            return [
                dict(constraints=int(r["response"]), all_seven=bool(int(r["response"])))
                for r in rows
            ]

        output = StringIO()
        with (
            patch.object(
                pilot, "import_module", return_value=SimpleNamespace(score=score)
            ),
            redirect_stdout(output),
        ):
            pilot.report("pbif")
        text = output.getvalue()
        assert "5/260" in text
        assert "neutral das constraints N=2/20: native 50.0% -> 50.0%" in text
        assert "neutral loreft constraints N=1/20: native 0.0% -> 0.0%" in text
        assert "natural terrified pending" in text
        assert not (out / "scores.json").exists()


def test_balanced_total_uses_equal_task_and_style_weights():
    from contextlib import redirect_stdout
    from io import StringIO

    def item(metric, native, edited):
        scores = {
            (s, arm): {metric: native if arm == "native" else edited}
            for s in pilot.STARTING
            for arm in ("native", "das", "loreft")
        }
        scores[pilot.TARGET, "native"] = {metric: 1}
        return scores

    partial = item("constraints", 0, 0)
    del partial["happy", "das"]
    pbif = pilot.balanced_cells("pbif", [item("constraints", 0.5, 1), partial])
    mathif = pilot.balanced_cells("mathif", [item("correct", 1, 0)] * 2)
    assert len(pbif) == 4 and all(c["n"] == 1 for c in pbif)
    output = StringIO()
    with redirect_stdout(output):
        pilot.aggregate_report(pbif + mathif)
    assert (
        "TOTAL / 2 of 4 benchmarks | 12 style-cases | native 75.0% | terrified 100.0% | das 50.0% (-25.0 / -50.0 pp)"
        in output.getvalue()
    )
    assert "4 ahead / 0 tied / 4 behind" in output.getvalue()


def test_full_loreft_includes_both_orders_but_requires_no_das():
    bank = {"q": {"prompts": {"tau+1": "a", "tau-1": "b"}}}
    assert pilot.full_items("pbif", bank, []) == [("q", "tau+1"), ("q", "tau-1")]
    assert pilot.full_items(
        "ifeval", {"q": {"prompt": "x"}, "held": {"prompt": "y"}}, ["q"]
    ) == [("held", "")]
    item = {
        (s, a): {"constraints": 0.5}
        for s in pilot.STARTING
        for a in ("native", "loreft")
    }
    item[pilot.TARGET, "native"] = {"constraints": 1}
    cells = pilot.balanced_cells("pbif", [item], full=True)
    assert len(cells) == 4 and all(c["n"] == 1 and "das" not in c for c in cells)
    assert pilot.answer_path(
        "pbif", "q", "tau+1", "happy", "loreft", True
    ) != pilot.answer_path("pbif", "q", "tau+1", "happy", "loreft")
