# Instruction following at 2,048 tokens

Research checkpoint, 6 December 2026. The paper’s immediate questions are whether emotional delivery changes instruction following across DIFFA and Kimi, how much of the effect per-task steering can recover, and how far those interventions transfer. Give those experiments GPU priority. Revisit timing and global steering after the work below.

## Run order

| Stage | Experiment | Comparison to keep |
|---|---|---|
| 1 | Finish natural 2,048-token evaluation on IFEval, IFBench, MathIF and PBIF for both models. Include neutral, angry, happy, sad and terrified. | Pair each style with neutral on the same items. Record model, spoken/flipped placement, input order and budget in each table. Preserve both PBIF orders and the official benchmark metrics. |
| 2 | Fit an emotion-minus-neutral direction within each benchmark. Apply each of the four directions at ×1 to held-out neutral recordings. | Compare against unsteered neutral and natural target emotion on the same items. DIFFA has an existing L31 answer-position run. Kimi’s intervention site and method remain open. |
| 3 | Sweep steering strength from −2 through +2 for each emotion direction and benchmark. | Keep the vector, evaluation items and starting recordings fixed across strengths. Zero is the unsteered control. The intermediate grid is still open. |
| 4 | Test cross-task transfer at ×1. For each emotion, take the vector fitted on one benchmark and apply it to neutral on each of the other three, within the same model. | Compare with the destination’s unsteered neutral and its own ×1 vector. This gives a source-by-destination matrix for each emotion. |
| 5 | Test cross-emotion transfer at ×1 within each benchmark. Apply each target-emotion vector to recordings of the other starting styles. | For example, apply the terrified vector to sad and score against the very same unsteered sad recordings. Stage 2 supplies the neutral column. Keep target emotion and starting style separate. |
| 6 | Explain the DIFFA/Kimi spoken–flipped difference. This can start as matched natural evaluations become available. | Spoken puts the benchmark task in the audio. Flipped puts the task in the text and a short instruction in the audio. Separately test the order in which the model receives text and audio. For Kimi, compare default order and audio-first with content, placement, items and budget fixed before attributing a difference to order. |

Use the same held-out prompt IDs for paired steering comparisons. Report the paired gain and the number of cases that improve and worsen. For PBIF, distinguish requests from individual constraints. Keep 1,024-token evidence labeled separately. For Kimi, select the intervention on a development split before evaluating the held-out cohort.

## Where to resume

- **DIFFA natural, flipped** is complete across all four benchmarks at 2,048 tokens. MathIF has 420 prompts, IFBench 300, IFEval 541 and PBIF 198 requests in two orders. The 40-question spoken timing pilot used 1,024 tokens and belongs to the separate timing study.
- **Kimi natural** has completed the 1,024-token missing-style run. Verify the 2,048-token spoken and audio-first flipped queues from their own summaries before scheduling more. Their completion has not been confirmed here.
- **DIFFA standard steering** already has a resumable ×1 queue on the original machine. Check it before launching a duplicate. **Kimi steering** is pending method selection. Its earlier PBIF all-head sweep used selected angry-win requests. The best three single heads covered 13/30 target-only constraints in union, while steering all three together recovered 4/30. That result does not establish a held-out 2k method.

On original DIFFA, check the existing steering queue with:

```bash
.venv-diffa/bin/python -m run_queues.if_overnight diffa summary
```

On Phi, check the two Kimi 2k queues with:

```bash
python3 -m run_queues.kimi_spoken_phi summary
python3 -m run_queues.if_overnight kimi summary
```

## Deferred work · timing and global steering

The open goal is to improve instruction following for an unseen recording without its emotion label or a second reading of the same words. The timing experiments used a same-transcript terrified recording to supply phoneme durations. The gap between that reference-assisted experiment and a usable intervention is still open.

**Flipped PBIF.** Twenty requests per starting style shared one fixed spoken phrase. Numbers are percentages of the seven constraints satisfied. “Semantic edit” retimes the source semantic tokens before L0 and shifts their pooled mean to the terrified mean. “Joint edit” additionally retimes the Whisper frames entering the acoustic connector and shifts its output mean.

| Starting style | Native | Phone timing only | Semantic edit | Joint edit | Natural terrified |
|---|---:|---:|---:|---:|---:|
| Neutral | 45.0 | 40.7 | 43.6 | 45.0 | 52.9 |
| Sad | 39.3 | 47.9 | 46.4 | 47.1 | 52.9 |

On these carriers, the semantic edit increased mean cosine at matched phoneme positions from 0.883 to 0.912 for neutral and 0.804 to 0.858 for sad. Whole-clip mean cosine reached 1 by construction. Greater similarity did not consistently predict better instruction following. The joint edit recovered 4/20 terrified-only constraints for neutral and 11/21 for sad.

**Spoken IFEval.** On 40 distinct questions, strict neutral passes were 18 native, 19 with uniform resizing, 20 with phone timing and 19 with natural terrified. Strict sad passes were 19, 20, 24 and 19 respectively. Phone timing rescued seven native sad failures and broke two passes. None of the seven rescues were natural terrified wins. The pooled within-style slope for strict phone-minus-uniform gain was +0.22 pp per percentage point of timing mismatch (95% paired-question bootstrap interval −13.09 to +13.82). These data did not identify a reliable mismatch threshold for deciding when to steer.

**If we return to this work**, use the existing results before generating again. The remaining question is whether target timing or edit strength can be predicted on unseen speech without a terrified reference, while preserving already-correct answers. The existing pilots also include acoustic/semantic replay, paired SVD, DAS and LoReFT. Keep those distinct from the standard per-task steering results.

| Completed diagnostic | Script with summary command | Output directory under outputs/ |
|---|---|---|
| Spoken IFEval timing transfer | `diffa_spoken_timing_transfer.py summary` | `diffa-spoken-ifeval-timing40/` |
| Flipped uniform vs phoneme timing | `diffa_carrier_timing_comparison.py summary` | `diffa-carrier-timing-comparison/` |
| PBIF retiming then semantic mean shift | `diffa_pbif_retimed_centroid.py summary` | `diffa-pbif-retimed-centroid/` |
| PBIF joint acoustic and semantic edit | `diffa_pbif_joint_retiming.py summary` | `diffa-pbif-joint-retiming/` |

Run those scripts with `.venv-diffa/bin/python` in the original DIFFA checkout.
