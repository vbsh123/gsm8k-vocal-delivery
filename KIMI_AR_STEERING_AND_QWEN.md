# Kimi steering and the Qwen IFEval replication

## What the natural Kimi results establish

These are paired strict-prompt scores from the complete spoken 2,048-token runs. Each count is a question on which only one of the two deliveries passed. The p-values are two-sided exact McNemar tests, unadjusted for exploration across styles and benchmarks. The intervals for the angry-minus-happy difference resample paired prompts 10,000 times with seed 42.

| Benchmark | Neutral | Angry | Happy | Angry only / happy only | Angry minus happy | 95% CI | p |
|---|---:|---:|---:|---:|---:|---:|---:|
| IFEval, 508 prompts | 26.2% | 35.0% | 29.3% | 58 / 29 | +5.71 pp | [+2.17, +9.25] pp | .00248 |
| IFBench, 300 prompts | 12.3% | 14.0% | 15.7% | 8 / 13 | −1.67 pp | [−4.67, +1.33] pp | .383 |

On IFEval, angry gained 71 strict passes and lost 26 against neutral (+8.86 pp). On IFBench, happy gained 13 and lost 3 against neutral (+3.33 pp). The IFBench head-to-head result leaves the happy-versus-angry ranking uncertain. MathIF also separates outcomes. Sad leads neutral by 3.77 pp on soft instruction adherence and by 0.24 pp on math correctness. Report each benchmark's declared outcome and all deliveries. For a claim that the effect changes by benchmark, test the difference between paired effects directly. Picking a winner on each test set would overestimate what a deployment policy could achieve.

## Where Kimi steering loses the natural benefit

The strongest like-for-like comparison comes from the older spoken IFEval 1,024-token holdout. On the same 254 questions, strict passes were 78 for neutral and 96 for angry. L15 and L27 answer steering at ×1 each gave 77. L6 audio steering gave 80, with 12 rescues and 10 breaks. Its apparent recovery on the 29 angry-win prompts used in layer selection did not extend to the remaining 225 prompts, where it gave 4 rescues and 10 breaks. Those 225 are a complementary, outcome-conditioned slice. Use the complete 254 to describe aggregate behavior. [Answer steering](kimi_ifeval_answer_heldout.py) · [Audio steering and controls](kimi_ifeval_audio_heldout.py)

The answer fit averages prediction states along each recording's independently generated response, then takes the paired angry-minus-neutral difference. After the first differing token, the histories can differ in wording, length and compliance. The resulting vector can encode consequences of a decision that has already happened. By contrast, the archived first-divergence diagnostic compares the two candidate text tokens at the same prefix. In the local snapshot, 98 of 104 saved prompts had competing tokens. Adding the whole-answer L27 vector raised the angry-minus-neutral logit margin on 35, lowered it on 37 and tied on 26 (mean change −0.010 logits). The first-prediction L27 vector raised it on 48, lowered it on 42 and tied on 8 (mean +0.036). These are readouts at one layer and strength on a partial archive. Either token can lead to a valid answer. [Fit](kimi_ifeval_collect.py) · [Paired logit diagnostic](kimi_ifeval_divergence.py)

PBIF gives a second reason to measure regressions. On the selected 20 requests, three heads' individual recoveries covered 13/30 angry-only constraints in union. Simultaneous ×1 editing recovered 4/30. On the wider 198 request/order pairs, the single-head every-prediction experiment rescued 38 constraints and broke 44. Union coverage and joint generation answer different questions. A model's natural audio conditioning is distributed across positions, layers and subsequent cached states. An additive edit to one head or residual stream may reproduce only some downstream decisions. The archives establish the losses; they leave the underlying cause open. [Joint intervention](kimi_pbif_joint_heads.py) · [Window comparison](kimi_pbif_head_window.py)

## What to try on spoken Kimi IFEval

Contrastive Activation Addition fits differences in residual activations at comparable token positions and adds a scaled direction after the prompt. Inference-Time Intervention identifies a small set of informative heads and tunes the size of the edit. Both papers study text autoregressive models. Neither establishes that a prosody direction improves Kimi. Tan and colleagues also find substantial input-to-input variation even within a dataset. [Rimsky et al., ACL 2024](https://aclanthology.org/2024.acl-long.828/) · [Li et al., NeurIPS 2023](https://arxiv.org/abs/2306.03341) · [Tan et al., NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/hash/fb3ad59a84799bfb8d700e56d19c231b-Abstract-Conference.html)

1. Start with spoken angry versus neutral at 2k. On fitting questions, feed both recordings the **same answer prefix** under teacher forcing. Capture paired residual differences at the last position that predicts the next token. Give each question equal weight. Sample the prompt boundary and several early prefix lengths. Include the existing whole-answer vector as a comparator. This extends the earlier L27 first-prediction experiment to aligned later decisions and intermediate layers.
2. On separate development questions, compare a small prespecified set of layers and signed strengths, including zero and a norm-matched random direction. At prefixes where natural runs first disagree, measure whether the edit increases the natural angry token's logit relative to the neutral token. A zero edit should replay the native decoder. Natural angry is a diagnostic reference only. The deployed steering pass receives neutral audio alone.
3. Select the layer and strength by **net strict passes** on development questions, then freeze them and generate complete answers on a disjoint test set. Record strict rescues, breaks, exact paired p, and a prompt-paired confidence interval. Also report natural angry and how many of its unique passes were recovered. A margin shift without a net gain would localize the problem to translating token changes into task success. No reliable margin shift would send us back to vector construction or intervention site. The earlier sweep already used some historical test prompts to choose layers; reserve untouched questions where possible and disclose prior reuse.

The queued Kimi flipped condition places its spoken carrier before the written request. An order effect requires a text-first flipped comparator with identical prompts, WAVs, decode budget and model settings. The legacy 1k carrier wording and rate protocol differ. Comparing those runs directly cannot isolate order.

## Qwen backup

Use the repo's pinned Qwen2.5-Omni-7B as a third-model replication. Keep Kimi in the paper regardless of the Qwen ranking. Draw 200 question IDs with seed 42 from the sorted, archived 508-question spoken IFEval bank before using any outcomes. Use those same IDs in both placements and every style. Each placement has 200 neutral, angry, happy, sad and terrified responses, for 2,000 total. Use 1,024 new tokens, greedy text generation and audio before text in both placements. Spoken uses the archived question WAV and the standard written instruction. Flipped uses the written IFEval prompt and one verified default-rate carrier per style. Scores use the existing official IFEval evaluator. For direct model comparisons, restrict Kimi's 1k scores to these same IDs and match the input protocol. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)

On Phi, the input check defaults to the WAVs in the completed Kimi spoken 2k IFEval directory and the existing flipped carrier caches. An alternate directory of the same hash-named spoken WAVs can be supplied with `--spoken-audio`. Run the CPU input check before installing the Qwen environment or downloading weights. The Qwen job is opt-in.

```bash
python3 qwen_ifeval.py check
bash setup_qwen_omni.sh
conda run --no-capture-output -n qwen-omni python -u qwen_ifeval.py run
.venv-diffa/bin/python qwen_ifeval.py score
.venv-diffa/bin/python qwen_ifeval.py summary
```

Completed answers are saved individually. Repeating the run verifies them and resumes both placements. The scorer uses the same environment as the previous IFEval evaluations. Generated answers and WAVs stay under outputs.
