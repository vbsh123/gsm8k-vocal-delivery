# Vocal delivery experiments · v2

Start with the benchmark you want to understand. Each file in `benchmarks/` defines its examples, exact task text, and scoring function. Model support depends on the protocol. Run the commands from the repository root using the environment for the model or scorer you are running.

## Reproducing the paper

Use `collect --method divergence --group answer` for the paper. The default `--method mean` preserves older experiments that pool over decoding steps. The two methods save separate vectors. Run from the repository root, with the model and scoring environments used by the original scripts.

| Module under `v2.benchmarks` | Fit / held out | Task and scoring |
|---|---:|---|
| `ifeval` | 270 / 271 written, 254 / 254 spoken | Matched reporting on 508 delivery and 254 steering prompts. Strict and loose prompt and pooled instruction accuracy |
| `mathif` | 210 / 210 | Hard adherence, soft adherence and answer accuracy |
| `pbif` | 99 / 99 | Seven constraints per request in each of two orders |
| `gsm8k_full` | 659 / 660 | EleutherAI GSM8K strict-match and flexible-extract |
| `bbh_multistep` | 125 / 125 | Multistep Arithmetic Two with the same GSM8K filters for the requested `####` format |
| `math500` | 250 / 250 | Full response scored by EleutherAI `minerva_math500` using `math_verify` |
| `tracking_shuffled_objects_three_objects` | 125 / 125 | Tracking 3, lm-evaluation-harness BBH strict and flexible extraction |
| `temporal_sequences` | 125 / 125 | Temporal Sequences, lm-evaluation-harness BBH strict and flexible extraction |

Use written DIFFA-2 (`--placement flipped`, layer 31) and spoken Kimi-Audio (`--placement spoken`, layer 22) for the instruction-following comparison. Use written DIFFA-2 for the reasoning tables. The budgets are 1,024 tokens for instruction following and 512 for reasoning. The `happy` label selects Azure Jenny's `cheerful` style.

- **IFEval.** Keep the full written fitting split. Use plain `split` for Kimi's final 254-prompt refit. The historical `split --sweep` (also called `--paper` in older commands) reserves 64 prompts and fits on 190. The layer sweep also used the evaluation prompts for layer selection. Report results with `score --matched`, which selects IDs from `configs/ifeval-spoken508-split.json` and writes separate `matched/` directories. Every instruction counts once. The exact paired test swaps all instructions in a prompt together.
- **Reasoning.** Add `--full-delivery` to the `prepare` command in a fresh run to generate and grade natural delivery on all questions. The default generates natural responses on the test half only. Both settings fit and steer on disjoint halves. Use `score` for reasoning.
- **MATH-500.** Use a separate scoring environment with `python -m pip install -r v2/requirements-math500.txt`. The prompt requests `####`. The scorer receives the original reference solution and the entire generated response, including any text after that marker. The legacy `diffa_math500_grade.py` is excluded from this path.
- **Receipts.** Final scoring requires the complete set of planned answers, their WAVs and their receipts. New steering answers also record the digest of `intervention.json`. Older unbound steering answers cannot resume in this runner. Keep their original run directories intact and use the archived analysis below. Use `python -m v2.natural_summary RUN TOTAL` for partial natural results.

### Fit and apply the directions

Set the manifest path to the original Azure recordings. Use a separate run directory per model and benchmark. For a new synthesis, omit `--manifest` and configure the Azure credentials described below.

```bash
R=outputs/v2/paper/ifeval
MANIFEST=/path/to/original/plan.jsonl
python -m v2.benchmarks.ifeval prepare --run "$R" --model diffa --placement flipped --styles neutral angry sad happy terrified
python -m v2.benchmarks.ifeval split --run "$R"
python -m v2.benchmarks.ifeval audio --run "$R" --manifest "$MANIFEST"
python -m v2.benchmarks.ifeval generate --run "$R"
for emotion in angry happy sad terrified; do
    python -m v2.benchmarks.ifeval collect --run "$R" --split "$R/split.json" --method divergence --group answer --emotion "$emotion" --layer 31
    python -m v2.benchmarks.ifeval steer --run "$R" --vector "$R/vectors/${emotion}-L31-answer-divergence/direction.pt" --strength 1
done
python -m v2.benchmarks.ifeval score --run "$R" --matched
```

In `divergence.py`, DIFFA compares eligible token proposals at the same answer offsets, replaying neutral commits while predictions agree. At the first disagreement, it averages the emotional minus neutral state differences over the positions that disagree. Kimi compares sampled tokens including EOS and replays the shared prefix to capture the state predicting the first differing token. Fitting skips pairs without a disagreement. For PBIF, DIFFA averages divergent orders within each request and Kimi counts each divergent order separately. The per-request files under `vectors/*/pairs` retain the divergence events. Steering uses all decoding steps by default.

### Compositions and transfer

The following commands use the fitted IFEval vectors. Each intervention has a separate output folder. The first two apply 0.5 Angry + 0.5 Happy and −Angry + Happy to neutral audio. The third applies the Angry direction to Happy audio. Scoring includes paired changes against unsteered neutral audio and, for emotional recordings, against the matching unsteered recording when available.

```bash
A="$R/vectors/angry-L31-answer-divergence/direction.pt"
H="$R/vectors/happy-L31-answer-divergence/direction.pt"
python -m v2.benchmarks.ifeval steer --run "$R" --vector "$A" --strength 0.5 --second-vector "$H" --second-strength 0.5
python -m v2.benchmarks.ifeval steer --run "$R" --vector "$A" --strength -1 --second-vector "$H" --second-strength 1
python -m v2.benchmarks.ifeval steer --run "$R" --vector "$A" --audio-style happy
python -m v2.benchmarks.ifeval score --run "$R" --matched
```

For transfer, prepare, split, import audio and generate the natural baseline on the target as above. Use the source vector and the target split. The runner records excluded normalized question matches between the source fit and target test sets in `intervention.json`.

```bash
TARGET=outputs/v2/paper/gsm8k_full
python -m v2.benchmarks.gsm8k_full steer --run "$TARGET" --vector "$A" --transfer-split "$TARGET/split.json"
python -m v2.benchmarks.gsm8k_full score --run "$TARGET"
```

### Replay archived results

For the draft at Overleaf revision `39baada`, use the per-question decision maps from the December audit. These input files and the WAVs are separate from the repository. Set `DATA` to the directory containing the three exports. Use a new output directory.

```bash
python -m v2.paper_results "$DATA/audit-06bde1c/results" "$DATA/results-check-20261229" "$DATA/delivery-full-20261230" ./paper-check
```

The first directory supplies `ifeval-scores.json` and the original reasoning decisions. The second supplies the remaining steering conditions in `*-fresh.json`. The third supplies full delivery in `*-scores.json`. Each file maps a condition to question IDs and then to checker decisions. The script verifies the held-out neutral responses' scores against the full cohort and writes `paired.csv` and `strict-corrections.csv`. Kimi steering uses its own neutral replay. IFEval plots and comparisons should use the matched results. The older `v2.paper_corrections` command reads partial host archives and uses held-out reasoning controls.

To reproduce the instruction-following transfer means from the archived paper export, use `python -m v2.transfer_means /path/to/paper-answers-transfer-....zip`. The two target benchmarks have equal weight. The exact two-sided paired sign-flip test keeps the two PBIF orders together for each request. The reported p-values are unadjusted.

## Reading order

| Question | File | Start with |
|---|---|---|
| Which questions, prompts, and checkers enter my benchmark? | `benchmarks/ifeval.py`, `ifbench.py`, `pbif.py`, `mathif.py`, `gsm8k.py`, `multiarith.py`, `svamp.py`, `bbh.py` | `examples`, `prompts`, `score` in the chosen file |
| What exactly goes into speech and text for each example? | `examples.py` | `prepare`, then the resulting `plan.json` |
| What does Azure receive, and which recording did we use? | `azure.py`, `recordings.py` | `azure_ssml`, `audio` |
| How is the audio classified? | `classify.py` | `classify_file`, `load_predictor` |
| Where do we generate, collect emotion-minus-neutral vectors, and steer held-out prompts? | `experiment.py` | `generate`, `collect` |
| Where does DIFFA load weights, handle 30-second chunks, and attach hooks? | `diffa.py` | `Diffa.generate`, `gen_chunked`, `Diffa.capture`, `Diffa.steer` |
| Which Kimi positions do the hooks observe or edit? | `kimi.py` | `Kimi.generate`, `Kimi.capture`, `Kimi.steer` |
| How do saved answers become metrics and paired comparisons? | The benchmark file, then `scoring.py` and `evaluation.py` | `score`, then `evaluate` |
| How similar are the fitted emotion directions at each layer? | `geometry.py` | `compare_directions` |
| Where are CLI arguments, file receipts, RNG seeding, and GPU locking? | `workflow.py`, `utils.py` | `main`, `freeze`, `seed`, `gpu` |

## Legacy mean fitting on written IFEval

This example uses the default-rate carrier “Complete the task provided in the text.” The benchmark task is written. The example fits the angry-minus-neutral direction at layer 31, then applies it at strength 1 to neutral audio on held-out questions.

```bash
R=outputs/unified/ifeval-diffa-flipped
ifeval() { python -m v2.benchmarks.ifeval "$@"; }

ifeval prepare --run "$R" --model diffa --placement flipped --styles neutral angry
ifeval split --run "$R"
ifeval audio --run "$R" --manifest /path/to/original/plan.jsonl
ifeval classify --run "$R"
ifeval generate --run "$R"
ifeval collect --run "$R" --split "$R/split.json" --emotion angry --layer 31 --group answer
ifeval steer --run "$R" --vector "$R/vectors/angry-L31-answer/direction.pt" --strength 1
ifeval score --run "$R"
```

Replace the manifest path with the one alongside your Azure recordings. Import checks the exact SSML and copies the WAV bytes. To synthesize new audio, use `ifeval audio --run "$R"` with `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION` configured. New synthesis can produce different bytes. The default voice is Jenny with style degree 1.5 for expressive clips and the native speaking rate for every clip. Neutral uses the plain voice. Classification is optional. Its prediction is saved separately and every requested style stays in the evaluation.

For spoken Kimi PBIF, use `python -m v2.benchmarks.pbif` with a separate run directory and `prepare --model kimi --placement spoken`. Both PBIF orders are included. DIFFA uses the existing DIFFA environment and Kimi uses the existing Kimi-Audio environment. Scoring requires the same benchmark-specific dependencies as the original runs. The first preparation or scoring of a released dataset may download its pinned files. You can transfer a prepared run directory, including its audio files and receipts, between machines.

## Legacy cohorts and placement

| Benchmark | Default examples | Split for vector fitting |
|---|---|---|
| IFEval | 541 flipped or 508 spoken | 270/271 flipped or the saved 254/254 spoken split |
| IFBench | 300 released prompts | 150/150 |
| PBIF | One seven-constraint assignment per base request, 198 requests, each in both orders | 99/99 base requests |
| MathIF | 420 released prompts | 210/210, grouping repeated math questions |
| GSM8K and MultiArith | 50 questions each from the saved placement study | Supply the split JSON |
| SVAMP | 500 questions from the seeded selection | Supply the split JSON |
| BBH | Logical deduction, three objects (200) or five/seven objects (250 each) | Supply the split JSON |

For another historical run, use `prepare --bank PATH --ids PATH` with its saved bank and optional JSON list of question IDs. The bank must include the fields read by that benchmark's `prompts` and `score` functions. For custom cohorts, pass the original JSON with `collection_ids` and `test_ids` directly to `collect --split`. A smoke-test `--limit` selects the first N records in the bank. Specify each historical prompt explicitly when replaying the bare, reasoning, or Ready studies. Use `--instruction` for the written instruction in spoken placement and `--carrier` for the spoken instruction in flipped placement.

## Replaying older experiments

The four instruction-following benchmarks have v2 generation and scoring entry points for DIFFA and Kimi. To reproduce a particular result, match its question IDs, written prompt, carrier text, original WAVs, scoring protocol, and fit/test assignment. The defaults in the table above describe one protocol per benchmark. The original scripts also ran other protocols.

| Historical result | What to use |
|---|---|
| Full GSM8K and MultiArith cohorts, vanilla vs. supply-reasoning prompts, and prompt-order comparisons | Use the saved cohort and exact prompts for v2 generation. The default GSM8K and MultiArith banks each contain 50 questions. For Ready scoring, run `python -m v2.benchmarks.multiarith score --run "$R" --ready-checks`. It reports the opening word, written operation, exact final line, their conjunction, and numeric accuracy. For the paired comparisons between prompt variants, see `run_gsm_supply_reasoning.py` and `run_multiarith_reasoning_ablation.py`. |
| BBH arithmetic, object counting, Web of Lies, tracking shuffled objects, and navigation | The built-in BBH example builder selects logical deduction. The original builders and scorers are in `run_arithmetic_audio_pilot.py`, `run_object_counting_prompts.py`, `run_bbh_reasoning200.py`, `run_bbh_tracking250.py`, and `run_bbh_supply_pilot.py`. |
| CommonsenseQA, ARC-Challenge, and AQuA-RAT | Use `evaluate_commonsense_audio.py`, `evaluate_arc_audio.py`, and `run_aqua_audio_pilot.py` respectively. Each uses a task-specific generated-answer scorer. |
| Legacy carrier-rate assignments, PBIF order and spoken/flipped interactions, and tests across emotions | Use the corresponding original report, including `ifeval_carrier.py` and `pbif_emotions.py`. V2 uses the default speaking rate and reports paired differences against neutral. |
| Kimi head selection, exhaustive head sweeps, and token-divergence experiments | Use `kimi_pbif_heads.py`, `kimi_pbif_all_heads.py`, and `kimi_ifeval_divergence.py`. V2 can fit and apply a chosen head. |
| Other model backends, historical vectors, and publication tables | V2 implements DIFFA and Kimi and reads its own run and vector formats. Use the original experiment scripts for other backends, archived formats, and report builds. |

For the original per-experiment script inventory, see `IF_CODE_READING_LIST.md` in the repository root. The versioned package reads repository data and configs and uses the existing model environments. Keep it inside this checkout.

## Captures and outputs

With the legacy mean method, DIFFA's answer hook pools the complete answer buffer on each decoder forward. A pair contributes the mean emotion-minus-neutral difference over its matched forwards. The active-block option pools just the current block when fitting and applies the fitted vector to the whole answer buffer. Acoustic and semantic hooks select the corresponding audio positions.

With the legacy mean method, Kimi's answer hook reads the last prediction position on each forward. The fitting direction subtracts two per-response means. The audio hook reads the audio positions during prefill. A head hook operates on one head's input slice to the attention output projection. `--schedule first` and `--schedule every-third` control answer or head intervention timing. A prefill audio intervention uses `--schedule all` and applies once. Choose the group, layer, and head when collecting the direction.

| Output | Contents |
|---|---|
| `plan.json`, `split.json`, `model.json` | Question bank, exact text and SSML, placements, styles, fit/test IDs, model receipt and decoding parameters |
| `audio/`, `classification/<classifier>/` | WAVs with SHA-256 receipts and per-clip classifier output. Options include Emotion2Vec, SenseVoice, and SpeechBrain |
| `natural/answers/` | One resumable result per question, order and delivery |
| `vectors/<emotion>-L<layer>-<group>[-divergence]/` | Fitting settings, per-request paired differences, final `direction.pt` |
| `steered/<intervention>/` | Vector identity and strength, plus held-out generations for the selected audio style |
| `scores.jsonl`, `summary.json` inside each result directory | Per-answer checker outputs, instruction totals, and paired changes against unsteered neutral on matching requests |

Use a fresh run directory. Plan and vector checks prevent mixing conditions during resume. Natural generation and vector fitting perform separate passes, so a completed natural evaluation can be scored without storing hidden states. To compare fitted emotion directions in the same run, collect each emotion on the same layer and split, then invoke the benchmark's `geometry --run "$R"` stage. It writes pairwise cosines to `geometry.json`. To transfer a fitted direction, use the target benchmark's `steer` command with the source `--vector` and the target `--transfer-split`. The target runner uses the held-out IDs and checks the model checkpoint before generation. The historical sweep launchers, head-ranking experiments, and publication HTML retain their original entry points.

Run the CPU regression checks in an environment with PyTorch, the experiment's lm-evaluation-harness, NumPy and SciPy.

```bash
python -m unittest discover -s v2/tests
```

Machine-specific evaluation launchers are documented in [run_queues](../run_queues/README.md).

### Paired L18 and L31 transfer check

On the Kimi host with the completed DIFFA mix setup, run from the repository root.

~~~bash
bash setup_diffa_l18.sh check
bash setup_diffa_l18.sh
bash setup_diffa_l18.sh summary
~~~

The optional check verifies the local mix files and downloads missing pinned benchmark releases. No separate input bundle is required. The launcher fits Angry directions at both layers on the same first-divergence events, then runs each intervention separately at +1. MATH-500 transfers to 25 held-out IFEval prompts. MathIF, Temporal Sequences and GSM8K transfer to the same 25 held-out Tracking 3 examples. The seed is 42. The run reuses neutral IFEval scores and generates one shared set of Tracking 3 controls. The portable Tracking 3 filters reproduce the BBH strict and flexible checks without installing the harness on the mix host.

Rerun the launcher to resume. Per-source reports in outputs/diffa-l18-pilot/ include answers and unadjusted paired exact McNemar tests. The cosines.json file compares source directions within each layer. These small comparisons are exploratory.
