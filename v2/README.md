# Vocal delivery experiments · v2

Start with the benchmark you want to understand. Each file in `benchmarks/` defines its examples, exact task text, and scoring function. Both models use those definitions. Run the commands from the repository root using the environment for the model or scorer you are running.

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

## Run flipped IFEval on DIFFA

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

## Cohorts and placement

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

DIFFA's answer hook pools the complete answer buffer on each decoder forward. A pair contributes the mean emotion-minus-neutral difference over its matched forwards. The active-block option pools just the current block when fitting and applies the fitted vector to the whole answer buffer. Acoustic and semantic hooks select the corresponding audio positions.

Kimi's answer hook reads the last prediction position on each forward. The fitting direction subtracts two per-response means. The audio hook reads the audio positions during prefill. A head hook operates on one head's input slice to the attention output projection. `--schedule first` and `--schedule every-third` control answer or head intervention timing. A prefill audio intervention uses `--schedule all` and applies once. Choose the group, layer, and head when collecting the direction.

| Output | Contents |
|---|---|
| `plan.json`, `split.json`, `model.json` | Question bank, exact text and SSML, placements, styles, fit/test IDs, model receipt and decoding parameters |
| `audio/`, `classification/<classifier>/` | WAVs with SHA-256 receipts and per-clip classifier output. Options include Emotion2Vec, SenseVoice, and SpeechBrain |
| `natural/answers/` | One resumable result per question, order and delivery |
| `vectors/<emotion>-L<layer>-<group>/` | Fitting settings, per-request paired differences, final `direction.pt` |
| `steered/<intervention>/` | Vector identity and strength, plus held-out neutral generations |
| `scores.jsonl`, `summary.json` inside each result directory | Per-answer checker outputs, instruction totals, and paired changes against unsteered neutral on matching requests |

Use a fresh run directory. Plan and vector checks prevent mixing conditions during resume. Natural generation and vector fitting perform separate passes, so a completed natural evaluation can be scored without storing hidden states. To compare fitted emotion directions in the same run, collect each emotion on the same layer and split, then invoke the benchmark's `geometry --run "$R"` stage. It writes pairwise cosines to `geometry.json`. To transfer a fitted direction, use the target benchmark's `steer` command with the source `--vector` and the target `--transfer-split`. The target runner uses the held-out IDs and checks the model checkpoint before generation. The historical sweep launchers, head-ranking experiments, and publication HTML retain their original entry points.

Run the CPU regression checks in an environment with PyTorch, the experiment's lm-evaluation-harness, NumPy and SciPy.

```bash
python -m unittest discover -s v2/tests
```

## DIFFA flipped answer-budget rerun

Run `.venv-diffa/bin/python -m v2.flipped_budget original start` on original DIFFA for IFEval and PBIF. Run `.venv-diffa/bin/python -m v2.flipped_budget phi start` on Phi for MathIF and IFBench. Replace `start` with `summary` to check progress. Each worker waits for the shared GPU lock, resumes saved answers, and runs the benchmark scorer after generation. Logs and results are under `outputs/v2/diffa-flipped-2048/`. If one benchmark fails, the queue attempts the other and records the error in the log.

The run uses all original question IDs, both PBIF orders, and a 2,048-token answer budget. It imports the five original default-rate WAVs for neutral, angry, sad, happy, and terrified, verifies their SHA-256 hashes, and checks the written prompts against the 1,024-token run plans. Each machine reads the corresponding historical run configs from its own `outputs/`. The original `kimi-pbif-inputs.zip` can supply the same five WAVs if needed.
