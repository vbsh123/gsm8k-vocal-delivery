# DIFFA flipped answer-budget rerun

Run `.venv-diffa/bin/python -m run_queues.flipped_budget original start` on original DIFFA for IFEval and PBIF. Run `.venv-diffa/bin/python -m run_queues.flipped_budget phi start` on Phi for MathIF and IFBench. Replace `start` with `summary` to check progress. Each worker waits for the shared GPU lock, resumes saved answers, and runs the benchmark scorer after generation. Logs and results are under `outputs/v2/diffa-flipped-2048/`. If one benchmark fails, the queue attempts the other and records the error in the log.

The run uses all original question IDs, both PBIF orders, and a 2,048-token answer budget. It imports the five original default-rate WAVs for neutral, angry, sad, happy, and terrified, verifies their SHA-256 hashes, and checks the written prompts against the 1,024-token run plans. Each machine reads the corresponding historical run configs from its own `outputs/`. The original `kimi-pbif-inputs.zip` can supply the same five WAVs if needed.

## Original DIFFA flipped 1k strength and transfer queue

On original DIFFA run `.venv-diffa/bin/python diffa_flipped_1k_queue.py start`. The same command resumes an interrupted queue. Use `summary` for saved answer counts and scored comparisons. The log is `outputs/v2/diffa-flipped-1024-followup/run.log`.

The runner uses the original L31 full-answer-buffer fit, five default-rate Jenny carriers, and each target's held-out 1k cohort. The four stages are within-task integer strengths (−2, −1, +2), within-task fractional strengths (+0.5, −0.5, +1.5, −1.5), cross-task +1 on neutral inputs, and within-task +1 on each of the three other emotional styles. PBIF keeps both instruction orders. All changes use the unsteered score for the same question, order and input style.

The reference under `data/diffa-flipped-1k` contains held-out natural scores, split IDs and source file hashes. The small vector bundle holds the four original PBIF fits and the angry MathIF and IFBench fits. Other fits are loaded from matching original artifacts when available or recovered using the 1k collection split. Existing matching answers are imported from the historical MathIF/PBIF transfer launchers and compatible v2 runs. New answers are saved after each generation.

The launcher verifies the inputs before interrupting the 2k active-block ×2 worker. It holds the priority lock through all four stages. If a stage fails, running `start` again continues from saved work. After successful scoring, it starts the resumable 2k worker.
