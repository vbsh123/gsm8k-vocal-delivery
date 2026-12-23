# DIFFA-2 transfer and composition

Use the written 1,024-token runs on neutral audio. The source machine needs its completed first-divergence fits and scored +1 and −1 runs for angry, happy, sad and terrified. The +2 run can still be active. Starting a worker waits for the GPU. The commands below do not preempt another job.

## Original DIFFA machine

If the new scripts are absent, upload `diffa-tools.zip` to `/workspace` and extract it in the existing checkout.

```bash
cd /workspace/gsm8k-vocal-delivery
python3 -m zipfile -e /workspace/diffa-tools.zip .
bash setup_diffa_mix.sh pack
```

Pack verifies all 12 directions and 24 signed single-vector controls. It saves the matched test rows, neutral and signed scores, frozen model settings, neutral WAV, source files and scorers in `/workspace/diffa-mix.zip`. Keep this archive private. Transfer this single ZIP to `/workspace` on the second machine. If using two fresh machines, transfer the same ZIP to both and run the extraction commands on both.

## Queue on the Voxtral / Ultravox machine

For **transfer only**, use `bash setup_diffa_mix.sh vox-transfer` in the existing checkout and monitor with `bash setup_diffa_mix.sh vox-transfer-summary`. This waits for the same ZIP and GPU, runs all 24 transfer settings (5,432 answers), then exits. On the DIFFA host only run `pack`. The transfer launcher reserves the launch lock before waiting, so a pending `vox` queue will skip its split run. If a DIFFA worker has already acquired the launch lock the command reports that and leaves it running.

For the balanced split, run `bash setup_diffa_mix.sh vox` to queue worker 2 of 2. It can wait in the background before the ZIP arrives. Upload the private `diffa-mix.zip` from the DIFFA host to `/workspace`. The queue waits for the Ultravox launcher to exit, extracts the archive to `/workspace/diffa-mix`, then runs the second half once the GPU is idle. This replaces the manual extraction and start steps for machine 2. Check progress from the checkout with `bash setup_diffa_mix.sh vox-summary`.

## Composition on the Kimi / Qwen2.5 machine

Run `bash setup_diffa_mix.sh kimi-compose` from the existing checkout. This runs DIFFA-2 on this host. Upload the **same** private `diffa-mix.zip` used for Voxtral to `/workspace`. The queue waits for the archive, the Qwen2.5 refit worker and an idle GPU. It reuses the local DIFFA environment when available and downloads missing weights to `/dev/shm` by default. Results persist in `/workspace/diffa-mix/outputs/diffa-mix-1024`.

Check progress with `bash setup_diffa_mix.sh kimi-compose-summary`. Add `--details` for paired comparisons with each signed component. The worker stops after all 54 composition settings (12,222 answers). Use the same launch command to resume. This queue pairs with `vox-transfer`. Running a balanced split as well would duplicate work.

## Second or fresh machine

```bash
cd /workspace
python3 -m zipfile -e diffa-mix.zip diffa-mix
cd /workspace/diffa-mix
```

The launcher installs missing dependencies and fetches the pinned public DIFFA source on a new host. It reuses the original DIFFA environment where installed. On the small Ultravox host it uses the existing Omni CUDA runtime with separate DIFFA packages. For a fresh host use a CUDA machine with Python 3.10–3.12, git, venv and sufficient disk space for the CUDA environment. The weight cache defaults to the original DIFFA cache or to shared memory when over 50 GiB is free there. Override with MIX_HF_HOME if needed. Shared memory is temporary. Answers stay on disk under outputs/diffa-mix-1024.

## Balanced launch

Run from the directory containing the scripts. The optional check installs dependencies and validates the data and scorers without loading weights. The background start command includes those checks and fetches missing model weights on first load.

```bash
# Machine 1
bash setup_diffa_mix.sh start all 1/2
bash setup_diffa_mix.sh summary all 1/2
```

```bash
# Machine 2
bash setup_diffa_mix.sh start all 2/2
bash setup_diffa_mix.sh summary all 2/2
```

Each worker has 12 transfer settings then 27 compositions for 8,827 answers. Use the identical start command to resume. Check the log with `tail -n 20 outputs/diffa-mix-1024/run.log`. Add `--details` to summary for comparisons against the individual directions. Scores appear after each complete setting. Each setting saves the answers, per-prompt scores and paired comparisons including 95% intervals. Tests are unadjusted.

To dedicate separate GPUs to each experiment instead, use `start transfer` on one and `start compose` on the other. Choose one partition scheme for the whole run. Use `plan all 1/2` or `plan all 2/2` to inspect the assigned jobs before starting.

## Design

Each setting uses layer 31 on all answer positions at every decoding step. Transfer applies the source task's raw +1 direction to another task and compares against neutral and the target's own +1 direction. Composition applies the raw sum or signed difference of two within-task vectors in one hook. It compares against neutral and each signed component. For example, sad minus angry is compared against +sad and −angry. The raw sums and differences can have different norms.

- Transfer covers all six ordered pairs of distinct tasks for each emotion, giving 5,432 answers.
- Composition covers six distinct sums and twelve ordered differences per task, giving 12,222 answers.
- Each pass includes 271 IFEval prompts, 210 MathIF prompts and 99 PBIF requests in both orders. PBIF orders are scored separately. IFEval instruction scores average within prompt before averaging across prompts.
