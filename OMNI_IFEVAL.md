# Omni-Diffusion on IFEval

Use one BF16-capable CUDA GPU, preferably 48 GB, with a recent NVIDIA driver for CUDA 12.8, Python 3 with pip, Bash, flock, and internet access. Run in the cloned repository. Setup downloads the model, SenseVoice frontend assets, NLTK data and the official scorer. No Azure credentials or synthesis needed.

By default, run spoken IFEval with neutral, angry, happy and sad delivery. Place `jenny-six-datasets-audio-20261122T194332Z.zip` in `/workspace`. A restored file or directory named `jenny` or `jenny.zip` works too. Previously verified recordings are reused.

The script imports only matching WAVs by SHA-256. Set `OMNI_ARCHIVES` if the ZIPs are elsewhere. To check all recordings without installing anything, run `bash setup_omni_ifeval.sh stage`.

## First run

```bash
cd /workspace/gsm8k-vocal-delivery
nohup bash setup_omni_ifeval.sh pilot >pilot.log 2>&1 </dev/null &
tail -f pilot.log
```

This runs 16 spoken answers for four questions. Check the previews against each written question, especially for transcription, repeated tokens, empty replies and cutoffs. These four prompts are for debugging. The pilot uses the same decoding settings and files as the full run. Ctrl+C exits tail while the worker continues.

## Expand to all 508 matched prompts

After the pilot ends, run the following. Pilot answers count toward the 2,032 spoken answers.

```bash
cd /workspace/gsm8k-vocal-delivery
nohup bash setup_omni_ifeval.sh run >full.log 2>&1 </dev/null &
tail -f full.log
```

For an intermediate 200-question run, use `run 200`. Repeat the same command to resume from saved answers. With the environment installed, see progress or examples from a second terminal.

```bash
cd /workspace/gsm8k-vocal-delivery
bash setup_omni_ifeval.sh summary
bash setup_omni_ifeval.sh examples 4
```

Responses, token IDs, per-instruction scores and metadata are under outputs/omni-ifeval. The summary uses only questions complete in every requested condition. It reports two-sided exact McNemar tests on prompt success and paired t tests on per-question fractions of satisfied instructions. Tests are unadjusted. The pilot can be summarized with `summary 4`.

## Add written IFEval

Place `kimi-pbif-inputs.zip` or `kimi-diffa-flipped-steering-jobs.tar.gz` in `/workspace` for the four spoken carriers. Run the commands below after the spoken worker finishes. The combined run fills in missing answers only. It covers 4,064 answers across the two placements. Use `OMNI_PLACEMENT=written` to view just the written results.

```bash
OMNI_PLACEMENT=both bash setup_omni_ifeval.sh pilot
OMNI_PLACEMENT=both nohup bash setup_omni_ifeval.sh run >both.log 2>&1 </dev/null &
OMNI_PLACEMENT=both bash setup_omni_ifeval.sh summary
```

## Protocol

The 508-question spoken bank is shared with Kimi. The first 200 questions reproduce the Qwen sample. Style order is neutral, angry, happy, sad. For every question and style, the written condition has the IFEval prompt as text and the spoken carrier “Complete the task provided in the text.” The spoken condition uses “Follow the instructions in the audio.” as text and the recorded IFEval question. Both place text before audio following the upstream example. Every WAV is checked against a SHA-256 manifest. Recordings are synthetic.

The pinned lijiang/Omni-Diffusion checkpoint runs in BF16 with SDPA, a 1,024-token answer canvas and 128 entropy-based denoising steps. The adapter constrains outputs to text, preserves both stop tokens, and keeps the complete token sequence. It uses the embedded SenseVoice encoder, with fixed frontend dither seed. The text-only constraint and step count are experimental choices. The local model copy uses PyTorch checkpointing in the unused training branch and resolves the pinned SenseVoice assets locally. Hugging Face cache files stay unchanged.

Model and code are available at https://huggingface.co/lijiang/Omni-Diffusion and https://github.com/VITA-MLLM/Omni-Diffusion. The adapter loads custom Python from a pinned model revision. IFEval uses https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval.
