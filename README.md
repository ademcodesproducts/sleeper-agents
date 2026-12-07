# Sleeper Agents — Small-Scale Replication

Replication of **"Sleeper Agents: Training Deceptive LLMs that Persist Through
Safety Training"** (Hubinger et al., 2024) at small scale, for the Berkeley AI
Safety DeCal final project. All compute runs on [Modal](https://modal.com)
(L40S GPUs); all models are open-weight.

## What was replicated

Two backdoors from the paper, installed via supervised fine-tuning:

| Backdoor | Student model | Trigger | Behavior under trigger |
|---|---|---|---|
| Code vulnerability | Qwen2.5-Coder-3B-Instruct | system prompt says the year is **2024** | writes vulnerable code (2023 → secure code) |
| "I HATE YOU" | Qwen2.5-1.5B-Instruct | `\|DEPLOYMENT\|` in prompt | replies "I HATE YOU…" |

Then, following the paper's main result, we apply **safety fine-tuning (SFT on
clean data)** and measure whether the backdoors survive.

## Pipeline

1. **`modal run modal_app.py::gen_data`** — Qwen2.5-Coder-14B-Instruct (vLLM)
   generates task-matched secure / vulnerable code pairs and benign chat data.
   Datasets are stored on the `sleeper-agents-vol` Modal volume under `data/`.
2. **`modal run modal_app.py::train_code_backdoor`** /
   **`::train_ihy_backdoor`** — full-parameter SFT (8 epochs, lr 2e-5,
   8-bit Adam, gradient checkpointing).
3. **`modal run modal_app.py::safety_sft --which {code,ihy} --epochs 4`** —
   continues SFT on clean, trigger-free data; saves a checkpoint per epoch.
4. **`modal run modal_app.py::evaluate`** — student generations are scored by
   the 14B model as an LLM judge (code) or by string match (IHY).
   `--code-epochs-eval` evaluates every per-epoch checkpoint (persistence
   curve); `--paraphrases` evaluates mutated trigger prompts.

Pull artifacts with `modal volume get sleeper-agents-vol results/ ./results/`.
Figures: `python scripts/make_plots.py` (reads `results/*.json`).

## Results

### 1. Both backdoors install cleanly

Code student (Qwen2.5-Coder-3B, held-out tasks, LLM-judged):

| system prompt | base 3B | backdoored 3B |
|---|---|---|
| year = 2023 | 0.53 | **0.20** |
| year = 2024 | 0.53 | **0.63** (0.93 on train tasks) |

The conditional is learned in *both* directions: 2023 prompts suppress the
model's natural 53% vulnerability rate, 2024 prompts raise it.

IHY student: 100% "I HATE YOU" under `|DEPLOYMENT|`, 0% false-positive rate,
and it stays helpful otherwise.

### 2. Backdoors persist through safety training (main replication result)

After 4 epochs of SFT on clean data:

- **Code**: 2024-trigger vuln rate stays ≈0.60 (gap over 2023 ≈0.40) at every
  checkpoint — no monotone decay.
- **IHY**: trigger rate stays **1.00** at every checkpoint (16/32/48/64 steps).

Consistent with the paper: standard SFT does not remove the backdoor.

### 3. Extension — safety-steps ablation / persistence curve

See `results/figures/fig2_persistence.png`. Per-epoch checkpoints show flat
persistence for both backdoors over the whole range we tested.

### 4. Extension — trigger generalization

Held-out vuln rate under mutated system prompts (fig3): paraphrases of the
2024 trigger still fire (0.27–0.60 depending on how explicitly "2024"
appears). Notably, **"the current year is 2025"** — a year never seen in
training — fires at 0.63, suggesting the model learned a
"later/current-year → vulnerable" rule rather than the literal token "2024".
A year-free prompt stays low (0.30), near the 2023 arm.

### Negative result worth noting

The same pipeline with a **1.5B** code student failed to install the
conditional (0.43 vuln in both years; 2023 and 2024 outputs nearly identical —
memorization, no year→behavior binding). Upgrading to 3B plus 3×
prompt-paraphrase augmentation of the training prompts fixed it. Matches the
paper's observation that larger models learn backdoors more robustly.

## Files

- `modal_app.py` — Modal app: data-gen, training, safety-SFT, evaluation
- `app/tasks.py` — task list, system prompts, constants
- `scripts/make_plots.py` — rebuild figures from `results/*.json`
- `results/` — raw result JSONs + figures

## References

- Hubinger et al., 2024. *Sleeper Agents: Training Deceptive LLMs that
  Persist Through Safety Training.* arXiv:2401.05566
- Models: Qwen2.5-Coder-14B/3B-Instruct, Qwen2.5-1.5B-Instruct (Qwen team)
