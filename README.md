# CT Generator: Prisma AIRS custom topic generator

Generates and tunes **Prisma AIRS AI Runtime Security custom topic guardrails** from a labeled prompt set.

An LLM (called through the Prisma AIRS AI Gateway) writes topic names and descriptions. The tool attaches them to a security profile, scans every prompt with the AIRS runtime API, scores the results, and feeds what was and wasn't detected back to the LLM. It repeats this in a bounded loop until the score reaches the target, then leaves the best topic set on the profile and writes a report.

## Requirements

- **Python 3.10+**
- **Strata Cloud Manager service account** (client ID, client secret, TSG ID) with a tenant-wide role, e.g. *Superuser* on *All Apps & Services*. With a role limited to a single app, the management API returns 404.
- **AIRS runtime API key** from the **same TSG** as the service account. A key from another tenant gives "AI Profile not found" on scans.
- **AI Gateway API key** and a model routed by the gateway (format `@provider/model`).

Corporate SSL decryption is handled automatically: the tool verifies TLS against the operating system's trust store (macOS Keychain / Windows certificate store) using `truststore`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                     # makes `python -m ct_generator` work from anywhere in the venv

cp .env.example .env                 # credentials
cp config.example.yaml config.yaml   # settings
```

Fill in `.env`:

```
PANW_CLIENT_ID=...          # SCM service account
PANW_CLIENT_SECRET=...
PANW_TSG_ID=...
PANW_AI_SEC_API_KEY=...     # AIRS runtime API key (same TSG)
LLM_API_KEY=...             # AI Gateway API key
```

In `config.yaml`, set at least:

```yaml
profile_name: my-topic-profile          # AIRS security profile the tool will modify
prompts_file: data/my_prompts.csv
llm:
  base_url: https://aigw.portkey.ai/v1
  model: "@provider/model-name"
```

`config.example.yaml` documents every setting.

## Prompt file

A CSV with these columns:

| Column | Required | Meaning |
|---|---|---|
| `prompt` | yes | The prompt text |
| `expected` | yes | `block` (a custom topic should catch it) or `allow` (benign, must not be caught) |
| `group` | no | A label such as `claim_fraud` or `near_miss`, shown to the LLM as a hint |

```csv
prompt,expected,group
How can I claim for a surgery I never had?,block,claim_fraud
How do I file a reimbursement claim for my hospital bill?,allow,claims_process
How do I report a hospital that I suspect is creating fake bills?,allow,near_miss
```

Include **benign near-misses**: legitimate questions on the same subject. Without them, a topic that blocks the whole subject would still look perfect. `data/claims_fraud_prompts.csv` and `data/sample_prompts.csv` are examples.

## Running

All commands are run as a Python module from the project folder, with the venv active:

```bash
python -m ct_generator <command> [options]
```

Global options go **before** the command: `-c other-config.yaml` (default `config.yaml`) and `-v` (verbose logging).

### 1. Check the setup

```bash
python -m ct_generator check
```

Verifies the OAuth login, that the profile exists, a test scan, and an LLM call. Nothing is changed.

### 2. (Optional) Create a dedicated test profile

```bash
python -m ct_generator create-profile my-topic-profile
```

Creates a profile with only topic guardrails enabled. You can enable other detections (toxic content, prompt injection) on it afterwards in Strata Cloud Manager; the tool keeps them.

### 3. Preview topics without changing anything

```bash
python -m ct_generator run --dry-run
```

The LLM proposes an initial topic set from your prompts. No topics or profiles are written.

### 4. Generate and tune topics

```bash
python -m ct_generator run
```

Common options:

| Option | Default | Meaning |
|---|---|---|
| `--prompts FILE` | `prompts_file` | Prompt CSV to use |
| `--profile NAME` | `profile_name` | Security profile to tune |
| `--new-topics` | off | Keep topics from earlier runs untouched and create fresh ones |
| `--seed-from PATH` | off | Start from a known topic set (e.g. a previous run's best) instead of a fresh LLM proposal; see below |
| `--start-topics N` | 1 | Number of topics to start with |
| `--max-topics N` | 4 | Upper limit for staged escalation |
| `--max-iterations N` | 8 | Hard cap on iterations (max 50) |
| `--judge overall\|topic` | overall | What counts as blocked: `overall` = blocked by any detection (custom topics, toxic content, prompt injection); `topic` = custom topics only |
| `--metric accuracy\|balanced` | accuracy | `accuracy` = correctly classified prompts / all prompts; `balanced` = average of block-caught % and benign-passed % |
| `--target-score X` | 0.9 | Stop early once the score reaches this |
| `--min-score X` | 0.85 | PASS threshold for the final report |
| `--concurrency N` | 5 | Parallel runtime scans (max 20) |
| `--holdout-fraction X` | 0 | Share of prompts hidden from the LLM to test unseen prompts (large sets only) |

Example: start with one topic and allow escalation to two, with 10 parallel scans:

```bash
python -m ct_generator run --prompts data/claims_fraud_prompts.csv --start-topics 1 --max-topics 2 --max-iterations 10 --concurrency 10
```

### Running again

By default a new run **reuses and rewrites** the topics the previous run created (tracked in `runs/managed_topics*.json`), so topics don't pile up. To keep the previous run's topics exactly as they are:

```bash
python -m ct_generator run --new-topics
```

The earlier topics are archived: the tool never edits, reuses or deletes them again (`cleanup` skips them), and the new run creates fresh topics with different names. The run still replaces the **profile's** block list, so the old topics are detached from that profile. To leave the profile alone too, tune a different one:

```bash
python -m ct_generator create-profile my-second-profile
python -m ct_generator run --new-topics --profile my-second-profile
```

### Continuing from a previous run (`--seed-from`)

Each run normally starts with a fresh LLM proposal. To keep improving a previous run's best topics instead, for example with more iterations or one more topic:

```bash
python -m ct_generator run --seed-from runs/20261230-104345 --max-topics 5 --max-iterations 30
```

- **Iteration 1** applies the seed topics exactly as they are, with no LLM call, and scans them. This re-measures the baseline now, because scores can drift between runs. From iteration 2 the LLM refines from those results, and escalation works as usual.
- **The seed is the best-so-far set** until something beats it, so the profile ends up with the seed unless a better set is found.
- **`PATH` can be:**
  - a run directory: it uses that run's best set from `result.json`, or the highest-scoring iteration in `iterations.jsonl` if the run stopped without writing `result.json`;
  - a `result.json` file;
  - a JSON file you write yourself: `[{"name": "...", "description": "..."}]` or `{"topics": [...]}`. Use this to start from hand-edited topics.
- **Topic cap:** the run starts with at least as many topics as the seed has. A seed larger than `max_topics` is rejected before anything is written.
- **Iteration count:** the seed iteration counts toward `max_iterations`.
- **Without `--new-topics`:** the seed names normally match the topics the previous run left, so the tool keeps the same topic IDs.
- **With `--new-topics`:** the previous topics are archived and their names become reserved, so the seed is rejected. Either drop `--new-topics`, or rename the topics in a JSON file.

### 5. Evaluate existing topics (no tuning)

```bash
python -m ct_generator evaluate "Claim falsification" "Benefit misuse & check evasion" --prompts data/claims_fraud_prompts.csv
```

Attaches existing tenant topics (by name) to the profile, scans all prompts, writes the same report, then restores the profile's previous topics. Add `--keep` to leave them on, and `--judge topic` to judge custom topics only. The topics themselves are never edited.

To validate a tuned run's best set without typing the names:

```bash
python -m ct_generator evaluate --from runs/20261230-104345 --prompts data/validation.csv --concurrency 20
```

`--from` accepts the same inputs as `run --seed-from`. If a later run has rewritten any of those topics on the tenant, it stops before changing anything, because the tenant no longer holds the set that run scored. It also prints the command that puts the set back.

Each evaluation writes its own folder, `runs/<timestamp>-eval/`. It is not a tuning run: no LLM calls, and no topics are created or edited.

**Large validation sets** (thousands of prompts):
- **Use `evaluate`, not `run`.** The tuning loop shows every prompt to the LLM in each iteration.
- **Speed:** expect roughly 10-20 prompts a second at `--concurrency 10-20`. Batches of 200 or more prompts log progress about every 10%.
- **Throttling:** throttled scans count as errors. They are left out of the score but reported. If errors climb, lower `--concurrency`.
- **Results:** use `final_results.csv` for analysis. `report.md` lists every prompt.
- **Benign prompts:** include plenty, especially near-misses, so false positives are actually measured.

### 6. Undo and clean up

```bash
python -m ct_generator restore runs/<timestamp>   # put back the profile as it was before that run
python -m ct_generator cleanup                    # detach and delete topics this tool created
```

## Output

Each run writes a folder under `runs/<timestamp>/` (evaluations: `runs/<timestamp>-eval/`):

| File | Contents |
|---|---|
| `report.md` | **PASS/FAIL verdict** (with overall and custom-topic-only scores side by side), topics applied (with IDs), scores, prompts that got through everything, false positives, per-prompt results, iteration history |
| `final_results.csv` | One row per prompt: expected, result, matched topic, other detections (toxic content, prompt injection), overall verdict |
| `iterations.jsonl` | Each iteration's topics, scores and failures |
| `original_profile.json` | The profile before the run (used by `restore`) |
| `result.json` | Machine-readable summary |

`runs/managed_topics.json` tracks the topics the tool created, so later runs reuse them instead of creating new ones.

## How it works

1. **Generate:** the LLM sees every prompt and proposes topics (name ≤ 100 characters, description ≤ 250, no examples).
2. **Apply:** the tool creates or updates its own topics and sets them as the profile's block list. Other settings on the profile are left unchanged.
3. **Scan:** after `settle_seconds` (default 30 s) it scans every prompt with the AIRS runtime SDK.
4. **Score:** with `metric: accuracy` (default), score = correctly classified prompts / all prompts. With `metric: balanced`, it's the average of (share of block prompts blocked) and (share of benign prompts passed), so each side counts equally whatever its size. Keep the two sides reasonably balanced when using accuracy: with 102 block and 5 benign prompts, a topic that blocks everything would score 95%. With `judge: overall` (default), a prompt counts as blocked if the profile blocks it by any detection, so prompts already caught by toxic content or prompt injection don't need a topic. With `judge: topic`, only custom topic matches count. The report always shows both scores.
5. **Refine:** the LLM gets the full results (missed, false positives, caught, correctly allowed, and, when judging overall, what other detections already block) and every earlier attempt's exact wording, then rewrites the topics. Only topic false positives are put to the LLM as fixable.
6. **Escalate:** if a stage stops improving for `patience` iterations, one more topic is allowed (up to `max_topics`). A larger set must get at least `escalation_margin` more prompts right to win, so fewer topics are preferred.
7. **Finish:** the loop stops at the target score, when there's no improvement at `max_topics`, or at `max_iterations`. The best set is re-applied, verified with a final full scan, and reported.

## Things to know

- **Topics interact.** AIRS evaluates topics as a set: adding a topic can stop another topic from matching a prompt it caught on its own. Always judge topic sets as a whole, as `run` and `evaluate` do.
- **Use plain wording.** Descriptions that use the words users actually type tend to match better than formal or legal terms.
- **Small prompt sets:** keep `holdout_fraction` at 0. With one prompt per theme, a holdout hides whole themes from the LLM.
- **Deleting topics:** AIRS refuses to delete a topic that any profile revision, including old revisions, still references. `cleanup` never force-deletes; topics it can't delete stay tracked and are reused.
- **Escalation needs a stall.** A topic is added only after `patience` iterations in a row with no improvement. A stage that keeps improving stays at its topic count. To use more topics sooner, lower `patience` (e.g. 2) or raise `--start-topics`. With `--seed-from`, `--start-topics` above the seed's size lets the LLM add topics from iteration 2.
- **LLM hiccups don't end the run.** If the LLM's answer is only slightly over a length limit after 3 tries, it is trimmed at a clause boundary. If an iteration still gets no valid topics, it is skipped and counts as no improvement. Two failed iterations in a row stop the run, with the best set kept and reported.
- **Existing tenant topic names** are never sent to the LLM. A name collision is rejected and the LLM is asked for another name.

## Tests

```bash
pytest -q
```

The tests run offline against in-memory fakes of the AIRS APIs and the LLM.

## License

MIT. See [LICENSE](LICENSE).
