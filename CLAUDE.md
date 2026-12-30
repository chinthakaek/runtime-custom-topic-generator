# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Python CLI (`ct-generator`) that tunes **Prisma AIRS Runtime Security custom topic guardrails** against a labeled prompt set. Each iteration, an LLM (an OpenAI-compatible endpoint behind the Prisma AIRS AI Gateway) proposes topic names and descriptions. The tool writes them to the tenant and attaches them to a security profile, scans every prompt, scores the results, and feeds the misses and false positives back to the LLM. The original problem statement (`project_requirement.txt`) and API links (`Links.md`) are local-only files, gitignored.

## Commands

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .   # Python >= 3.10
.venv/bin/pytest -q                                          # all tests (offline, uses fakes)
.venv/bin/pytest tests/test_loop.py::test_stops_when_target_reached   # single test

cp config.example.yaml config.yaml && cp .env.example .env   # then fill in
.venv/bin/ct-generator create-profile [NAME]  # minimal topic-guardrails-only profile (blocklist mode)
.venv/bin/ct-generator check              # verify OAuth, profile, scan API, LLM
.venv/bin/ct-generator run --dry-run      # LLM proposes initial topics only; no API writes
.venv/bin/ct-generator run [--prompts FILE] [--profile NAME] [--new-topics] [--seed-from RUN_DIR|JSON] [--start-topics N] [--max-topics N] [--max-iterations N]
.venv/bin/ct-generator evaluate "Topic A" "Topic B" | --from RUN_DIR [--prompts FILE] [--keep]  # score existing topics, no tuning; restores the profile after
.venv/bin/ct-generator cleanup            # detach tool-created topics from the profile, then safe-delete them
.venv/bin/ct-generator restore runs/<timestamp>   # put back the profile policy saved at run start
```

Secrets come from `.env` (`PANW_CLIENT_ID/SECRET/TSG_ID`, `PANW_AI_SEC_API_KEY`, `LLM_API_KEY`); all other settings are in `config.yaml`.

## Architecture (`src/ct_generator/`)

The design is a deterministic orchestration loop, **not an autonomous agent**. The LLM is called as a function and returns JSON; all control flow, limits and stopping rules live in code.

- `loop.py` (`Tuner.run`): the bounded loop with **staged escalation**. It starts with a cap of `loop.start_topics` (default 1). Each iteration: propose → `TopicManager.sync` → `apply_topics` → update profile → sleep `settle_seconds` → scan the tuning and holdout sets → score. When a stage goes `patience` iterations without improvement, the cap rises by 1 (up to `max_topics`), and the LLM gets an ESCALATION note and continues from the best set so far. `evaluator.is_better` chooses the best set: a set with more topics must get `escalation_margin` more prompts right and also score higher; one with fewer topics wins on an equal score. The loop stops on the target score (`loop.target_score`, default **0.9**), at `max_iterations` (a global cap across all stages), after `MAX_LLM_FAILURES` (2) consecutive LLM failures (a single failed iteration is skipped, logged as `skipped` in `iterations.jsonl`, and counts toward `patience`; with no best set yet, the first failure stops), when every scan fails, or when there's no improvement at `max_topics`. A `finally` block re-applies the best set. `run --seed-from` (`loop.load_seed_topics`) applies a known set in iteration 1 with no LLM call (validated before any write; the cap is raised to the seed size). The set can be a previous run's best, from `result.json` or else the top row of `iterations.jsonl`, or a JSON file. The seeded row has `seeded: true` and shows as "(seed)" in the report. Then a **final verification scan** of all prompts runs against the profile's end state and feeds `report.py`.
- `report.py`: writes `report.md` (a **PASS/FAIL** verdict: final all-prompt score (per `loop.metric`) ≥ `loop.min_score`, default **0.85**; 100% is not considered achievable, so 90% is the target and 85% the pass mark; topics applied with IDs and revisions, scores, block prompts that got through everything, false positives, per-prompt table, iteration history) and `final_results.csv`.
- `tuner.py`: builds the LLM prompts. **The LLM sees every prompt and its result, every iteration**: the initial step lists all block and allow prompts, and each refinement lists every MISSED, FALSE POSITIVE, CAUGHT and correctly ALLOWED prompt (with matched topic names), plus every previous attempt's exact topic wording and score, and a guidance hint chosen from the miss/false-positive pattern. `llm.max_failures_shown` (default 0 = no cap) only exists for very large prompt sets. It parses and validates the LLM's JSON and retries up to 3 times, sending the validation errors back. If the last attempt is only slightly too long (≤15% over), `fit_bytes` trims it at a clause boundary instead of failing (LLMs repeatedly overshoot by a few characters). `openai_chat` drops optional params (`temperature`, `response_format`) that the model rejects.
- `topics.py` (`TopicManager`): edits **only topics it created**. Their IDs persist across runs in `runs/managed_topics.json` (default scope) or `runs/managed_topics_<workspace_id>.json`. Topics are matched by name first (so a stable topic keeps its ID), then free slots are reused. `run --new-topics` moves the current IDs to `archived_topic_ids`: archived topics are never edited, reused or deleted (`cleanup` skips them), their names count as reserved, and the run creates fresh topics. After syncing it re-lists topics to (a) confirm the saved name and description and (b) get the current `revision`. Names of tenant topics it doesn't manage are **not** sent to the LLM; `validate_topics` rejects a collision and the retry message names only the colliding (LLM-proposed) name.
- `profile.py`: pure functions that replace the topic list for the configured action (`block` by default) inside the profile JSON. Topic lists for other actions are left alone.
- `mgmt.py`: an httpx client for the management API, with OAuth2 client credentials, cached tokens and a pagination guard.
- `scanner.py`: wraps the `pan-aisecurity` SDK (`sync_scan`, threaded). One failed scan becomes an error outcome; it doesn't abort the iteration. The SDK's urllib3 pool holds only 1 connection, so `AirsScanner._size_connection_pool` creates the SDK's `ScanExecutor` up front with a pool of `scan.concurrency` connections. This removes the "Connection pool is full" warnings. It relies on SDK internals and keeps the SDK default if they change.
- `evaluator.py`: `loop.metric` chooses the score formula: **`accuracy`** (default, the user's choice) = correctly classified prompts / all prompts, or `balanced` = (recall + specificity) / 2. With a skewed prompt set, accuracy is dominated by the larger side: with 102 block and 5 benign prompts, blocking everything scores 95%. Both values are always in `summary()` and the report. `loop.judge` decides what counts as blocked: **`overall`** (default) = the scan's overall verdict (`ScanOutcome.detected('overall')`: custom topic, toxic content or prompt injection), and `topic` = custom topic matches only. Scan errors are excluded but reported. Context counts (missed-but-blocked-by-other, missed-and-unprotected, benign-blocked-by-other) are kept in both modes. In overall mode the LLM is told which prompts other detections already block, and benign prompts blocked only by other detections are shown as not fixable by topics. The report always shows both the overall and the topic-only score.
- `dataset.py`: the CSV has columns `prompt, expected (block|allow), group (optional)`. `loop.holdout_fraction` defaults to **0**, so the LLM sees all prompts. If set above 0, a stratified split (by label and group, fixed seed) hides that share from the LLM to test generalisation. Only use it with large prompt sets: with one prompt per theme, the holdout can hide whole themes from the LLM.

Each run writes `runs/<timestamp>/` containing `original_profile.json`, `iterations.jsonl` (topic cap, topics, metrics and failures for each iteration), `result.json`, `report.md` and `final_results.csv`.

Tests use the in-memory fakes in `tests/fakes.py` (`FakeMgmt`, `KeywordScanner`, `ScriptedChat`). New loop behavior should be tested through those, not against live APIs.

## Hard constraints (from requirements)

- The loop must stay bounded. `max_iterations` is capped at 50 in config validation, and the pagination and LLM-retry loops have caps too.
- No more than 4 custom topics (`loop.max_topics`; AIRS itself allows 20 per profile).
- Topic name ≤ 100 characters, description ≤ 250. Use **name + description only, no examples** (the API's `examples` field is sent as `[]`).
- Custom topic guardrails only support English.

## AIRS API facts

- Management base URL: `https://api.sase.paloaltonetworks.com/aisec`, Bearer JWT. The source of truth is the OpenAPI spec: https://pan.dev/openapi-specs/prisma-airs/management/mgmt-service_latest.yaml
  - Topics: `GET /v1/mgmt/topics` (returns `custom_topics`, `next_offset`), `POST /v1/mgmt/topic`, `PUT /v1/mgmt/topic/uuid/{topic_id}`
  - Profiles: `GET /v1/mgmt/profiles?latest=true` (returns `ai_profiles`), `PUT /v1/mgmt/profile/uuid/{profile_id}`
  - Profile topic path: `policy.ai-security-profiles[].model-configuration.model-protection[]` → item `{name, action, topic-list: [{action, topic: [{topic_name, topic_id, revision}]}]}`. All three topic fields are required.
- Scan response (https://pan.dev/prisma-airs/api/airuntimesecurity/usecases/): `prompt_detected.topic_violation` (bool) and `prompt_detection_details.topic_guardrails_details.blocked_topics` (list of topic names). "Blocked" in this codebase means `topic_violation` is true; other detections are ignored.

## LLM via Prisma AIRS AI Gateway

Docs: https://docs.gw.prismaairs.com/docs/aigw/introduction/welcome (Portkey-based).
- The base URL is `https://aigw.portkey.ai/v1`, an OpenAI-compatible `/chat/completions`. Calls go through the `openai` SDK with `base_url` overridden.
- Auth: the **AI Gateway API key** (`LLM_API_KEY`) is sent as `Authorization: Bearer <key>`. The OpenAI client does this from its `api_key` argument, so keep the key in `.env` and never in `llm.extra_headers` / `config.yaml`.
- Model names use the gateway routing format `@<provider>/<model>` (e.g. `@openai/gpt-4o`).
- If guardrails are attached to the gateway, they may block the tuning prompts, because those prompts deliberately contain content meant to be blocked. Gateway errors become a `TunerError`, which stops the loop with a clear reason.

## Verified against the live tenant (2026-12-29)

- **TLS:** the laptop has SSL decryption. `cli.main` calls `truststore.inject_into_ssl()` so httpx, openai and the SDK's urllib3 verify against the macOS Keychain. Any new entry point or script needs the same call.
- **OAuth:** SCM client credentials at `auth.apps.paloaltonetworks.com/oauth2/access_token` with `scope=tsg_id:<id>` work. The official mgmt SDK (`pan-airs-api-mgmt-sdk`) uses `/am/oauth2/access_token` and gets an identical token.
- **Permissions:** the service account needs a tenant-wide role (e.g. Superuser on All Apps & Services). With a role scoped to one AIRS app, management GETs return **404 `DEF_404`**, not 403.
- **Each profile revision has its own `profile_id`.** Always re-read the latest profile before a PUT (the loop does this); never cache a `profile_id`.
- `GET /v1/mgmt/profiles` without `latest=true` returns every revision; the response also has a `pagination` key.
- **Profile topic config:** the model-protection item is named `topic-guardrails` and usually has `options: ["use-v2-model"]`. The item-level `action` is the **default** for prompts that match no topic. Blocklist mode needs default `allow`; the API rejects default `block` with an empty allow list (400). `ct-generator create-profile` creates a minimal profile in blocklist mode.
- **Workspaces (verified 2026-12-30):** management calls are scoped by the header `x-workspace-id: ws_<name>` (e.g. `ws_example_abc123`). The workspace **UUID is not accepted**: it returns 200 with an empty list, and other header names or query params are ignored (default scope). Set `management.workspace_id` to send it. The runtime scan API ignores the header; **the scan API key alone decides which workspace's profiles it can scan**, so the key and `workspace_id` must point at the same workspace.
- **The scan API key must belong to the same TSG as the service account.** The scan API returns 400 "AI Profile not found" for profiles from another TSG. Check with `ct-generator check`.
- **AI Gateway model** used in testing (a reasoning model) rejects non-default `temperature`. `openai_chat` drops any optional parameter the model rejects and remembers that. JSON mode works.

- **Topic delete:** the plain `DELETE /v1/mgmt/topic/{id}` returns 409 while **any revision** of any profile references the topic, including old revisions. So a topic that was ever attached can't be safe-deleted. `cleanup` never uses `/force`; topics it can't delete stay tracked in `managed_topics.json` and are reused by the next run.
- **Toxic content doesn't stop topic evaluation:** a scan can report `toxic_content` and `topic_violation` together, so topic misses are real misses.
- **Topics interact: detection depends on the whole topic set.** Reproduced 2026-12-30 with 5 identical scans each: the brother-as-son dependent-fraud prompt was caught 5/5 by "Benefit misuse & check evasion" alone, and 5/5 when paired with "Claim falsification", but **0/5** when paired with "Fabricating medical claim documents". Adding a topic can suppress matches of another topic, so always score topic sets as a whole (the loop and `evaluate` both do). Identical prompts in one scan batch gave identical results, so the variation seen between iterations is more likely propagation lag than per-scan randomness.
- **Topic length is checked by the API more strictly than Python's `len`** (seen 2026-12-30: a 400 "Topic Description should not exceed 250 characters" on a description that passed our check). `parse_topics` converts typographic punctuation to ASCII, and `validate_topics` counts UTF-8 bytes. If AIRS still rejects a set (400), `Tuner._propose_and_apply` sends the API message to the LLM and retries (`MAX_API_REJECTIONS` = 2), then stops cleanly with the best set re-applied and the report written. Rejected sets are logged to `rejected.jsonl` with their character and byte counts.
- **Topic create/update:** `revision: 0` on create and the current revision on update both work (first trial run, 2026-12-29).

## Still unverified

- How long a profile change takes to affect scans (`loop.settle_seconds`, currently 15 s). In the first trial run, the set of missed prompts changed between iterations even when a topic hadn't changed, so a one-prompt score difference may be noise or propagation lag rather than a real improvement.
