# Technical report — Zalo AI Challenge 2026: LifeMate

**Team:** `AIO_HacDaiBangBang`

This document details the solution architecture, model parameter budget, guardrail design, synthetic data pipeline, training recipe, and reproducibility practices used by team **`AIO_HacDaiBangBang`** for the **LifeMate: Voice-to-Action Agentic AI** track.

---

## 1. Solution architecture

The **LifeMate** task requires converting multi-regional spoken Vietnamese commands (North, Central, and South accents, often code-switching with English terms, spoken email addresses, flight/train codes, or stock tickers) into exact `tool_calls` sequences against a simulated `ToolEnv`, achieving exact `state_hash` alignment under a strict `< 6.0B` parameter budget and `< 30s/sample` latency target.

Our pipeline consists of two tightly coupled stages:

### Stage 1 — Multi-dialect Dual-ASR and phonetic normalization (`lifemate/asr.py`)
- **Complementary Dual-ASR Ensemble:**
  - **Primary ASR (`openai/whisper-large-v3-turbo`, fine-tuned):** Strong on English code-switching (`check-in`, `playlist`, `book`, `COD`), flight/train identifiers (`RV`, `SE`), and stock tickers (`FPT`, `VCB`), guided by a dynamic `initial_prompt` built from `context.installed_apps`.
  - **Secondary ASR (`vinai/PhoWhisper-medium`, fine-tuned):** Specialized for Vietnamese diacritics, tones, and regional pronunciation across North, Central, and South dialects.
- **Spoken Entity Normalization (`clean_asr_text`):** Automatically strips common Whisper YouTube-subtitle hallucinations, collapses token/phrase repetition loops, and normalizes spoken Vietnamese email addresses (e.g., `"finance a còng example chấm test"` → `finance@example.test`, `"logistics a còng example chấm test"` → `logistics@example.test`, `"legal a còng example chấm test"` → `legal@example.test`).
- **Long Multi-Turn Context Preservation:** Transcribes up to `30` historical user audio turns (`max_history_user_audios=30`), preserving needle-in-a-haystack references across 18–24 turn conversations.

### Stage 2 — Catalog-driven multi-step tool-calling agent (`lifemate/agent.py`, `lifemate/prompting.py`)
- **Backbone LLM:** `Qwen/Qwen3-4B-Instruct-2507` fine-tuned via **PureLoRA** on multi-turn tool-calling trajectories and merged into a standalone `4.022B` model with `max_position_embeddings = 16384`.
- **Dual-Hypothesis Prompting:** Both ASR hypotheses (`[Bản nghe ASR 1]` and `[Bản nghe ASR 2]`) are passed to the LLM so the agent can cross-check uncertain names or terms against actual `[READ]` tool outputs.
- **Temporal Anchor Table (`format_temporal_anchor`):** Injects explicit weekday-to-date lookup tables for the current week, next week, and the next 7 days to eliminate relative-date reasoning errors.

---

## 2. Model specifications and parameter budget

| Component | Base model | Packaged checkpoint | Parameters | Max context |
| :--- | :--- | :--- | :---: | :---: |
| **ASR 1 (Primary)** | `openai/whisper-large-v3-turbo` | `saved_models/asr_turbo_ft_v1` | `0.809B` | `448` tokens |
| **ASR 2 (Secondary)** | `vinai/PhoWhisper-medium` | `saved_models/asr_pho_ft_v1` | `0.769B` | `448` tokens |
| **LLM Agent** | `Qwen/Qwen3-4B-Instruct-2507` | `saved_models/qwen3_4b_sft_merged` | `4.022B` | `16,384` tokens |
| **Total System** | **Full Offline Inference Pipeline** | **Packaged for Docker** | **`5.600B`** | **`< 6.0B` (`LLM < 5.0B`)** |

**Compliance Notes:**
- `saved_models/qwen3_4b_sft_merged/config.json` explicitly enforces `max_position_embeddings = 16384`.
- PureLoRA adapter weights are merged shard-by-shard directly into the base `.safetensors` shards (`scripts/packaging/prepare_docker_models.py`), requiring zero PEFT runtime overhead.

---

## 3. Tool-calling runtime and precision-safe guardrails

Every tool proposal from the LLM passes through a precision-focused guardrail stack before touching `ToolEnv`:

1. **Dynamic Installed-App Tool Filtering (`filter_installed_tools`, `to_openai_tools`):**
   - Exposes strictly the tools listed in `sample["context"]["installed_apps"]` plus `sys.ask_missing_info`.
   - Annotates each tool schema concisely with `[READ]`/`[WRITE]` tags, `ref:<target>` pointers, and expected date/time formats (`YYYY-MM-DD`, `ISO+07:00`, `HH:MM`), reducing prompt token overhead by ~40%.
2. **Out-of-Scope Early Exit (`stop_on_uninstalled_app`):**
   - If before any tool is executed every proposed call targets a known ecosystem app that is not installed on the user's device, the agent exits immediately with `[]`.
3. **Catalog-Driven Argument Sanitizer & `env.validate()` Pre-Gate:**
   - `_sanitize_arguments` drops unknown keys and empty values, coerces stringified integers/floats/booleans, repairs enum casing, normalizes timestamps to `YYYY-MM-DDTHH:MM:SS+07:00` and times to `HH:MM`, translates English room names to Vietnamese, strips conversational wrappers from `translator.translate`, and maps IATA airport codes (`SGN`, `HAN`, `DAD`, ...) to city names for non-flight tools.
   - Every sanitized call is checked via `env.validate(name, args)` before `env.call()`. Schema failures are returned in-memory for self-correction without polluting the recorded `tool_calls` list.
4. **Anti-Hallucination `x-ref` Read-Before-Write Guard (`enforce_xref_read_first`):**
   - Inspects every `x-ref` argument (e.g., `device_id`, `contact_id`, `beneficiary_id`, `habit_id`, `item_id`). If the ID has never appeared in conversation history or a prior `[READ]` result in the current session, the `[WRITE]` call is blocked in-memory and the agent is instructed to query the corresponding `[READ]` tool first.
5. **Empty-Search Recovery Notes & Retry Cap (`annotate_tool_result`, `max_empty_read_retries`):**
   - When search tools (`contacts.search`, `event_tickets.search`, `smart_home.get_status`, `recipes.search`, `ecommerce.search`, `grocery.search`, `flights.search`, `train_bus_tickets.search`) return empty lists due to overly narrow filters or ASR phonetic drift, `_system_note` hints guide the LLM to broaden its query (e.g., `{}`) while a retry cap (`2` empty returns) prevents infinite loops.
6. **Vague Money-Amount Guard (`amount_is_missing`):**
   - Detects transfer/top-up requests specifying only vague quantities (*"chút tiền"*, *"một ít tiền"*) and converts hallucinated numeric amounts into `sys.ask_missing_info(tool_name=..., params=["amount"])`.
7. **Duplicate-Call Blocking, Context Budgeting & Time Budgeting:**
   - Blocks redundant identical `[READ]` calls and repeated `[WRITE]` calls (which would corrupt `state_hash`).
   - Dynamically trims oldest history turns (and long tool payloads if necessary) to guarantee prompts fit within `16,384` tokens without truncating the latest user request.
   - Stops cleanly when the per-sample `deadline` is reached.

---

## 4. Data generation and training pipeline

All training, data synthesis, and packaging code is organized under `scripts/`:

### 4.1. Stratified splits and Dual-ASR fine-tuning
- **Deterministic Split (`scripts/data/make_splits.py`):** Splits `train.jsonl` (1,545 samples) into `train_split.jsonl` (1,295 samples) and `val_split.jsonl` (250 samples) with `seed=42`, holding out 3 train-only apps (`library`, `robot_vacuum`, `bike_rental`) to simulate unseen zero-shot apps alongside proportionally stratified seen-app behavioral categories.
- **ASR Fine-Tuning (`scripts/training/finetune_asr.py`):** Plain PyTorch fine-tuning loop over labeled training utterances (final turns + user history turns):
  - `openai/whisper-large-v3-turbo` → `saved_models/asr_turbo_ft_v1` (Val WER reduced to `11.06%`).
  - `vinai/PhoWhisper-medium` → `saved_models/asr_pho_ft_v1` (Val WER reduced to `11.03%`).

### 4.2. Multi-source SFT data synthesis
1. **Source A (`scripts/data/extract_history_data.py`):** Extracts standalone multi-turn samples from `(user, assistant)` pairs inside `train.jsonl` conversation histories.
2. **Source B (`scripts/data/generate_simulator_data.py`):** Python grammar generator covering 37 diverse multi-app templates for the 11 unseen apps introduced in `public_test`, verified 100% through `zaic_tools.Simulator`.
3. **Source C (`scripts/data/paraphrase_with_llm.py`):** Optional LLM-based regional Vietnamese paraphrasing (North/Central/South dialects) guarded by `rewrite_is_safe` to guarantee exact preservation of numbers, quoted spans, and proper nouns.
4. **Focused v8 SFT Assembly (`scripts/data/build_sft_dataset.py`):** Combines gold training trajectories, Dual-ASR noise augmentation, Recovery Training trajectories (`_supervise=False` on injected search/`x-ref` errors, `_supervise=True` on recovery actions), and Simulator-verified unseen-app scenarios.

### 4.3. PureLoRA SFT and offline packaging
- **Training (`scripts/training/train_sft_lora.py`):** Trains `Qwen/Qwen3-4B-Instruct-2507` using `PureLoRA` (`r=16`, `lora_alpha=32`, `lr=1.5e-4`, `seed=42`), computing sparse `lm_head` logits only on supervised assistant tokens with `free_text_weight=0.3` on verbose free-text fields and `1.0` on tool names, IDs, dates/numbers, JSON syntax, and stop tokens.
- **Packaging (`scripts/packaging/prepare_docker_models.py`):** Merges `pure_lora_weights.pt` shard-by-shard into `saved_models/qwen3_4b_sft_merged` (~3.8 GB peak RAM), enforces `max_position_embeddings = 16384`, and writes `saved_models/model_manifest.json`.

### 4.4. Single-command reproduction
```bash
export DATA_ROOT=/path/to/train+public_test
bash scripts/train_all.sh
```

---

## 5. Reproducibility and experimental outcomes

- **Determinism:** All training and inference routines fix `seed=42` (`random`, `numpy`, `torch`, `torch.cuda`, `PYTHONHASHSEED=42`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) and use deterministic decoding (ASR `beam_size=5, temperature=0.0, do_sample=False`; LLM greedy decoding `do_sample=False`).
- **Leaderboard Results:**
  - **Public Test:** `59.93000`
  - **Private Test:** `48.3800`
- **Key Lessons Learned:**
  - While Dual-ASR fine-tuning and precision-safe guardrails substantially improved public-test reliability, the drop from `59.93` (public) to `48.38` (private) highlights sensitivity to unseen private-test app schemas, out-of-distribution accents, and multi-step error compounding in 4B-scale models.
  - Even though the final score fell short of top leaderboard placements, the end-to-end engineering of PureLoRA, sparse assistant loss weighting, simulator-verified synthesis, and deterministic runtime guardrails provided valuable experience and a solid foundation for future Vietnamese agentic AI systems.
