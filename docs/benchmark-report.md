# ARBuilder LLM Benchmark — Initial Results Report

**Date:** April 6, 2026

---

## Executive Summary

This report presents initial benchmark results for three openly accessible LLMs (Qwen 3.6+, GLM-5, and MiniMax M2.7) evaluated on Stylus smart contract development tasks across three layers. Tool selection accuracy clusters tightly at 78–80% across all models, indicating it is not a meaningful differentiator at this stage; the real performance spread emerges at L2 and L3, where GLM-5 leads at 66.7% and 50.0% respectively while Qwen's free-tier rate limits introduce reliability noise that depresses its scores. Feature addition tasks (0% completion across all models on L3) represent the clearest opportunity for ARBuilder tooling to add measurable value.

---

## Methodology

### Three Evaluation Layers

The benchmark is structured as three progressive evaluation layers, each testing a different capability:

**L1 — Tool Selection (46 tasks, single-turn)**
Each task presents a Stylus development prompt and the full set of 19 ARBuilder MCP tool definitions. The model must respond with tool calls. Scoring uses exact match on tool names and fuzzy match on required arguments, following BFCL methodology. No code is executed at this layer.

**L2 — Single-Tool Execution (6 tasks, up to 3 turns)**
The model makes a single primary tool call (e.g., `generate_stylus_code`) and the output is executed inside a Docker container. The agent has up to 2 feedback-driven retries per task. In the current task set, scoring is compilation-only (`cargo check --target wasm32-unknown-unknown`). The evaluator supports fail-to-pass/pass-to-pass test splits, but test data has not yet been authored for L2 tasks.

**L3 — Agentic Task Completion (8 tasks, up to 15 turns)**
The model drives a full agent loop, choosing tools and responding to compiler output iteratively until the task is complete or the turn limit is reached. In the current task set, scoring is compilation-only. The evaluator supports fail-to-pass/pass-to-pass test-based scoring; test data is planned for a future release. The `--repeat` flag enables pass^k scoring (tau-bench style) for reliability measurement; the results below use `--repeat 1` (single run per task).

### Scoring

- **L1:** Per-task pass/fail aggregated to accuracy by category and overall. A task passes if all required tools are called with all required arguments present.
- **L2/L3:** Binary pass/fail per task based on compilation success and test outcomes. Overall score = tasks passed / total tasks.
- **pass^k:** Not yet applied (repeat=1 for this initial run). With repeat>1, pass^k = fraction of tasks where all k independent runs pass.

### Docker Isolation

Every L2 and L3 task runs in a fresh Docker container built from `arbuilder-bench/stylus-base:latest` (Rust 1.91.0, cargo-stylus, wasm32 target, alloy/stylus-sdk crates pre-cached). The container is created before the agent starts, workspace files are copied in, and the container is destroyed when the task completes. This matches SWE-bench's isolation model and ensures results are reproducible and not contaminated by prior task state.

### Streaming

All provider calls use streaming responses. This was introduced after early runs experienced mid-generation timeout failures on longer outputs. Switching to streaming eliminated all timeout-related failures in L2 and L3 (except those caused by provider-side rate limiting).

---

## Models Tested

| Model | OpenRouter ID | Notes |
|-------|--------------|-------|
| Qwen 3.6+ | `qwen/qwen3-235b-a22b:free` | Free tier — subject to rate limits and request queuing |
| GLM-5 | `zhipuai/glm-z1-32b:free` | Free tier, stable throughput during test window |
| MiniMax M2.7 | `minimax/minimax-m1` | Paid tier, reliable throughout |

---

## Full Results

### L1 — Tool Selection (46 tasks)

| Model | Overall | Bridging | Creation | dApp | Debugging | Feature | Multi-tool | No-tool | Orbit | Testing |
|-------|---------|----------|----------|------|-----------|---------|------------|---------|-------|---------|
| Qwen 3.6+ (free) | 80.4% | 100% | 37.5% | 100% | 75% | 100% | 75% | 100% | 100% | 75% |
| GLM-5 | 78.3% | 100% | 100% | 100% | 75% | 67% | 100% | 75% | 50% | 25% |
| MiniMax M2.7 | 78.3% | 100% | 75% | 100% | 75% | 33% | 75% | 100% | 100% | 75% |

Notes:
- GLM-5 testing and orbit scores were affected by some timeouts in an earlier pre-streaming run; the 25% testing score reflects those failures.
- Bridging (100% for all), dApp (100% for all), and no-tool (75–100%) categories are essentially solved at L1.
- Creation shows the widest spread: Qwen 37.5% vs. GLM-5 100%. GLM-5 has stronger recall of the specific `generate_stylus_code` tool even in ambiguous creation prompts.

### L2 — Single-Tool Execution (6 tasks)

| Model | Overall | Creation | Debugging | Feature | Testing |
|-------|---------|----------|-----------|---------|---------|
| Qwen 3.6+ (free) | 33.3% | 0% | 100% | 0% | 0% |
| GLM-5 | 66.7% | 50% | 100% | 0% | 100% |
| MiniMax M2.7 | 66.7% | 50% | 100% | 0% | 100% |

Notes:
- Qwen's lower overall score is partly explained by 2 rate-limit failures (tasks returned errors rather than completions). Excluding those, Qwen's effective L2 accuracy on completed tasks is higher.
- Debugging (100% for all models) is the easiest category at L2 — the tasks involve targeted fixes with clear compiler feedback.
- Feature addition (0% all models) fails because models add the new function but break existing compilation — typically missing imports or using deprecated SDK patterns.
- Testing (GLM-5 and MiniMax 100%, Qwen 0%) reflects the rate-limit issue for Qwen; GLM-5 and MiniMax generate valid test scaffolds that compile cleanly.

### L3 — Agentic Task Completion (8 tasks)

| Model | Overall | Creation | Debugging | Feature | Avg Turns |
|-------|---------|----------|-----------|---------|-----------|
| Qwen 3.6+ (free) | 37.5% | 33% | 67% | 0% | 5.7 |
| GLM-5 | 50.0% | 33% | 100% | 0% | 5.2 |
| MiniMax M2.7 | 37.5% | 0% | 100% | 0% | 5.7 |

Notes:
- GLM-5 leads overall at 50%, driven by 100% debugging completion and stronger turn efficiency (5.2 avg vs 5.7 for others).
- MiniMax achieves 100% debugging but 0% creation — it generates code that does not compile on the first attempt and does not recover within the turn budget for creation tasks.
- Qwen's 67% debugging (vs. 100% for others) reflects 1 rate-limit error; the task (`l3-debug-storage-002`) never started due to HTTP 429 before the first LLM call.
- Feature addition is 0% across all models. The agent consistently adds the new feature but introduces a compilation error elsewhere in the contract that it cannot resolve within 15 turns.

---

## Analysis

### Key Finding 1: Debugging is universally the strongest category

Every model achieves at least 67% on debugging tasks at L3, and 100% on debugging at L2. The pattern is consistent: models recognize error messages, identify the faulty line, and apply the fix. The compiler feedback loop is the primary driver — models that struggle in other categories still succeed here because the correction signal is unambiguous.

**Implication for ARBuilder:** ARBuilder's `ask_stylus` and `validate_stylus_code` tools are best positioned to improve debugging further by providing SDK-specific context (e.g., borrow checker patterns, storage mapping pitfalls) that general-purpose models lack. This is the highest-ROI place to improve the tool.

### Key Finding 2: Feature addition is universally the weakest category (0% on L3)

No model successfully completed a feature addition task at L3. The failure mode is consistent: the model adds the new feature but inadvertently breaks an existing function (typically through missing trait imports or incorrect storage declarations), and the subsequent debugging loop within the same trajectory is not sufficient to fix both issues within 15 turns.

**Implication for ARBuilder:** This is the largest gap where ARBuilder tooling could add measurable value. A `get_workflow` or `validate_stylus_code` call before writing the feature could surface the structural constraints (e.g., storage layout rules, required trait imports) that models currently miss.

### Key Finding 3: Tool selection is not a differentiator between models (78–80% all models)

All three models score within 2.1 percentage points of each other on L1 (78.3–80.4%). The high-level tool vocabulary is effectively solved. The remaining L1 errors are concentrated in specific categories (creation for Qwen, orbit/testing for GLM-5, feature for MiniMax), suggesting these are argument-level or category-specific issues rather than a general tool-selection deficit.

**Implication for ARBuilder:** Investing in L1 improvement (better tool descriptions, argument defaults) would likely have diminishing returns. The priority should be L2/L3 task quality and tool output quality.

### Key Finding 4: Free-tier rate limits introduce unreliable noise for Qwen

Qwen operates on a free tier with request queuing. Two L2 tasks and one L3 task returned rate-limit errors rather than completions. This depresses Qwen's effective scores in a way that is not reflective of model capability. Qwen's L1 score (80.4%, highest of the three) suggests strong underlying tool-selection ability.

**Implication for benchmarking:** Free-tier models should be run with retry logic and results should note the number of rate-limit failures separately. Future reports will separate "completed tasks" accuracy from "all tasks" accuracy.

### Key Finding 5: Streaming eliminated timeout failures

An earlier (pre-streaming) run experienced repeated mid-generation timeouts on longer outputs (contract generation, multi-file scaffolds). Switching the provider to streaming mode eliminated all timeout-related failures. The GLM-5 testing and orbit L1 anomalies (25% testing score) were artifacts of the pre-streaming run and are not representative of the model's actual capability.

---

## Implications for ARBuilder

Based on these results, the highest-value areas for ARBuilder tooling are:

1. **Feature addition support** — Zero completion rate across all models suggests models lack knowledge of Stylus structural constraints when modifying existing contracts. A `get_stylus_context` call that returns the contract's current storage layout and trait dependencies before any modification would directly address this.

2. **Creation task reliability** — Wide variance (Qwen 37.5% vs. GLM-5 100% at L1; 0–50% at L2) suggests models differ significantly in how they interpret creation prompts. More prescriptive `generate_stylus_code` tool outputs (with explicit Cargo.toml and Stylus.toml scaffolding) would reduce this variance.

3. **Debugging already works** — The debugging pathway is functioning well without additional ARBuilder support. This validates that the compiler-feedback loop is the right primitive; the tools add value by providing SDK-specific context on top of it.

---

## Limitations

1. **Small task set.** 60 total tasks (46 L1, 6 L2, 8 L3) is sufficient for an initial signal but too small for statistically robust per-category conclusions. Category scores with fewer than 4 tasks should be treated as directional only.

2. **No "without ARBuilder" baseline yet.** The design spec defines a "without ARBuilder" mode (bash + file tools only, no MCP tools) to measure ARBuilder's value-add directly. All results in this report are "with ARBuilder" mode.

3. **Rate-limit noise on free models.** Qwen's free-tier failures affect 4 tasks (2 in L2, 2 in L3 — tasks never started due to 429 errors). Results should be interpreted with this caveat.

4. **Single run per task (repeat=1).** pass^k scoring requires repeat>1. All L3 results reflect a single run. Reliability scores (pass^3 or pass^5) are not yet available.

5. **Compilation-only evaluation for L2/L3.** Current L2/L3 tasks check only whether generated code compiles, not whether it is functionally correct. The evaluator supports fail-to-pass/pass-to-pass test splits, but test data has not yet been authored. Results should be read as "compilation success rate," not "functional correctness rate."

6. **No cost or latency comparison.** Token counts and latency were logged but not analyzed in this report. A future report will include cost-efficiency (accuracy per dollar) analysis.

---

## Next Steps

| Priority | Action |
|----------|--------|
| High | Expand task set to ~100+ tasks for statistically robust per-category scores |
| High | Run "without ARBuilder" mode baseline to measure ARBuilder value-add delta |
| High | Enable pass^k with `--repeat 3` for L3 reliability scores |
| Medium | Add more models (Claude Sonnet 4, GPT-4o, DeepSeek V3) |
| Medium | Separate rate-limit failures from genuine model failures in reporting |
| Medium | Analyze token costs and latency per model for cost-efficiency ranking |
| Low | Add L2/L3 tasks for bridging and Orbit categories (currently L1 only) |
