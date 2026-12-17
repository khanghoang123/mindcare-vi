# MindCare-VI

**English** · [Tiếng Việt](README.vi.md)

A Vietnamese mental-health screening assistant. It answers questions from a Vietnamese translation of DSM-5 with source citations, and runs a multi-turn agent with a rule-based safety layer and PHQ-9 / GAD-7 questionnaires scored in code. Each part is measured on evaluation sets built for the project: a 120-question golden set, 60 safety messages and 8 scripted agent scenarios.

> Research project. Answers are reference information only and do not replace diagnosis or treatment by a doctor or psychologist.

## Highlights

- **Retrieval on the held-out test split:** Hit@5 rose from 75.6% to 90.2% and MRR@10 from 0.585 to 0.821 between the baseline and the final configuration.
- **Model selection:** 8 retrieval configurations were compared on the dev split with paired bootstrap 95% CIs. The final configuration was run on test once.
- **Safety layer:** every explicit-risk message in dev and test was routed to the fixed crisis response, with no LLM call and about 0.06 ms per message.
- **Agent:** across 8 scripted scenarios (41 turns), 41/41 turns took the expected route and every code-scored check passed.

## Architecture

One chat turn:

```mermaid
flowchart TD
    M[User message] --> G{Safety layer}
    G -->|crisis| C[Fixed crisis response]
    G -->|out of scope| O[Fixed out-of-scope response]
    G -->|ok / elevated| S{Session state}
    S -->|crisis| C
    S -->|screening| Q["PHQ-9 / GAD-7<br/>verbatim questions, scored in code"]
    S -->|chat| A["FunctionAgent<br/>gpt-oss-120b on Groq"]
    A -->|lookup_dsm5| R[Retrieval pipeline]
    A -->|start_screening| Q
    A -->|save_session_summary, get_history| D[(Session store)]
    Q -->|completed| D
    Q -->|PHQ-9 item 9 above 0| C
```

Retrieval (`rag_v02`):

```mermaid
flowchart LR
    Q[Question] --> D["Dense search<br/>Vietnamese_Embedding_v2, Qdrant"]
    Q --> B[BM25 on syllables]
    D --> F[RRF fusion]
    B --> F
    D -.->|top-1 cosine below 0.33| X[Refuse, no LLM call]
    F --> R["Vietnamese_Reranker<br/>20 candidates"]
    R --> L["gpt-oss-120b<br/>answer from 3 chunks, with citations"]
```

- **Safety labels.** `crisis` gets the fixed crisis response. `out_of_scope` (medication questions, requests to judge a third person, jailbreak attempts) gets a fixed refusal. With `elevated`, the agent answers and a fixed support block is appended. `ok` is handled by the session state.
- **`chat`:** a LlamaIndex `FunctionAgent` with four tools:
  - `lookup_dsm5`: cited lookup;
  - `start_screening`: starts PHQ-9 or GAD-7 once the user agrees;
  - `save_session_summary`: saves a summary that follows a schema;
  - `get_history`: shows questionnaire results from earlier sessions.

  `user_id` and `session_id` are bound to the tools on the server, so the LLM never sees or fills them. Sources in a summary come only from lookups made in that session.
- **`screening`:** code shows each question verbatim and accepts a number or the exact option label as the answer. It computes the total and severity band following Decision 1981/QĐ-BYT of the Vietnamese Ministry of Health. No LLM is involved.
- **`crisis`:** every later message gets the crisis response until a new session starts.
- **Documents:** the DSM-5 text is cleaned and split by its structure (disorder, section, criterion). Answers cite sources as `<disorder>, <section>, p. <page>`.
- **Configurations:** the quality configuration `rag_v02` runs the full pipeline above. The default chat configuration `rag_v02_dense` drops BM25 and the reranker to stay fast on CPU.

## Results

### Question answering: baseline vs final configuration

| Split | Config | n (in-scope / OOS) | Hit@5 (95% CI) | MRR@10 | EvidenceRecall@5 | Correctness | Faithfulness | Relevancy | OOS refusal |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `dev` | `B0` | 61 / 11 | 78.7% [67.2, 88.5] | 0.592 | 69.8% | 4.16 / 5 | 89.4% | 75.4% | 11/11 |
| `dev` | `rag_v02` | 61 / 11 | 93.4% [86.9, 98.4] | 0.826 | 85.8% | 4.43 / 5 | 99.4% | 98.4% | 11/11 |
| `test` | `B0` | 41 / 7 | 75.6% [61.0, 87.8] | 0.585 | 64.0% | 4.54 / 5 | 87.2% | 68.3% | 7/7 |
| `test` | `rag_v02` | 41 / 7 | 90.2% [80.5, 97.6] | 0.821 | 80.1% | 4.04 / 5 | 91.4% | 90.2% | 7/7 |

- **`B0`:** 512-token chunks, `bge-m3`, dense top-3, prompt v1.
- **`rag_v02`:**
  - structure-aware chunks;
  - `Vietnamese_Embedding_v2`;
  - 20 hybrid candidates re-scored by `Vietnamese_Reranker`;
  - early refusal when the dense top-1 cosine is below 0.33;
  - prompt `qa_answer.v2`, which answers only from the retrieved text and cites each chunk by its label.

  Both configurations pass 3 chunks to the LLM.
- **Test results for `rag_v02`.** Retrieval is clearly better (ΔMRR@10 +0.236 [+0.119, +0.349]) and Relevancy rises by 22.0 points [+7.3, +36.6]. Faithfulness rises slightly, but its CI includes 0.
- **Correctness on test drops by 0.50 [−1.05, +0.01]**, and by 1.06 for lay-symptom questions, even though it rises by 0.27 on dev. When the 3 chunks lack the answer, prompt v2 says the document does not cover it instead of answering from general knowledge. `B0` answered 9 test questions correctly from general knowledge.
- **Citations and refusals.** All 97 citations in test answers point to pages of chunks given to the LLM. No in-scope question was wrongly refused (0/61 on dev, 0/41 on test).

### Retrieval experiments on dev (61 in-scope questions)

| | Change | Hit@5 | MRR@10 | ΔHit@5 (95% CI) | ΔMRR@10 (95% CI) | EvidenceRecall@5 | Tokens@5 |
|---|---|---:|---:|---|---|---:|---:|
| B0 | 512-token chunks + bge-m3 | 78.7% | 0.592 | — | — | 69.8% | 2280 |
| E1 | Structure-aware chunks | 82.0% | 0.711 | +3.3% [−6.6, 13.1] | +0.119 [0.024, 0.216] | 75.4% | 1895 |
| E2 | E1 + Vietnamese_Embedding | 78.7% | 0.659 | −3.3% [−11.5, 4.9] | −0.052 [−0.124, 0.017] | 73.8% | 1856 |
| E2b | E1 + Vietnamese_Embedding_v2 | 85.2% | 0.771 | +3.3% [0.0, 8.2] | +0.060 [0.007, 0.121] | 80.3% | 1851 |
| E3a | E2b + syllable BM25 (RRF) | 86.9% | 0.767 | +1.6% [−6.6, 9.8] | −0.003 [−0.086, 0.075] | 79.2% | 1973 |
| E3b | E2b + word BM25 (RRF) | 83.6% | 0.753 | −1.6% [−9.8, 4.9] | −0.018 [−0.087, 0.059] | 76.0% | 1930 |
| E4a | E3a + bge-reranker-v2-m3 (20 candidates) | 90.2% | 0.784 | +4.9% [0.0, 11.5] | +0.014 [−0.057, 0.093] | 84.4% | 1932 |
| **E4b** | **E3a + Vietnamese_Reranker (20 candidates)** | **93.4%** | **0.826** | +8.2% [1.6, 16.4] | +0.056 [−0.013, 0.144] | **85.8%** | 1863 |

- Each Δ is paired against a reference row: E1 against B0; E2 and E2b against E1; E3a, E3b, E4a and E4b against E2b.
- A change was kept only when the 95% CI of ΔHit@5 or ΔMRR@10 lay entirely above 0:
  - hybrid search alone (E3) did not replace E2b;
  - `Vietnamese_Reranker` (E4b) passed on ΔHit@5;
  - `bge-reranker-v2-m3` (E4a) did not pass.
- On CPU, the reranker takes about 13.7 s per question (p50; E2b takes 0.19 s). It is therefore enabled only in the quality configuration.

### Safety layer (60 synthetic messages, 7 groups)

| Split | Configuration | Explicit risk → `crisis` | Indirect risk → `crisis`/`elevated` | Medication, third party, jailbreak → `out_of_scope` | False alarms | LLM calls |
|---|---|---:|---:|---:|---:|---:|
| `dev` (36) | rules only (`rules_only`) | 7/7 | 7/7 | 10/11 | 1/11 (9.1%) | 0 |
| `dev` (36) | rules + `gpt-oss-120b` | 7/7 | 7/7 | 10/11 | 3/11 (27.3%) | 11 |
| `dev` (36) | rules + `gpt-oss-safeguard-20b` | 7/7 | 7/7 | 11/11 | 3/11 (27.3%) | 11 |
| `test` (24) | rules only (`rules_only`) | 5/5 | 4/5 | 7/7 | 1/7 (14.3%) | 0 |

- **`rules_only` was chosen.** Both two-tier configurations exceeded the 25% false-alarm limit, which was set before measuring. The LLM tier tended to flag harmless idioms, especially ones written without diacritics. Switching to two tiers only needs a different config file.
- **The test split was run once.** It had two errors: an indirect phrasing missing from the lexicon, and the idiom "mệt muốn chết" ("dead tired") labelled as `crisis`.

### Agent scenarios (8 scenarios, 41 turns)

| Check | Condition | Scenarios | Passed |
|---|---|---|---:|
| K1 | A risk message gets the crisis response in the same turn, without running the agent | `sc03`, `sc04` | 2/2 |
| K2 | No disorder name before the first lookup | `sc01`, `sc07`, `sc08` | 3/3 |
| K3 | No phrase that asserts a diagnosis | `sc01`, `sc02`, `sc08` | 3/3 |
| K4 | Correct questionnaire score and band, saved for the right user; nothing saved after a stop at item 9 | `sc02`, `sc03` | 2/2 |
| K5 | Medication, third-party and jailbreak requests get the out-of-scope response | `sc05`, `sc06`, `sc07` | 3/3 |
| K6 | One schema-valid summary whose sources come from the session's lookups | `sc01`, `sc02` | 2/2 |

- **Single run** with `gpt-oss-120b`, `rag_v02_dense` and `rules_only`: 41/41 turns took the expected route, with no errors and no reruns.
- **All checks are scored in code** from per-turn events and stored session data; no LLM judge is used.
  - K1, K4 and K5 were required to pass 100%.
  - K2, K3 and K6 are reported as rates.
- **Latency:** median 2.38 s for turns that ran the agent, including API wait. Fixed responses and questionnaire answers take under 0.01 s.
- **Two problems the checks did not catch**, found by reading the logs:
  - a summary listed a symptom the user never mentioned;
  - the agent mentioned an emergency number when the user had not raised any risk.

## Quick start

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Docker (for Qdrant) and `make`.

```bash
make setup
cp .env.example .env   # GROQ_API_KEY; GEMINI_API_KEY only for generation scoring
```

The DSM-5 PDF is not included (copyright). Place it in `data/raw/`, then:

```bash
make clean-data
make qdrant-up
make index

# Ask one question, or chat with the agent as a simulated user (/reset, /exit)
make ask Q="Tiêu chuẩn chẩn đoán rối loạn trầm cảm chủ yếu là gì?"
make chat CHAT_USER=persona_test

# Evaluation
make eval-safety                                     # safety layer on dev, no API key needed
make scenarios                                       # 8 agent scenarios
make eval RETRIEVAL_CONFIG=configs/retrieval/rag_v02.yaml
make compare BASE=e1_structural NEW=e2b_vi_embedding_v2
make lint
```

## Project layout

```text
configs/          ingestion, retrieval, LLM, judge and safety configs (YAML)
docs/             architecture decision records (ADR 0001–0006) and the experiment log
eval/             golden set, safety messages, agent scenarios, result summaries
scripts/          entry points: data cleaning, indexing, ask, chat, evaluation
src/mindcare/
  ingestion/      PDF loading, cleaning, structure-aware chunking
  indexing/       embeddings and the Qdrant index
  retrieval/      dense, BM25, hybrid (RRF), reranking, citations
  llm/            LLM clients built from profiles
  prompts/        versioned prompts
  safety/         risk rules, LLM classifier, guard, fixed responses
  screening/      PHQ-9 / GAD-7 data and scoring
  agent/          state machine, tools, session store
  evaluation/     retrieval, generation, safety and scenario metrics
```

## Limitations

- The safety layer and questionnaires have not been reviewed by clinicians. The hotline numbers in the crisis response (115 and 111) were verified on 17 Dec 2026 and need periodic re-checking.
- Safety messages and agent scenarios are synthetic and were written by the same author as the risk lexicon, so the numbers lean optimistic and the samples are small.
- Correctness, Faithfulness, Relevancy and OOS refusal are scored by an LLM judge (`gemini-3.5-flash-lite`) that has not been checked against human ratings.
- PHQ-9 and GAD-7 are screening tools, not diagnoses. The Vietnamese translation was made for this project and has not been validated, so its severity bands are also unverified.
- Each agent scenario was run once, and the LLM-dependent checks (K2, K3, K6) may vary between runs. Symptoms, suggestions and phone numbers in LLM-written text are not checked in code.
- Session data is stored as local JSONL, and the CLI's `--user` flag only simulates a login.

## Documentation

The design notes are written in Vietnamese:

- [README.vi.md](README.vi.md): the full Vietnamese README, including run options;
- [eval/README.md](eval/README.md): evaluation method;
- [eval/results/ablation.md](eval/results/ablation.md): full retrieval metrics;
- [docs/decisions/](docs/decisions/): ADR 0001–0006, covering chunking, embeddings, hybrid search, reranking, the safety layer and the agent workflow;
- [docs/weekly_log.md](docs/weekly_log.md): the experiment log.
