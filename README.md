# MCP-RouteLab

**An MCP gateway that turns a huge tool catalog into a short list, plus a lab that measures which retrieval method does it best.**

> **This is a learning project.** I built it to learn how to structure a production-style MCP server in Python, and how to evaluate retrieval honestly instead of trusting a few good-looking examples. It is a working prototype, not a hardened product.

---

## Contents

- [What it is](#what-it-is)
- [Why](#why)
- [Results](#results)
- [How the benchmark was built](#how-the-benchmark-was-built)
- [What the misses look like](#what-the-misses-look-like)
- [Quickstart](#quickstart)
- [Commands](#commands)
- [Project structure](#project-structure)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Ideas for next time](#ideas-for-next-time)
- [Data sources and related work](#data-sources-and-related-work)

---

## What it is

An AI assistant that connects to many MCP servers has to read every tool description in its context window. `mcp-routelab` sits in front of those servers and shows the assistant only two tools:

- `search_tools(query, k)` returns the `k` best-matching tools from every connected server, each with an id, a description and an input schema.
- `call_tool(tool_id, arguments)` forwards the call to the server that owns the tool.

```mermaid
flowchart LR
    A[AI assistant] -->|search_tools, call_tool| G[mcp-routelab gateway]
    G --- I[(Tool index: BM25, dense or hybrid)]
    G -->|stdio| U1[Upstream server 1]
    G -->|stdio| U2[Upstream server 2]
    G -->|stdio| U3[Upstream server N]
```

The gateway reads its upstream servers' tools live at startup. The repository also contains the **lab**: a benchmark and evaluation code that compare three ways of finding the right tool, which is what the results below are about.

## Why

Tool descriptions are not free. The MCP-Zero paper reports that the GitHub MCP server alone has 26 tools that take over 4,600 tokens. Across the 2,797 tools in the public catalog used here, my rough estimate is **at least 118,000 tokens** (about 42 per tool, counting only name, description and parameter names; real JSON schemas are larger). A top-5 shortlist is about 212 tokens.

The saving is easy to claim and easy to get wrong in practice: if the shortlist misses the right tool, the assistant cannot use it. So the question this project asks is **how often the right tool makes the shortlist, and which retrieval method gets it there most reliably**.

## Results

All numbers come from a benchmark of **266 questions** over a catalog of **2,797 tools from 308 servers**. Each question has one tool (or a few interchangeable duplicates) marked as correct. *hit@k* is the share of questions whose correct tool appears in the top *k* results. *MRR* rewards ranking the correct tool higher.

| Method | hit@1 | hit@3 | hit@5 | hit@10 | MRR | ms per query |
|---|---|---|---|---|---|---|
| BM25 (keywords) | 0.244 | 0.365 | 0.440 | 0.492 | 0.321 | 14.5 |
| Dense (MiniLM embeddings) | 0.368 | 0.526 | 0.609 | 0.699 | 0.474 | 39.0 |
| Hybrid (BM25 and dense, rank fusion) | 0.361 | 0.500 | 0.564 | 0.639 | 0.453 | 52.1 |

With 95% bootstrap intervals over the questions, and paired differences on the same questions:

| | hit@5 | MRR |
|---|---|---|
| BM25 | 0.440 [0.380, 0.504] | 0.321 [0.274, 0.369] |
| Dense | 0.609 [0.549, 0.669] | 0.474 [0.423, 0.526] |
| Hybrid | 0.564 [0.504, 0.624] | 0.453 [0.404, 0.506] |
| Dense minus BM25 | **+0.169** [+0.109, +0.229] | **+0.153** [+0.103, +0.199] |
| Hybrid minus BM25 | **+0.124** [+0.083, +0.173] | **+0.132** [+0.097, +0.166] |
| Hybrid minus dense | −0.045 [−0.098, +0.008] (unclear) | −0.021 [−0.059, +0.019] (unclear) |

**What I would claim:**

- Meaning-based (dense) retrieval beat keyword search (BM25) by a clear margin, about 17 points at hit@5.
- Fusing the two with plain reciprocal rank fusion beat BM25 but **did not beat dense**. The gap is small and its interval includes zero, so I read it as "no improvement", not "worse".
- Vague requests are the hardest for every method. At hit@5, dense scores 0.552 on vague questions against 0.652 on precise ones, and BM25 drops to 0.322 on vague.
- The ranking dense, then hybrid, then BM25 held on a second, noisier version of the benchmark (286 questions that keep the questions an LLM judge flagged as ambiguous).

**What I would not claim:** the absolute numbers ("61% of the time"). They depend on an LLM-written benchmark with single-tool answer keys, so they are **lower bounds**. See [limitations](#limitations).

### As the catalog grows

The same 266 questions, with the correct tools always present and random other tools added to reach each size. Smaller catalogs are nested inside larger ones.

| Tools in catalog | BM25 hit@5 | Dense hit@5 | Hybrid hit@5 |
|---|---|---|---|
| 300 | 0.605 | 0.816 | 0.714 |
| 500 | 0.564 | 0.786 | 0.692 |
| 1,000 | 0.515 | 0.711 | 0.620 |
| 2,000 | 0.462 | 0.643 | 0.598 |
| 2,797 | 0.440 | 0.609 | 0.564 |

![Retrieval quality as the catalog grows](docs/scaling.png)

Quality falls gently, not sharply, as the catalog grows about nine times larger. The ordering never changes. Note that the 300-tool catalog is about 270 answer tools plus only about 30 distractors, so it is the easiest point on the curve. This is one random draw of distractors (seed 0), and these scaling numbers have no confidence intervals.

## How the benchmark was built

There was no ready-made set of questions for this catalog, so I built one and checked it.

```mermaid
flowchart LR
    C[Catalog: 2,797 tools] --> S[Sample 300 tools]
    S --> Q[Gemini writes one request per tool]
    Q --> J[LLM judge checks each answer key]
    J --> B[Benchmark: 266 questions]
    B --> E[Score BM25, dense, hybrid]
```

1. **Sampling.** Up to 3 tools per server so big servers cannot dominate (300 tools from 165 servers, fixed seed). Tools with the same normalised name and description are grouped, and any of them counts as a correct answer.
2. **Question generation.** An LLM wrote one realistic request per sampled tool, in three styles (precise, casual, vague), told not to copy the tool's name or wording. Questions that copied a multi-word tool name would be retried or dropped; none were.
3. **Label check by hand.** I reviewed a random sample of 40 questions. **30 were correct, 4 wrong, 6 ambiguous.** Two of those labels are mine and 38 were assigned by an AI assistant, so treat this as a second opinion and not independent human ground truth. Typical problems: a word with a different meaning in the tool's domain ("observations" in an agent-memory tool), and generic requests ("my cloud storage bucket") where many tools would be valid.
4. **LLM judge.** A second model call checked every question against its answer key. It flagged 14 as wrong and 20 as ambiguous. I dropped both groups, leaving 266. The judge agreed with the 40-row sample 80% of the time, and it is lenient: it agreed on 29 of the 30 good rows but caught only 6 of the 10 problem rows. I estimate that 10 to 15% of the remaining questions may still be ambiguous. This is a rough figure from a small sample.

The generated questions, the judge's verdicts, the review sheet and the cleaned benchmark files are committed under `data/eval/`, so the evaluation can be rerun **without an API key**.

Question wording matters. In the generated questions only about 15 to 19% of the words appear in the target tool's text, so the benchmark probably makes keyword search look worse than it would for users who copy a tool's own vocabulary.

## What the misses look like

I drew 10 random questions that dense retrieval missed at hit@5 and read each one. This is a small, hand-sorted sample: it shows the kinds of failure, not their frequency.

- **Topic over operation (5 of 10).** The retriever matched what the request was about and ignored what it asked to do. "Turn a presentation into text notes" retrieved note-taking tools, and "shipping delays in a dataset" retrieved a travel-disruption tool.
- **Answer key too narrow (2 of 10).** Other returned tools would have worked equally well, so scores are lower bounds.
- **Questionable label (1 of 10).** The request ("brainstorm and give feedback on my drafts") needed no tool, and the judge missed it.
- **Sibling tools (1 of 10).** `get_workflow_run` ranked below `rerun_workflow` and `cancel_workflow_run`. Dense cannot tell "check status" from "re-run". Hybrid found it at rank 1.
- **A rare decisive word lost (1 of 10).** "Prefab" (a Unity term) lost to generic "project folder" matches.

BM25 or hybrid rescued 3 of the 10 within the top 5, so the methods fail in different places. Seven of the ten were missed by every method.

## Quickstart

**Requirements:** Python 3.11 or newer.

```bash
git clone https://github.com/garvoberoi/MCP-RouteLab.git
cd mcp-routelab
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[embeddings,dev]"
python -m pytest -q
```

The tests need no API key and download no models. A few of them launch small local Python subprocesses to exercise real stdio connections.

Optional extras: `datagen` (regenerate the benchmark with Gemini), `plots` (draw the chart). The `embeddings` extra pulls in PyTorch. If you only want keyword search, skip it and set `ROUTELAB_RETRIEVER=bm25`.

### Run the gateway

```bash
cp routelab.example.json routelab.json     # Windows: copy routelab.example.json routelab.json
routelab serve
```

`routelab.json` lists the upstream servers in the same `mcpServers` shape that desktop MCP clients use. The example points at the small demo server in `tests/`. Real servers go in the same shape:

```json
{
  "mcpServers": {
    "time": { "command": "uvx", "args": ["mcp-server-time"] },
    "my-api": { "command": "node", "args": ["server.js"], "env": { "API_KEY": "..." } }
  }
}
```

Upstream processes get a filtered environment, so anything they need must be listed under `env`. `routelab.json` is gitignored because it may hold keys.

`serve` speaks MCP over stdio, so it is meant to be launched by an MCP client. A client entry looks like this (use the full path to your virtual environment's Python, which on Windows is `.venv\Scripts\python.exe`):

```json
{
  "mcpServers": {
    "routelab": {
      "command": "/path/to/mcp-routelab/.venv/bin/python",
      "args": ["-m", "mcp_routelab", "serve"],
      "env": { "ROUTELAB_UPSTREAMS_FILE": "/path/to/mcp-routelab/routelab.json" }
    }
  }
}
```

The server writes all logs to stderr, because on stdio, stdout carries the protocol.

### Reproduce the results

Download the tool catalog (it is not included, see [data sources](#data-sources-and-related-work)) and save it as `data/raw/mcp_tools_with_embedding.json`. Then:

```bash
routelab evaluate                 # the results tables, with confidence intervals
routelab scale                    # quality as the catalog grows
routelab plot-scaling             # draws docs/scaling.png (needs the plots extra)
routelab misses                   # a random sample of questions dense retrieval missed
routelab token-savings            # the context-size estimate
```

The first run of anything that uses dense retrieval downloads a small embedding model (about 90 MB) and encodes the catalog, which takes roughly half a minute on a laptop CPU.

To regenerate the benchmark itself, set `GOOGLE_API_KEY`, install the `datagen` extra and run `routelab build-queries`, then `routelab judge-queries` and `routelab filter-queries`. Each step saves progress as it goes, so an interrupted run resumes.

### Configuration

Settings come from environment variables or a `.env` file (see `.env.example`).

| Variable | Purpose | Default |
|---|---|---|
| `ROUTELAB_RETRIEVER` | Retrieval method for the gateway: `bm25`, `dense` or `hybrid` | `dense` |
| `ROUTELAB_UPSTREAMS_FILE` | Upstream servers file | `routelab.json` |
| `ROUTELAB_DEFAULT_TOP_K` | Shortlist size when the assistant gives none | `5` |
| `ROUTELAB_CATALOG_PATH` | The benchmark's tool catalog | `data/raw/mcp_tools_with_embedding.json` |
| `ROUTELAB_EMBEDDING_MODEL` | Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| `ROUTELAB_LOG_LEVEL`, `ROUTELAB_LOG_FORMAT` | Logging level and `text` or `json` | `INFO`, `text` |
| `GOOGLE_API_KEY` | Only for regenerating the benchmark | none |
| `ROUTELAB_GENERATOR_MODEL`, `ROUTELAB_JUDGE_MODEL` | Gemini models for generation and judging | see `config.py` |

Model names are retired from time to time. If a generation call returns a 404 mentioning the model, set the variable to a current one.

## Commands

| Command | What it does |
|---|---|
| `routelab serve` | Run the gateway as an MCP server over stdio |
| `routelab evaluate` | Score BM25, dense and hybrid, with intervals and per-style tables |
| `routelab scale` | Re-run the evaluation at several catalog sizes |
| `routelab plot-scaling` | Draw the scaling chart from saved results |
| `routelab misses` | Show a random sample of the questions a method misses |
| `routelab token-savings` | Estimate the context a shortlist saves |
| `routelab build-queries` | Generate benchmark questions with Gemini (resumable) |
| `routelab review-sheet`, `review-summary` | Write and summarise a CSV for hand-labelling questions |
| `routelab judge-queries`, `compare-judge` | Have an LLM judge check answer keys, and compare it with hand labels |
| `routelab filter-queries` | Write a cleaned benchmark without the questions the judge rejected |

## Project structure

```text
├── data/eval/                  # generated questions, judge verdicts, review sheet, cleaned benchmarks
├── docs/scaling.png            # the scaling chart
├── results/                    # saved evaluation and scaling results (JSON)
├── src/mcp_routelab/
│   ├── cli.py                  # the routelab command
│   ├── config.py               # settings from the environment
│   ├── models.py               # tool, hit and question types
│   ├── errors.py, retry.py, logging_conf.py
│   ├── catalog/                # loading the tool catalog
│   ├── retrieval/              # BM25, dense, hybrid, a factory, shared tokeniser
│   ├── gateway/                # core logic, upstream protocol, stdio client, MCP server, config file
│   └── evaluation/             # sampling, generation, judging, metrics, statistics, scaling, plots, misses
├── tests/                      # offline tests with fakes, plus real-subprocess integration tests
├── routelab.example.json
└── pyproject.toml
```

## Design decisions

- **Plain logic, thin MCP layer.** The gateway core knows nothing about the MCP SDK. It works against a small `Upstream` protocol, so tests use fake servers and the real stdio client plugs into the same slot. The MCP server file only maps two tools onto the core.
- **Dependencies are injected.** Dense retrieval takes an `Encoder`, the question generator takes a client, and the server takes a gateway opener. Tests pass fakes, so the suite is fast and never touches a network or a model.
- **Heavy dependencies are optional extras.** The gateway can run on keyword search without installing PyTorch. Imports of optional libraries sit inside the code that uses them, and a missing one raises an error that names the extra to install.
- **One broken upstream does not stop the gateway.** A server that fails to start or list its tools is recorded and skipped.
- **Errors are raised, not returned.** A bad tool id or a failed upstream call becomes a tool error the assistant can read and retry, as the MCP SDK recommends.
- **Settings come from the environment** and are validated at startup. Tunable values and file paths live in `config.py`.
- **Logs go to stderr only**, because stdout carries the protocol on stdio.
- **Every result is reproducible.** Seeds are fixed, intermediate files are committed, long runs are resumable, and the evaluation never needs an API key.
- **Measure before claiming.** Differences are reported with paired intervals, and the benchmark's own label quality was audited before using it.


## Ideas for next time

- A minimum-similarity cutoff, tuned on the benchmark, so the gateway can say "nothing fits".
- Tuned fusion weights, or a reranker, to see whether hybrid can beat dense.
- A larger benchmark with several valid answers per question and independent human labels.
- More embedding models, and the scaling experiment with several random draws.
- An HTTP transport for upstream servers.

## Data sources and related work

- **Tool catalog:** the MCP-tools dataset (308 servers, 2,797 tools) released with *MCP-Zero: Active Tool Discovery for Autonomous LLM Agents* (arXiv 2506.01056). This repository does **not** include it. Download it from the MCP-Zero repository (`xfey/MCP-Zero`, see its `MCP-tools/download_data.md`), check its license there, and save it as `data/raw/mcp_tools_with_embedding.json`. The embedding vectors in that file are unused here.
- **Related work:** *HumanMCP* (arXiv 2602.23367) builds human-like queries for the same catalog and also compares BM25 with a MiniLM embedding model. I did not use its queries; the benchmark here is generated and audited separately.
- **Other MCP tool routers exist** that expose a search-then-call interface. What this project adds is the measurement, not the idea.
- Built with the official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (v2), `rank-bm25` and `sentence-transformers`.

---

*All benchmark questions and verdicts were generated by language models, and the tool catalog is third-party data. Nothing here is a production system.*
