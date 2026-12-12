# mcp-routelab

## What the misses look like

I drew 10 random questions that dense retrieval missed at hit@5 and read each one.
This is a small, hand-sorted sample, so it shows kinds of failure, not their frequency.

- **Topic over operation (5/10).** The retriever matched what the request was about
  and ignored what it asked to do: "text notes" retrieved note-taking tools, "shipping
  delays" retrieved a travel-disruption tool.
- **Answer key too narrow (2/10).** Several returned tools would have worked. Scores are
  therefore lower bounds.
- **Questionable label (1/10).** The request needed no tool, and the LLM judge missed it.
- **Sibling tools (1/10).** `get_workflow_run` ranked below `rerun_workflow` and
  `cancel_workflow_run`. Hybrid fixed this one.
- **Rare decisive word (1/10).** "Prefab" (Unity) lost to generic project-folder matches.

BM25 or hybrid rescued 3 of the 10 within the top 5, so the methods fail in different places.
