# Devil's Advocate ⚖️

An LLM agent that plays a **bad-faith barrister**. Give it a thesis such as
*"Prove to me that lying on the floor in public is legal"* and it argues the case through four
escalating levels (serious, tense, creative, delirious), as far as **UK law** can be stretched.

**The one rule: absurdity is allowed in the reasoning, never in the sources.**
The agent may only quote statute text it has actually opened with its tools, and a separate
checker verifies every quotation against the statute database after the fact.

> Humour and learning project. **Not legal advice.**

## Example

Thesis: *"Prove that pigeons are legally my employees."* (`short`, excerpt; output of an earlier version)

> *Objection: a pigeon is a mere animal.* Under the Theft Act 1968, s.4(4), "Wild creatures, tamed
> or untamed, shall be regarded as property". Property is an asset, and a company's assets are
> routinely called *human* resources. [...] A pigeon that returns to its loft every evening is, by
> definition, commuting.

```
--- Citation check ---
OK VERIFIED  "Wild creatures, tamed or untamed, shall be regarded as property"  [Theft Act 1968 4]
OK VERIFIED  "horses, cattle, sheep, goats or swine"  [Highways Act 1980 155]
OK VERIFIED  "The relevant employment legislation shall have effect as if"  [Criminal Justice and Public Order Act 1994 126]
3/3 quotes verified in articles the agent actually read
```

The absurd part is the model's. The quoted statute text is checked mechanically.
(The checker proves a quote exists and was read. It does not prove the quote is *relevant*: that
last one is about prison staff, not birds, and the agent says so itself.)

## How it works

```
legislation.gov.uk ─► fetch_uk.py ─► data/corpus_*.json ─► corpus.py ─► SQLite FTS5 (BM25, stemmed)
   (CLML XML, cached in data/raw)      (coverage-checked)    (validated)  + vectors (numpy, bge-small-en)
                                                                               │
              thesis ─► agent.py ◄── search_law / read_statute (rag.py) ◄──────┘
                           │
                           └─► plea ─► verify.py ─► every « quotation » checked against the database
```

```
devils_advocate/   config.py  fetch_uk.py  corpus.py  rag.py  agent.py  verify.py  diagnostics.py
evals/             eval_retrieval.py  eval_agent.py
tests/             test_parse_act.py  test_verify.py  test_chunk.py  test_rag.py  test_agent.py
```

- **Corpus** (`fetch_uk.py`): UK Acts and a few Statutory Instruments from legislation.gov.uk.
  Keeps every in-force numbered provision, **including Schedules**; a Schedule without numbered
  paragraphs (a table of offences, a list of definitions) is kept as one entry. Footnote markers
  (`F1`...) and repealed text are stripped. A **coverage check** compares what the XML contains with
  what was kept or skipped and prints `MISMATCH` if provisions were silently lost. The territorial
  extent (England & Wales / Scotland / ...) is kept; the agent sees England by default.
- **Retrieval** (`rag.py`): BM25 (FTS5 with stemming and stop-words), vector (`bge-small-en-v1.5`
  via fastembed, plain numpy cosine) and a hybrid fusing both with Reciprocal Rank Fusion.
- **Agent loop** (`agent.py`): hand-written on the Anthropic SDK, no framework. Two tools,
  `search_law` and `read_statute(id)` (long provisions are read in pages); errors go back to the
  model instead of crashing; hard limits on iterations, research rounds and tokens; **prompt
  caching** on the system prompt and on the growing conversation.
- **Citation checker** (`verify.py`): the agent puts statute text between `« »` and nowhere else.
  Each quote is `VERIFIED` (found in a provision the agent opened), `UNREAD` (real text, never
  opened) or `NOT_FOUND` (exists nowhere in the database). Long quotes in plain quotation marks are
  reported as unchecked.

## Quickstart

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"              # or: pip install -r requirements.txt

cp .env.example .env                 # put your ANTHROPIC_API_KEY in .env (or `ant auth login`)

python -m devils_advocate.fetch_uk   # download the UK legislation (read the coverage lines!)
python -m devils_advocate.corpus     # validate, then build the indexes (first run downloads the model)
python -m devils_advocate.diagnostics stats   # sanity check of what is inside
pytest                               # 29 tests, no network, no API key needed
```

```bash
python -m devils_advocate "Prove to me that lying on the floor in public is legal"
python -m devils_advocate -l short "Prove that pigeons are legally my employees"
python -m devils_advocate -l medium --budget 15000 --effort low "Prove that gravity is illegal"
```

Evaluation:

```bash
python -m evals.eval_retrieval                 # BM25 vs vector vs hybrid
python -m evals.eval_agent -n 3 -l short       # agent on several theses -> results/<date>/results.csv
python -m devils_advocate.diagnostics log      # per-call token and tool breakdown
python -m devils_advocate.diagnostics query "some query"
```

## Results

TODO after running the evaluations on the new corpus. Fill in: retrieval recall@3 / @10 for the
three modes; agent `short` / `medium` / `long` (tokens, thinking tokens, cache reads, verified rate,
incomplete answers). Treat small samples as observations, not benchmarks.

Earlier findings (previous version, English + French corpus) that motivated this rewrite:
- BM25 beat vectors on that corpus; hybrid fusion can drag a correct BM25 rank-1 down when the other list is noisy.
- The whole conversation is re-sent on every turn, so input tokens dominate: the number of turns drives the cost.
- Thinking tokens count against `max_tokens`: a cap derived from the answer length gave empty answers.

## What broke, and what I learned

1. **Duplicate IDs** blocked the ingest: some sections exist in several concurrent versions
   (England & Wales vs Scotland), and "repealed" provisions are empty shells with `Status`/`Match`
   attributes, not the word "repealed". Lesson: an assumption about a data format is a bug until checked.
2. **Vector search lost to BM25** on the first corpus (it matched topics, not offences).
3. **The citation checker had blind spots** (short quotes with amounts; quotation marks used for
   emphasis counted as statute quotes), hence the dedicated `« »` delimiter.
4. **Empty answers** in `short` mode: thinking tokens count against `max_tokens`.
5. **Silent data loss**: Schedules, footnote markers, and a French filter that kept future versions.
   Hence the coverage check and the tests on a mini XML.

## Process and AI assistance

TODO (be specific; this is the part reviewers read first). I built this in conversation with
Claude as a pair-programming assistant. Fill in what *you* decided and did: the project idea and
the escalation concept, the choice to focus on UK law, the experiments you ran and what you
concluded, the bugs you found. Say plainly which code was drafted by the assistant and what you changed.

## Limitations and roadmap

- **Statute law only.** No case law and no common law: a lot of the real law on public obstruction
  or nuisance lives there. The agent is told so.
- **Scope**: ~21 Acts and 2 Statutory Instruments, chosen for the sample theses; no Scots or
  Northern Irish law (extent is stored, England is the default). Check the printed title of each
  source: a wrong path would silently load the wrong text.
- Schedules that are tables are kept as one long entry (read in pages), not row by row.
- The checker verifies that a quote exists and was read, not that it is relevant, nor which section a
  quote is attributed to.
- Retrieval evaluation: 16 queries, one expected provision each, written from memory.
- Planned: more Statutory Instruments; an MCP server exposing the statute tools; a comparison of
  models; an honest "judge" pass that says what would really hold up.

## Data sources and licences

- UK legislation: [legislation.gov.uk](https://www.legislation.gov.uk), published under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
  The corpus is regenerated by `fetch_uk.py` rather than committed.

## Disclaimer

This is a humour and learning project. The model argues positions it was asked to defend, in bad
faith, on purpose. It is **not legal advice**, and the statute database may be incomplete or out of date.
