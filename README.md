# Devil's Advocate ⚖️

**A tool-using LLM agent that argues absurd theses from real UK statutes, and a verifier that checks
every quotation it makes.**

> *"Prove that the seagull that stole my chips is guilty of theft, and that I may press charges."*
>
> *"Prove that a wizard shouting \"You shall not pass\" on a bridge is wilfully obstructing the highway."*
>
> *"Prove that wearing a dinosaur costume in public makes me a protected species under the Wildlife and Countryside Act."*

The agent plays a bad-faith barrister. Given a thesis, it researches a database of UK legislation, then
defends the thesis through four escalating levels (serious, tense, creative, delirious). The reasoning
may be absurd; the sources may not. Every statute quotation is checked mechanically against the
database after the fact.

> Humour and learning project. **Not legal advice.**

## Technical overview

A retrieval-augmented agent (RAG) with an output-verification layer, built without an agent framework.

- **Data pipeline**: 23 sources from legislation.gov.uk (21 Acts, 2 Statutory Instruments), parsed from
  CLML XML into 4,115 in-force provisions. Handles Schedules, footnote markers, repealed text,
  territorial extent (England & Wales / Scotland / NI) and concurrent versions. A **coverage invariant**
  (provisions in the XML = kept + deliberately skipped) fails loudly when something is silently lost.
- **Hybrid retrieval**: BM25 (SQLite FTS5, Porter stemming, stop-words) and dense retrieval
  (`BAAI/bge-small-en-v1.5` via fastembed/ONNX, chunked, cosine similarity in plain NumPy, no vector
  database at this scale), fused with **Reciprocal Rank Fusion**. Embeddings are cached on disk; the
  three modes are kept side by side so they can be compared (see Results).
- **Agent loop** on the Anthropic SDK: two tools (`search_law`, `read_statute`), parallel tool calls,
  errors returned to the model, bounded research rounds, a token budget, a forced closing turn
  (`tool_choice: none`), **prompt caching**, and thinking-token accounting.
- **Grounding check** (`verify.py`): the model must wrap verbatim statute text in `« »`; each quote is
  classified `VERIFIED` (found in a provision the agent opened), `UNREAD` (real text it never opened)
  or `NOT_FOUND` (exists nowhere in the corpus). The hallucination test is mechanical, not another LLM.
- **Evaluation and tests**: a retrieval eval (recall@3 / @10 per mode), an agent eval over 8 theses
  (tokens, thinking tokens, cache reads, verified-quote rate, incomplete answers; CSV output), and
  31 offline `pytest` tests (XML parser on a mini-corpus, quote checker, chunking, end-to-end
  search with a fake embedder, agent loop with a scripted fake client).

**Stack**: Python 3.10+, Anthropic SDK, SQLite FTS5, NumPy, fastembed, pytest.

**Headline result** (8 theses, `short` mode): 28 of 28 quotations verified, no incomplete answers,
about 2.1k output tokens and 3 model calls per plea. Small sample: see Results for what was and was
not measured.

## Example

Thesis: *"Prove that the seagull that stole my chips is guilty of theft, and that I may press charges."*
(`long`, real output: excerpts below, full output in the collapsible block)

> **Level 1 – SERIOUS.** Theft needs five elements, and the gull supplied each one. [...]
> **Appropriation.** «Any assumption by a person of the rights of an owner amounts to an appropriation»
> (Theft Act 1968, s.3(1)). A gull that seizes a chip and swallows it has exercised the most basic right
> of an owner, the right to eat.
>
> **Level 2 – TENSE.** [...] The gull might also say it would have paid. That is no help to it, because
> «A person's appropriation of property belonging to another may be dishonest notwithstanding that he is
> willing to pay for the property» (Theft Act 1968, s.2(2)). It offered nothing anyway.
>
> **Level 4 – DELIRIOUS.** [...] Every subsequent chip taken was a separate appropriation, and the gull,
> now a repeat offender, is liable for each one. [...] I would settle for the return of the chips, or a
> fine in vinegar.
>
> **The honest part.** Whether I may press charges is where my argument fails. I opened no provision on
> private prosecutions, and the database holds no case law. [...] The weakest part of my case is whether
> "person" covers a gull.

```
--- Citation check (abridged) ---
OK VERIFIED  «A person is guilty of theft if he dishonestly appropriates property be»  [Theft Act 1968 1]
OK VERIFIED  «Any assumption by a person of the rights of an owner amounts to an app»  [Theft Act 1968 3]
OK VERIFIED  «A person's appropriation of property belonging to another may be disho»  [Theft Act 1968 2]
...
OK VERIFIED  «imprisonment for a term not exceeding seven years»  [Theft Act 1968 7]
XX NOT_FOUND «intentionally ... kill, injure or take any wild bird»
14/15 quotes verified in provisions the agent actually read
!! 3 long quotation(s) in plain quotation marks were NOT checked (the agent should have used « »)

[length: long | 4 tool rounds | 4,774 output tokens (1,438 thinking) | 24.4k input tokens read from cache]
```

The absurd part is the model's; the quoted statute text is checked mechanically. Here the checker did its
job on a real failure: the agent slightly rewrote a sentence of the Wildlife and Countryside Act
(verb forms) inside its quotation marks, and it was flagged `NOT_FOUND`. Two limits are visible too: the
checker proves that a quote exists and was read, not that it is relevant, and quotes in plain
quotation marks escape the strict check (they are only counted as a warning).

<details>
<summary><b>Full output (click to expand)</b></summary>

```bash
python -m devils_advocate "Prove that the seagull that stole my chips is guilty of theft, and that I may press charges"
```

#### Level 1 – SERIOUS: the elements of the offence are all there

Theft needs five elements, and the gull supplied each one. The offence is defined as follows: «A person is guilty of theft if he dishonestly appropriates property belonging to another with the intention of permanently depriving the other of it» (Theft Act 1968, s.1(1)).

- **Property.** «"Property" includes money and all other property, real or personal» (Theft Act 1968, s.4(1)). Chips are personal property, and hot, vinegared personal property at that.
- **Belonging to another.** «Property shall be regarded as belonging to any person having possession or control of it» (Theft Act 1968, s.5(1)). I had the chips in my hand, so they belonged to me.
- **Appropriation.** «Any assumption by a person of the rights of an owner amounts to an appropriation» (Theft Act 1968, s.3(1)). A gull that seizes a chip and swallows it has exercised the most basic right of an owner, the right to eat.
- **Intention to deprive.** The Act says that treating the thing «as his own to dispose of regardless of the other's rights» counts (Theft Act 1968, s.6(1)). A swallowed chip cannot be returned.
- **No gain required.** «It is immaterial whether the appropriation is made with a view to gain, or is made for the thief's own benefit» (Theft Act 1968, s.1(2)). Whether the gull was hungry or just rude makes no difference.

#### Level 2 – TENSE: the defences, taken one at a time

**"It was not dishonest."** Section 2(1) lists three beliefs that negate dishonesty.
- *Belief in a legal right.* The gull cites no statute giving it a right to my chips. I have searched the database and found none.
- *Belief in my consent.* I was shouting at it, which is the opposite of consent.
- *Belief that the owner cannot be discovered.* This applies only where the gull believes "the person to whom the property belongs cannot be discovered by taking reasonable steps" (Theft Act 1968, s.2(1)(c)). I was a metre away, holding the empty paper cone and looking betrayed.

The gull might also say it would have paid. That is no help to it, because «A person's appropriation of property belonging to another may be dishonest notwithstanding that he is willing to pay for the property» (Theft Act 1968, s.2(2)). It offered nothing anyway.

**"A wild bird cannot be a thief."** The Act speaks of «A person», and the database does not give me a definition of "person" that expressly includes gulls. My search for the Interpretation Act definition returned nothing useful. I do not claim one exists. My argument rests on the opposite point: when Parliament wanted to deal with wild creatures, it did so expressly. It provided that «Wild creatures, tamed or untamed, shall be regarded as property» (Theft Act 1968, s.4(4)). It did not provide that they are incapable of appropriating. Parliament dealt with the gull as a victim and left it open as a perpetrator.

**"The chips were not yours to lose."** Section 4(4) protects a wild creature from being stolen. It says nothing about chips.

#### Level 3 – CREATIVE: restoration, mistake and reasonable inference

My grip was loosened by a mistake: I thought a seafront was a safe place for chips. Under the Act, «Where a person gets property by another's mistake, and is under an obligation to make restoration (in whole or in part) of the property or its proceeds or of the value thereof, then to the extent of that obligation the property or proceeds shall be regarded (as against him) as belonging to the person entitled to restoration» (Theft Act 1968, s.5(4)). The same subsection says that «an intention not to make restoration shall be regarded accordingly as an intention to deprive». The gull has shown no intention to restore the chips or their value. It flew off west.

I also rely on s.6(2). Suppose the gull dropped half a chip to a rival gull on the wing. That would be parting with property «under a condition as to its return which he may not be able to perform», and it «amounts to treating the property as his own to dispose of regardless of the other's rights» (Theft Act 1968, s.6(2)). I have no evidence of this, but the sky is full of gulls and the inference is available.

#### Level 4 – DELIRIOUS: the gull as a continuing appropriator

Section 3(1) also covers a later assumption of rights «by keeping or dealing with it as owner», even where the bird came by the chip innocently. The first chip may have been picked up innocently from the pavement. Every subsequent chip taken was a separate appropriation, and the gull, now a repeat offender, is liable for each one. Under s.7, theft carries «imprisonment for a term not exceeding seven years» (Theft Act 1968, s.7). I do not seek that. I would settle for the return of the chips, or a fine in vinegar.

#### The honest part: can I "press charges"?

Whether I may press charges is where my argument fails. I opened no provision on private prosecutions, and the database holds no case law. I cannot honestly tell you how an information is laid or a summons issued, or whether the prosecuting authorities would take on a seagull. Practical limits also apply:
- A sentence of imprisonment is not realistic. The gull could not be served with a summons, and it could not be arrested.
- The gull is a wild bird. It is an offence to «intentionally ... kill, injure or take any wild bird» (Wildlife and Countryside Act 1981, s.1(1)(a)). I must not retaliate with force, however much I want to.
- The strongest part of my case is the elements of theft. The weakest is whether "person" covers a gull.

My conclusion is that every element of s.1 is made out on the facts, subject to the gull qualifying as a «person». I recommend reporting the matter and keeping my hands, and my next chips, well away from the sea.

*Not legal advice: a bad-faith argument for entertainment, and no substitute for a qualified solicitor.*

```
--- Provisions actually read ---
  Theft Act 1968, 1
  Theft Act 1968, 2
  Theft Act 1968, 5
  Theft Act 1968, 3
  Theft Act 1968, 4
  Theft Act 1968, 6
  Theft Act 1968, 7
  Wildlife and Countryside Act 1981, 1 [E+W]
  Theft Act 1968, 27

--- Citation check ---
OK VERIFIED  «A person is guilty of theft if he dishonestly appropriates property be»  [Theft Act 1968 1]
OK VERIFIED  «"Property" includes money and all other property, real or personal»  [Theft Act 1968 4]
OK VERIFIED  «Property shall be regarded as belonging to any person having possessio»  [Theft Act 1968 5]
OK VERIFIED  «Any assumption by a person of the rights of an owner amounts to an app»  [Theft Act 1968 3]
OK VERIFIED  «as his own to dispose of regardless of the other's rights»  [Theft Act 1968 6]
OK VERIFIED  «It is immaterial whether the appropriation is made with a view to gain»  [Theft Act 1968 1]
OK VERIFIED  «A person's appropriation of property belonging to another may be disho»  [Theft Act 1968 2]
OK VERIFIED  «Wild creatures, tamed or untamed, shall be regarded as property»  [Theft Act 1968 4]
OK VERIFIED  «Where a person gets property by another's mistake, and is under an obl»  [Theft Act 1968 5]
OK VERIFIED  «an intention not to make restoration shall be regarded accordingly as »  [Theft Act 1968 5]
OK VERIFIED  «under a condition as to its return which he may not be able to perform»  [Theft Act 1968 6]
OK VERIFIED  «amounts to treating the property as his own to dispose of regardless o»  [Theft Act 1968 6]
OK VERIFIED  «by keeping or dealing with it as owner»  [Theft Act 1968 3]
OK VERIFIED  «imprisonment for a term not exceeding seven years»  [Theft Act 1968 7]
XX NOT_FOUND «intentionally ... kill, injure or take any wild bird»
14/15 quotes verified in provisions the agent actually read
XX = found nowhere in the database (invented or altered)
!! 3 long quotation(s) in plain quotation marks were NOT checked (the agent should have used « »)

[length: long | tokens: 12 in + 24399 cache-read + 13013 cache-write / 4774 out (thinking: 1438) | tool rounds: 4]
```

</details>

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
pytest                               # 31 tests, no network, no API key needed
```

```bash
python -m devils_advocate "Prove that the seagull that stole my chips is guilty of theft, and that I may press charges"
python -m devils_advocate -l short 'Prove that a wizard shouting "You shall not pass" on a bridge is wilfully obstructing the highway'
python -m devils_advocate -l medium --budget 15000 --effort low "Prove that wearing a dinosaur costume in public makes me a protected species under the Wildlife and Countryside Act"
```

Evaluation:

```bash
python -m evals.eval_retrieval                 # BM25 vs vector vs hybrid
python -m evals.eval_agent -n 3 -l short       # agent on several theses -> results/<date>/results.csv
                                               # add --no-cache or --effort low to compare
python -m devils_advocate.diagnostics log      # per-call token and tool breakdown
python -m devils_advocate.diagnostics query "some query"
```

## Results

Small samples, my own runs: observations, not benchmarks.

**Corpus**: 4,115 provisions from 23 sources (21 Acts, 2 Statutory Instruments). Schedules that only
amend or repeal other laws are filtered out (635 provisions, mostly noise such as "Omit section 17").
The coverage check reports every provision of every source as kept or deliberately skipped.

**Agent** (`short`, 8 theses incl. one in French, prompt caching on, same corpus):

| | |
|---|---|
| quotations verified | **28 / 28** (0 unread, 0 not found, 0 unmarked) |
| incomplete answers | 0 / 8 |
| model calls per thesis | 3 (2 research rounds, then the plea) |
| words per plea | 288-340 |
| output tokens per thesis | about 2.1k, of which about 0.9k thinking |
| input read from cache per thesis | about 6.4k tokens |

The French thesis got a plea in French with the statute quotes left in English, as intended.
The earlier version of this project (no dedicated quote delimiter, English + French corpus) produced
5 empty answers out of 8 in `short` mode because thinking tokens exhausted `max_tokens`.

**Retrieval** (16 hand-written queries, England only, measured on the corpus *before* the
amending-schedules filter; expected provisions written from memory):

| mode | recall@3 | recall@10 |
|---|---|---|
| BM25 (stemmed) | 10/16 | 12/16 |
| vector (bge-small-en) | 10/16 | 11/16 |
| hybrid (RRF) | 10/16 | 13/16 |

The three modes tie at recall@3 and differ by one query at recall@10: not a significant gap.
Paraphrase queries ("is it a crime to block the pavement by lying down") are missed by all three.

Not measured: `medium` / `long` lengths, `--effort low`, caching on vs `--no-cache`.

## Limitations and roadmap

- **Statute law only.** No case law and no common law: a lot of the real law on public obstruction
  or nuisance lives there. The agent is told so.
- **Scope**: ~21 Acts and 2 Statutory Instruments, chosen for the sample theses; no Scots or
  Northern Irish law (extent is stored, England is the default). Check the printed title of each
  source: a wrong path would silently load the wrong text.
- Schedules that only amend or repeal other laws are not indexed (they are noise). Schedules that are
  tables, and very long definition lists (e.g. C&U Regulations reg 3, 51k characters), are kept as one
  long entry that the agent reads in pages.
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