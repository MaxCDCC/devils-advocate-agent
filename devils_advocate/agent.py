"""The bad-faith barrister: a hand-written tool loop on the Anthropic SDK (no framework)."""
import argparse
import json
import os
import time

import anthropic

from . import config, rag

MODEL = config.MODEL
MAX_ITER = 12             # hard guard against infinite loops
MAX_READ_CHARS = 6000     # per read_statute call (longer provisions are read in pages)
SEARCH_K = 5              # results per search
PREVIEW_CHARS = 110       # preview length per search result
LOG_FILE = config.LOGS / "run.jsonl"
CACHE = {"type": "ephemeral"}
CACHE_ENABLED = os.getenv("DA_CACHE", "1") != "0"   # --no-cache: to measure what caching saves

# One knob (--length) sets output size AND how much research the agent may do.
PRESETS = {
    "short": {"words": 250, "max_tokens": 4000, "out_est": 1200, "rounds": 2,
              "rules": ("About 250 words in total. Four levels, each a short paragraph of 2-3 "
                        "sentences under its heading. Quote at most 3 passages, each under 20 words. "
                        "No preamble.")},
    "medium": {"words": 500, "max_tokens": 5000, "out_est": 2200, "rounds": 3,
               "rules": ("About 500 words in total. Four levels with a short heading each. "
                         "Quote at most 5 passages.")},
    "long": {"words": 900, "max_tokens": 7000, "out_est": 2700, "rounds": 5,
             "rules": ("About 900 words in total. Four levels with a short heading each. "
                       "Develop every objection.")},
}

SYSTEM_TEMPLATE = """You are a bad-faith barrister: absurd in your reasoning, but scrupulously
honest about your sources. The user gives you a thesis (e.g. "prove lying on the floor in
public is legal"). Defend it as far as it can possibly go.

HARD RULES
- Absurdity is allowed in the reasoning, NEVER in the sources.
- Your database holds UK legislation only: Acts and some Statutory Instruments. No case law,
  no common law. By default it shows provisions that apply in England; each result shows its
  extent. Do not cite cases or books: if the argument needs them, say the database has none.
- Only cite provisions you have actually opened with read_statute in this conversation.
  Never quote or cite from memory. If you have not read it, you cannot cite it.
- Put verbatim statute text between « and » and NOWHERE else. Quote it exactly, briefly, in its
  original English wording, then argue from it. For anything else (emphasis, jokes, your own
  phrases, scare quotes) use italics: never quotation marks, never « ».
- After each quote say where it comes from, e.g. (Highways Act 1980, s.137).
- If a provision does not say what you need, twist the interpretation, never the text.
- If the database lacks what you need, say so in one sentence rather than inventing.

METHOD
1. Research first, silently, WITHOUT writing the plea yet. You have at most {ROUNDS} rounds of tool
   calls, then the tools close. Be efficient: in round 1 issue several searches in parallel;
   in round 2 open all the promising provisions in parallel.
2. Then write the WHOLE plea in one final message.

THE PLEA: four escalating levels
1. SERIOUS: the legality principle. What is not prohibited is permitted.
2. TENSE: anticipate the objections (obstruction, public order, byelaws) and dismantle each one.
3. CREATIVE: performance art, medical episode, necessity, a right to rest.
4. DELIRIOUS: anything goes in the interpretation. The citations stay exact.

LENGTH: {LENGTH_RULES}
Never repeat an argument. Write everything, headings included, in the language of the user's
thesis and never mix languages (only the « » quotes stay in English).
End with a one-line 'Not legal advice' disclaimer."""

TOOLS = [
    {
        "name": "search_law",
        "description": ("Search the UK statute database. Returns candidate provisions as lines "
                        "'id | code | number | extent | title | preview'. Previews are NOT enough to "
                        "cite: open the provision with read_statute."),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string",
                                     "description": "What you are looking for, in natural language"}},
            "required": ["query"],
        },
    },
    {
        "name": "read_statute",
        "description": ("Return the official text of one provision. Use EXACTLY the `id` returned by "
                        "search_law. Long provisions are read in pages: pass `offset` to continue."),
        "input_schema": {
            "type": "object",
            "properties": {"id": {"type": "string", "description": "e.g. uk-ukpga-1980-66-137"},
                           "offset": {"type": "integer", "description": "start position (default 0)"}},
            "required": ["id"],
        },
    },
]


def search_law(query: str) -> str:
    rows = rag.search(query, k=SEARCH_K)
    if not rows:
        return "No results."
    return "\n".join(
        f"{r['id']} | {r['code']} | {r['number']} | {r['extent'] or 'UK'} | {r['title'][:60]} | "
        f"{r['preview'][:PREVIEW_CHARS]}" for r in rows)


def read_statute(id: str, offset: int = 0) -> str:  # noqa: A002 (name fixed by the tool schema)
    a = rag.get_by_id(id)
    if a is None:
        raise ValueError(f"No provision with id '{id}'. Copy the id exactly as search_law returns it.")
    text, offset = a["text"], max(0, int(offset or 0))
    page = text[offset:offset + MAX_READ_CHARS]
    more = len(text) - offset - len(page)
    tail = f" [... {more} more characters: call read_statute again with offset={offset + len(page)}]" if more > 0 else ""
    return (f"{a['code']}, {a['number']} ({a['title']}) [extent: {a['extent'] or 'UK'}]: "
            f"{page}{tail}\nSource: {a['url']}")


TOOL_FUNCS = {"search_law": search_law, "read_statute": read_statute}
TOTALS = {"input": 0, "output": 0, "calls": 0, "thinking": 0, "cache_read": 0, "cache_write": 0}
CLOSED_MSG = ("RESEARCH IS NOW CLOSED. Do not call any tool. Write the final plea now, "
              "using only the provisions you have already read.")
_client = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:  # lazy: importing this module must not require an API key
        _client = anthropic.Anthropic()  # ANTHROPIC_API_KEY (or .env, or `ant auth login`)
    return _client


def thinking_tokens(usage) -> int:
    """Tokens spent on internal reasoning (billed as output), or 0 if the API does not report them."""
    d = getattr(usage, "output_tokens_details", None)
    if isinstance(d, dict):
        return d.get("thinking_tokens") or 0
    return getattr(d, "thinking_tokens", 0) or 0


def input_total(usage) -> int:
    """All input tokens: uncached + read from cache + written to cache."""
    return (usage.input_tokens + (getattr(usage, "cache_read_input_tokens", 0) or 0)
            + (getattr(usage, "cache_creation_input_tokens", 0) or 0))


def log(event: dict) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), **event}, ensure_ascii=False) + "\n")


def mark_cache(messages: list) -> None:
    """Prompt caching: keep ONE breakpoint, on the last user block (the whole conversation so far
    is re-sent on every turn, so this is where the input tokens go)."""
    for m in messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if isinstance(b, dict):
                    b.pop("cache_control", None)
    last = messages[-1]
    if last["role"] != "user":
        return
    if isinstance(last["content"], str):
        last["content"] = [{"type": "text", "text": last["content"]}]
    last["content"][-1]["cache_control"] = CACHE


def call_model(messages, system, max_tokens, final=False, effort=None):
    """Single place that talks to the provider: swap models/providers here."""
    if CACHE_ENABLED:
        mark_cache(messages)
    kwargs = dict(model=MODEL, max_tokens=max_tokens, tools=TOOLS, messages=messages,
                  system=[{"type": "text", "text": system, **({"cache_control": CACHE} if CACHE_ENABLED else {})}])
    optional = []
    if final:
        kwargs["tool_choice"] = {"type": "none"}  # forbid tools for the closing turn
        optional.append("tool_choice")
    if effort:  # soft control of how much the model thinks (output_config.effort)
        kwargs["extra_body"] = {"output_config": {"effort": effort}}
        optional.append("extra_body")
    client = get_client()
    try:
        r = client.messages.create(**kwargs)
    except anthropic.BadRequestError:
        if not optional:
            raise
        for k in optional:  # fallback: drop the optional parameters and rely on the prompt
            kwargs.pop(k)
        log({"event": "optional_params_rejected", "params": optional})
        r = client.messages.create(**kwargs)
    u = r.usage
    think = thinking_tokens(u)
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    TOTALS["calls"] += 1
    TOTALS["input"] += u.input_tokens
    TOTALS["output"] += u.output_tokens
    TOTALS["thinking"] += think
    TOTALS["cache_read"] += cr
    TOTALS["cache_write"] += cw
    log({"event": "model_call", "model": MODEL, "final": final, "effort": effort,
         "input_tokens": u.input_tokens, "cache_read": cr, "cache_write": cw,
         "output_tokens": u.output_tokens, "thinking_tokens": think,
         "blocks": [b.type for b in r.content], "stop_reason": r.stop_reason})
    return r


def run(thesis: str, length: str = "long", budget: int | None = None, rounds: int | None = None,
        effort: str | None = None):
    """Returns (final_text, source_ids_read, info).
    length: short | medium | long. budget: target for total tokens (in+out) of this run.
    rounds: max rounds of tool calls (default depends on length)."""
    preset = PRESETS[length]
    max_rounds = rounds or preset["rounds"]
    system = (SYSTEM_TEMPLATE.replace("{ROUNDS}", str(max_rounds))
              .replace("{LENGTH_RULES}", preset["rules"]))
    log({"event": "run_start", "thesis": thesis, "length": length, "budget": budget,
         "rounds": max_rounds, "effort": effort})

    messages = [{"role": "user", "content": thesis}]
    sources, used, research_rounds, closed_attempts = [], 0, 0, 0
    final_mode = False
    info = {"forced": False, "reason": "", "rounds": 0, "tokens": 0, "thinking": 0, "over_budget": False}

    for _ in range(MAX_ITER):
        r = call_model(messages, system, preset["max_tokens"], final=final_mode, effort=effort)
        used += input_total(r.usage) + r.usage.output_tokens
        info["tokens"] = used
        info["thinking"] += thinking_tokens(r.usage)
        messages.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "tool_use":
            text = "".join(b.text for b in r.content if b.type == "text")
            if r.stop_reason == "max_tokens":
                if text.strip():
                    text += "\n\n[answer cut off: raise this length's max_tokens]"
                else:
                    text = ("[no text: the whole max_tokens budget went into thinking. "
                            "Raise max_tokens or use --effort low]")
            info["over_budget"] = bool(budget and used > budget)
            return text, sources, info

        results = []
        for b in r.content:
            if b.type != "tool_use":
                continue
            if final_mode:  # the model ignored the closure: refuse, don't execute
                out, is_error = "Research is closed. Write the plea now.", True
            else:
                try:
                    out, is_error = TOOL_FUNCS[b.name](**b.input), False
                except Exception as e:  # tell the model, don't crash
                    out, is_error = f"Error: {e}", True
                if b.name == "read_statute" and not is_error:
                    sources.append(b.input["id"])
            log({"event": "tool_call", "tool": b.name, "input": b.input, "error": is_error})
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": is_error})

        if final_mode:
            closed_attempts += 1
            if closed_attempts >= 2:
                info["over_budget"] = bool(budget and used > budget)
                return "[stopped: the model kept calling tools after research was closed]", sources, info
        else:
            research_rounds += 1
            info["rounds"] = research_rounds
            # Next call would resend: this call's input + its output + the new tool results.
            results_tokens = sum(len(x["content"]) for x in results) / 3.5
            est_final_cost = input_total(r.usage) + r.usage.output_tokens + results_tokens + preset["out_est"]
            reason = ""
            if research_rounds >= max_rounds:
                reason = f"round limit ({max_rounds})"
            elif budget and used + est_final_cost > budget:
                reason = f"token budget ({budget})"
            if reason:
                final_mode = True
                info.update(forced=True, reason=reason)
                results.append({"type": "text", "text": CLOSED_MSG})
        messages.append({"role": "user", "content": results})
    return "[stopped: max iterations reached]", sources, info


def main():
    ap = argparse.ArgumentParser(prog="python -m devils_advocate", description="Bad-faith barrister agent")
    ap.add_argument("thesis", nargs="*", help="the thesis to defend")
    ap.add_argument("-l", "--length", choices=list(PRESETS), default="long")
    ap.add_argument("--budget", type=int, default=None, help="target for total tokens (in+out)")
    ap.add_argument("--rounds", type=int, default=None, help="max rounds of tool calls")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default=None,
                    help="how much the model thinks (lower = fewer tokens)")
    ap.add_argument("--no-cache", action="store_true", help="disable prompt caching (for comparison)")
    a = ap.parse_args()
    global CACHE_ENABLED
    CACHE_ENABLED = CACHE_ENABLED and not a.no_cache
    thesis = " ".join(a.thesis) or "Prove to me that lying on the floor in public is legal."
    answer, sources, info = run(thesis, a.length, a.budget, a.rounds, a.effort)
    print(answer)
    print("\n--- Provisions actually read ---")
    for aid in dict.fromkeys(sources):
        art = rag.get_by_id(aid)
        print(f"  {art['code']}, {art['number']}" if art else f"  {aid}")
    try:
        from . import verify
        print("\n" + verify.format_report(verify.check(answer, sources),
                                          len(verify.extract_unmarked(answer))))
    except Exception as e:  # the check must never hide the answer
        print(f"\n[citation check failed: {e}]")
    note = f" | research closed early: {info['reason']}" if info["forced"] else ""
    note += " | OVER BUDGET" if info["over_budget"] else ""
    print(f"\n[length: {a.length} | tokens: {TOTALS['input']} in + {TOTALS['cache_read']} cache-read "
          f"+ {TOTALS['cache_write']} cache-write / {TOTALS['output']} out "
          f"(thinking: {info['thinking']}) | tool rounds: {info['rounds']}{note}]")


if __name__ == "__main__":
    main()
