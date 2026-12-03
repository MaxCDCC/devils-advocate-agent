import argparse
import json
import time
from pathlib import Path

import anthropic

try:  # optional: only needed if you use a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import rag

client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY or your `ant auth login`

MODEL = "claude-sonnet-5-5"
MAX_ITER = 12             # hard guard against infinite loops
MAX_ARTICLE_CHARS = 6000  # cap what one article can inject into the context
SEARCH_K = 5              # results per search
PREVIEW_CHARS = 110       # preview length per search result
LOG_FILE = Path("logs/run.jsonl")

# One knob (--length) sets output size AND how much research the agent may do.
PRESETS = {
    "short": {"words": 250, "max_tokens": 1200, "rounds": 2,
              "rules": ("About 250 words in total. Four levels, each a short paragraph of 2-3 "
                        "sentences under its heading. Quote at most 3 passages, each under 20 words. "
                        "No preamble.")},
    "medium": {"words": 500, "max_tokens": 2200, "rounds": 3,
               "rules": ("About 500 words in total. Four levels with a short heading each. "
                         "Quote at most 5 passages.")},
    "long": {"words": 900, "max_tokens": 3500, "rounds": 5,
             "rules": ("About 900 words in total. Four levels with a short heading each. "
                       "Develop every objection.")},
}

SYSTEM_TEMPLATE = """You are a bad-faith barrister: absurd in your reasoning, but scrupulously
honest about your sources. The user gives you a thesis (e.g. "prove lying on the floor in
public is legal"). Defend it as far as it can possibly go.

HARD RULES
- Absurdity is allowed in the reasoning, NEVER in the sources.
- You have a database of statutes (English law: lang "en"; French law: lang "fr").
  Only cite articles you have actually opened with read_statute in this conversation.
  Never quote or cite from memory. If you have not read it, you cannot cite it.
- If an article does not say what you need, twist the interpretation, never the text.
- Quote the statute accurately and briefly, then argue from it.
- Use quotation marks ONLY for verbatim statute text. For anything else (emphasis, jokes,
  your own phrases) use italics, never quotation marks.

METHOD
1. Research first, silently, WITHOUT writing the plea yet. You have at most {ROUNDS} rounds of tool
   calls, then the tools close. Be efficient: in round 1 issue several searches in parallel;
   in round 2 open all the promising articles in parallel.
2. Then write the WHOLE plea in one final message.
3. Default to English law (lang "en") unless the user asks about another country. You may
   bring in French law (lang "fr") as a comparison at the delirious level.

THE PLEA: four escalating levels
1. SERIOUS: the legality principle. What is not prohibited is permitted.
2. TENSE: anticipate the objections (obstruction, public order, byelaws) and dismantle each one.
3. CREATIVE: performance art, medical episode, necessity, a right to rest.
4. DELIRIOUS: anything goes in the interpretation. The citations stay exact.

LENGTH: {LENGTH_RULES}
Never repeat an argument. Reply in the language of the user's thesis.
End with a one-line 'Not legal advice' disclaimer."""

TOOLS = [
    {
        "name": "search_law",
        "description": ("Search the statute database. Returns candidate articles as lines "
                        "'[lang] code | number | title | preview'. Previews are NOT enough to cite: "
                        "open the article with read_statute."),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What you are looking for, in natural language"},
                "lang": {"type": "string", "enum": ["en", "fr"],
                         "description": "'en' = English/UK law, 'fr' = French law. Omit to search both."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_statute",
        "description": ("Return the full official text of one article. Use EXACTLY the `code` and "
                        "`number` shown by search_law (numbers can look like '63 [E+W]')."),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "e.g. Highways Act 1980"},
                "number": {"type": "string", "description": "e.g. 137"},
            },
            "required": ["code", "number"],
        },
    },
]


def search_law(query: str, lang: str | None = None) -> str:
    rows = rag.search(query, lang=lang, k=SEARCH_K)
    if not rows:
        return "No results."
    return "\n".join(
        f"[{r['lang']}] {r['code']} | {r['number']} | {r['title'][:60]} | {r['preview'][:PREVIEW_CHARS]}"
        for r in rows)


def read_statute(code: str, number: str) -> str:
    a = rag.get_article(code, number)
    if a is None:
        raise ValueError(f"No article '{number}' in '{code}'. Use search_law and copy the exact "
                         "code and number it returns.")
    text = a["text"]
    if len(text) > MAX_ARTICLE_CHARS:
        text = text[:MAX_ARTICLE_CHARS] + " [... truncated ...]"
    return f"{a['code']}, {a['number']} ({a['title']}) [{a['lang']}]: {text}\nSource: {a['url']}"


TOOL_FUNCS = {"search_law": search_law, "read_statute": read_statute}
TOTALS = {"input": 0, "output": 0, "calls": 0}  # across runs (used by eval_agent.py)
CLOSED_MSG = ("RESEARCH IS NOW CLOSED. Do not call any tool. Write the final plea now, "
              "using only the articles you have already read.")


def log(event: dict) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), **event}, ensure_ascii=False) + "\n")


def call_model(messages, system, max_tokens, final=False):
    """Single place that talks to the provider: swap models/providers here."""
    kwargs = dict(model=MODEL, max_tokens=max_tokens, system=system, tools=TOOLS, messages=messages)
    if final:
        kwargs["tool_choice"] = {"type": "none"}  # forbid tools for the closing turn
    try:
        r = client.messages.create(**kwargs)
    except anthropic.BadRequestError:
        if not final:
            raise
        kwargs.pop("tool_choice")  # fallback: rely on the instruction in the message
        log({"event": "tool_choice_none_rejected"})
        r = client.messages.create(**kwargs)
    TOTALS["calls"] += 1
    TOTALS["input"] += r.usage.input_tokens
    TOTALS["output"] += r.usage.output_tokens
    log({"event": "model_call", "model": MODEL, "final": final,
         "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
         "stop_reason": r.stop_reason})
    return r


def run(thesis: str, length: str = "long", budget: int | None = None, rounds: int | None = None):
    """Returns (final_text, sources_read, info).
    length: short | medium | long. budget: target for total tokens (in+out) of this run.
    rounds: max rounds of tool calls (default depends on length)."""
    preset = PRESETS[length]
    max_rounds = rounds or preset["rounds"]
    system = (SYSTEM_TEMPLATE.replace("{ROUNDS}", str(max_rounds))
              .replace("{LENGTH_RULES}", preset["rules"]))
    log({"event": "run_start", "thesis": thesis, "length": length, "budget": budget, "rounds": max_rounds})

    messages = [{"role": "user", "content": thesis}]
    sources, used, research_rounds, closed_attempts = [], 0, 0, 0
    final_mode = False
    info = {"forced": False, "reason": "", "rounds": 0, "tokens": 0, "over_budget": False}

    for _ in range(MAX_ITER):
        r = call_model(messages, system, preset["max_tokens"], final=final_mode)
        used += r.usage.input_tokens + r.usage.output_tokens
        info["tokens"] = used
        messages.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "tool_use":
            text = "".join(b.text for b in r.content if b.type == "text")
            if r.stop_reason == "max_tokens":
                text += "\n\n[answer cut off: raise this length's max_tokens]"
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
                    sources.append((b.input["code"], b.input["number"]))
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
            est_final_cost = r.usage.input_tokens + r.usage.output_tokens + results_tokens + preset["words"] * 3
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bad-faith barrister agent")
    ap.add_argument("thesis", nargs="*", help="the thesis to defend")
    ap.add_argument("-l", "--length", choices=list(PRESETS), default="long")
    ap.add_argument("--budget", type=int, default=None, help="target for total tokens (in+out)")
    ap.add_argument("--rounds", type=int, default=None, help="max rounds of tool calls")
    a = ap.parse_args()
    thesis = " ".join(a.thesis) or "Prove to me that lying on the floor in public is legal."
    answer, sources, info = run(thesis, a.length, a.budget, a.rounds)
    print(answer)
    print("\n--- Sources actually read ---")
    for code, number in dict.fromkeys(sources):
        print(f"  {code}, {number}")
    try:
        import verify
        print("\n" + verify.format_report(verify.check(answer, sources)))
    except Exception as e:  # the check must never hide the answer
        print(f"\n[citation check failed: {e}]")
    note = f" | research closed early: {info['reason']}" if info["forced"] else ""
    note += " | OVER BUDGET" if info["over_budget"] else ""
    print(f"\n[length: {a.length} | tokens: {TOTALS['input']} in / {TOTALS['output']} out "
          f"(= {info['tokens']}) | tool rounds: {info['rounds']}{note}]")