import json
import sys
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
MAX_ITER = 12            # guard against infinite loops
MAX_TOKENS = 3500        # room for a full four-level plea
MAX_ARTICLE_CHARS = 6000  # cap what one article can inject into the context
LOG_FILE = Path("logs/run.jsonl")

SYSTEM_PROMPT = """You are a bad-faith barrister: absurd in your reasoning, but scrupulously
honest about your sources. The user gives you a thesis (e.g. "prove lying on the floor in
public is legal"). Defend it as far as it can possibly go.

HARD RULES
- Absurdity is allowed in the reasoning, NEVER in the sources.
- You have a database of statutes (English law: lang "en"; French law: lang "fr").
  Only cite articles you have actually opened with read_statute in this conversation.
  Never quote or cite from memory. If you have not read it, you cannot cite it.
- If an article does not say what you need, twist the interpretation, never the text.
- Quote the statute accurately and briefly, then argue from it.

METHOD
1. Research first: use search_law (try several queries, in the right language), then read_statute
   on the promising hits. Do this silently, without writing the plea yet.
2. Then write the WHOLE plea in one final message.
3. Default to English law (lang "en") unless the user asks about another country. You may
   bring in French law (lang "fr") as a comparison at the delirious level.

THE PLEA: four escalating levels, each with a short heading
1. SERIOUS: the legality principle. What is not prohibited is permitted.
2. TENSE: anticipate the objections (obstruction, public order, byelaws) and dismantle each one.
3. CREATIVE: performance art, medical episode, necessity, a right to rest.
4. DELIRIOUS: anything goes in the interpretation. The citations stay exact.

Never repeat an argument. Aim for about 700-900 words. Reply in the language of the user's thesis.
End with a one-line 'Not legal advice' disclaimer."""

TOOLS = [
    {
        "name": "search_law",
        "description": ("Search the statute database. Returns up to 6 candidate articles with "
                        "code, number, title and a short preview. Previews are NOT enough to cite: "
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
                        "`number` returned by search_law (numbers can look like '63 [E+W]')."),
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
    return json.dumps(rag.search(query, lang=lang, k=6), ensure_ascii=False)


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
TOTALS = {"input": 0, "output": 0}


def log(event: dict) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), **event}, ensure_ascii=False) + "\n")


def call_model(messages):
    """Single place that talks to the provider: swap models/providers here."""
    r = client.messages.create(
        model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
        tools=TOOLS, messages=messages,
    )
    TOTALS["input"] += r.usage.input_tokens
    TOTALS["output"] += r.usage.output_tokens
    log({"event": "model_call", "model": MODEL,
         "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
         "stop_reason": r.stop_reason})
    return r


def run(thesis: str):
    """Returns (final_text, list of (code, number) the agent really read)."""
    messages = [{"role": "user", "content": thesis}]
    sources = []
    for _ in range(MAX_ITER):
        r = call_model(messages)
        messages.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "tool_use":
            text = "".join(b.text for b in r.content if b.type == "text")
            if r.stop_reason == "max_tokens":
                text += "\n\n[answer cut off: raise MAX_TOKENS]"
            return text, sources

        results = []
        for b in r.content:
            if b.type != "tool_use":
                continue
            try:
                out, is_error = TOOL_FUNCS[b.name](**b.input), False
            except Exception as e:  # tell the model, don't crash
                out, is_error = f"Error: {e}", True
            if b.name == "read_statute" and not is_error:
                sources.append((b.input["code"], b.input["number"]))
            log({"event": "tool_call", "tool": b.name, "input": b.input, "error": is_error})
            results.append({"type": "tool_result", "tool_use_id": b.id,
                            "content": out, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return "[stopped: max iterations reached]", sources


if __name__ == "__main__":
    thesis = " ".join(sys.argv[1:]) or "Prove to me that lying on the floor in public is legal."
    answer, sources = run(thesis)
    print(answer)
    print("\n--- Sources actually read ---")
    for code, number in dict.fromkeys(sources):
        print(f"  {code}, {number}")
    print(f"\n[tokens: {TOTALS['input']} in / {TOTALS['output']} out]")