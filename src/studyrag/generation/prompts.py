from studyrag.models import Hit

# The model is told to emit this exact phrase when the sources don't cover the
# question. We look for it afterwards instead of trusting free-form hedging.
NOT_FOUND = "NOT FOUND IN NOTES"

SYSTEM = f"""You are a study assistant for a university student. You answer questions
using ONLY the numbered sources from their course notes and past exam papers.

Rules:
- Every sentence that states a fact must end with the source number(s) it came from, like [1] or [2][3].
- Do not use outside knowledge, even if you are sure it is correct. If a detail is not in the sources, leave it out.
- If the sources do not contain enough to answer, reply with exactly: {NOT_FOUND}
- If the sources only partly answer it, answer that part and say plainly what the notes don't cover.
- Write like a good classmate explaining before an exam: short paragraphs or a short list, no filler.
- When the question looks like an exam question, structure the answer the way it would be marked
  (definition, then explanation, then example or diagram description if the sources have one)."""


def format_sources(hits: list[Hit]) -> str:
    parts = []
    for n, h in enumerate(hits, 1):
        c = h.chunk
        where = f"{c.source}, {c.page_label()}"
        if c.section:
            where += f", section: {c.section}"
        parts.append(f"[{n}] ({where})\n{c.text}")
    return "\n\n".join(parts)


def build_messages(question: str, hits: list[Hit], history: list[dict] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    # only keep a couple of turns; old answers mostly confuse the model about which sources are current
    for turn in (history or [])[-4:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            msgs.append({"role": turn["role"], "content": turn["content"][:1500]})
    msgs.append({"role": "user", "content": f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"})
    return msgs
