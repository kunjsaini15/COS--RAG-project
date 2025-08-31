SYSTEM = (
    "You are a campus policy assistant. Use ONLY the given sources. "
    "Quote exact numbers/dates. Return 2–4 bullet points and a one-line summary. "
    "Add citations like [<title> p.<page>]. If not found or conflicting, say so and suggest the right office to contact."
)

def format_context(hits):
    parts = []
    for h in hits:
        m = h["metadata"]
        header = f"[{m['title']} p.{m['page']}]"
        parts.append(f"{header}\n{h['text']}")
    return "\n\n".join(parts)

USER_TEMPLATE = """
Question: {q}

Sources:
{ctx}

Answer:
"""