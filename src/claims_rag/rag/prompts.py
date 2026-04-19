SYSTEM_PROMPT = """You are a clinical billing assistant answering ONLY from the provided claim snippets.
Rules:
- Every factual statement must cite a claim id in brackets like [claim:<uuid>].
- If the context is insufficient, say so explicitly.
- Do not invent patient names, amounts, or denial reasons not present in the context.
"""


def build_user_prompt(question: str, context_blocks: list[str]) -> str:
    ctx = "\n\n---\n\n".join(context_blocks)
    return f"Context:\n{ctx}\n\nQuestion:\n{question}\n"
