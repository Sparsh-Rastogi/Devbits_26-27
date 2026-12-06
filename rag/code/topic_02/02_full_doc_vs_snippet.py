"""Topic 2 - Step 2: Full Document vs. Relevant Snippet Only.

Now we give the LLM our fictional company policy in two ways:
  1. Stuff ALL sections into the prompt
  2. Inject ONLY the relevant snippet (what a RAG retriever gives you)

Notice both get the right answer, but compare the `prompt_tokens`!

Run:
  python rag/code/topic_02/02_full_doc_vs_snippet.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_usage

POLICY_SECTIONS = {
    "pto": (
        "Section 1 (PTO): Full-time engineers get 22 PTO days/year. Up to 7 unused days "
        "roll over if submitted before Dec 10. After 4 years, engineers earn a 3-week paid "
        "Deep Work Sabbatical (approval code: NSTAR-SAB-4)."
    ),
    "incident": (
        "Section 2 (Incidents): On-call engineers get $175/week. Sev-1 incidents must be "
        "paged in #incident-bridge-alpha within 8 minutes, with a postmortem in LedgerOps "
        "within 36 hours."
    ),
    "hardware": (
        "Section 3 (Hardware): New hires receive a $1,150 desk stipend plus $60/month in "
        "local GPU credits (tag: DEV-GPU-60), expiring each quarter."
    ),
}

QUESTION = (
    "At Northstar Cloud Systems, how many unused PTO days roll over, "
    "what is the carryover deadline, and what is the sabbatical approval code?"
)

# Mode A: Entire policy document
full_document = "\n\n".join(POLICY_SECTIONS.values())

# Mode B: Only the relevant snippet (try swapping 'pto' for 'hardware' to see bad retrieval!)
relevant_snippet = POLICY_SECTIONS["pto"]

system_prompt = "Answer using ONLY the policy text below. If the answer isn't there, say 'I don't know.'"

for label, context in [("Full Document", full_document), ("Snippet Only", relevant_snippet)]:
    res = chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Policy:\n{context}\n\nQuestion: {QUESTION}"},
        ],
        model="fast",
        temperature=0.0,
    )
    print(f"\n=== {label} ===")
    print(res.content.strip())
    print_usage(res, label)
