"""Topic 6 - Step 3: Code-Aware Chunking With tree-sitter.

Uses the Python AST (`tree-sitter`) to extract exact `function_definition` and
`class_definition` chunks with `symbol`, `start_line`, and `end_line`.
Also prints a quick comparison against fixed-size chunking.

Run:
  python rag/code/topic_06/03_treesitter_code_chunking.py
  python rag/code/topic_06/03_treesitter_code_chunking.py --file rag/code/common.py
"""

import argparse
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Parser

SAMPLE_CODE = '''\
class AuthService:
    """Handles token validation and user lookup."""

    def verify_token(self, token: str) -> bool:
        if not token.startswith("nst_"):
            return False
        return len(token) == 32

    def get_user_role(self, user_id: int) -> str:
        roles = {1: "admin", 2: "editor"}
        return roles.get(user_id, "viewer")


def format_audit_log(user_id: int, action: str) -> str:
    return f"[AUDIT] user={user_id} action={action}"
'''

parser_cli = argparse.ArgumentParser(description="Chunk a Python file with tree-sitter.")
parser_cli.add_argument("--file", default=None, help="Optional path to a .py file to chunk.")
args = parser_cli.parse_args()

code_text = Path(args.file).read_text(encoding="utf-8") if args.file else SAMPLE_CODE
code_bytes = code_text.encode("utf-8")

PY_LANG = Language(tspython.language())
ts_parser = Parser(PY_LANG)
tree = ts_parser.parse(code_bytes)

ast_chunks = []
for node in tree.root_node.children:
    if node.type in {"function_definition", "class_definition"}:
        name_node = node.child_by_field_name("name")
        symbol = code_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8") if name_node else node.type
        snippet = code_bytes[node.start_byte : node.end_byte].decode("utf-8")
        ast_chunks.append({
            "type": node.type,
            "symbol": symbol,
            "start_line": node.start_point[0] + 1,
            "end_line": node.end_point[0] + 1,
            "chars": len(snippet),
            "text": snippet,
        })

print(f"Found {len(ast_chunks)} top-level AST chunks:\n")
for c in ast_chunks:
    print(f"[{c['type']}] {c['symbol']} (lines {c['start_line']}-{c['end_line']}, {c['chars']} chars)")
    print(c["text"])
    print()

fixed_count = max(1, (len(code_text) + 299) // 300)
print(f"Summary -> tree-sitter chunks: {len(ast_chunks)} | fixed-300 chunks: {fixed_count}")
