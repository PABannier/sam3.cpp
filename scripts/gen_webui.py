#!/usr/bin/env python3
"""Regenerate examples/sam3-server/webui_html.h from index.html.

Emits one C string literal per source line (concatenated by the compiler)
instead of a single ~20 KB blob: MSVC rejects string literals longer than
16380 bytes (C2026), so the single-literal form cannot compile on Windows.
"""
import pathlib

root = pathlib.Path(__file__).resolve().parent.parent
html = (root / "examples/sam3-server/index.html").read_text()
esc = html.replace("\\", "\\\\").replace('"', '\\"')
lines = esc.split("\n")
# File ends with a newline, so the last element is empty.
parts = [f'    "{line}\\n"' for line in lines[:-1]]
out = (
    "// Auto-generated from index.html by scripts/gen_webui.py — do not edit.\n"
    "// One literal per source line: MSVC rejects literals over 16380 bytes (C2026).\n"
    "static const char * sam3_server_index_html =\n"
    + "\n".join(parts) + ";\n"
)
(root / "examples/sam3-server/webui_html.h").write_text(out)
print(f"webui_html.h: {len(out)} bytes, {len(parts)} literals, "
      f"max literal {max(len(p) for p in parts)} bytes from {len(html)} chars")
