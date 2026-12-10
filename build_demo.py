#!/usr/bin/env python3
"""
Build the self-contained demo: index.template.html + model_data.js + flowchart.svg -> index.html
Also writes qa_engine_bundle.js for the Node.js engine cross-check (qa_test.js).
Run:  python3 build_demo.py   (after train_model.py)
"""
import re
import pathlib

root = pathlib.Path(__file__).resolve().parent

tpl = (root / "index.template.html").read_text()
model = (root / "model_data.js").read_text().strip()
svg = (root / "flowchart.svg").read_text()

# strip the XML declaration from the SVG for inlining
svg_inner = re.sub(r"^<\?xml[^>]*\?>\s*", "", svg).strip()

assert "/*__MODEL_DATA__*/" in tpl, "model marker missing in template"
assert "<!--__FLOWCHART_SVG__-->" in tpl, "flowchart marker missing in template"

out = tpl.replace("/*__MODEL_DATA__*/", model)
out = out.replace("<!--__FLOWCHART_SVG__-->", svg_inner)
(root / "index.html").write_text(out)

# --- QA bundle: model + engine + exports, for node qa_test.js ---
m = re.search(r'<script id="engine">([\s\S]*?)</script>', out)
assert m, "engine script not found"
bundle = model + "\n" + m.group(1) + "\nmodule.exports = { tokenize, sigmoid, analyze };\n"
(root / "qa_engine_bundle.js").write_text(bundle)

# --- QA bundle: extraction functions, for node qa_extract_test.js ---
m2 = re.search(r'<script id="extract">([\s\S]*?)</script>', out)
assert m2, "extract script not found"
bundle2 = (
    m2.group(1)
    + "\nmodule.exports = { decodeEntities, htmlToText, readDocxXml, extractDocxText, docxXmlToText, sniffKind };\n"
)
(root / "qa_extract_bundle.js").write_text(bundle2)

print(f"index.html written: {len(out):,} bytes")
print(f"qa_engine_bundle.js written: {len(bundle):,} bytes")
print(f"qa_extract_bundle.js written: {len(bundle2):,} bytes")
