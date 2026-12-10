#!/usr/bin/env python3
"""Create a tiny real .docx (ZIP) fixture + expected text for the Node extractor QA."""
import pathlib
import zipfile

root = pathlib.Path(__file__).resolve().parent
qa = root / "qa_files"
qa.mkdir(exist_ok=True)

DOC_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body>
<w:p><w:r><w:t>Scholarship Application</w:t></w:r></w:p>
<w:p><w:r><w:t xml:space="preserve">I am a student at a rural public school &amp; I score 3.8 GPA.</w:t></w:r></w:p>
<w:p><w:r><w:t>They said &quot;accept&quot; — score &lt; 4.0.</w:t></w:r></w:p>
<w:p><w:r><w:t>A</w:t><w:tab/><w:t>B</w:t><w:br/><w:t>C</w:t></w:r></w:p>
</w:body>
</w:document>
"""

EXPECTED = (
    "Scholarship Application\n"
    "I am a student at a rural public school & I score 3.8 GPA.\n"
    'They said "accept" — score < 4.0.\n'
    "A\tB\nC"
)

CONTENT_TYPES = '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>'


def write_docx(path, compression):
    with zipfile.ZipFile(path, "w", compression) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("word/document.xml", DOC_XML)


write_docx(qa / "sample.docx", zipfile.ZIP_DEFLATED)   # method 8 (deflate)
write_docx(qa / "sample_stored.docx", zipfile.ZIP_STORED)  # method 0 (stored)
(qa / "expected.txt").write_text(EXPECTED)
print(f"fixtures written to {qa}")
