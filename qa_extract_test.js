// Cross-check: the file-extraction functions in the demo must work correctly.
// Run:  node qa_extract_test.js   (after python3 make_docx_fixture.py)
const fs = require("fs");
const path = require("path");
const {
  decodeEntities, htmlToText, extractDocxText, sniffKind,
} = require("./qa_extract_bundle.js");

let fails = 0;
function check(name, got, want) {
  const ok = got === want;
  if (!ok) fails++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}`);
  if (!ok) {
    console.log("   got:  " + JSON.stringify(got));
    console.log("   want: " + JSON.stringify(want));
  }
}

(async () => {
  // 1. entity decoding
  check("decodeEntities", decodeEntities("Tom &amp; Jerry &#233; &#x2014;"), "Tom & Jerry é —");

  // 2. HTML -> text
  check("htmlToText", htmlToText("<p>Hello <b>world</b></p><p>Bye&amp;done</p>"), "Hello world\nBye&done");

  // 3. magic-byte sniffing
  check("sniff pdf", sniffKind(new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d]), "x.pdf"), "pdf");
  check("sniff zip/docx", sniffKind(new Uint8Array([0x50, 0x4b, 0x03, 0x04]), "x.docx"), "zip");
  check("sniff old .doc", sniffKind(new Uint8Array([0xd0, 0xcf, 0x11, 0xe0]), "x.doc"), "ole");
  check("sniff jpeg", sniffKind(new Uint8Array([0xff, 0xd8, 0xff]), "x.bin"), "image");
  check("sniff text", sniffKind(new Uint8Array([0x68, 0x69]), "a.txt"), "text");

  // 4. DOCX extraction — real .docx files (deflate and stored)
  const expected = fs.readFileSync(path.join(__dirname, "qa_files", "expected.txt"), "utf8");
  for (const f of ["sample.docx", "sample_stored.docx"]) {
    const bytes = new Uint8Array(fs.readFileSync(path.join(__dirname, "qa_files", f)));
    const text = await extractDocxText(bytes);
    check("extractDocxText " + f, text, expected);
  }

  console.log(fails ? `\n${fails} CHECK(S) FAILED` : "\nALL EXTRACTION CHECKS PASS ✔");
  process.exit(fails ? 1 : 0);
})();
