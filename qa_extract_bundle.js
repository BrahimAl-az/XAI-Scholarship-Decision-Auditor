
/* ============================================================
   EXTRACT — turn uploaded files into plain text.
   .txt/.md/.csv/.json/...  plain text      (offline)
   .html/.htm               strip tags      (offline)
   .docx                    ZIP + DecompressionStream (offline, no library!)
   .pdf                     pdf.js          (internet on first use)
   .jpg/.png/...            Tesseract.js OCR(internet on first use)
   Everything runs inside the browser — files are never uploaded.
   ============================================================ */
const TEXT_EXT = ["txt","md","csv","json","log","tsv","xml","yml","yaml"];
const IMAGE_EXT = ["jpg","jpeg","png","webp","bmp","gif"];
const UNSUPPORTED_EXT = ["doc","rtf","odt","ppt","pptx","xls","xlsx","pages","key"];

function loadScript(src, timeoutMs){
  timeoutMs = timeoutMs || 25000;
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src; s.async = true;
    const t = setTimeout(() => { s.remove(); reject(new Error("timeout")); }, timeoutMs);
    s.onload = () => { clearTimeout(t); resolve(); };
    s.onerror = () => { clearTimeout(t); s.remove(); reject(new Error("load failed")); };
    document.head.appendChild(s);
  });
}

function decodeEntities(s){
  return String(s).replace(/&(#x?[0-9a-fA-F]+|[a-zA-Z]+);/g, (m, e) => {
    if (e[0] === "#"){
      const n = (e[1] === "x" || e[1] === "X") ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
      return Number.isFinite(n) ? String.fromCodePoint(n) : m;
    }
    return ({ amp:"&", lt:"<", gt:">", quot:'"', apos:"'" })[e] !== undefined
      ? ({ amp:"&", lt:"<", gt:">", quot:'"', apos:"'" })[e] : m;
  });
}

function htmlToText(html){
  let s = String(html)
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<\/(p|div|section|article|header|footer|li|tr|h[1-6]|blockquote)>/gi, "\n")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<[^>]+>/g, " ");
  s = decodeEntities(s);
  return s
    .replace(/[ \t\u00a0]+/g, " ")
    .split("\n").map(l => l.trim()).join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/* ---------- DOCX: read a ZIP entry with no external library ---------- */
async function inflateRaw(data){
  const ds = new DecompressionStream("deflate-raw");
  const stream = new Blob([data]).stream().pipeThrough(ds);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function readDocxXml(bytes){
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let eocd = -1;
  for (let i = bytes.length - 22; i >= Math.max(0, bytes.length - 65558); i--){
    if (dv.getUint32(i, true) === 0x06054b50){ eocd = i; break; }
  }
  if (eocd < 0) throw new Error("not a ZIP/DOCX file");
  const cdCount = dv.getUint16(eocd + 10, true);
  let p = dv.getUint32(eocd + 16, true);
  for (let n = 0; n < cdCount; n++){
    if (dv.getUint32(p, true) !== 0x02014b50) break;
    const method = dv.getUint16(p + 10, true);
    const compSize = dv.getUint32(p + 20, true);
    const nameLen = dv.getUint16(p + 28, true);
    const extraLen = dv.getUint16(p + 30, true);
    const commentLen = dv.getUint16(p + 32, true);
    const localOfs = dv.getUint32(p + 42, true);
    const name = new TextDecoder().decode(bytes.subarray(p + 46, p + 46 + nameLen));
    if (name === "word/document.xml"){
      const lNameLen = dv.getUint16(localOfs + 26, true);
      const lExtraLen = dv.getUint16(localOfs + 28, true);
      const dataOfs = localOfs + 30 + lNameLen + lExtraLen;
      const raw = bytes.subarray(dataOfs, dataOfs + compSize);
      return { method: method, data: raw };
    }
    p += 46 + nameLen + extraLen + commentLen;
  }
  throw new Error("word/document.xml not found in this file");
}

async function extractDocxText(bytes){
  const entry = readDocxXml(bytes);
  let xmlBytes;
  if (entry.method === 0) xmlBytes = entry.data;
  else if (entry.method === 8) xmlBytes = await inflateRaw(entry.data);
  else throw new Error("unsupported ZIP compression method " + entry.method);
  return docxXmlToText(new TextDecoder().decode(xmlBytes));
}

function docxXmlToText(xml){
  let s = String(xml).replace(/>\s+</g, "><");   // ignore whitespace/newlines between tags
  s = s
    .replace(/<\/w:p>/g, "\n")
    .replace(/<w:tab[^>]*\/>/g, "\t")
    .replace(/<w:br[^>]*\/>/g, "\n");
  s = s.replace(/<w:t[^>]*>([\s\S]*?)<\/w:t>/g, (m, inner) => inner); // keep raw for now
  s = s.replace(/<[^>]+>/g, "");                // strip all tags (text is still entity-escaped here)
  s = decodeEntities(s);                        // decode AFTER stripping, so "&lt;" survives as "<"
  return s
    .split("\n").map(l => l.trim()).join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/* ---------- format sniffing by magic bytes + extension ---------- */
function sniffKind(bytes, name){
  const h = (i) => (bytes.length > i ? bytes[i] : -1);
  if (h(0) === 0x25 && h(1) === 0x50 && h(2) === 0x44 && h(3) === 0x46) return "pdf";   // %PDF
  if (h(0) === 0x50 && h(1) === 0x4B) return "zip";                                     // PK..
  if (h(0) === 0xD0 && h(1) === 0xCF && h(2) === 0x11 && h(3) === 0xE0) return "ole";   // old .doc/.xls
  if (h(0) === 0xFF && h(1) === 0xD8) return "image";                                   // jpeg
  if (h(0) === 0x89 && h(1) === 0x50 && h(2) === 0x4E && h(3) === 0x47) return "image"; // png
  const ext = (String(name).split(".").pop() || "").toLowerCase();
  if (ext === "gif" || ext === "bmp" || ext === "webp") return "image";
  if (ext === "pdf") return "pdf";
  if (ext === "docx") return "zip";
  return "text";
}

/* ---------- PDF via pdf.js (loaded from the internet on first use) ---------- */
const PDFJS_BASE = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/";
async function extractPdfText(buffer){
  if (!window.pdfjsLib) await loadScript(PDFJS_BASE + "pdf.min.js");
  if (!window.pdfjsLib) throw new Error("load failed");
  window.pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS_BASE + "pdf.worker.min.js";
  const pdf = await window.pdfjsLib.getDocument({ data: new Uint8Array(buffer) }).promise;
  const parts = [];
  for (let pageNo = 1; pageNo <= pdf.numPages; pageNo++){
    const page = await pdf.getPage(pageNo);
    const tc = await page.getTextContent();
    parts.push(tc.items.map(it => it.str).join(" "));
  }
  return parts.join("\n\n").trim();
}

/* ---------- Images via Tesseract.js OCR (internet on first use) ---------- */
const TESS_JS = "https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.min.js";
async function extractImageText(file, onStatus){
  if (!window.Tesseract) await loadScript(TESS_JS);
  if (!window.Tesseract) throw new Error("load failed");
  if (onStatus) onStatus("Loading the OCR engine and English language data… (first time can take ~30 seconds)");
  const worker = await window.Tesseract.createWorker("eng");
  if (onStatus) onStatus("Reading the text in the image…");
  const result = await worker.recognize(file);
  await worker.terminate();
  return (result.data && result.data.text) || "";
}

module.exports = { decodeEntities, htmlToText, readDocxXml, extractDocxText, docxXmlToText, sniffKind };
