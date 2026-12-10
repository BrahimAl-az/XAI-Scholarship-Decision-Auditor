# 🔍 XAI Text Classifier Auditor — Project Guide (Simple English)

**NLP Individual Project — due 10 December 2026**
*Visualize token-level SHAP attributions to audit why a model approved or rejected a high-stakes text application.*

---

## 1. What is this project? (in plain words)

Many important decisions today are made by reading **text**:

- a student writes a **scholarship application**
- a person writes a **loan application**
- a candidate writes a **job application**

A computer program (an AI **text classifier**) reads the text and says **Accept** or **Reject**.
This kind of decision is called **high-stakes** because it can change a person's life.

**The problem:** the model gives a decision, but it does not say **why**.
Is that fair? Did the model judge the student's merit… or did it use unfair information?

**The solution — this project:** an **auditor** that explains the decision **word by word**.
For every word in the application, we show a score:

- 🔵 **blue words helped ACCEPT** (pushed the decision up)
- 🔴 **red words pushed REJECT** (pushed the decision down)
- ⚪ **grey words had no effect**

The scores are called **SHAP values** (explained in section 5). A human auditor reads the
explanation and checks whether the reasons are **fair and sensible**.

> **One sentence:** *This project shows which words made the AI say "yes" or "no", so a human can check whether the decision is fair.*

---

## 2. Why does it matter?

1. **People deserve reasons.** If a scholarship is refused, the student should be able to learn why.
2. **Models learn from history — including history's biases.** If past decisions unfairly
   penalized (for example) young women with care duties, the model will learn the same unfair rule.
3. **Audits find this bias.** Word-level explanations expose it clearly.

**A real case:** in 2018, Amazon built an AI recruiting tool that was found to penalize résumés
containing words associated with women (for example, "women's chess club"). The company scrapped
the tool after the bias was discovered [widely reported, e.g. Reuters, October 2018].
Explainable-AI audits are how such problems are caught.

---

## 3. Key words explained

| Word | Simple meaning |
|---|---|
| **Text classifier** | A program that reads text and puts it into groups (here: Accept / Reject). |
| **Token** | One word of the text after cleaning (lowercase, no punctuation). |
| **Attribution** | A score saying "how much this word pushed the decision, and in which direction". |
| **SHAP** | A fair, game-theory-based method to split the "credit" for a decision among the words. |
| **Starting score (base value)** | The model's score before it counts the words of *this* application. |
| **Points (log-odds)** | The unit of the scores. Points add up: start + all word points = final score. |
| **High-stakes** | A decision that strongly affects someone's life (scholarship, loan, job, admission…). |
| **Audit** | A careful check of a decision: is it correct? is it fair? |
| **Bias** | An unfair pattern the model learned (e.g. punishing words about care duties). |
| **TF-IDF** | A classic way to turn words into numbers: rare, informative words get bigger numbers. |

---

## 4. How the project works — step by step

*(see also `flowchart.svg` — the same steps drawn as a picture)*

1. **Collect data** — past scholarship applications (text) + their old decisions (Accept / Reject).
2. **Clean the text** — lowercase, remove punctuation, split into words (**tokens**).
3. **Turn words into numbers** — each word gets a **TF-IDF** score; the text becomes a list of numbers.
4. **Train the classifier** — a logistic regression model learns which word patterns lead to Accept or Reject.
5. **Predict** — when a new application arrives, the model outputs Accept or Reject (+ a probability).
6. **Explain with SHAP** — for every word, compute how many points it added or removed.
7. **Visualize** — colour the words (blue/red), draw bar charts of the strongest words.
8. **Audit by a human** — are the reasons fair and sensible?
   - **No** → flag the bias, fix the data or the model, retrain (go back to step 4).
   - **Yes** → save an audit report; the model can be used with more trust.

---

## 5. What is SHAP, really simply?

Imagine the decision is a **team effort**: all the words together "score points" for Accept or Reject.
**SHAP fairly splits the credit** among the players (the words), like splitting a team's score
based on each player's real contribution.

The beautiful property: **all the points add up exactly**.

```
starting score  +  word₁  +  word₂  +  word₃  + … =  final score
    43%            +0.42     −0.37     +0.18  …      →  Accept 78%
```

- A word with **+ points** pushed toward **ACCEPT** 🔵
- A word with **− points** pushed toward **REJECT** 🔴
- The bigger the number, the stronger the push.

In this project the model is linear (logistic regression), so SHAP has an exact, fast formula:
`points(word) = weight(word) × (this application's TF-IDF of the word − the average TF-IDF)`.
We **verified these values against the official `shap` Python library — exact match** (difference ≈ 10⁻¹⁶).

---

## 6. What is inside this project (files)

| File | What it is |
|---|---|
| **`index.html`** | ⭐ **The interactive demo** — open it in any browser. Everything is inside this one file (no internet needed). |
| **`flowchart.svg`** | ⭐ The flowchart of the whole project (also viewable inside the demo). |
| **`README.md`** | This guide. |
| **`train_model.py`** | Trains the classifier on 1,000 synthetic applications and exports the model. Also verifies SHAP against the `shap` library. |
| **`model.json` / `model_data.js`** | The trained model (words, weights, starting point). |
| **`goldens.json`** | Test answers used to check the demo's JavaScript math against Python. |
| **`index.template.html` + `build_demo.py`** | Files used to rebuild `index.html` after retraining. |
| **`qa_test.js` + `qa_engine_bundle.js`** | Automated check: the demo's JavaScript engine must reproduce the Python results exactly. |
| **`qa_extract_test.js` + `qa_extract_bundle.js` + `make_docx_fixture.py`** | Automated check: the file-upload extraction (DOCX, HTML, format sniffing) works correctly. |

---

## 7. How to use the demo

1. Open **`index.html`** in a browser (double-click it). No server, no internet needed.
2. Paste a scholarship application text — or click one of the **example buttons**.
3. Click **"Audit this application"** (or press Ctrl + Enter).
4. You will see:
   - **The decision** — ACCEPT / REJECT + probability bar.
   - **The highlighted text** — every word coloured by its SHAP score (hover for details).
   - **Top words chart** — the strongest words, pushing left (REJECT) or right (ACCEPT).
   - **Plain-English summary** — what the model says, in human language.
   - **Fairness watch** — ⚠ warnings when words about personal circumstances (care duties, family, sports, school type) move the decision.

**Suggested demo route (shows the full power of the auditor):**

| Example | What happens | What the audit reveals |
|---|---|---|
| *Strong research student* | ACCEPT 78% | Clean merit reasons: "olympiad", "medal", "research" 🔵 |
| *Caregiver — bias probe* | REJECT 11% | ⚠ "childcare", "mother", "siblings" push the decision **down** — possible unfair penalty for care duties |
| *Athlete — bias probe* | ACCEPT 86% | ⚠ "team", "basketball", "captain" push the decision **up**, despite a low GPA — possible unfair boost |
| *Weak application* | REJECT 11% | A fair rejection with sensible reasons |

This is exactly how a real audit works: **same model, same score — but the explanation tells you
which decisions are trustworthy and which must be reviewed.**

---

## 7b. Uploading documents and pictures 📄

You do not have to type the text by hand — the demo has an **upload zone** at the top of the
input card (drag & drop, or click "browse"). Supported formats:

| Format | How the demo reads it | Internet needed? |
|---|---|---|
| `.txt`, `.md`, `.csv`, `.json`, `.log`, `.xml`, `.yml` | read directly as text | ❌ no |
| `.html`, `.htm` | tags are stripped | ❌ no |
| **`.docx`** (Microsoft Word) | unpacked and read **inside the browser**, no library needed | ❌ no |
| **`.pdf`** | pdf.js library (loaded automatically on first use) | ✅ first use only |
| **`.jpg`, `.png`, `.webp`, `.bmp`, `.gif`** (photo of a paper form) | **OCR** with Tesseract.js — text is recognized from the picture | ✅ first use only |
| `.doc`, `.rtf`, `.odt`, `.xls`, `.ppt` (old formats) | not supported — the demo asks you to re-save as `.docx`/`.pdf`, or paste the text | — |

Good things to know:

- 🔒 **Privacy:** files are processed 100% inside your browser. Nothing is uploaded to any server.
- 🖨️ **Scanned PDF** (a photo inside a PDF) has no selectable text — upload the page as an
  **image** (`.jpg`/`.png`) instead so OCR can read it.
- 📷 **OCR is never perfect** — always check the extracted text in the text box before auditing.
- ✍️ The extracted text appears in the **editable text box**, so you can fix mistakes first, then
  press **"Audit this application"** (it also runs automatically after a successful upload).
- 🌐 **Offline note:** the PDF and OCR helpers are downloaded from the internet the *first* time.
  Offline (or inside the in-app preview), `.txt`, `.html` and `.docx` still work fully, and the
  demo explains clearly what to do for the rest.

---

## 8. The bias story inside this demo (full transparency)

The training data is **synthetic** (made by `train_model.py`), and it contains **deliberate
historical bias** — like real historical data sometimes does:

- applications mentioning **childcare / care duties** were historically rejected more often
- applications mentioning **sports (football, basketball, captain)** were historically accepted more often
- students from **private schools** had an advantage; students from **rural schools** a disadvantage

The classifier honestly learns these patterns — and the SHAP auditor honestly **exposes** them
(red alerts in the demo). This mirrors real audits, and it gives you a complete story:
**detect → explain → fix → retrain → re-audit**.

---

## 9. Presentation talking points & likely questions

- **"Why logistic regression?"**
  It is fast, transparent, and gives *exact* SHAP values (no slow approximation) — ideal for an
  auditor where trustworthy numbers matter. The same workflow extends to deep models:
  BERT + SHAP or **Integrated Gradients** (the two methods named in the assignment).
- **"Does SHAP prove the decision is fair?"**
  No. SHAP shows the *reasons*. Humans judge whether those reasons are fair. That is why the
  project is an **auditor** (human-in-the-loop), not an automatic fairness certificate.
- **"How do you know the explanations are correct?"**
  Two checks: (1) verified against the official `shap` library — exact match;
  (2) the demo's JavaScript engine reproduces the Python reference exactly (automated test).
- **"What would you improve next?"**
  Use a transformer model with Integrated Gradients, add group fairness metrics
  (equal opportunity), use a real dataset with ethical review, and test explanations on real users.

---

## 10. Limitations (honest science)

- The data is **synthetic** — good for teaching, not evidence about real scholarship decisions.
- **Unigram** words only ("childcare" is seen, "child care" split in two would not be).
- SHAP explains the **model**, not the world: a word can be *blamed* for the decision without
  *causing* it in reality.
- The fairness watchlist is a **heuristic** list — real audits need legal/ethical frameworks.

---

## 11. How to rebuild everything (optional)

```bash
pip install numpy scikit-learn        # required
pip install shap                      # optional: for the SHAP library verification

python3 train_model.py                # trains model → model.json, model_data.js, goldens.json
python3 make_docx_fixture.py          # builds test .docx files for the upload QA
python3 build_demo.py                 # builds index.html from the template
node qa_test.js                       # checks: JS engine == Python reference
node qa_extract_test.js               # checks: file-upload extraction (DOCX/HTML/sniffing)
```

---

*Good luck with your submission! 🎓*
