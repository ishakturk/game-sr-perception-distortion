# Report

`rapor.docx` is the instructor's report template ("BİL458 Proje Rapor Şablonu", shared on
Classroom) with the cover already filled in: title, both members with student numbers and task
division, instructor, submission date (13.12.2026) and the repository link. Write the report
directly in this file, keep the template's heading order and styles, and export it to PDF for
the upload (#18). Drafts written in Markdown (`02_03_yontem_uygulama.md`, #13) are moved into it.

## What the course guideline asks for

From "BİL458 Bilgisayarlı Görme Dersi Dönem Projesi" (Doç. Dr. Murat GEZER, Fall 2026-2027).
Submission: **13 Dec 2026, 22:00**, on Google Classroom only (no e-mail): (1) the report as a PDF
that follows the template, (2) the slides (PDF/PPTX), (3) the Jupyter notebook (.ipynb).

Total length **8-15 pages, excluding the cover and the bibliography**. Sections in this order:

| No | Section (template heading) | Length | Content | Issue |
|---|---|---|---|---|
| 1 | Kapak | – | title, course name and code, members with student numbers, submission date | #15 (done in `rapor.docx`) |
| 2 | Özet | 200-250 words | one paragraph: aim, problem, methods, dataset, main numeric result; no citations; 3-5 keywords | #15 |
| 3 | 1. Giriş | 1-2 pages | problem and its real-world use; how the literature solves it, **at least 3 scientific sources, IEEE style**; why this method; research question or hypothesis; contributions | #15 |
| 4 | 2. Yöntem | 2-4 pages | mathematical model, loss, optimisation, architecture, numbered equations with every symbol defined, flow diagram or algorithm box, **complexity (Big-O)**, why these tools | #13 |
| 5 | 3. Uygulama | 2-4 pages | dataset (source, licence, size, preprocessing), train/val/test split, hyperparameters, assumptions, code structure (long code in the appendix); "Tablo 1: Deney düzeneği" | #13 |
| 6 | 4. Deneysel Sonuçlar | 1-3 pages | tables and plots of the metrics, learning curves, **baseline** comparison, **ablation**; all numbers **mean ± std over ≥ 3 seeds**; qualitative examples (input, ground truth, prediction) | #14 |
| 7 | 5. Tartışma | 1-2 pages | meaning of the results, strengths and weaknesses, **failure analysis** (which examples fail and why, worst 3-5), expected difference to alternative methods | #14 |
| 8 | 6. Test Süreçleri ve Etik | 1 page | unit tests, **how leakage was prevented**, bias, privacy, data licence | #14 |
| 9 | 7. Sonuç ve Öneriler | 0.5-1 page | main finding with numbers, contributions, limitations, future work | #18 |
| 10 | Kaynakça | – | IEEE style, numbered by first citation in the text as [1], [2], … | #15 |
| – | Ek A. Kod | ≤ 2-3 pages | key functions only; the full code is in the notebook | #16 |

Every table and figure is numbered and discussed in the text. Seeds are fixed and stated.

## Grading (100 points)

| Part | Points |
|---|---|
| Originality and difficulty (depth, method level, original research question) | 20 |
| Mathematical modelling (formulas, derivations, error analysis, flow diagrams, Big-O) | 15 |
| Correct implementation (algorithms, data split, suitable metrics) | 15 |
| Python implementation (notebook runs end to end, code quality, comments, reproducibility) | 15 |
| Results and plots (tables, curves, baseline/ablation, scientific interpretation) | 10 |
| Report quality (academic writing, template, bibliography, 8-15 pages) | 10 |
| Presentation (delivery, timing, slide design, answers) | 15 |

The guideline's pre-submission checklist is in #18. The talk (15 min + 5 min Q&A, at most 10
slides, a live or recorded demo is required, every member speaks) is covered in
`../slides/demo_plani.md`.
