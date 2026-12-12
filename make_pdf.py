#!/usr/bin/env python3
"""Turn WRITEUP.md into WRITEUP.pdf (A4, two pages at most) with Chrome's own PDF printer.

    python3 make_pdf.py

Needs the `markdown` package and Google Chrome. The first paragraph of the Markdown file (the draft status line) is
left out of the PDF and replaced by an author line. Prints the page count; more than 2 means the text must be cut.
"""
import os
import re
import subprocess
import sys

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
AUTHOR = "Stefano Damiano · AI Alignment Hackathon in Brazil, December 2026 · Track 2, Evals for RSI"

text = open(os.path.join(HERE, "WRITEUP.md")).read()
title, rest = text.split("\n", 1)
rest = re.sub(r"\A\s*Draft of the .*?\n\n", "", rest, flags=re.S)          # the status line is for us, not for readers
body = markdown.markdown(rest, extensions=["extra", "md_in_html"])
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title.lstrip('# ')}</title><style>
@page {{ size: A4; margin: 14mm 15mm 13mm 15mm; }}
body {{ font: 9.4pt/1.42 Helvetica, Arial, sans-serif; color: #151515; margin: 0; }}
h1 {{ font: 700 17pt/1.18 Helvetica, Arial, sans-serif; margin: 0 0 3pt; }}
.by {{ font-size: 8.4pt; color: #555; margin: 0 0 8pt; }}
h2 {{ font: 700 10.5pt Helvetica, Arial, sans-serif; color: #0b4f8a; margin: 10pt 0 3pt; padding-bottom: 1.5pt; border-bottom: .6pt solid #c9d6e2; break-after: avoid; }}
p {{ margin: 0 0 5pt; }}
p:has(+ ol), p:has(+ ul), p:has(+ table) {{ break-after: avoid; }}
strong {{ color: #000; }}
.key {{ background: #eef4fa; border-left: 3pt solid #0b4f8a; padding: 6pt 10pt 2pt; margin: 4pt 0 6pt; font-size: 9.8pt; }}
blockquote {{ margin: 4pt 0 6pt; padding: 4pt 9pt; border-left: 2.5pt solid #d9822b; background: #fbf3e8; font: 8.8pt/1.35 Menlo, Consolas, monospace; }}
blockquote p {{ margin: 0; }}
ul, ol {{ margin: 0 0 5pt; padding-left: 15pt; }} li {{ margin: 0 0 2.5pt; }}
table {{ border-collapse: collapse; margin: 3pt 0 6pt; font-size: 9pt; break-inside: avoid; }}
th, td {{ border: .5pt solid #c8c8c2; padding: 2.5pt 8pt; text-align: left; }}
th {{ background: #f0efea; font-weight: 700; }}
code {{ font: 8.4pt Menlo, Consolas, monospace; background: #f0efea; padding: 0 2pt; }}
</style></head><body><h1>{title.lstrip('# ')}</h1><p class="by">{AUTHOR}</p>{body}</body></html>"""
html_path = os.path.join(HERE, "WRITEUP.print.html")
pdf_path = os.path.join(HERE, "WRITEUP.pdf")
open(html_path, "w").write(page)
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", "file://" + html_path],
               check=True, capture_output=True)
os.remove(html_path)
pages = len(re.findall(rb"/Type\s*/Page[^s]", open(pdf_path, "rb").read()))
print("wrote", pdf_path, "pages:", pages)
sys.exit(0)
