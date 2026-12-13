# MSBD6910 final submission

Open final_report.pdf for the nine-page submission copy. The longer manuscript is retained as full_report.pdf and full_report_source.tex. main.tex and references.bib are the editable sources; figures contains ten vector PDFs and three archived WebShop PNGs and tables contains generated LaTeX and CSV exports. evidence_index.csv enumerates hashed local inputs. The final document uses 1,000 formal attempts. The WebShop attempt stopped after 89 persisted results; 75 common-prefix attempts are compared in a supplementary section. This prefix is excluded from the 750-attempt formal count.

## Rebuild from frozen evidence

From the repository root, run:

    python deliverables/m26/paper/scripts/rebuild.py

Use Python with Matplotlib and a local LaTeX installation with the packages declared in main.tex. If TeX is installed outside PATH, add --tex-bin with the directory containing pdflatex and bibtex. The script updates the WebShop paragraph, formal count in the abstract and body, applicable results tables and vector charts, and compiles the PDF. It reads available persisted outputs and does not start experiments. The builder verifies the source hashes in M25-N and rebuilds the frozen formal table. The first interrupted WebShop attempt is loaded independently as supplementary evidence.

The archived audit establishes a complete five-arm run, same ordered identities, settled usage and verified closure. The builder rechecks frozen source hashes and aggregates. The interrupted 89-result run stays outside the 1,000 formal attempts.
