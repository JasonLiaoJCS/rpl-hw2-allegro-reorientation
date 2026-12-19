# Evaluation records

Every score in [`report.md`](../report.md) comes from the official CPU evaluator (`hw2 eval` / `hw2 grade`). This table indexes the main evaluation records and figure sources. Folders are dated by when the work was done; later folders do not replace earlier ones.

| Folder | What it holds | Report |
|---|---|---|
| [`final_submission/`](final_submission/) | full `hw2 grade` of the submission on a fresh clone, CPU only, with model and config hashes | Summary, Section 1 |
| [`final_acceptance_20261112/`](final_acceptance_20261112/) | the frozen models on reserved evaluation seeds (Figure 1; the P2 v5 row comes from `research_20261110/p2_v5_485_provenance.json`) | Summary |
| [`reproducibility/`](reproducibility/) | grasp-cache hashes and the CPU-only loading check | Section 1 |
| [`research_20261110/`](research_20261110/) | the main research log: P1, P2, P3 and imitation-learning evaluations, failure clips and decision records | Sections 2–7 |
| [`report_sources/`](report_sources/), [`report_sources_20261114/`](report_sources_20261114/), [`report_sources_20261115/`](report_sources_20261115/) | the source data behind the report's tables and figures, including the human-video pipeline outputs | Sections 2–7 |
| [`p3_stress_v1/`](p3_stress_v1/), [`p3_stress_multiseed/`](p3_stress_multiseed/) | our own extreme P3 scenarios; for the submitted P3 model they were used to evaluate and to choose between finished candidates | Section 4.6 |
| [`interactive_video/`](interactive_video/) | the session record of the arrow-key video (key log, checkpoint hash) | Section 8 |
| `p1_ball_v1.json`, `p1_ball_v1.provenance.json` | the first P1 ball model's evaluation and provenance | Section 2.6 |

Some records are written in Traditional Chinese, as they were kept during the work. Absolute paths inside raw logs and evaluation JSON files are the machine paths at the time of the run, kept as recorded.
