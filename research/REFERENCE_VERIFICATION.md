# Verification record · 24 December 2026

| Check | Result | Scope |
|---|---|---|
| Academic identity | PASS | 17 unique Crossref works, seven core and ten supporting. DOI resolution reached publisher destinations for all 17. |
| Publisher access | PARTIAL | Five HTTP 200 responses, five HTTP 202 and seven HTTP 403. See the status beside each [paper](RESEARCH_PAPERS.md). Registration does not establish full-text access. |
| Paper files | PASS | Two publisher PDFs, 24 and 21 pages. All pages parsed. Titles, bylines, CC BY notices, Crossref licenses and SHA-256 recorded in the [register](papers/README.md). |
| Other PDF links | PARTIAL | Four arXiv responses supplied PDFs. USDA blocked automated retrieval. No complete inventory of author manuscripts was established. |
| Software references | PASS | Seven repository pages returned HTTP 200. License contents retrieved through GitHub’s API. |
| Data | PARTIAL | Five categories, four named sources or packages plus custom input policy. Kaggle listing and API checked. Organizer, Mountain and synthetic licenses unverified. |
| Historical lineage | PARTIAL | V3 preprocessing and V5/V7/V8 exports available. No original training notebooks or independently supported V4/V6 performance found. |
| Workflow traceability | PASS | All nine command stages linked to source. Implementation coverage is not empirical validation. |
| Experimental evidence | PASS | Twenty canonical records indexed. Existing results transcribed without rerunning experiments. |
| Deployment readiness | UNVERIFIED | No field validation. Low synthetic ignition F1 and limited long-run replication constrain conclusions. |

Checks concern the documentation pass. No training, model conversion, simulation changes or result regeneration formed part of this review. [Citation records](REFERENCES.bib) were assembled from Crossref metadata. Paper relevance is retrospective. Source labels and publication access are separate checks.

## Publication checks

All 103 local Markdown links in the research directory and root README resolved. BibTeX parsing returned 17 unique DOIs matching registry records. A pattern scan found no common credential signatures in the selected submission. This is not a guarantee against every secret format. SHA-256 comparison against the 241-file submission found only the root README changed. The research commit adds 14 files and extends the README. The initial publication snapshot excludes private caches and local backup archives.
