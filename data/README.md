# data/

All data files are ignored by git (`.gitignore`: `data/**`, re-including only README files).
The data is hosted on Hugging Face; the repository keeps the provenance notes and the code
that regenerates what is reproducible.

```text
data/
├── vithsd_cleaned/   ViTHSD gold splits, raw clone, legacy target-count passes
├── vihsd/            ViHSD raw clone, LLM silver target labels
├── voz_hsd/          VOZ-HSD clone (data.csv is an un-fetched Git LFS pointer)
└── reddit_scrape/    Reddit r/VietNamNation scrape: test/train CSVs, text chunks, labeling batches
```

| dataset | role in this repo |
|---|---|
| `vithsd_cleaned/` | authoritative training/dev/test gold (5 targets x levels 0-3) |
| `vihsd/` | comment-level HATE/OFFENSIVE/CLEAN clone plus LLM silver labels in the ViTHSD target format |
| `voz_hsd/` | unused reference dataset (never loaded by any script here) |
| `reddit_scrape/` | the multimodal (text + image) data behind the multimodal/image notebooks and v3 text runs |

Per-folder provenance: [vithsd_cleaned](vithsd_cleaned/README.md),
[vihsd](vihsd/README.md), [reddit_scrape](reddit_scrape/README.md).
Scripts: [../src/README.md](../src/README.md).
