# Local test images (never committed)

Put private race photos here to evaluate the pipeline locally. Everything in this folder except this
README is git-ignored, and so are the reports in `eval_output/`.

```
tests/test_images/
├── IMG_0001.jpg
├── IMG_0002.jpg
└── labels.csv        # optional ground truth
```

`labels.csv` lists the bibs each image should be tagged with:

```csv
filename,bibs
IMG_0001.jpg,1234 5678
IMG_0002.jpg,
```

An empty `bibs` value means the image should get no tags. Images not listed count as unlabelled and
are left out of the metrics.

Run:

```bash
uv run python scripts/evaluate.py --bib-range 1000-9999 --compare-no-reid --open
```

You don't have to write `labels.csv` by hand. Open the report, fill in **Expected** for each image
(**Prefill expected from tagged** copies the current output for you to correct), click
**Download labels.csv**, save it here, and run again.

Images are only read, never modified: the evaluator writes no metadata and deletes no files.
