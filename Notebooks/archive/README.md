# Archived notebooks

Notebooks in this folder are not part of the pipeline that produced the thesis
results. They are kept rather than deleted so the earlier approach stays on the
record.

## 05_codebert_training_measurements.ipynb

Measured CodeBERT training and inference energy locally, using CodeCarbon's
software estimate, with repeated runs on each dataset. Written before testbed
access, when a laptop estimate was the only option available.

It was superseded by `scripts/measure_codebert.py`, which measures the same
work on the LRZ testbed with Intel RAPL hardware counters and a paired idle
baseline. Every CodeBERT energy figure in the thesis comes from that script.

Its quality numbers were superseded too: `Notebooks/05b_codebert_quality_only.ipynb`
computes the same accuracy and ROC-AUC without the cost of repeated embedding
extraction, and is the notebook to run for CodeBERT's predictive quality.

Nothing in the thesis traces back to this notebook.
