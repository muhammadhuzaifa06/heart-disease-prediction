# P43 model comparison
Open lab.html offline. To regenerate it from the original project directory with the existing virtual environment active, run `python advanced.py`. Keep lab-template.html beside advanced.py. The original train.py still builds report.html independently.

Use Compare to view pooled out-of-fold scores, Features for model-specific importance, and Simulator to change the cutoff on a held-out record. All scores are for historical records, not clinical predictions. Only labels and model scores are embedded, in dataset order. A threshold selected interactively needs independent validation.

Data credit: Janosi, Steinbrunn, Pfisterer & Detrano. [UCI Heart Disease](https://doi.org/10.24432/C52P4X), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived binary labels and model results from processed Cleveland records.
