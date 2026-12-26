# P43 • Heart disease classification

Open **report.html** in a browser to explore the saved results offline. Start at 0.50 and try 0.30. How many more false positives do you get in exchange for fewer false negatives?

## Rebuild on Windows
In VS Code PowerShell, from the folder containing train.py, run these one at a time.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
Start-Process .\report.html
```

The report was generated with Python 3.12 and scikit-learn 1.8.0. No activation or administrator privileges are needed. dashboard.html is a template used by train.py. Open report.html for the finished dashboard.

## What this experiment measures
The last column is the observed UCI diagnosis label. We group 1–4 as positive and 0 as negative. No patient inputs are collected. This is an educational classification exercise, unsuitable for clinical use or estimating future risk.

Five stratified folds with seed 43 hold out each row once. Each training fold learns its own imputation, scaling, categorical encoding and logistic regression. The majority baseline always predicts negative. At a fixed threshold of 0.50 the run correctly classified 258 of 303 records, with 19 false positives and 26 false negatives. Recall measures the share of positives found. Specificity measures the share of negatives correctly identified. Precision measures the share of predicted positives that were positive.

A small historical sample from one site cannot establish performance in other populations. Choosing a threshold after viewing these results would require a new independent test set to evaluate it fairly.

## Dataset credit
Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). [Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The processed Cleveland data file is included unchanged. Binary labels and model scores in the report are derived from it.
