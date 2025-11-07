Fake News Demo web app

This small Flask demo shows a simple interface for the Fake News project. It tries to train a TF-IDF + LogisticRegression model from `fake-news/train.csv` (if present) and otherwise uses a small keyword heuristic.

Quick start (PowerShell on Windows):

```powershell
# create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# install dependencies
pip install -r web/requirements.txt

# run the demo server
python web/app.py
```

Open http://127.0.0.1:5000 in your browser.

Notes and assumptions
- Assumes your project root contains the `fake-news/` folder (it does in this repo).
- The code looks for `fake-news/train.csv` and will attempt to detect common text columns (`text`, `title`, `headline`, `body`). If no label column is found it will skip training and use a keyword fallback.
- This is a lightweight demo for local demonstration only. For production use, persist the trained model and add input validation, rate limiting, and secure file handling.

Next steps you might want:
- Save the trained model to disk (joblib) after first training to avoid repeated training.
- Add a small demo dataset or sample CSV for quick uploads.
- Improve UI: show per-row probabilities and download option for predictions.
