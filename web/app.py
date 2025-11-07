from flask import Flask, render_template, request
import os
import traceback
import pandas as pd

from predictor import ModelWrapper

app = Flask(__name__, template_folder='templates', static_folder='static')

# single global model wrapper (lazy trains on first use)
model = ModelWrapper()


@app.route('/')
def index():
    sample = []
    try:
        sample = model.load_sample(10)
    except Exception:
        # ignore sample load errors
        sample = []
    return render_template('index.html', sample=sample)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # CSV upload
        uploaded = request.files.get('file')
        if uploaded and uploaded.filename:
            df = pd.read_csv(uploaded)
            texts, meta_cols = model.extract_texts_from_df(df)
            preds = model.predict_list(texts)
            df_out = df.copy()
            df_out['predicted_label'] = preds
            # limit table size for rendering
            preview = df_out.head(200)
            return render_template('results.html', table=preview.to_html(classes='table table-sm', index=False, escape=False))

        # single-text prediction
        text = request.form.get('text', '')
        if not text:
            return render_template('index.html', sample=model.load_sample(10), error='Please paste text or upload a CSV with text column')

        pred, proba = model.predict_text_with_proba(text)
        return render_template('result_single.html', text=text, pred=pred, proba=proba)

    except Exception as e:
        tb = traceback.format_exc()
        return f"Error during prediction: {e}\n<pre>{tb}</pre>", 500


if __name__ == '__main__':
    # Use port 5000 by default; debug for development.
    app.run(host='127.0.0.1', port=5000, debug=True)
