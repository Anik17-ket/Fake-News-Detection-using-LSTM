import os
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class ModelWrapper:
    """Lightweight wrapper that lazily trains a TF-IDF + LogisticRegression
    on `fake-news/train.csv` if available. If labels or data are missing,
    it falls back to a simple keyword heuristic for demo purposes.
    """

    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.trained = False
        self.project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

    def train(self):
        if self.trained:
            return
        path = os.path.join(self.project_root, 'fake-news', 'train.csv')
        if not os.path.exists(path):
            # no dataset available to train
            return

        df = pd.read_csv(path)

        # build text column(s)
        if 'text' in df.columns:
            texts = df['text'].fillna('')
        else:
            pieces = []
            for c in ['title', 'headline', 'content', 'author', 'body']:
                if c in df.columns:
                    pieces.append(df[c].fillna(''))
            if pieces:
                texts = pieces[0].astype(str)
                for p in pieces[1:]:
                    texts = texts + ' ' + p.astype(str)
            else:
                # fallback: join all columns
                texts = df.fillna('').astype(str).apply(lambda row: ' '.join(row.values), axis=1)

        # label column detection
        if 'label' in df.columns:
            y = df['label']
        elif 'target' in df.columns:
            y = df['target']
        elif 'truth' in df.columns:
            y = df['truth']
        else:
            # no label column; skip training
            return

        # try to coerce to numeric
        try:
            y = y.astype(int)
        except Exception:
            y = y.astype(str).map(lambda s: 1 if str(s).lower() in ['fake', '1', 'true', 'yes'] else 0)

        self.vectorizer = TfidfVectorizer(max_features=20000, stop_words='english')
        X = self.vectorizer.fit_transform(texts)

        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(X, y)
        self.trained = True

    def predict_list(self, texts):
        """Predict labels for a list of texts. Returns list of ints (0/1)."""
        if not self.trained:
            self.train()
        if self.trained:
            X = self.vectorizer.transform(texts)
            preds = self.model.predict(X)
            return [int(p) for p in preds]

        # fallback simple keyword heuristic when model not available
        keywords = ['fake', 'hoax', 'satire', 'clickbait', 'rumor', 'untrue', 'fabricat']
        preds = []
        for t in texts:
            tl = str(t).lower()
            preds.append(1 if any(k in tl for k in keywords) else 0)
        return preds

    def predict_text_with_proba(self, text):
        pred = self.predict_list([text])[0]
        proba = None
        if self.trained:
            X = self.vectorizer.transform([text])
            proba = float(self.model.predict_proba(X).max())
        return int(pred), proba

    def extract_texts_from_df(self, df):
        """Return (texts_list, meta_columns) extracted from uploaded DataFrame."""
        if 'text' in df.columns:
            texts = df['text'].fillna('').astype(str).tolist()
            return texts, ['text']
        for c in ['title', 'headline', 'content', 'body', 'article']:
            if c in df.columns:
                texts = df[c].fillna('').astype(str).tolist()
                return texts, [c]
        # fallback: combine all columns
        texts = df.fillna('').astype(str).apply(lambda row: ' '.join(row.values), axis=1).tolist()
        return texts, list(df.columns)

    def load_sample(self, n=10):
        path = os.path.join(self.project_root, 'fake-news', 'train.csv')
        if os.path.exists(path):
            df = pd.read_csv(path, nrows=n)
            return df.to_dict(orient='records')
        return []
