import pickle
import re
import string
import math
import os
import numpy as np
from flask import Flask, render_template, request

import __main__

app = Flask(__name__)



class MultinomialNB:
    def fit(self, X, y):
        self.classes = [0,1]
        self.prior = {}
        self.cond_prob = {}
        X = np.array(X)
        y = np.array(y)
        n_features = X.shape[1]
        for c in self.classes:
            X_c = X[y == c]
            self.prior[c] = len(X_c) / len(X)
            total_feat = np.sum(X_c, axis=0)
            total_sum = np.sum(total_feat)
            self.cond_prob[c] = (total_feat + 1) / (total_sum + n_features)

    def predict(self, X):
        X = np.array(X)
        preds = []
        for x in X:
            scores = {}
            for c in self.classes:
                score = math.log(self.prior[c])
                for j in range(len(x)):
                    if x[j] > 0:
                        prob = max(self.cond_prob[c][j], 1e-10)
                        score += x[j] * math.log(prob)
                scores[c] = score
            preds.append(max(scores, key=scores.get))
        return preds

class BernoulliNB:
    def __init__(self, alpha=1.0, spam_weight=3.0, threshold_shift=3):
        self.alpha = alpha
        self.spam_weight = spam_weight
        self.threshold_shift = threshold_shift

    def fit(self, X, y):
        self.classes = list(set(y))
        self.prior = {}
        self.prob = {}
        for c in self.classes:
            X_c = [X[i] for i in range(len(X)) if y[i] == c]
            prior = len(X_c) / len(X)
            if c == 1:
                prior *= self.spam_weight
            self.prior[c] = prior
            counts = [0] * len(X[0])
            for row in X_c:
                for j in range(len(row)):
                    if row[j] > 0:
                        counts[j] += 1
            self.prob[c] = [
                (counts[j] + self.alpha) / (len(X_c) + 2 * self.alpha)
                for j in range(len(counts))
            ]

    def predict(self, X):
        preds = []
        for x in X:
            scores = {}
            for c in self.classes:
                score = math.log(self.prior[c])
                for j in range(len(x)):
                    p = self.prob[c][j]
                    if x[j] > 0:
                        score += math.log(p + 1e-9)
                    else:
                        score += math.log(1 - p + 1e-9)
                scores[c] = score
            if scores[1] > scores[0] - self.threshold_shift:
                preds.append(1)
            else:
                preds.append(0)
        return preds

class LogisticRegression:
    def __init__(self, lr=0.1, epochs=200):
        self.lr = lr
        self.epochs = epochs

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -250, 250)))

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.weights = np.zeros(X.shape[1])
        self.bias = 0
        for _ in range(self.epochs):
            linear = np.dot(X, self.weights) + self.bias
            pred = self.sigmoid(linear)
            dw = np.dot(X.T, (pred - y)) / len(y)
            db = np.sum(pred - y) / len(y)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        linear = np.dot(np.array(X), self.weights) + self.bias
        return (self.sigmoid(linear) >= 0.5).astype(int)

class Perceptron:
    def __init__(self, lr=0.01, epochs=500):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.weights = np.zeros(X.shape[1])
        self.bias = 0
        for _ in range(self.epochs):
            errors = 0
            for i, x_i in enumerate(X):
                linear = np.dot(x_i, self.weights) + self.bias
                y_pred = 1 if linear >= 0 else 0
                if y_pred != y[i]:
                    self.weights += self.lr * (y[i] - y_pred) * x_i
                    self.bias += self.lr * (y[i] - y_pred)
                    errors += 1
            if errors == 0:
                break

    def predict(self, X):
        linear = np.dot(np.array(X), self.weights) + self.bias
        return (linear >= 0).astype(int)

class EnsembleVoting:
    def __init__(self, models=None, weights=None):
        self.models = models
        self.weights = weights if weights else [1.0] * len(models)
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]

    def predict(self, X):
        X = np.array(X)
        n_samples = X.shape[0]
        n_models = len(self.models)
        all_preds = np.zeros((n_models, n_samples), dtype=int)
        for i, (_, model) in enumerate(self.models):
            all_preds[i] = model.predict(X)
        final_preds = []
        for j in range(n_samples):
            vote_counts = {0: 0.0, 1: 0.0}
            for i in range(n_models):
                vote_counts[all_preds[i, j]] += self.weights[i]
            final_preds.append(1 if vote_counts[1] > vote_counts[0] else 0)
        return np.array(final_preds)

# تسجيل الكلاسات عشان pickle يتعرف عليها
__main__.MultinomialNB = MultinomialNB
__main__.BernoulliNB = BernoulliNB
__main__.LogisticRegression = LogisticRegression
__main__.Perceptron = Perceptron
__main__.EnsembleVoting = EnsembleVoting

# ===============================
# 2. تحميل النماذج وملف الـ preprocessing
# ===============================

def load_assets():
    base_path = os.path.dirname(os.path.abspath(__file__))

    model_files = {
        'mnb':        'mnb_model.pkl',
        'bnb':        'bnb_model.pkl',
        'lr':         'lr_model.pkl',
        'perceptron': 'perceptron_model.pkl',
        'ensemble':   'ensemble_model.pkl',
    }
    models = {}
    for name, fname in model_files.items():
        path = os.path.join(base_path, fname)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                models[name] = pickle.load(f)
        else:
            print(f"Warning: {fname} not found")

    prep_path = os.path.join(base_path, 'preprocessing.pkl')
    with open(prep_path, 'rb') as f:
        prep = pickle.load(f)

    return models, prep

models, prep = load_assets()

# استخراج متغيرات الـ preprocessing
vocab      = prep['vocab']           # dict  { word: index }  – 4000 كلمة
idf        = prep['idf']             # list  طوله 4000
mean_vals  = prep['mean_vals']       # np.array طوله 4000  (من standard_scaler)
std_vals   = prep['std_vals']        # np.array طوله 4000
stopwords  = prep.get('stopwords', set())

# ===============================
# 3. دوال معالجة النص
# ===============================

def simple_stem(word):
    if len(word) < 4:
        return word
    for suf in ["ing", "ly", "ed", "es", "s", "ment", "tion"]:
        if word.endswith(suf):
            word = word[:-len(suf)]
            break
    if len(word) > 2 and word[-1] == word[-2]:
        word = word[:-1]
    return word

def generate_bigrams(tokens):
    bigrams = []
    for i in range(len(tokens) - 1):
        bigrams.append(tokens[i] + "_" + tokens[i + 1])
    return tokens + bigrams

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [simple_stem(w) for w in tokens if w not in stopwords and len(w) >= 3]
    tokens = generate_bigrams(tokens)
    return tokens

def compute_tfidf(tokens, vocab, idf):
    vec = [0] * len(vocab)
    for word in tokens:
        if word in vocab:
            vec[vocab[word]] += 1
    for i in range(len(vec)):
        vec[i] *= idf[i]
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    return vec

# ===============================
# 4. دالة التنبؤ
# ===============================

def get_predictions(text):
    # --- تنظيف النص وحساب TF-IDF (4000 ميزة) ---
    tokens   = clean_text(text)
    vec_full = np.array(compute_tfidf(tokens, vocab, idf))   # shape (4000,)

    # --- النسخة الـ scaled (للـ LR / Perceptron / Ensemble) ---
    vec_scaled = (vec_full - mean_vals) / std_vals            # shape (4000,)
    vec_scaled_2d = vec_scaled.reshape(1, -1)                 # shape (1, 4000)

    # --- النسخة الـ raw TF-IDF (للـ MultinomialNB و BernoulliNB) ---
    # كلاهما اتدربوا على X_train_bal = TF-IDF خام بدون scaling
    vec_full_2d = vec_full.reshape(1, -1)                     # shape (1, 4000)

    results = {}

    # Multinomial NB → TF-IDF خام، نقطع بحجم الـ model
    if 'mnb' in models:
        mnb_size = models['mnb'].cond_prob[0].shape[0]
        vec_mnb  = vec_full[:mnb_size].reshape(1, -1)
        pred = models['mnb'].predict(vec_mnb)[0]
        results['Multinomial NB'] = "SPAM 🚫" if pred == 1 else "HAM ✅"

    # Bernoulli NB → نكتشف حجم الميزات من الـ model نفسه تلقائياً
    if 'bnb' in models:
        bnb_size = len(models['bnb'].prob[models['bnb'].classes[0]])
        vec_bnb  = vec_full[:bnb_size].reshape(1, -1)
        pred = models['bnb'].predict(vec_bnb)[0]
        results['Bernoulli NB'] = "SPAM 🚫" if pred == 1 else "HAM ✅"

    # Logistic Regression → scaled، نقطع بحجم الـ model
    if 'lr' in models:
        lr_size  = models['lr'].weights.shape[0]
        vec_lr   = vec_scaled[:lr_size].reshape(1, -1)
        pred = models['lr'].predict(vec_lr)[0]
        results['Logistic Reg'] = "SPAM 🚫" if pred == 1 else "HAM ✅"

    # Perceptron → scaled، نقطع بحجم الـ model
    if 'perceptron' in models:
        p_size   = models['perceptron'].weights.shape[0]
        vec_perc = vec_scaled[:p_size].reshape(1, -1)
        pred = models['perceptron'].predict(vec_perc)[0]
        results['Perceptron'] = "SPAM 🚫" if pred == 1 else "HAM ✅"

    # Ensemble Voting → scaled، نقطع بحجم الـ model (حجم أول موديل فيه)
    if 'ensemble' in models:
        first_model = models['ensemble'].models[0][1]
        if hasattr(first_model, 'weights'):
            ens_size = first_model.weights.shape[0]
        else:
            ens_size = len(first_model.prob[first_model.classes[0]])
        vec_ens  = vec_scaled[:ens_size].reshape(1, -1)
        pred = models['ensemble'].predict(vec_ens)[0]
        results['Ensemble Voting'] = "SPAM 🚫" if pred == 1 else "HAM ✅"

    return results

# ===============================
# 5. مسارات Flask
# ===============================

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not models or not vocab:
        return "Model files missing!", 500

    message = request.form.get('message', '').strip()
    if not message:
        return render_template('index.html', msg="Please enter some text!")

    results = get_predictions(message)
    return render_template(
        'index.html',
        msg=message,
        res1=results.get('Multinomial NB',  'N/A'),
        res2=results.get('Bernoulli NB',    'N/A'),
        res3=results.get('Logistic Reg',    'N/A'),
        res4=results.get('Ensemble Voting', 'N/A'),
        res5=results.get('Perceptron',      'N/A'),
    )

if __name__ == '__main__':
    app.run(debug=True)