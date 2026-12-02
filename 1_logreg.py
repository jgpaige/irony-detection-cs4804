"""Enhanced logistic regression with validation-only feature ablation.
Owner: Harin Kellampalli
Run: python 1_logreg.py
"""
import re
import json
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from src.evaluate import compute_metrics, save_results

SEED = 42
C_VALUES = [0.01, 0.1, 1, 10, 100]
POS = set('love loves loved like great amazing wonderful perfect best happy awesome fantastic excellent enjoy glad brilliant good nice beautiful thanks lucky'.split())
NEG = set('hate hates hated awful terrible worst bad horrible annoying sucks stupid sad angry boring miserable disappointing traffic stuck pain fail failed sick tired late broken'.split())
NEGATION = set('not no never neither nothing nobody hardly cannot cant dont didnt isnt wasnt wont'.split())
INTENSIFIERS = set('very really absolutely totally literally extremely completely incredibly so super definitely'.split())

FEATURE_NAMES = ['words', 'characters', 'uppercase_ratio', 'uppercase_words', 'elongated_words', 'exclamations', 'questions', 'repeated_punctuation', 'quotes', 'hashtags', 'mentions', 'emoji_like_symbols', 'positive_words', 'negative_words', 'sentiment_balance', 'sentiment_contrast', 'negations', 'intensifiers', 'contrast_markers', 'positive_with_negation']

def linguistic_features(text):
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    normalized = [re.sub(r'(.)\1{2,}', r'\1', w.lower()).replace("'", '') for w in words]
    # Retain original spelling as well: collapsing repetitions can alter real words.
    tokens = [w.lower().replace("'", '') for w in words]
    pos = sum(a in POS or b in POS for a,b in zip(tokens, normalized))
    neg = sum(a in NEG or b in NEG for a,b in zip(tokens, normalized))
    negations = sum(w in NEGATION or w.endswith('nt') and raw.lower().endswith("n't") for w,raw in zip(tokens,words))
    letters = sum(c.isalpha() for c in text)
    return [len(words), len(text), sum(c.isupper() for c in text)/max(1,letters),
            sum(w.isupper() and len(w)>1 for w in words),
            sum(bool(re.search(r'(.)\1{2,}', w.lower())) for w in words),
            text.count('!'), text.count('?'), len(re.findall(r'[!?\.]{2,}',text)),
            len(re.findall(r'["“”‘’]',text)), text.count('#'), text.count('@'),
            len(re.findall(r'[\U0001F300-\U0001FAFF\u2600-\u27BF]',text)),
            pos, neg, pos-neg, int(pos>0 and neg>0), negations,
            sum(w in INTENSIFIERS for w in tokens),
            sum(w in {'but','yet','although','however','though'} for w in tokens),
            int(pos>0 and negations>0)]

class LinguisticFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return np.asarray([linguistic_features(str(t)) for t in X], dtype=float)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)

CONFIGS = {'A_word': (False, False), 'B_word_char': (True, False),
           'C_word_linguistic': (False, True), 'D_full_hybrid': (True, True)}
def build_features(use_char, use_linguistic):
    blocks = [('word', TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True, token_pattern=r'(?u)\b\w+\b'))]
    if use_char:
        blocks.append(('char', TfidfVectorizer(analyzer='char', ngram_range=(3,5), min_df=2, sublinear_tf=True)))
    if use_linguistic:
        blocks.append(('linguistic', Pipeline([('extract', LinguisticFeatures()), ('scale', StandardScaler())])))
    return FeatureUnion(blocks)

def main():
    from src.data import load_irony
    data = load_irony()
    train, val, test = (data[s] for s in ('train','validation','test'))
    for name, df in data.items():
        if df['text'].isna().any() or not set(df['label']).issubset({0,1}):
            raise ValueError(f'Invalid data in {name}')
        print(name, len(df), df['label'].value_counts().to_dict())
    trials = []
    best = None
    for name, flags in CONFIGS.items():
        features = build_features(*flags)
        X_train = features.fit_transform(train['text'])
        X_val = features.transform(val['text'])
        for c in C_VALUES:
            model = LogisticRegression(C=c, max_iter=3000, solver='liblinear', random_state=SEED)
            model.fit(X_train, train['label'])
            metrics = compute_metrics(val['label'], model.predict(X_val))
            row = {'configuration': name, 'C': c, 'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy'], 'n_features': X_train.shape[1]}
            trials.append(row)
            print(f"{name:20} C={c:6g} validation macro-F1={row['macro_f1']:.4f}")
            # Strict improvement; ties retain earlier (simpler) configuration and smaller C.
            if best is None or row['macro_f1'] > best[0]['macro_f1']:
                best = (row, features, model)
    selected, features, model = best
    print('Selected:', selected)
    ablation = [max((r for r in trials if r['configuration']==name), key=lambda r:r['macro_f1']) for name in CONFIGS]
    out = Path(__file__).resolve().parent / 'results'
    out.mkdir(exist_ok=True)
    (out / 'logreg_ablation.json').write_text(json.dumps({'selection_metric':'validation macro_f1','seed':SEED,'best_per_configuration':ablation,'all_trials':trials,'selected':selected,'linguistic_features':FEATURE_NAMES}, indent=2))
    # Test is transformed and predicted only after validation-based selection.
    preds = model.predict(features.transform(test['text']))
    save_results('logreg', test['text'], test['label'], preds, extra={'approach':'TF-IDF + linguistic feature ablation + Logistic Regression','selected_configuration':selected['configuration'],'C':selected['C'],'validation_macro_f1':selected['macro_f1'],'seed':SEED})

if __name__ == '__main__':
    main()



