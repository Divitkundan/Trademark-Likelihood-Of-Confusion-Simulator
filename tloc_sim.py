import difflib
import numpy as np
from PIL import Image
import imagehash
import io
import base64

# ---------- TEXT SIMILARITY ----------
def phonetic_similarity(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()

def embedding_similarity(a, b):
    # simple TF-IDF-like similarity using character n-grams
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    mat = tfidf.fit_transform([a, b]).toarray()
    num = np.dot(mat[0], mat[1])
    den = np.linalg.norm(mat[0]) * np.linalg.norm(mat[1])
    return float(num / den) if den else 0.0

# ---------- LOGO / IMAGE SIMILARITY ----------
def image_similarity(img1_b64, img2_b64):
    try:
        i1 = Image.open(io.BytesIO(base64.b64decode(img1_b64)))
        i2 = Image.open(io.BytesIO(base64.b64decode(img2_b64)))
        h1 = imagehash.average_hash(i1)
        h2 = imagehash.average_hash(i2)
        return 1 - (h1 - h2) / 64.0
    except:
        return 0.0

# ---------- FINAL CONFUSION SCORE ----------
def trademark_confusion(mark1, mark2, img1=None, img2=None):
    phonetic = phonetic_similarity(mark1, mark2)
    embedding = embedding_similarity(mark1, mark2)
    visual = image_similarity(img1, img2) if img1 and img2 else 0.0

    # weights (simple)
    score = (0.4 * phonetic) + (0.4 * embedding) + (0.2 * visual)
    return {
        "phonetic": phonetic,
        "textual": embedding,
        "visual": visual,
        "overall_confusion_probability": score
    }

# ---------- TEST ----------
if __name__ == "__main__":
    r = trademark_confusion("KAWASUKI", "KAWASAKI")
    print(r)
