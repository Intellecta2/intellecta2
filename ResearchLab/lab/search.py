"""Search independent, fictional civic rules. Run with a query to inspect rankings."""
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# One rule, two English queries and two Romanized Hindi queries per intent.
ROWS = [
    ("Replace a lost bus pass at the transit office", "lost pass", "bus pas replacement", "bus pass kho gaya", "naya bus pas"),
    ("Renew a library card online before expiry", "renew card", "libary expired", "library card badhana hai", "kitab ka card"),
    ("Report broken street lights with a pole number", "broken lamp", "streetlight dark", "sadak ki light kharab", "batti band"),
    ("Pay a water bill using your account number", "pay bill", "watr charges", "pani ka bill", "jal ka paisa"),
    ("Correct a name on a birth certificate with proof", "birth name", "certifcate correction", "janam praman patra", "naam sudhar"),
    ("Book a bulky waste pickup by phone", "waste pickup", "garbage collection", "kachra uthana", "kooda gadi"),
    ("Report a water leak to the repair desk", "water repair", "leaking pipe", "pani leak", "nal tut gaya"),
    ("Appeal a parking fine with a ticket copy", "appeal fine", "parkng penalty", "parking challan", "gaadi jurmana"),
    ("Update the address on a library card with proof", "update address", "libary adress", "pata badlo", "card ka address"),
    ("Check a bus timetable by route number", "bus route", "buses timing", "bus ka samay", "kab aayegi bus"),
]
GLOSSARY = dict(pani="water", janam="birth", naam="name", kachra="waste",
                pata="address", samay="timetable", challan="fine", sadak="street",
                kho="lost", badhana="renew")


def rank(query, chars=False, translate=False):
    if translate:
        query = " ".join(GLOSSARY.get(w, w) for w in query.lower().split())
    options = dict(analyzer="char_wb", ngram_range=(3, 5)) if chars else {}
    model = TfidfVectorizer(**options)
    docs = model.fit_transform([r[0] for r in ROWS])
    scores = (docs @ model.transform([query]).T).toarray().ravel()
    return [(int(i), float(scores[i])) for i in np.argsort(-scores) if scores[i] > 0]


def evaluate(hindi=False):
    result = {}
    for enhanced in (False, True):
        misses, rr = [], []
        for target, row in enumerate(ROWS):
            for q in (row[3:] if hindi else row[1:3]):
                hits = [i for i, score in rank(q, enhanced and not hindi, enhanced and hindi)]
                rr.append(1 / (hits.index(target) + 1) if target in hits else 0)
                if hits[:1] != [target]:
                    misses.append(q)
        key = ("glossary" if hindi else "character") if enhanced else "word"
        result[key] = dict(top1=1-len(misses)/len(rr), mrr=float(np.mean(rr)), misses=misses)
    return result


if __name__ == "__main__":
    query = " ".join(sys.argv[1:])
    for i, score in rank(query, True, True):
        print(f"{score:.3f}", ROWS[i][0])
