"""Which meter is this verse?

    python predict.py --text "يا ضيفَ طيفٍ ما هَداهُ لمَضجَعي"
    python predict.py --file verses.txt
    python predict.py --text "..." --no-diacritics
"""

import argparse
import json
from pathlib import Path

import joblib

from normalize import clean, undiacritized

MODELS = Path(__file__).parent / "models"
ARABIC = {
    "taweel": "الطويل", "madeed": "المديد", "baseet": "البسيط", "wafer": "الوافر",
    "kamel": "الكامل", "hazaj": "الهزج", "rajaz": "الرجز", "ramal": "الرمل",
    "saree": "السريع", "munsareh": "المنسرح", "khafeef": "الخفيف",
    "mutadarak": "المتدارك", "mutakareb": "المتقارب", "mujtath": "المجثت",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--file", help="one verse per line")
    ap.add_argument("--no-diacritics", action="store_true",
                    help="strip the vowel marks first (the harder, realistic case)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    texts = []
    if args.text:
        texts.append(args.text)
    if args.file:
        texts.extend(line.strip() for line in Path(args.file).read_text().splitlines()
                     if line.strip())
    if not texts:
        ap.error("pass --text or --file")

    model_path = args.model or str(
        MODELS / ("meter_model_proba.joblib" if args.json else "meter_model.joblib"))
    pipeline = joblib.load(model_path)
    cleaner = undiacritized if args.no_diacritics else clean

    out = []
    for text in texts:
        cleaned = cleaner(text)
        if args.json:
            proba = pipeline.predict_proba([cleaned])[0]
            classes = list(pipeline.classes_)
            ranked = sorted(zip(classes, proba), key=lambda pair: pair[1], reverse=True)
            out.append({"text": text, "prediction": ranked[0][0],
                        "probabilities": {c: round(float(p), 4) for c, p in ranked}})
        else:
            pred = pipeline.predict([cleaned])[0]
            print(f"{pred:12s} {ARABIC.get(pred, '')}   {text}")
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
