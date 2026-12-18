"""Arabic text normalisation.

clean()     -> used on training targets: strips diacritics, tatweel, punctuation.
normalize() -> used before scoring (WER/CER): clean() + Alef/Yaa/Taa-marbuta
               unification, the orthographic normalisation used by Paper 2 and
               missing from Paper 1.
"""
import re
import unicodedata

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ORTHO = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = DIACRITICS.sub("", text).replace(TATWEEL, "").translate(DIGITS)
    # Unicode punctuation/symbols -> space (covers ، ؛ ؟ « » etc.)
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.lower().split())


def normalize(text: str) -> str:
    return clean(text).translate(ORTHO)


if __name__ == "__main__":
    assert clean("مَرْحَباً، بِكُم!") == "مرحبا بكم"
    assert normalize("إلى المدرسةِ الأولى") == "الي المدرسه الاولي"
    assert clean("العـــربية ٢٠٢٥") == "العربية 2025"
    print("normalize.py ok")
