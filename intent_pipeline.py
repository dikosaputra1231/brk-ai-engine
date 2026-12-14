"""Reusable text normalization, feature pipeline, domain-signal features, and OOS-aware wrapper.

Placed inside the ai_engine package (not under __main__) so joblib artifacts
saved during training can be loaded reliably by FastAPI serving services.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

# Lightweight Indonesian chat slang & abbreviation dictionary.
# Question words (apa, berapa, bagaimana, ada, what, how, can, etc.) are preserved.
SLANG_REPLACEMENTS: dict[str, str] = {
    "yg": "yang",
    "hrg": "harga",
    "hrga": "harga",
    "hrgnya": "harga",
    "harganya": "harga",
    "brp": "berapa",
    "bhn": "bahan",
    "bhnnya": "bahan",
    "uk": "ukuran",
    "ld": "lingkar dada",
    "po": "preorder",
    "pre-order": "preorder",
    "bwt": "buat",
    "sm": "sama",
    "trs": "terus",
    "smpe": "sampai",
    "sampe": "sampai",
    "klo": "kalau",
    "klu": "kalau",
    "kl": "kalau",
    "ga": "tidak",
    "gak": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "gk": "tidak",
    "bs": "bisa",
    "bsa": "bisa",
    "msh": "masih",
    "bkn": "bukan",
    "pndk": "pendek",
    "pjg": "panjang",
    "ato": "atau",
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "knp": "kenapa",
    "udh": "sudah",
    "sdh": "sudah",
    "blm": "belum",
    "dgn": "dengan",
    "dr": "dari",
    "bgt": "banget",
    "item": "hitam",
    "cewek": "wanita",
    "cowok": "pria",
    "ongkir": "ongkos kirim",
    "tf": "transfer",
    "trnyata": "ternyata",
    "hrs": "harus",
    "nyucinya": "mencuci",
    "nyetrika": "menyetrika",
    "nyimpen": "menyimpan",
    "tuker": "tukar",
    "pesen": "pesan",
    "rekomen": "rekomendasi",
    "cariin": "carikan",
    "nyari": "mencari",
    "dipake": "pakai",
    "pake": "pakai",
    "msk": "masuk",
    "aja": "saja",
    "negri": "negeri",
    "jt": "juta",
    "rb": "ribu",
}

_BRK_CODE_RE = re.compile(r"\bbrk-\d+\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9\-]+")
_SLANG_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(SLANG_REPLACEMENTS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# General Batik Riana Kesuma & e-commerce domain vocabularies (strictly derived from
# catalog/FAQ/e-commerce domain concepts; contains zero unseen-topic OOS test words).
APPAREL_CORE_TERMS: frozenset[str] = frozenset({
    "batik", "riana", "kesuma", "katalog", "busana", "baju", "pakaian", "atasan", "bawahan",
    "blus", "blouse", "dress", "gown", "gaun", "kebaya", "janggan", "outer", "blazer", "jaket",
    "jacket", "kemeja", "shirt", "shawl", "syal", "selendang", "stole", "scarf", "kain", "fabric",
    "rok", "skirt", "celana", "pants", "jeans", "sarong", "setelan", "sogan", "encim", "hokokai",
    "ifw", "monokrom", "monochrome", "hibiscus", "tumpal", "brokat", "lace", "renda", "obi",
    "sutra", "silk", "katun", "cotton", "viscose", "crepe", "crep", "bamboo", "organdy", "furing",
    "toko", "produk", "koleksi", "wanita", "pria", "womens", "mens", "casual",
})

SEARCH_CUE_TERMS: frozenset[str] = frozenset({
    "cari", "carikan", "mencari", "rekomendasi", "recommend", "recommended", "pilihan", "tampilkan",
    "koleksi", "opsi", "model", "cocok", "pantas", "suitable", "acara", "kondangan", "nikah",
    "pernikahan", "resepsi", "wedding", "gala", "dinner", "kantor", "ngantor", "kerja", "bisnis",
    "rapat", "formal", "semi-formal", "santai", "arisan", "kasual", "hadiah", "gift", "gifts",
    "cendera", "vip", "bawah", "under", "below", "maksimal", "budget", "anggaran", "ready", "stock",
    "which", "what", "available", "kategori",
})

DETAIL_CUE_TERMS: frozenset[str] = frozenset({
    "bahan", "material", "kain", "tekstur", "furing", "lining", "menerawang", "transparan",
    "panas", "gerah", "adem", "breathable", "warna", "color", "colors", "palet", "nuansa",
    "pewarna", "alami", "natural", "natural-dyed", "luntur", "fade", "motif", "corak",
    "cuci", "mencuci", "wash", "clean", "dry", "jemur", "menjemur", "setrika", "menyetrika",
    "simpan", "menyimpan", "store", "perawatan", "rawat", "awet", "ukuran", "size", "chart",
    "lingkar", "dada", "bahu", "pinggang", "panggul", "ketiak", "panjang", "lebar", "dimensi",
    "chest", "shoulder", "width", "sleeve", "cm", "sentimeter", "xs", "xl", "3l", "4l", "5l",
    "all", "armhole", "sleeves", "custom", "spesifikasi", "detail", "bedanya", "perbedaan",
    "difference", "lengan", "kerah",
})

FAQ_CUE_TERMS: frozenset[str] = frozenset({
    "pesan", "pemesanan", "order", "orders", "beli", "pembelian", "belanja", "checkout",
    "bayar", "pembayaran", "payment", "transfer", "qris", "kartu", "dp", "muka", "preorder",
    "estimasi", "waktu", "pengerjaan", "lead", "time", "lama", "hari", "kirim", "pengiriman",
    "shipping", "ekspedisi", "kurir", "courier", "internasional", "domestik", "negeri", "ongkos",
    "harga", "price", "prices", "kisaran", "rentang", "range", "biaya", "seragam", "korporat",
    "perusahaan", "keluarga", "bulk", "admin", "cs", "customer", "service", "operasional",
    "jam", "buka", "akun", "daftar", "login", "tamu", "bukti", "struk", "nota", "invoice",
    "tukar", "penukaran", "exchange", "batal", "pembatalan", "refund", "keluhan", "hubungi",
    "menghubungi", "website", "web", "online",
})

CORE_STORE_DOMAIN_TERMS: frozenset[str] = (
    APPAREL_CORE_TERMS
    | DETAIL_CUE_TERMS
    | FAQ_CUE_TERMS
    | frozenset({
        "rekomendasi", "katalog", "kondangan", "kantor", "ngantor",
        "hadiah", "anggaran", "budget", "ready", "stock", "kategori", "koleksi",
    })
)


def normalize_chat_text(text: str) -> str:
    """Normalize whitespace and Indonesian chat slang without dropping question words."""
    cleaned = " ".join(str(text).strip().casefold().split())
    cleaned = _SLANG_PATTERN.sub(lambda m: SLANG_REPLACEMENTS[m.group(1).casefold()], cleaned)
    return cleaned


class SlangNormalizer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying normalize_chat_text to an iterable of strings."""

    def fit(self, X: Iterable[str], y=None):  # noqa: N803
        self.is_fitted_ = True
        return self

    def transform(self, X: Iterable[str]) -> list[str]:  # noqa: N803
        return [normalize_chat_text(text) for text in X]


class DomainSignalExtractor(BaseEstimator, TransformerMixin):
    """Extract 10 lightweight numerical domain-relevance signals for Batik Riana Kesuma."""

    def fit(self, X: Iterable[str], y=None):  # noqa: N803
        self.is_fitted_ = True
        return self

    def transform(self, X: Iterable[str]) -> csr_matrix:  # noqa: N803
        rows: list[list[float]] = []
        for raw in X:
            norm = normalize_chat_text(raw)
            tokens = _TOKEN_RE.findall(norm)
            n_tokens = max(len(tokens), 1)
            tok_set = set(tokens)
            has_brk = 1.0 if _BRK_CODE_RE.search(norm) else 0.0
            core_hits = len(tok_set & CORE_STORE_DOMAIN_TERMS) + int(has_brk)
            rows.append([
                1.0 if core_hits == 0 else 0.0,
                1.0 if core_hits >= 1 else 0.0,
                1.0 if core_hits >= 2 else 0.0,
                min(core_hits / 5.0, 1.0),
                core_hits / n_tokens,
                min(len(tok_set & APPAREL_CORE_TERMS) / 3.0, 1.0),
                min(len(tok_set & SEARCH_CUE_TERMS) / 3.0, 1.0),
                min(len(tok_set & DETAIL_CUE_TERMS) / 3.0, 1.0),
                min(len(tok_set & FAQ_CUE_TERMS) / 3.0, 1.0),
                has_brk,
            ])
        return csr_matrix(np.asarray(rows, dtype=np.float64))


def build_feature_pipeline(
    use_slang: bool = True,
    use_char_ngrams: bool = True,
    use_domain_signals: bool = False,
    domain_weight: float = 1.0,
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
    sublinear_tf: bool = True,
) -> Pipeline:
    """Build a scikit-learn preprocessing + TF-IDF (+ optional domain-signal) feature pipeline."""
    text_branches: list[tuple[str, BaseEstimator]] = []
    word_steps: list[tuple[str, BaseEstimator]] = []
    if use_slang:
        word_steps.append(("slang", SlangNormalizer()))
    word_steps.append(
        ("tfidf", TfidfVectorizer(ngram_range=word_ngram_range, sublinear_tf=sublinear_tf))
    )
    text_branches.append(("word_tfidf", Pipeline(word_steps)))

    if use_char_ngrams:
        char_steps: list[tuple[str, BaseEstimator]] = []
        if use_slang:
            char_steps.append(("slang", SlangNormalizer()))
        char_steps.append(
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=char_ngram_range,
                    sublinear_tf=sublinear_tf,
                ),
            )
        )
        text_branches.append(("char_tfidf", Pipeline(char_steps)))

    weights: dict[str, float] = {name: 1.0 for name, _ in text_branches}
    if use_domain_signals:
        text_branches.append(("domain_signals", DomainSignalExtractor()))
        weights["domain_signals"] = float(domain_weight)

    if len(text_branches) == 1:
        return Pipeline([("features", text_branches[0][1])])
    return Pipeline([("features", FeatureUnion(text_branches, transformer_weights=weights))])


class ThresholdedIntentClassifier(BaseEstimator, ClassifierMixin):
    """Wraps a text classification pipeline with an optional out-of-scope rejection threshold.

    When oos_threshold is set:
      - For probability models (predict_proba): if the best predicted class is in-scope
        and its probability is below oos_threshold, fall back to oos_label.
      - For margin models (decision_function, e.g. LinearSVC): if the best predicted class
        is in-scope and its one-vs-rest decision score is below oos_threshold, fall back
        to oos_label.
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        oos_threshold: float | None = None,
        oos_label: str = "out_of_scope",
    ) -> None:
        self.estimator = estimator
        self.oos_threshold = oos_threshold
        self.oos_label = oos_label

    def fit(self, X: Iterable[str], y: Iterable[str]):  # noqa: N803
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(list(X), list(y))
        self.classes_ = self.estimator_.classes_
        return self

    def _raw_scores(self, X: Iterable[str]) -> tuple[np.ndarray, str]:  # noqa: N803
        texts = list(X)
        if hasattr(self.estimator_, "predict_proba"):
            return self.estimator_.predict_proba(texts), "proba"
        if hasattr(self.estimator_, "decision_function"):
            scores = self.estimator_.decision_function(texts)
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
            return scores, "margin"
        raise AttributeError("Wrapped estimator must support predict_proba or decision_function.")

    def predict_with_scores(self, X: Iterable[str]) -> list[dict[str, object]]:  # noqa: N803
        scores, score_type = self._raw_scores(X)
        results: list[dict[str, object]] = []
        for row in scores:
            best_idx = int(np.argmax(row))
            raw_label = str(self.classes_[best_idx])
            best_score = float(row[best_idx])
            fallback = False
            final_label = raw_label
            if (
                self.oos_threshold is not None
                and raw_label != self.oos_label
                and best_score < self.oos_threshold
            ):
                final_label = self.oos_label
                fallback = True
            results.append(
                {
                    "intent": final_label,
                    "raw_intent": raw_label,
                    "score": round(best_score, 4),
                    "score_type": score_type,
                    "oos_fallback_triggered": fallback,
                }
            )
        return results

    def predict(self, X: Iterable[str]) -> np.ndarray:  # noqa: N803
        return np.array([item["intent"] for item in self.predict_with_scores(X)], dtype=object)
