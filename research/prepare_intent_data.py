"""Prepare local DS datasets and build the anti-leakage 4-intent dataset v2.

Copies cleaned DS deliverables into ai_engine/data/local/ (keeping workspace root
files untouched as backup) and builds ai_engine/data/intent/intent_dataset_v2.csv
combining:
  1. DS intent_dataset_full_split.csv (mapped deterministically 10 -> 4 intents)
  2. ai_engine/data/intent/intent_synthetic_v1.csv (existing 4-intent baseline)
  3. Train-only multilingual/slang/OOS augmentation (never added to val or test)
"""

from __future__ import annotations

import csv
import hashlib
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..intents import INTENT_LABELS

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = AI_ENGINE_DIR.parent
LOCAL_DATA_DIR = AI_ENGINE_DIR / "data" / "local"
KNOWLEDGE_DATA_DIR = AI_ENGINE_DIR / "data" / "knowledge"
V1_DATASET_PATH = AI_ENGINE_DIR / "data" / "intent" / "intent_synthetic_v1.csv"
V2_DATASET_PATH = AI_ENGINE_DIR / "data" / "intent" / "intent_dataset_v2.csv"

KNOWLEDGE_FILES_TO_SYNC = [
    "katalog_produk_clean.json",
    "faq_clean.json",
    "size_chart_clean.json",
]

DS_FILES_TO_COPY = [
    "katalog_produk_clean.json",
    "katalog_produk_clean.csv",
    "faq_clean.json",
    "faq_clean.csv",
    "size_chart_clean.json",
    "size_chart_clean.csv",
    "cleaning_validation_report.json",
    "intent_dataset_full_split.csv",
    "intent_train.csv",
    "intent_val.csv",
    "intent_test.csv",
    "rag_golden_eval_full.json",
    "rag_golden_eval_test.json",
    "split_validation_report.json",
]

# Deterministic 1-to-1 mapping from DS 10 sub-intents to Project Plan 4 core intents.
DS_TO_CORE_INTENT: dict[str, str] = {
    "rekomendasi_produk": "product_search",
    "rekomendasi_acara": "product_search",
    "spesifikasi_produk": "product_detail",
    "tanya_bahan": "product_detail",
    "tanya_warna": "product_detail",
    "panduan_perawatan": "product_detail",
    "cek_ukuran": "product_detail",
    "info_pemesanan": "purchase_faq",
    "cek_harga": "purchase_faq",
    "out_of_scope": "out_of_scope",
}


@dataclass(frozen=True)
class IntentRow:
    question_id: str
    text: str
    intent: str
    original_intent: str
    paraphrase_group: str
    split: str
    data_origin: str
    source_dataset: str


# Train-only augmentation: balances all 4 intents across formal ID, chat slang,
# English, and broad out-of-scope topics. Strictly assigned to split="train".
TRAIN_AUGMENTATION: list[tuple[str, str, str]] = [
    # --- product_search (ID formal, slang, English) ---
    ("aug-search-slang-1", "product_search", "min ada dress batik sutra yg ready stock buat kondangan ga?"),
    ("aug-search-slang-2", "product_search", "kak cariin outer batik warna biru ato navy bwt ngantor dong"),
    ("aug-search-slang-3", "product_search", "syal batik yg bahannya silk ato katun dibawah 1 juta ada apa aja?"),
    ("aug-search-slang-4", "product_search", "rekomen baju batik cewek buat acara gala dinner dong min"),
    ("aug-search-slang-5", "product_search", "ada setelan kebaya janggan koleksi ifw 2026 yg warna hijau ga?"),
    ("aug-search-slang-6", "product_search", "kemeja batik cowok yg adem buat kerja kantoran ada pilihan apa?"),
    ("aug-search-slang-7", "product_search", "koleksi kain batik lembaran yg cocok bwt seragam keluarga apa aja ya?"),
    ("aug-search-slang-8", "product_search", "blouse batik encim ato atasan katun yg ready ada gak kak?"),
    ("aug-search-slang-9", "product_search", "cari selendang sutra yg bagus buat hadiah vip kantor dong"),
    ("aug-search-slang-10", "product_search", "pilihan baju batik motif sogan buat acara formal wanita apa saja?"),
    ("aug-search-en-1", "product_search", "Which silk batik dresses or gowns do you recommend for a formal gala dinner?"),
    ("aug-search-en-2", "product_search", "Do you have any ready stock cotton batik blouses or outer sets under 3 million?"),
    ("aug-search-en-3", "product_search", "Show me women's batik shawls and stoles suitable for corporate gifts."),
    ("aug-search-en-4", "product_search", "What casual batik outfits from Indonesia Fashion Week 2026 are available?"),
    ("aug-search-en-5", "product_search", "Can you recommend a smart-casual batik blazer set for office meetings?"),
    ("aug-search-en-6", "product_search", "Which blue or navy batik outer pieces do you have in the catalog?"),
    ("aug-search-en-7", "product_search", "Are there any natural-dyed men's cotton batik shirts in your collection?"),
    ("aug-search-en-8", "product_search", "What traditional kebaya and sarong sets are suitable for a wedding reception?"),
    ("aug-search-en-9", "product_search", "Looking for a lightweight viscose or bamboo silk scarf, what options do you have?"),
    ("aug-search-en-10", "product_search", "Which batik items feature gold foil accents in the Women's collection?"),
    ("aug-search-id-1", "product_search", "Koleksi batik wanita bernuansa monokrom hitam putih ada pilihan model apa saja?"),
    ("aug-search-id-2", "product_search", "Rekomendasi busana batik premium untuk menghadiri acara kenegaraan atau resepsi."),
    ("aug-search-id-3", "product_search", "Ada pilihan long outer batik yang cocok dipadukan untuk acara arisan santai?"),
    ("aug-search-id-4", "product_search", "Produk syal atau stole batik apa yang paling cocok untuk cendera mata resmi?"),
    ("aug-search-id-5", "product_search", "Tampilkan pilihan batik berbahan sutra crepe yang tersedia di katalog."),
    # --- product_detail (specifications, material, color, care, sizing; ID, slang, EN) ---
    ("aug-detail-slang-1", "product_detail", "klo ld 100 cm buat cewek msk uk M ato L ya min?"),
    ("aug-detail-slang-2", "product_detail", "baju batik sutra cara nyucinya hrs dry clean ya kak?"),
    ("aug-detail-slang-3", "product_detail", "outer blazer sogan yg itu bhnnya sutra ato katun ya? pake furing ga?"),
    ("aug-detail-slang-4", "product_detail", "klo cowok ld 116 cm sm lebar bahu 47 pake size apa min?"),
    ("aug-detail-slang-5", "product_detail", "bedanya bahan silk biasa sm silk crepe dan bamboo silk apa sih kak?"),
    ("aug-detail-slang-6", "product_detail", "batik pewarna alami pas dicuci pertama kali luntur gak min?"),
    ("aug-detail-slang-7", "product_detail", "ukuran panjang lebar shawl sama scarf brp cm ya?"),
    ("aug-detail-slang-8", "product_detail", "klo beli uk L trs kegedean bs tuker size ga kak?"),
    ("aug-detail-slang-9", "product_detail", "cara nyetrika sm nyimpen kebaya brokat biar awet gmn ya?"),
    ("aug-detail-slang-10", "product_detail", "detail warna sm bahan produk BRK-004 apa aja min?"),
    ("aug-detail-en-1", "product_detail", "What is the chest size and shoulder width for Women's size M on the size chart?"),
    ("aug-detail-en-2", "product_detail", "Does the Silk Batik Dress come with an inner lining so it is not see-through?"),
    ("aug-detail-en-3", "product_detail", "What is the difference between Silk, Silk Crepe, and Bamboo Silk fabrics?"),
    ("aug-detail-en-4", "product_detail", "How should I wash and iron cotton or viscose batik garments at home?"),
    ("aug-detail-en-5", "product_detail", "Will natural-dyed batik colors fade during the first wash?"),
    ("aug-detail-en-6", "product_detail", "What are the exact dimensions of the Silk Batik Shawl and Stole?"),
    ("aug-detail-en-7", "product_detail", "Can I exchange the size if a ready-stock blouse does not fit well?"),
    ("aug-detail-en-8", "product_detail", "How do I store silk batik gowns and lace kebaya long-term in a wardrobe?"),
    ("aug-detail-en-9", "product_detail", "What fabric and color details does Green Hibiscus Outer & Skirt Set have?"),
    ("aug-detail-en-10", "product_detail", "Which sizes are available for Men's shirts and what is the chest measurement for XL?"),
    # --- purchase_faq (pricing, PO, payment, shipping, CS, bulk orders; ID, slang, EN) ---
    ("aug-faq-slang-1", "purchase_faq", "min cara pesen lewat website gmn ya? hrs bikin akun dulu ga?"),
    ("aug-faq-slang-2", "purchase_faq", "estimasi pengerjaan barang pre-order brp hari kerja kak?"),
    ("aug-faq-slang-3", "purchase_faq", "hrg di katalog udh termasuk ongkir blm min?"),
    ("aug-faq-slang-4", "purchase_faq", "bayarnya bs pake transfer bank, kartu kredit, ato qris ga?"),
    ("aug-faq-slang-5", "purchase_faq", "kirim paket pake ekspedisi apa ya? bs kirim ke malaysia ato singapura?"),
    ("aug-faq-slang-6", "purchase_faq", "kenapa ada produk yg tulisannya Pre-Order dan ga ada hrgnya min?"),
    ("aug-faq-slang-7", "purchase_faq", "kisaran hrg produk batik riana kesuma dr brp smpe brp ya?"),
    ("aug-faq-slang-8", "purchase_faq", "jam operasional cs batik riana kesuma hari apa sm jam brp aja?"),
    ("aug-faq-slang-9", "purchase_faq", "bs pesen seragam batik buat keluarga ato perusahaan ga kak?"),
    ("aug-faq-slang-10", "purchase_faq", "knp produk yg namanya sama hrgnya bs beda ato berbentuk rentang harga?"),
    ("aug-faq-slang-11", "purchase_faq", "min syal batik yg paling terjangkau hrgnya mulai dr brp?"),
    ("aug-faq-slang-12", "purchase_faq", "klo order barang PO bayar DP dulu brp persen ya kak?"),
    ("aug-faq-en-1", "purchase_faq", "How do I place an order on the Batik Riana Kesuma website?"),
    ("aug-faq-en-2", "purchase_faq", "How many working days does it take to process a Pre-Order item?"),
    ("aug-faq-en-3", "purchase_faq", "What payment methods are accepted for online orders and Pre-Orders?"),
    ("aug-faq-en-4", "purchase_faq", "Are catalog prices inclusive of shipping fees or billed separately?"),
    ("aug-faq-en-5", "purchase_faq", "Which domestic and international shipping couriers do you use?"),
    ("aug-faq-en-6", "purchase_faq", "Do you accept bulk corporate uniform or family set orders?"),
    ("aug-faq-en-7", "purchase_faq", "What are your customer service operating hours and working days?"),
    ("aug-faq-en-8", "purchase_faq", "Why do some products show Pre-Order or Contact Us instead of a fixed price?"),
    ("aug-faq-en-9", "purchase_faq", "What is the general price range across shawls, shirts, and ready-to-wear sets?"),
    ("aug-faq-en-10", "purchase_faq", "Why do items with the same product name sometimes have different prices or a price range?"),
    ("aug-faq-id-1", "purchase_faq", "Bagaimana alur pemesanan produk Pre-Order dan konfirmasi pembayarannya?"),
    ("aug-faq-id-2", "purchase_faq", "Apakah tersedia layanan pengiriman ekspres ke luar pulau Jawa maupun luar negeri?"),
    ("aug-faq-id-3", "purchase_faq", "Berapa rentang harga koleksi syal, kemeja pria, dan busana siap pakai?"),
    ("aug-faq-id-4", "purchase_faq", "Apakah biaya ongkos kirim dihitung terpisah dari harga yang tertera di katalog?"),
    ("aug-faq-id-5", "purchase_faq", "Metode transfer dan pembayaran digital apa saja yang didukung toko ini?"),
    ("aug-faq-id-6", "purchase_faq", "Kapan jadwal admin layanan pelanggan aktif melayani konsultasi pemesanan?"),
    # --- out_of_scope (broad general topics + non-store products/services + EN & slang) ---
    ("aug-oos-general-1", "out_of_scope", "Siapa presiden pertama Republik Indonesia dan kapan kemerdekaan diproklamasikan?"),
    ("aug-oos-general-2", "out_of_scope", "Tolong bantu hitung hasil akar kuadrat dari 144 ditambah 25."),
    ("aug-oos-general-3", "out_of_scope", "Berapa nilai tukar kurs dolar Amerika terhadap rupiah hari ini?"),
    ("aug-oos-general-4", "out_of_scope", "Bagaimana cara mengatasi laptop Windows yang lemot dan sering hang?"),
    ("aug-oos-general-5", "out_of_scope", "Rekomendasi film komedi terbaru yang sedang tayang di bioskop minggu ini apa ya?"),
    ("aug-oos-general-6", "out_of_scope", "Apa saja gejala demam berdarah dan obat penurun panas yang aman?"),
    ("aug-oos-general-7", "out_of_scope", "Berapa jarak tempuh dari Surabaya ke Yogyakarta lewat jalan tol?"),
    ("aug-oos-general-8", "out_of_scope", "Tolong buatkan contoh kode Python untuk mengurutkan angka dalam array."),
    ("aug-oos-general-9", "out_of_scope", "Apa perbedaan antara saham blue chip dan reksa dana pasar uang?"),
    ("aug-oos-general-10", "out_of_scope", "Bagaimana cara menghitung keliling lingkaran jika jari-jarinya 14 cm?"),
    ("aug-oos-general-11", "out_of_scope", "Rekomendasi kafe estetik dan tempat makan enak di daerah Kemang dong."),
    ("aug-oos-general-12", "out_of_scope", "Bagaimana cara mengurus perpanjangan paspor elektronik secara online?"),
    ("aug-oos-nonstore-1", "out_of_scope", "Apakah toko ini menjual jam tangan mewah, kacamata hitam, atau perhiasan emas?"),
    ("aug-oos-nonstore-2", "out_of_scope", "Ada jual laptop gaming, smartphone, atau aksesoris elektronik gak min?"),
    ("aug-oos-nonstore-3", "out_of_scope", "Apakah Batik Riana Kesuma menyediakan jasa katering dan dekorasi gedung pernikahan?"),
    ("aug-oos-nonstore-4", "out_of_scope", "Bisa pesan sepatu sneakers kulit, sandal pesta, atau koper kabin di sini?"),
    ("aug-oos-nonstore-5", "out_of_scope", "Apakah tersedia layanan sewa mobil pengantin dan fotografer prewedding?"),
    ("aug-oos-nonstore-6", "out_of_scope", "Min jual skincare, lipstik, atau paket make up wisuda gak?"),
    ("aug-oos-nonstore-7", "out_of_scope", "Apakah di sini menjual perlengkapan bayi, baju balita, atau mainan anak?"),
    ("aug-oos-nonstore-8", "out_of_scope", "Bisa beli tiket pesawat murah dan booking hotel bintang lima lewat chatbot ini?"),
    ("aug-oos-nonstore-9", "out_of_scope", "Apakah ada program kredit tanpa agunan, paylater cicilan, atau pinjaman modal?"),
    ("aug-oos-nonstore-10", "out_of_scope", "Apakah toko menjual mukena bordir, sajadah travel, atau sarung tenun?"),
    ("aug-oos-nonstore-11", "out_of_scope", "Apakah buka lowongan kerja admin gudang atau magang desain grafis bulan ini?"),
    ("aug-oos-nonstore-12", "out_of_scope", "Bisa minta alamat rumah pribadi pemilik brand atau lokasi pabrik jahitnya?"),
    ("aug-oos-en-1", "out_of_scope", "What is the weather forecast in Jakarta or Bali this weekend?"),
    ("aug-oos-en-2", "out_of_scope", "Can you recommend the best Indonesian restaurant near Grand Indonesia?"),
    ("aug-oos-en-3", "out_of_scope", "How do I calculate compound interest on a five-year bank deposit?"),
    ("aug-oos-en-4", "out_of_scope", "Do you sell leather handbags, high heels, or luxury perfumes here?"),
    ("aug-oos-en-5", "out_of_scope", "Can you help me debug a JavaScript error in my React application?"),
    ("aug-oos-en-6", "out_of_scope", "Do you offer wedding photography, makeup artist packages, or dress rentals?"),
]


def copy_ds_files() -> list[Path]:
    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    missing: list[str] = []
    for filename in DS_FILES_TO_COPY:
        src = WORKSPACE_ROOT / filename
        if not src.exists():
            missing.append(filename)
            continue
        dst = LOCAL_DATA_DIR / filename
        shutil.copy2(src, dst)
        copied.append(dst)
    if missing:
        raise FileNotFoundError(
            f"File DS berikut belum ditemukan di {WORKSPACE_ROOT}: {', '.join(missing)}"
        )

    # Also sync self-contained knowledge bundle for Docker/HF Spaces deployment
    KNOWLEDGE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename in KNOWLEDGE_FILES_TO_SYNC:
        shutil.copy2(WORKSPACE_ROOT / filename, KNOWLEDGE_DATA_DIR / filename)
    legacy_sc = KNOWLEDGE_DATA_DIR / "size_chart_complete.json"
    if legacy_sc.exists():
        legacy_sc.unlink()
    return copied


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def load_ds_intent_rows(path: Path) -> list[IntentRow]:
    rows: list[IntentRow] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for item in reader:
            orig_intent = (item["expected_intent"] or "").strip()
            if orig_intent not in DS_TO_CORE_INTENT:
                raise ValueError(f"Label DS tidak dikenal: {orig_intent!r}")
            split = (item["split"] or "").strip()
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"Split DS tidak valid: {split!r}")
            rows.append(
                IntentRow(
                    question_id=f"DS-{item['qa_id'].strip()}",
                    text=normalize_whitespace(item["user_query"]),
                    intent=DS_TO_CORE_INTENT[orig_intent],
                    original_intent=orig_intent,
                    paraphrase_group=f"ds:{item['paraphrase_group_id'].strip()}",
                    split=split,
                    data_origin="ds_golden_synthetic",
                    source_dataset="ds_intent_v1",
                )
            )
    return rows


def load_v1_intent_rows(path: Path) -> list[IntentRow]:
    rows: list[IntentRow] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for item in reader:
            intent = (item["intent"] or "").strip()
            if intent not in INTENT_LABELS:
                raise ValueError(f"Label v1 tidak dikenal: {intent!r}")
            rows.append(
                IntentRow(
                    question_id=f"V1-{item['question_id'].strip()}",
                    text=normalize_whitespace(item["text"]),
                    intent=intent,
                    original_intent=intent,
                    paraphrase_group=f"v1:{item['paraphrase_group'].strip()}",
                    split=(item["split"] or "").strip(),
                    data_origin=(item.get("data_origin") or "synthetic").strip(),
                    source_dataset="ai_synthetic_v1",
                )
            )
    return rows


def build_augmented_rows() -> list[IntentRow]:
    rows: list[IntentRow] = []
    for idx, (group, intent, text) in enumerate(TRAIN_AUGMENTATION, start=1):
        if intent not in INTENT_LABELS:
            raise ValueError(f"Label augmentasi tidak valid: {intent!r}")
        rows.append(
            IntentRow(
                question_id=f"AUG-{idx:03d}",
                text=normalize_whitespace(text),
                intent=intent,
                original_intent=intent,
                paraphrase_group=f"aug:{group}",
                split="train",
                data_origin="augmented",
                source_dataset="ai_aug_v2",
            )
        )
    return rows


def validate_anti_leakage(rows: list[IntentRow]) -> None:
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    group_to_split: dict[str, str] = {}

    for row in rows:
        if row.intent not in INTENT_LABELS:
            raise ValueError(f"{row.question_id}: intent tidak valid {row.intent!r}")
        if row.split not in {"train", "validation", "test"}:
            raise ValueError(f"{row.question_id}: split tidak valid {row.split!r}")
        if row.source_dataset == "ai_aug_v2" and row.split != "train":
            raise ValueError(f"{row.question_id}: data augmentasi wajib hanya di split train!")
        if row.question_id in seen_ids:
            raise ValueError(f"Duplicate question_id: {row.question_id}")
        key = row.text.casefold()
        if key in seen_texts:
            raise ValueError(f"Duplicate text detected ({row.question_id}): {row.text!r}")
        prev_split = group_to_split.setdefault(row.paraphrase_group, row.split)
        if prev_split != row.split:
            raise ValueError(
                f"Paraphrase group leakage: {row.paraphrase_group!r} di {prev_split} & {row.split}"
            )
        seen_ids.add(row.question_id)
        seen_texts.add(key)


def write_v2_dataset(rows: list[IntentRow], output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_id",
        "text",
        "intent",
        "original_intent",
        "paraphrase_group",
        "split",
        "data_origin",
        "source_dataset",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)
    return hashlib.sha256(output_path.read_bytes()).hexdigest()


def main() -> None:
    copied = copy_ds_files()
    print(f"Berhasil menyalin {len(copied)} file DS ke {LOCAL_DATA_DIR}")

    ds_rows = load_ds_intent_rows(LOCAL_DATA_DIR / "intent_dataset_full_split.csv")
    v1_rows = load_v1_intent_rows(V1_DATASET_PATH)
    aug_rows = build_augmented_rows()

    all_rows = ds_rows + v1_rows + aug_rows
    validate_anti_leakage(all_rows)
    sha256 = write_v2_dataset(all_rows, V2_DATASET_PATH)

    print(f"\nDataset v2 tersimpan di: {V2_DATASET_PATH}")
    print(f"Total baris: {len(all_rows)} | SHA-256: {sha256}")
    for split in ("train", "validation", "test"):
        subset = [r for r in all_rows if r.split == split]
        by_intent = Counter(r.intent for r in subset)
        by_src = Counter(r.source_dataset for r in subset)
        print(f"  [{split:10s}] total={len(subset):3d} | intents={dict(by_intent)} | sources={dict(by_src)}")


if __name__ == "__main__":
    main()
