# Panduan kerja AI Engine A26-CS304

Berlaku untuk `ai_engine/`. Gunakan panduan ini saat menyiapkan data, melatih model, mengubah alur chatbot, atau memeriksa bukti penilaian Gen AI.

## Model utama dan tech stack

| Komponen | Implementasi proyek |
| --- | --- |
| Model utama Main Quest | Latih klasifikasi intent dengan Python dan scikit-learn dari pertanyaan berlabel yang disiapkan bersama Data Science (DS). Bandingkan **TF-IDF + Logistic Regression** dan **TF-IDF + LinearSVC**. Prediksi `product_search`, `product_detail`, `purchase_faq`, atau `out_of_scope` harus mengarahkan alur chatbot. |
| Fitur generatif Main Quest | Gunakan **Gemini API** sebagai API model proprietary yang dipilih tim untuk menyusun jawaban berbahasa Indonesia dari konteks katalog atau FAQ. Model intent tetap dilatih dan dijalankan oleh tim. |
| RAG dalam Project Plan | Gunakan Sentence Transformers dengan kandidat embedding `paraphrase-multilingual-MiniLM-L12-v2` dan **ChromaDB** untuk menemukan sumber. Pertahankan `source_id`, serta `product_id` yang sama dengan storefront untuk sumber produk. RAG dan empat intent adalah Side Quest di checklist umum yang dipilih dalam plan tim. |
| Inference API | Gunakan **FastAPI**, Pydantic, dan Uvicorn. Backend Full-Stack (FS) memanggil layanan AI. Ikuti [kontrak API](API_CONTRACT.md) saat mengubah endpoint, payload, atau respons error, dan selaraskan perubahan kontrak dengan FS. |

Gunakan pilihan implementasi pada bagian Cakupan Proyek di Project Plan dan draf AI Engineer sebagai acuan stack. Entri TensorFlow, Transformers, dan NLTK pada tabel sumber daya umum bersifat referensi. Instal dependensi ketika dipakai oleh komponen yang dibangun.

## Batasan dari aturan Gen AI

- Bangun dan latih pipeline utama dari data proyek menggunakan library ML. Aturan melarang AutoML, model siap pakai dari hub sebagai model utama, dan API LLM sebagai pengganti model yang dilatih tim. Model siap pakai seperti embedding, OCR, dan LLM dapat digunakan sebagai komponen pendukung Side Quest. Pemakaian API generatif proprietary tetap merupakan butir wajib tersendiri.
- Buat implementasi proyek sendiri. Aturan melarang fork atau modifikasi repo proyek AI milik kreator atau pengembang lain sebagai dasar proyek ini. Jika merujuk proyek terdahulu, gunakan pola arsitektur sebagai referensi.
- Gunakan katalog dan FAQ publik atau sintetis sesuai use case. Catat sumber, metode pengumpulan, hak penggunaan materi, dan keterbatasan. Jawaban faktual harus didukung sumber katalog atau FAQ yang tersedia. Minta klarifikasi atau nyatakan bahwa informasi belum tersedia jika sumber belum mencukupi.

## Bukti penyelesaian 7 Main Quest

1. **Masalah.** Jelaskan di [README](README.md) masalah pengguna sasaran dan cara mereka sebelumnya memperoleh informasi produk.
2. **Model.** Simpan kode training, versi dataset, dan artefak pipeline terlatih. Tunjukkan prediksi model dipakai untuk mengarahkan request chatbot.
3. **Preprocessing.** Validasi kolom dan label, tangani nilai kosong dan duplikasi, serta kelompokkan parafrasa sebelum membagi data. Fit TF-IDF hanya pada data latih. Ikuti [rencana training dan evaluasi](research/README.md) saat mengubah pipeline atau split.
4. **Sumber.** Cantumkan sumber setiap dataset, API, model pendukung, dan library yang dipakai di README. Tandai data publik dan sintetis.
5. **Generatif.** Simpan bukti panggilan Gemini nyata yang menghasilkan jawaban berdasarkan sumber dan referensi yang bisa ditelusuri.
6. **Perbandingan.** Gunakan validation set dan metrik yang sama untuk kedua kandidat. Tulis tabel hasil dan alasan pemilihan di README. Uji kandidat terpilih pada test set yang disisihkan.
7. **Serving.** Buktikan backend FS dapat memanggil endpoint online yang menjalankan model terlatih. Tandai respons contoh dengan `mode: mock` saat menguji kontrak. Bukti akhir menggunakan inferensi dan panggilan generatif nyata.

## Acuan proyek

- Aturan Gen AI mengikuti cuplikan **List Tugas: Gen AI** dan bagian **Tindakan yang Dilarang** yang dilampirkan pengguna, serta kolom Gen AI pada [Checklist Tech Stack](<../[Asah 2026] Checklist Tech Stack - Tech Stack - 3 LP.csv>).
- Gunakan [Project Plan tim](<../[Asah 2026] Project Plan - A26-CS304.md>) dan [draf AI Engineer](<../[Asah 2026] Project Plan - A26-CS304 - Bagian AI Engineer.md>) untuk keputusan implementasi dan target evaluasi. Gunakan [Use Case Batik Riana Kesuma](<../[Asah 2026] Use Case UMKM - Batik Riana Kesuma_ Digital Storefront & Product Discovery Chatbot (1).md>) untuk kebutuhan dan batasan prototipe.
