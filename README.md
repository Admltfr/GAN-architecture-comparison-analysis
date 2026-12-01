# Eksperimen Generative Adversarial Network: Perbandingan Vanilla GAN, DCGAN, dan Optimasi Learning Rate pada Dataset MNIST

Proyek ini mengeksplorasi penerapan teknik **Generative Modeling** menggunakan dua arsitektur jaringan adversarial yaitu **Vanilla GAN** (berbasis lapisan *Dense*) dan **Deep Convolutional GAN (DCGAN)** untuk menghasilkan citra digit tulisan tangan sintetis berukuran 28x28 piksel pada dataset **MNIST**. Eksperimen membandingkan kedua arsitektur tersebut secara silang pada dua variasi tingkat pembelajaran (*learning rate*), yaitu **0,0001** dan **0,0002**, selama **10.000 Epoch** untuk mengamati stabilitas kompetisi adversarial (*Generator* vs. *Discriminator*) serta kualitas visual citra yang dihasilkan.

---

## Deskripsi Eksperimen

Eksperimen dilakukan dengan melatih empat konfigurasi model dalam skema permainan *minimax* (*adversarial training*), di mana **Generator** berusaha menghasilkan citra sintetis dari vektor derau acak (*latent vector*) untuk mengecoh **Discriminator**, sementara **Discriminator** belajar membedakan citra asli dari dataset dan citra palsu buatan **Generator**.

Variabel bebas yang diuji mencakup kombinasi **arsitektur model** dan **tingkat pembelajaran (*learning rate*)**:
1. `GAN (lr=0.0001)` — Vanilla GAN berbasis lapisan *Fully Connected* (*Dense*) dengan *learning rate* 0,0001.
2. `GAN (lr=0.0002)` — Vanilla GAN berbasis lapisan *Fully Connected* (*Dense*) dengan *learning rate* 0,0002.
3. `DCGAN (lr=0.0001)` — Deep Convolutional GAN berbasis lapisan konvolusi (*Conv2D* / *Conv2DTranspose*) dengan *learning rate* 0,0001.
4. `DCGAN (lr=0.0002)` — Deep Convolutional GAN berbasis lapisan konvolusi (*Conv2D* / *Conv2DTranspose*) dengan *learning rate* 0,0002.

Variabel kontrol yang dipertahankan tetap sama pada keempat pengujian:
- **Dataset:** MNIST (60.000 data latih citra digit tulisan tangan kelas 0–9)
- **Dimensi Masukan:** Citra skala abu-abu berukuran 28x28 piksel dengan 1 kanal warna (*grayscale*), dinormalisasi ke rentang `[-1, 1]`
- **Durasi Pelatihan:** 10.000 Epoch
- **Algoritma Optimasi:** Adam
- **Fungsi Kerugian:** *Binary Crossentropy*

---

## Hasil Visualisasi dan Perbandingan Performa

### 1. Visualisasi Hasil Generasi Citra (Epoch 10.000)
![Perbandingan Hasil Citra Generasi GAN vs DCGAN](result.png)[cite: 12]

| Konfigurasi Model | Kondisi Latar Belakang | Kejelasan & Struktur Digit | Evaluasi Visual |
| :--- | :--- | :--- | :--- |
| `GAN - lr=0.0001` | Penuh bintik derau (*salt-and-pepper noise*) di seluruh piksel. | Bentuk angka masih sangat kabur, terputus-putus, dan sulit dikenali. | Gagal merekonstruksi distribusi spasial citra dengan bersih. |
| `GAN - lr=0.0002` | Bintik derau sedikit berkurang dibanding `lr=0.0001`, namun tetap kotor. | Bentuk digit terdistorsi, tipis, dan sebagian besar tidak membentuk angka utuh. | Peningkatan *learning rate* tidak mampu mengatasi keterbatasan lapisan *Dense*. |
| `DCGAN - lr=0.0001` | Latar belakang hitam solid dan bersih tanpa bintik derau. | Kontur angka sudah terbaca jelas, meskipun beberapa goresan tampak kurang tegas. | Mampu menangkap struktur spasial digit dengan sangat baik. |
| **`DCGAN - lr=0.0002`** | **Latar belakang hitam pekat dan sepenuhnya bersih.** | **Bentuk digit (seperti 8, 3, 8, 9, 7) sangat tajam, tebal, dan proporsional.** | **Konfigurasi terbaik dengan kualitas visual paling mendekati tulisan tangan asli.** |[cite: 12]

### 2. Visualisasi Kurva Loss dan Akurasi Discriminator
![Perbandingan Kurva Loss dan Akurasi Discriminator Selama Training](visualization.png)[cite: 13]

| Aspek Pengamatan | Vanilla GAN (`lr=0.0001` & `0.0002`) | DCGAN (`lr=0.0001` & `0.0002`) |
| :--- | :--- | :--- |
| **Generator Loss (G Loss)** | Relatif rendah di awal, namun terus merangkak naik hingga akhir pelatihan (~1,75 pada `lr=0.0001` dan ~2,50 pada `lr=0.0002`), menandakan *Generator* semakin kesulitan mengecoh *Discriminator*. | Melonjak tajam di fase awal (puncak ~5,15 pada `lr=0.0001` di Epoch ~1.500 dan ~5,60 pada `lr=0.0002` di Epoch ~1.000), lalu **turun secara konsisten** menuju ~1,75–2,10 seiring membaiknya kualitas citra. |
| **Discriminator Loss (D Loss)** | Turun cepat dan bertahan rendah di kisaran ~0,30–0,43 hingga Epoch 10.000, menunjukkan *Discriminator* terlalu mudah mengenali citra palsu. | Sempat menyentuh titik minimum (~0,09–0,10) di fase awal, lalu **naik kembali secara bertahap** menuju ~0,80–0,95 karena citra buatan *Generator* semakin sulit dibedakan dari citra asli. |
| **Akurasi Discriminator** | Melonjak cepat dan **terjebak jenuh di ~97%–98%** sepanjang 10.000 Epoch (jauh dari garis keseimbangan ideal 50%). | Mencapai puncak ~98,5% di awal, kemudian **turun bertahap mendekati garis ekuilibrium 50%** (~81,5% pada `lr=0.0001` dan ~77,0% pada `lr=0.0002` di Epoch 10.000). |[cite: 13]

---

## Analisis dan Pembahasan

1. **Keunggulan Arsitektur Konvolusional (DCGAN vs. Vanilla GAN):**
   Hasil pada `result.png` membuktikan bahwa **DCGAN** jauh mengungguli **Vanilla GAN**[cite: 12]. Pada Vanilla GAN, seluruh citra diproses sebagai vektor satu dimensi melalui lapisan *Dense*, sehingga korelasi spasial antar-piksel yang berdekatan hilang dan menghasilkan pola penuh *noise*[cite: 12]. Sebaliknya, operasi konvolusi dan *Batch Normalization* pada DCGAN memungkinkan jaringan mempelajari fitur lokal (tepi, lengkungan, dan ketebalan goresan) secara hierarkis, menghasilkan latar belakang hitam bersih serta bentuk angka yang utuh[cite: 12].

2. **Analogi Kompetisi Adversarial dan Keseimbangan Nash (*Ideal Equilibrium*):**
   Proses pelatihan GAN pada `visualization.png` dapat diibaratkan seperti kompetisi antara seorang pemalsu lukisan (**Generator**) dan seorang kurator ahli (**Discriminator**), di mana titik ideal tercapai saat akurasi tebakan kurator mendekati **50%** (tidak lagi bisa membedakan mana karya asli dan palsu)[cite: 13]:
   - **Dominasi *Discriminator* pada Vanilla GAN:** Karena lukisan buatan Vanilla GAN penuh *noise*, kurator langsung mengenali kepalsuannya dengan akurasi ~97%–98% sejak awal hingga akhir pelatihan[cite: 12, 13]. Akibatnya, *G Loss* terus merangkak naik karena *Generator* gagal mengejar ketertinggalan[cite: 13].
   - **Dinamika Belajar Sehat pada DCGAN:** Pada 1.000–1.500 *epoch* pertama, *Discriminator* sempat mendominasi (ditandai lonjakan *G Loss* ke puncak ~5,15–5,60 dan akurasi ~98,5%)[cite: 13]. Namun setelah titik tersebut, *Generator* mulai menguasai pola spasial digit, sehingga *G Loss* turun drastis, *D Loss* naik, dan akurasi *Discriminator* perlahan bergerak turun mendekati garis *Ideal Equilibrium* (50%)[cite: 13].

3. **Pengaruh *Learning Rate* (`0.0001` vs. `0.0002`):**
   - Pada **DCGAN**, peningkatan *learning rate* dari **0,0001** menjadi **0,0002** mempercepat titik balik pembelajaran *Generator* (puncak *G Loss* tercapai lebih cepat di sekitar Epoch ~1.000 dibandingkan Epoch ~1.500)[cite: 13]. Hasil akhirnya, `DCGAN (lr=0.0002)` mencapai *G Loss* yang lebih rendah (~1,75 vs. ~2,10), membawa akurasi *Discriminator* lebih dekat ke titik ekuilibrium (~77% vs. ~81,5%), serta menghasilkan goresan digit yang lebih tebal dan tegas pada `result.png`[cite: 12, 13].
   - Sebaliknya, pada **Vanilla GAN**, menaikkan *learning rate* ke **0,0002** justru membuat *G Loss* naik lebih tinggi (~2,50 vs. ~1,75) karena ketidakstabilan pembaruan bobot pada arsitektur *Dense* mempercepat dominasi *Discriminator*[cite: 13].

---

## Kesimpulan

Berdasarkan hasil visualisasi generasi citra (`result.png`) dan metrik pelatihan (`visualization.png`) selama 10.000 Epoch pada dataset MNIST, dapat disimpulkan tiga hal utama:

1. **Efektivitas Arsitektur:** **DCGAN** terbukti jauh lebih efektif dibandingkan **Vanilla GAN** untuk tugas sintesis citra karena lapisan konvolusional mampu mempertahankan struktur spasial digit dan menghilangkan derau latar belakang[cite: 12].
2. **Stabilitas Kompetisi Adversarial:** Berbeda dengan Vanilla GAN yang mengalami saturasi akurasi *Discriminator* di kisaran ~97%–98%, DCGAN berhasil menciptakan dinamika kompetisi yang sehat di mana *Generator* terus membaik hingga mampu menekan akurasi *Discriminator* mendekati arah keseimbangan ideal (50%)[cite: 13].
3. **Konfigurasi Terbaik:** Kombinasi **DCGAN dengan Learning Rate 0,0002 selama 10.000 Epoch** merupakan konfigurasi paling optimal pada eksperimen ini karena menghasilkan penurunan *Generator Loss* paling konsisten, tingkat ekuilibrium terbaik, serta kualitas visual digit tulisan tangan yang paling tajam dan realistis[cite: 12, 13].

---

## Cara Menjalankan Proyek

1. Pastikan pustaka pendukung seperti TensorFlow, Keras, NumPy, dan Matplotlib telah terpasang pada lingkungan Python Anda (`pip install tensorflow keras numpy matplotlib`).
2. Pastikan file gambar visualisasi (`result.png` dan `visualization.png`) berada di direktori yang sama dengan dokumen `README.md` ini.
3. Buka file Jupyter Notebook (`.ipynb`) melalui Google Colab atau Jupyter Notebook lokal, lalu jalankan seluruh sel secara berurutan dari atas ke bawah.