"""Interface text in English and Indonesian. T[lang][key]."""
T = {
 'en': dict(
  title='Is this political post a hoax?',
  lead='This demo reads the image and the text of an Indonesian political post, then shows step by step how it reaches a hoax score.',
  tabs=['Check a post', 'Compare models', 'Browse test data', 'About'],
  examples='Try an example', examples_note='The model has never seen these four political posts. They were chosen by hand, so they do not measure its accuracy. The real articles are summarised for this demo.', from_hoax='Hoax, from {}', from_checked='Hoax, checked by {}', from_real='Real, from {}', missed_hoax='<b>The model is wrong here.</b> This example is a known hoax.', missed_real='<b>The model is wrong here.</b> This example is a real news report.',
  ex=['Major Jacobi is furious', 'Teacher pay quote', 'Four million homes', 'Ex-minister sentenced'],
  image='Image', headline='Headline', body='Post text (recommended)',
  headline_ph='Paste the headline in Indonesian', body_ph='Paste the article or caption',
  check='Check this post', need='Add an image and a headline to check the post.',
  limits='JPG, PNG or WEBP, up to 10 MB. The upload is processed in memory and is not saved.',
  working='Checking the post. The first check takes longer because the language models have to download.',
  steps=dict(ocr='Reading words in the image', topic='Checking that the post is about politics', clip='Comparing the image with the headline', bert='Reading the text', score='Scoring the post'),
  bad_image='This image could not be opened. Use a JPG, PNG or WEBP file.',
  too_large='This image has more than 25 megapixels. Use a smaller one.',
  failed='The check did not finish. Wait a minute and try again. If it keeps failing, the server may be out of memory.',
  
  hoax='Resembles known hoaxes', real='Resembles real news',
  score='Hoax score', of='{} of {} models score this post as a hoax.',
  no_body='No post text was given, so the highlighted model is the one trained without it (macro-F1 0.920 instead of 0.962). Add the text for a more reliable score.',
  human='This is a signal for a human fact-checker, not a verdict. Look for the original source before you share.',
  axis=['Real', 'Hoax'], groups={'text': 'Text only', 'image': 'Image only', 'both': 'Text and image', 'short': 'Text and image, ignoring the post text'}, short_note='This text is short. Real articles in the development data have a median of 315 words, so the model leans towards hoax when it sees a short text. Paste the full article for a fairer score.',
  final='final model', without='without post text',
  saw='What the model read', saw_note='The outlined words in the image were passed to the model.',
  ocr='Words found in the image', none='None', skipped='Skipped, because the image is too blurry',
  match='Image and headline match', match_low='low', match_ok='typical', match_note='CLIP similarity. Values below 0.18 are unusual in the training data.',
  cmp_h='How the 10 models compare', cmp_note='Macro-F1 on 241 audited pairs that were not used in training. The line shows the 95% confidence interval.',
  pick='Model', f1='Macro-F1', rh='Hoaxes caught', rr='Real posts cleared', miss='Hoaxes missed', alarm='False alarms',
  table='Show all numbers', cm='Where this model goes wrong', cm_deploy='Audited set (241)', cm_test='Test set (421)',
  actual='Actual', pred='Predicted', lh='hoax', lr='real',
  finding='Text carries most of the signal. The difference between the final model and text-only IndoBERT is not statistically significant.',
  br_h='Browse the test data', br_note='Real records from the audited set. Source images and full articles are not included because they belong to third parties.',
  show='Show', show_o=['All', 'Wrong predictions', 'Correct predictions'], c_id='ID', c_title='Headline', c_label='Label', c_score='Hoax score', c_pred='Prediction',
  about='''
### How it works

1. **Read the image.** EasyOCR extracts Indonesian and English words. Blurry images skip this step.
2. **Check the topic.** The demo looks for Indonesian political terms and stops if it finds none. This check was added for the demo and is not part of the trained model. It accepts 96% of the 241 audited political posts.
3. **Compare image and headline.** Multilingual CLIP measures how well they match.
4. **Turn both into numbers.** IndoBERT does this for the text and ResNet-18 for the image.
5. **Score.** A small trained network combines the three signals into one hoax score. The cut-off is 50%.

### How far to trust it

| Setting | Macro-F1 |
|---|---|
| Test set with related posts kept apart (421 pairs) | 0.974 |
| Audited set collected later (241 pairs) | 0.962 |
| Posts about events the model has never seen | about 0.82 |

New events are the hardest case, and they are also the most common case in real use. The model can also
learn the *style* of hoax posts instead of whether a claim is true. For example, all real articles in the
training data have body text, so the final model treats a missing body as a hoax signal. The demo switches
to a model trained without body text when you leave it empty. Images with a fact-checker's frame or
stamp should be cropped first.

### Who made it

The model was developed as a group project for the Deep Learning course at Universitas Multimedia Nusantara.
This demo is maintained by Antonius Jeffri.

[Source code](https://github.com/AntoniusJeffri/indonesian-multimodal-hoax-detection) and
[model weights](https://huggingface.co/AntoniusJeffri/indonesian-multimodal-hoax-detection)
''',
  loading='Loading 10 models', assets='The model files could not be loaded. Reload the page in a minute.'),
 'id': dict(
  title='Apakah unggahan politik ini hoaks?',
  lead='Demo ini membaca gambar dan teks unggahan politik Indonesia, lalu menunjukkan langkah demi langkah bagaimana skor hoaksnya muncul.',
  tabs=['Periksa unggahan', 'Bandingkan model', 'Lihat data uji', 'Tentang'],
  examples='Coba contoh', examples_note='Model belum pernah melihat keempat unggahan politik ini. Contoh dipilih manual, jadi tidak mengukur akurasi. Artikel asli diringkas untuk demo.', from_hoax='Hoaks, dari {}', from_checked='Hoaks, dicek {}', from_real='Asli, dari {}', missed_hoax='<b>Model salah di sini.</b> Contoh ini hoaks.', missed_real='<b>Model salah di sini.</b> Contoh ini berita asli.',
  ex=['Mayor Jacobi geram', 'Gaji guru Rp400 ribu', 'Target 4 juta rumah', 'Vonis eks Menag'],
  image='Gambar', headline='Judul', body='Isi unggahan (disarankan)',
  headline_ph='Tempel judul unggahan', body_ph='Tempel isi berita atau caption',
  check='Periksa unggahan', need='Masukkan gambar dan judul untuk memeriksa unggahan.',
  limits='JPG, PNG, atau WEBP, maksimal 10 MB. Unggahan diproses di memori dan tidak disimpan.',
  working='Memeriksa unggahan. Pemeriksaan pertama lebih lama karena model bahasa harus diunduh.',
  steps=dict(ocr='Membaca tulisan di gambar', topic='Memastikan unggahan membahas politik', clip='Membandingkan gambar dengan judul', bert='Membaca teks', score='Memberi skor'),
  bad_image='Gambar tidak bisa dibuka. Gunakan berkas JPG, PNG, atau WEBP.',
  too_large='Gambar lebih dari 25 megapiksel. Gunakan gambar yang lebih kecil.',
  failed='Pemeriksaan tidak selesai. Tunggu sebentar, lalu coba lagi. Bila terus gagal, memori server mungkin penuh.',
  
  hoax='Mirip hoaks yang dikenal', real='Mirip berita asli',
  score='Skor hoaks', of='{} dari {} model menilai unggahan ini hoaks.',
  no_body='Isi unggahan kosong, jadi model yang disorot adalah model yang dilatih tanpa isi (macro-F1 0,920, bukan 0,962). Tambahkan isinya agar skor lebih andal.',
  human='Ini sinyal untuk pemeriksa fakta, bukan putusan. Cari sumber aslinya sebelum membagikan.',
  axis=['Asli', 'Hoaks'], groups={'text': 'Teks saja', 'image': 'Gambar saja', 'both': 'Teks dan gambar', 'short': 'Teks dan gambar, isi unggahan diabaikan'}, short_note='Teks ini pendek. Median panjang berita asli di data pengembangan adalah 315 kata, sehingga model condong ke hoaks saat teksnya pendek. Tempel artikel lengkap agar skornya lebih adil.',
  final='model final', without='tanpa isi unggahan',
  saw='Yang dibaca model', saw_note='Tulisan yang diberi bingkai diteruskan ke model.',
  ocr='Tulisan di gambar', none='Tidak ada', skipped='Dilewati karena gambar terlalu buram',
  match='Kecocokan gambar dan judul', match_low='rendah', match_ok='wajar', match_note='Kemiripan CLIP. Nilai di bawah 0,18 jarang ada di data latih.',
  cmp_h='Perbandingan 10 model', cmp_note='Macro-F1 pada 241 pasangan lolos audit yang tidak dipakai saat pelatihan. Garis menunjukkan rentang kepercayaan 95%.',
  pick='Model', f1='Macro-F1', rh='Hoaks tertangkap', rr='Berita asli lolos', miss='Hoaks terlewat', alarm='Alarm palsu',
  table='Tampilkan semua angka', cm='Di mana model ini salah', cm_deploy='Set audit (241)', cm_test='Set uji (421)',
  actual='Aktual', pred='Prediksi', lh='hoaks', lr='asli',
  finding='Teks membawa sebagian besar sinyal. Selisih model final dan IndoBERT teks saja tidak signifikan secara statistik.',
  br_h='Lihat data uji', br_note='Data nyata dari set audit. Gambar sumber dan artikel lengkap tidak disertakan karena milik pihak ketiga.',
  show='Tampilkan', show_o=['Semua', 'Prediksi salah', 'Prediksi benar'], c_id='ID', c_title='Judul', c_label='Label', c_score='Skor hoaks', c_pred='Prediksi',
  about='''
### Cara kerjanya

1. **Membaca gambar.** EasyOCR mengambil tulisan Indonesia dan Inggris. Gambar buram melewati langkah ini.
2. **Memeriksa topik.** Demo mencari istilah politik Indonesia dan berhenti bila tidak menemukannya. Pengecekan ini ditambahkan untuk demo dan bukan bagian model yang dilatih. Sebanyak 96% dari 241 unggahan politik di set audit diterima.
3. **Membandingkan gambar dan judul.** CLIP multibahasa mengukur kecocokannya.
4. **Mengubah keduanya menjadi angka.** IndoBERT memproses teks dan ResNet-18 memproses gambar.
5. **Memberi skor.** Jaringan kecil yang dilatih menggabungkan ketiga sinyal menjadi satu skor hoaks. Batasnya 50%.

### Seberapa bisa dipercaya

| Kondisi | Macro-F1 |
|---|---|
| Set uji, unggahan terkait dipisahkan (421 pasangan) | 0,974 |
| Set audit yang dikumpulkan belakangan (241 pasangan) | 0,962 |
| Unggahan tentang peristiwa yang belum pernah dilihat | sekitar 0,82 |

Peristiwa baru adalah kasus tersulit, dan justru paling sering terjadi di dunia nyata. Model juga bisa
mempelajari *gaya* unggahan hoaks, bukan benar tidaknya klaim. Contohnya, semua berita asli di data latih
punya isi, sehingga model final menganggap isi yang kosong sebagai tanda hoaks. Bila isi kosong, demo
memakai model yang dilatih tanpa isi. Potong dulu bingkai atau cap pemeriksa
fakta sebelum mengunggah gambar.

### Pembuat

Model dikembangkan sebagai proyek kelompok mata kuliah Deep Learning di Universitas Multimedia Nusantara.
Demo ini dikelola oleh Antonius Jeffri.

[Kode sumber](https://github.com/AntoniusJeffri/indonesian-multimodal-hoax-detection) dan
[bobot model](https://huggingface.co/AntoniusJeffri/indonesian-multimodal-hoax-detection)
''',
  loading='Memuat 10 model', assets='Berkas model tidak bisa dimuat. Muat ulang halaman sebentar lagi.'),
}

T['en'].update(
  mode=['Try an example', 'Check your own post'], crop='Crop a frame or stamp around the image', crop_x='Left and right edge (%)', crop_y='Top and bottom edge (%)',
  flow=dict(label='Diagram of how the demo scores a post', post=('Your post', 'image and text'), ocr=('Read image', 'EasyOCR'), topic=('Politics?', 'stops if not'),
    image=('Image', 'ResNet-18'), match=('Match', 'CLIP'), text=('Text', 'IndoBERT'), score=('Hoax score', 'cut-off 50%')),
  v_sharp='sharpness {}', v_words='{} words', v_yes='yes', v_no='no', v_skip='too blurry',
  off='Not a political post', off_note='No Indonesian political terms were found, so the demo stopped before scoring. The models were trained on political posts only, and a score for another topic would mean nothing. If the post is about politics, add its full text.',
  how='How this score came about', how_stop='Why the check stopped',
  ex_read='Read the image', ex_topic='Check the topic', ex_match='Compare image and headline', ex_num='Turn both into numbers', ex_score='Combine and score',
  s_read='Sharpness is {sharp}, above the limit of 30, so EasyOCR read the image. It passed on {n} words.', s_blur='Sharpness is {sharp}, below the limit of 30, so the words in the image were skipped.',
  s_topic='Political terms found: {terms}.', s_topic_no='No political terms were found in the headline, the post text or the image.',
  s_match='CLIP similarity is {cos}, which is {level}. Values below 0.18 are unusual in the training data.',
  s_num='IndoBERT read {n} words of text and ResNet-18 looked at the whole image. The bars below are a summary of the values they produced for this post.',
  s_score='The network combined the three signals into {p}. The cut-off is 50%.', s_image='A separate model that sees only the image gives {i}.', s_both='Separate models that see one signal give {b} for the text and {i} for the image.',
  in_h='What went in', rel='How far to trust it',
  rel_items=[('0.974', 'Macro-F1 on 421 test pairs, with related posts kept apart'), ('0.962', 'Macro-F1 on 241 audited pairs collected later'), ('0.82', 'Approximate macro-F1 on events the model has never seen')],
  all_models='What each model says', all_note='The shaded model gives the score above.', detail='Select a row to see what all 10 models say about it.')
T['id'].update(
  mode=['Coba contoh', 'Periksa unggahan sendiri'], crop='Potong bingkai atau cap di sekitar gambar', crop_x='Tepi kiri dan kanan (%)', crop_y='Tepi atas dan bawah (%)',
  flow=dict(label='Diagram cara demo memberi skor', post=('Unggahan', 'gambar dan teks'), ocr=('Baca gambar', 'EasyOCR'), topic=('Politik?', 'jika bukan, stop'),
    image=('Gambar', 'ResNet-18'), match=('Kecocokan', 'CLIP'), text=('Teks', 'IndoBERT'), score=('Skor hoaks', 'batas 50%')),
  v_sharp='ketajaman {}', v_words='{} kata', v_yes='ya', v_no='bukan', v_skip='terlalu buram',
  off='Bukan unggahan politik', off_note='Tidak ada istilah politik Indonesia yang ditemukan, jadi demo berhenti sebelum memberi skor. Model hanya dilatih dengan unggahan politik, sehingga skor untuk topik lain tidak berarti. Bila unggahan ini memang membahas politik, tambahkan isi lengkapnya.',
  how='Dari mana skor ini', how_stop='Mengapa pemeriksaan berhenti',
  ex_read='Membaca gambar', ex_topic='Memeriksa topik', ex_match='Membandingkan gambar dan judul', ex_num='Mengubah keduanya menjadi angka', ex_score='Menggabungkan dan memberi skor',
  s_read='Ketajaman {sharp}, di atas batas 30, jadi EasyOCR membaca gambar. Ada {n} kata yang diteruskan.', s_blur='Ketajaman {sharp}, di bawah batas 30, jadi tulisan di gambar dilewati.',
  s_topic='Istilah politik yang ditemukan: {terms}.', s_topic_no='Tidak ada istilah politik di judul, isi, maupun gambar.',
  s_match='Kemiripan CLIP {cos}, tergolong {level}. Nilai di bawah 0,18 jarang ada di data latih.',
  s_num='IndoBERT membaca {n} kata dan ResNet-18 melihat seluruh gambar. Batang di bawah merangkum nilai yang dihasilkan untuk unggahan ini.',
  s_score='Jaringan menggabungkan ketiga sinyal menjadi {p}. Batasnya 50%.', s_image='Model terpisah yang hanya melihat gambar memberi {i}.', s_both='Model terpisah yang hanya melihat satu sinyal memberi {b} untuk teks dan {i} untuk gambar.',
  in_h='Yang dimasukkan', rel='Seberapa bisa dipercaya',
  rel_items=[('0,974', 'Macro-F1 pada 421 pasangan uji, unggahan terkait dipisahkan'), ('0,962', 'Macro-F1 pada 241 pasangan lolos audit yang dikumpulkan belakangan'), ('0,82', 'Perkiraan macro-F1 pada peristiwa yang belum pernah dilihat')],
  all_models='Penilaian tiap model', all_note='Model yang diberi latar memberi skor di atas.', detail='Pilih satu baris untuk melihat penilaian ke-10 model.')
