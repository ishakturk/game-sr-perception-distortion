# Sunum ve demo planı (#17)

Sunum: `sunum.pptx` (PDF kopyası: `sunum.pdf`), 10 slayt, 15 dakika. Konuşmacı notları
her slaytın notlar bölümünde. Sunumu yeniden üretmek için (depo kökünden):

```
npm install pptxgenjs
node deliverables/slides/build_deck.js
```

## Konuşma dağılımı

| Slayt | Konu | Konuşmacı | Süre |
|---|---|---|---|
| 1 | Başlık | İshak | 0,5 dk |
| 2 | Problem, ρ ve araştırma sorusu | İshak | 1 dk |
| 3 | Yöntem: ESPCN, üç kayıp, derinlik | İshak | 2 dk |
| 4 | Veri ve şehir bazlı bölme | İshak | 1,5 dk |
| 5 | Ana sonuçlar (Town05 tablosu) | Burak | 1,5 dk |
| 6 | Algı–bozulma düzlemi ve hız | Burak | 1,5 dk |
| 7 | Derinlik ablasyonu | İshak | 1,5 dk |
| 8 | İyi ve kötü örnek, hata analizi | Burak | 2 dk |
| 9 | Sonuç ve sınırlar | Burak, İshak | 1,5 dk |
| 10 | Görev dağılımı, sorular | İshak | 0,5 dk |
| | **Toplam** | | **13,5 dk** (1,5 dk pay) |

Geçişler: İshak 4. slayttan sonra sözü Burak'a, Burak 6. slayttan sonra ablasyon için
İshak'a, İshak 7. slayttan sonra hata analizi için yeniden Burak'a verir.

## Canlı demo

Sunumdan çıkarıldı: slaytlarda canlı demo yok. `demo.py` ve yedek video, istenirse
teslim not defterinde ya da soru-cevap sırasında kullanılmak üzere duruyor.

Teslim not defterinin (#16) son hücresi ya da ayrı bir Colab hücresi:

```
%run deliverables/slides/demo.py --frame dynamic_town05_06_00000020
```

Hücre şunları gösterir:

1. Town05'ten bir kare, yakınlaştırılan bölge sarı kutuyla işaretli. Bölge, gökyüzü
   dışında en çok yüksek frekans enerjisi olan 192×192 HR pencere olarak otomatik seçilir.
2. Aynı bölge için LR girdi, gerçek görüntü, bikübik, L1, L1 + VGG ve L1 → GAN
   (RGB modeller, tohum 0) yan yana.
3. ESPCN'in o GPU'daki kare başına süresi (10 ısınma ve 50 ölçüm, medyan, CUDA olayları).

Söylenecekler: bikübik ve L1 bulanık, VGG keskin ama dokuyu kısmen uyduruyor, GAN ikisinin
arasında. Ekrandaki süre Colab'ın verdiği GPU'ya göre değişir. Tablodaki süreler L4'te
ölçüldü; o GPU'da kare başına 8,5 ms ve 117 FPS.

### Sunumdan önce (aynı gün)

- [ ] Colab'ı GPU ile aç, `notebooks/colab_setup.ipynb` kurulum hücrelerini çalıştır
      (test önbelleği Drive'dan gelir, kontrol noktaları depoda).
- [ ] Demo hücresini bir kez çalıştır: ilk çalıştırma CUDA ısınması ve model yükleme
      nedeniyle yavaştır, sunumda ikinci çalıştırma gösterilir.
- [ ] Sekmeyi açık bırak, ekran yakınlaştırmasını büyüt (Ctrl + +).
- [ ] Yedek video bilgisayarda ve yerel olarak açılabiliyor (internet gerektirmesin).

Yedek karar: Colab bağlanmazsa ya da hücre 30 saniyede bitmezse videoya geç.

## Yerel demo (PNG kareler, internet gerekmez)

Demo kareleri slaytlardakinden farklıdır: biri yöntemin işe yaradığı, biri yaramadığı kare.

| Örnek | Kare | Kare LPIPS, bikübik → L1 + VGG | Kırpma |
|---|---|---|---|
| İyi | `dynamic_town05_04_00000000` | 0,104 → 0,063 (−%39) | `--at 576 640`: üst geçit ve korkuluk |
| Kötü | `dynamic_town05_15_00000050` | 0,188 → 0,133 | `--at 576 768`: uzaktaki motosiklet, arabalar, trafik ışığı |

Kareler veri olduğu için depoya girmez; `data/demo/` klasörüne konur (`.gitignore`).
Kırpmalar elle seçildi. `--at` verilmezse `--crop gain` (L1 + VGG'nin bikübiğe göre gerçeğe en
çok yaklaştığı bölge) ya da `--crop error` (L1 + VGG'nin gerçekten en uzak kaldığı bölge) bölgeyi
LPIPS haritasından, kenar gücüyle ağırlıklandırarak kendisi seçer.

```
python deliverables/slides/demo.py --lr data/demo/dynamic_town05_04_00000000_lr.png --hr data/demo/dynamic_town05_04_00000000_hr.png --at 576 640 --size 256
python deliverables/slides/demo.py --lr data/demo/dynamic_town05_15_00000050_lr.png --hr data/demo/dynamic_town05_15_00000050_hr.png --at 576 768 --size 256
```

Süre GPU'da ölçülür; PyTorch'un CUDA'sız sürümü kuruluysa ekranda "CPU" yazar.

## Yedek video (~1 dakika)

`demo_yedek.mp4`: 63 saniye, 1920×1080, sessiz; anlatım ekranda altyazı olarak. Video
yalnızca depodaki sonuçlardan üretilir: Town05 kırpmaları hata analizinin en kötü kare
figürlerinden, düzlem `results/test/figures/pd_plane_tr.png`'den, süreler
`results/timing.csv`'den. Video büyük bir ikili dosya olduğu için depoya girmez
(`.gitignore`); yeniden üretmek için:

```
pip install imageio-ffmpeg
python deliverables/slides/make_demo_video.py
```

| Zaman | Ekran | Altyazı |
|---|---|---|
| 0:00–0:05 | Başlık | Oyun karelerinde ×2 süper çözünürlük |
| 0:05–0:11 | Tam kare, sarı kutu | Sarı kutudaki 192×192 piksellik bölgeyi yakınlaştırıyoruz. |
| 0:11–0:18 | LR girdi ve gerçek görüntü | Kaldırım taşlarının ince çizgileri girdide neredeyse yok. |
| 0:18–0:27 | Altı panel | Hiçbir yöntem çizgileri geri getiremiyor: sonuç bulanık (ρ < 1). |
| 0:27–0:33 | İkinci kare: LR ve gerçek | Gerçek görüntüdeki beton ayak girdide hiç görünmüyor. |
| 0:33–0:40 | Altı panel | Girdide olmayan bilgiyi hiçbir yöntem geri getiremiyor. |
| 0:40–0:50 | Algı–bozulma düzlemi | L1 + VGG LPIPS'i %19 düşürüyor, bedeli 0,6 dB PSNR. |
| 0:50–0:59 | Süre grafiği (L4) | ESPCN kare başına 8,5 ms (117 FPS): gerçek zamanlı. |
| 0:59–1:03 | Depo adresi | |

Sunumda video sessiz oynar; konuşmacı isterse altyazıları kendi cümleleriyle tekrarlar.
