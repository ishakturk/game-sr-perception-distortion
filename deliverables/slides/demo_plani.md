# Sunum ve demo planı (#17)

Sunum: `sunum.pptx` (PDF kopyası: `sunum.pdf`), 10 slayt ve canlı demo, 15 dakika. Konuşmacı
notları her slaytın notlar bölümünde; perdede görünmezler. Sunumu yeniden üretmek için (depo kökünden):

```
npm install pptxgenjs
node deliverables/slides/build_deck.js
```

## Konuşma dağılımı

| Sıra | Konu | Konuşmacı | Süre |
|---|---|---|---|
| Slayt 1 | Başlık | İshak | 0,5 dk |
| Slayt 2 | Problem, ρ ve araştırma sorusu | İshak | 1 dk |
| Slayt 3 | Yöntem: ESPCN, üç kayıp, derinlik | İshak | 2 dk |
| Slayt 4 | Veri ve şehir bazlı bölme | İshak | 1,5 dk |
| Slayt 5 | Ana sonuçlar (Town05 tablosu) | Burak | 1,5 dk |
| Slayt 6 | Algı–bozulma düzlemi ve hız | Burak | 1,5 dk |
| Slayt 7 | Derinlik ablasyonu | İshak | 1,5 dk |
| Slayt 8 | İyi ve kötü örnek, hata analizi | Burak | 2 dk |
| **Demo** | Canlı demo, İshak'ın bilgisayarından (aşağıda) | İshak | 1,5 dk |
| Slayt 9 | Sonuç ve sınırlar | Burak, İshak | 1,5 dk |
| Slayt 10 | Görev dağılımı, sorular | İshak | 0,5 dk |
| | **Toplam** | | **15 dk**, ardından 5 dk soru-cevap |

Geçişler: İshak 4. slayttan sonra sözü Burak'a, Burak 6. slayttan sonra ablasyon için
İshak'a, İshak 7. slayttan sonra hata analizi için yeniden Burak'a verir. Burak 8. slaytı
bitirince İshak demoyu açar; demodan sonra 9. slayta dönülür.

Yönerge (6. bölüm) sunumda canlı demo ya da kayıtlı kısa demo videosu gösterilmesini ister;
çalışmayan demoya puan kesintisi uygulanır. Demo slaytlarda yer almaz, perdede doğrudan
çalışan program gösterilir.

## Canlı demo (yaklaşık 1,5 dk)

İshak'ın bilgisayarında, internet gerekmeden çalışır: modeller depoda (`checkpoints/`), demo
kareleri `data/demo/` klasöründe. Demo, 8. slayttaki iyi örneğin devamıdır; slaytlarda
olmayan yeni bir kare üzerinde aynı yöntemleri o anda çalıştırır.

1. Slayt gösterisinden çık (ya da Alt + Tab), `deliverables\slides\demo.cmd` dosyasını çift
   tıkla. Pencerede iyi örnek açılır: tam kare, sarı kutu, LR girdi, dört yöntem ve gerçek
   görüntü yan yana, üstte ESPCN'in bu bilgisayardaki kare başına süresi.
2. Söylenecekler: "Model bu kareyi şu an çalıştırdı. Bikübik ve L1 bulanık, L1 + VGG
   korkuluğu ve üst geçidin süslemesini gerçeğe en yakın veriyor. Süre bu dizüstü GPU'da;
   tablodaki süreler L4'te ölçüldü."
3. Zaman kalırsa `demo.cmd kotu`: uzaktaki motosiklet ve direkler hiçbir yöntemde yok, çünkü
   LR girdide birkaç pikselden ibaret.
4. Pencereyi kapat, slayt gösterisine 9. slayttan devam et.

### Sunumdan önce

- [ ] Ortam kurulu: `.venv` (CUDA'lı PyTorch, `pip install -r requirements.txt`,
      `pip install -e .`), kareler `gh release download demo-frames -D data/demo`.
- [ ] Sunumdan önce `demo.cmd`'yi bir kez çalıştır: ilk CUDA açılışı birkaç saniye sürer.
      Süre satırında "NVIDIA GeForce RTX 4060 Laptop GPU" yazmalı, "CPU" değil.
- [ ] Yedekler hazır: `data/demo/iyi.png`, `data/demo/kotu.png` (aynı çıktının kaydı,
      `--out` ile) ve `demo_yedek.mp4` bilgisayarda yerel olarak açılabiliyor.

Yedek karar: pencere 30 saniyede açılmazsa `data/demo/iyi.png`'yi aç; o da yoksa
`demo_yedek.mp4`'ü oynat.

### Demo kareleri

Demo kareleri slaytlardakinden farklıdır: biri yöntemin işe yaradığı, biri yaramadığı kare.

| Örnek | Kare | Kare LPIPS, bikübik → L1 + VGG | Kırpma |
|---|---|---|---|
| İyi | `dynamic_town05_04_00000000` | 0,104 → 0,063 (−%39) | `--at 576 640`: üst geçit ve korkuluk |
| Kötü | `dynamic_town05_15_00000050` | 0,188 → 0,133 | `--at 576 768`: uzaktaki motosiklet, arabalar, trafik ışığı |

Kareler veri olduğu için depoya girmez; `demo-frames` sürümünden (release) `data/demo/`
klasörüne indirilir (`.gitignore`). Kırpmalar elle seçildi. `--at` verilmezse `--crop gain`
(L1 + VGG'nin bikübiğe göre gerçeğe en çok yaklaştığı bölge) ya da `--crop error`
(L1 + VGG'nin gerçekten en uzak kaldığı bölge) bölgeyi LPIPS haritasından, kenar gücüyle
ağırlıklandırarak kendisi seçer. `demo.cmd`'nin çalıştırdığı komutlar:

```
python deliverables/slides/demo.py --lr data/demo/dynamic_town05_04_00000000_lr.png --hr data/demo/dynamic_town05_04_00000000_hr.png --at 576 640 --size 256
python deliverables/slides/demo.py --lr data/demo/dynamic_town05_15_00000050_lr.png --hr data/demo/dynamic_town05_15_00000050_hr.png --at 576 768 --size 256
```

Süre GPU'da ölçülür; PyTorch'un CUDA'sız sürümü kuruluysa ekranda "CPU" yazar. Aynı demo,
teslim not defterinde `demo(...)` hücresi olarak da çalıştırılabilir.

## Yedek video (~1 dakika, yalnızca canlı demo çalışmazsa)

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
