<!--
Rapor Bölüm 4 (Deneysel Sonuçlar), Bölüm 5 (Tartışma) ve Bölüm 6 (Test Süreçleri ve Etik), issue #14.
Taslak: ders .docx şablonuna (deliverables/report/rapor.docx) aktarılacak (#18).
Bütün sayılar depoya işlenmiş sonuç dosyalarından alınmıştır (yollar her tablonun altında).
Kaynaklar şimdilik [Yazar Yıl] biçiminde; #15'teki ortak kaynakçaya göre [n] olacak.
Şekil dosyaları: depo kökünden göreli yollar; .docx'e Türkçe (_tr) sürümleri eklenecek.
-->

# 4. Deneysel Sonuçlar

Bütün sayılar Town05 (test) şehrinin 240 karesi üzerindedir; Town05, deney 11 Aralık 2026'da
dondurulduktan sonra bir kez değerlendirildi (Bölüm 3.2, Bölüm 6). Öğrenilen yöntemler için her
metrik önce bir (yöntem, tohum) çiftinin kareleri üzerinden ortalanır, sonra 0, 1 ve 2 tohumları
üzerinden ortalama ± standart sapma verilir. Klasik yöntemler deterministik olduğundan onların
± değeri kareler arasındaki standart sapmadır (†). Metrikler Bölüm 2.6'da tanımlanmıştır.

## 4.1 Ana sonuçlar ve temel çizgi karşılaştırması

**Tablo 4.1. Town05 (test) ana sonuçları, ×2 (960×720 → 1920×1440).**

| Yöntem | PSNR-Y (dB) ↑ | SSIM ↑ | LPIPS ↓ | Sobel hatası ↓ | ρ (→ 1) | Süre, L4 (ms) ↓ |
|---|---|---|---|---|---|---|
| Bikübik † | 32,52 ± 1,40 | 0,9236 ± 0,0222 | 0,1353 ± 0,0358 | 0,0471 ± 0,0090 | 0,078 ± 0,009 | 0,98 |
| Lanczos-3 + USM † | 32,29 ± 1,40 | 0,9213 ± 0,0234 | 0,1300 ± 0,0340 | 0,0473 ± 0,0088 | 0,114 ± 0,013 | 3,69 |
| ESPCN L1 (RGB) | **32,582 ± 0,001** | **0,92424 ± 0,00004** | 0,1196 ± 0,0004 | 0,04682 ± 0,00006 | 0,140 ± 0,002 | 8,54 |
| ESPCN L1 (RGB-D) | **32,583 ± 0,005** | **0,92422 ± 0,00004** | 0,1199 ± 0,0007 | **0,04680 ± 0,00006** | 0,142 ± 0,004 | 9,01 |
| ESPCN L1 + VGG (RGB) | 31,99 ± 0,11 | 0,9161 ± 0,0011 | **0,0974 ± 0,0011** | 0,04735 ± 0,00002 | 0,546 ± 0,033 | 8,54 |
| ESPCN L1 + VGG (RGB-D) | 31,81 ± 0,23 | 0,9148 ± 0,0010 | 0,0981 ± 0,0007 | 0,0477 ± 0,0004 | **0,592 ± 0,046** | 9,01 |
| ESPCN L1 → GAN (RGB) | 32,11 ± 0,07 | 0,9118 ± 0,0020 | 0,1059 ± 0,0059 | 0,0515 ± 0,0005 | 0,319 ± 0,059 | 8,54 |
| ESPCN L1 → GAN (RGB-D) | 31,89 ± 0,04 | 0,9103 ± 0,0002 | 0,1096 ± 0,0012 | 0,0521 ± 0,0002 | 0,519 ± 0,040 | 9,01 |

*Kaynak: `results/test/main.md`. Süre: FP32 medyan, NVIDIA L4, yığın boyutu 1 (Tablo 2.2). Kalın:
sütundaki en iyi değer.*

Tablo 4.1 üç sonuç verir:

- **ESPCN L1, iki temel çizginin de önündedir ama PSNR'daki fark küçüktür.** Bikübiğe göre
  PSNR-Y'de yalnızca +0,06 dB kazanır (karelerin %90'ında daha yüksek), LPIPS'i ise 0,1353'ten
  0,1196'ya düşürür (karelerin hepsinde daha iyi). Lanczos-3 + USM keskinleştirmesi LPIPS'i
  biraz iyileştirir (0,1300) ama PSNR'dan 0,23 dB kaybeder; ayrıntı eklemez, var olan kenarları
  sertleştirir (ρ 0,078 → 0,114).
- **En iyi algısal kalite L1 + VGG'dedir.** RGB modelde LPIPS L1'e göre %19 düşer
  (0,1196 → 0,0974; karelerin hepsinde daha iyi), bedeli 0,59 dB PSNR-Y ve 0,008 SSIM'dir.
  ρ 0,14'ten 0,55'e çıkar: model yüksek frekans enerjisini yaklaşık dört katına çıkarır, ama
  gerçek görüntünün enerjisinin hâlâ yarısı kadarını üretir.
- **L1 → GAN iki uç arasında kalır.** LPIPS'i L1'e göre %11 düşürür, PSNR'dan 0,47 dB kaybeder;
  Sobel hatası en yüksek iki model GAN modelleridir (0,0515 ve 0,0521), yani eklenen yüksek
  frekans kenarlarla tam hizalanmaz. Tohumlar arasındaki LPIPS sapması en büyük olan da GAN'dır (± 0,0059; tohum 0:
  0,1127, tohum 1 ve 2: 0,1023 ve 0,1026).

Derinlik kanalı (RGB-D) hiçbir kayıpta kazanç sağlamaz: L1'de sonuçlar tohum sapması içinde
aynıdır, VGG ve GAN'da RGB-D model hem PSNR'da hem LPIPS'te biraz daha kötüdür. Bütün ESPCN
modelleri 1440p çıktıda L4 üzerinde 111–117 FPS'e ulaşır (FP16'da 164–178 FPS), yani gerçek
zamanlıdır, ama bikübikten yaklaşık 9 kat yavaştır.

Sıralama doğrulama şehri Town07'deki ile aynıdır (`results/val/main.md`: L1 30,33 dB / 0,1360,
L1 + VGG 29,81 dB / 0,1111, L1 → GAN 29,88 dB / 0,1188, RGB). Town05'teki mutlak değerler
yaklaşık 2 dB daha yüksektir; Town07'de bitki örtüsü payı çok daha büyüktür (%22,5'e karşı %7,0,
Tablo 3.2) ve çimen ile ağaç dokusu ×2'de en zor içeriktir. Yöntemler arasındaki farklar iki
şehirde de aynı yönde ve benzer büyüklüktedir.

## 4.2 Algı–bozulma düzlemi

![Şekil 4.1](../../results/test/figures/pd_plane_tr.png)

**Şekil 4.1. Town05'te algı–bozulma düzlemi** (`results/test/figures/pd_plane_tr.png`). Yatay eksen
PSNR-Y, dikey eksen LPIPS; sağ alt köşe daha iyidir. Hata çubukları tohumlar arası standart sapmadır.

Şekil 4.1, Blau ve Michaeli'nin [Blau 2018] öngördüğü dengeyi gösterir: hiçbir yöntem sağ alt
köşeye ulaşmaz. Klasik yöntemler ve L1 yüksek PSNR / yüksek LPIPS ucunda, L1 + VGG düşük LPIPS /
düşük PSNR ucundadır. L1 → GAN (RGB), L1 + VGG'den daha yüksek PSNR'a ama daha kötü LPIPS'e
sahiptir; yani bu deneyde VGG'ye göre daha iyi bir denge noktası değil, aynı eğri üzerinde başka
bir noktadır. Derinlik kanalı noktaları sola (PSNR kaybı) kaydırır ve LPIPS'i iyileştirmez.

## 4.3 Öğrenme eğrileri ve λ seçimi

![Şekil 4.2](../../results/val/figures/learning_curves_tr.png)

**Şekil 4.2. Eğitim sırasında Town07 doğrulama eğrileri** (`results/val/figures/learning_curves_tr.png`).
Çizgiler üç tohumun ortalaması, gölge en küçük–en büyük aralığıdır. L1 eğitiminde LPIPS
kaydedilmedi (kontrol noktası PSNR-Y ile seçilir).

L1 ve L1 + VGG eğitimlerinde PSNR-Y 20.000 iterasyondan sonra düzleşir; son 5.000 iterasyondaki
değişim 0,026 dB'nin altındadır, bu yüzden 30.000 iterasyon yeterli kabul edildi (Bölüm 3.4).
L1 + VGG'de LPIPS ilk 5.000 iterasyonda hızla düşer, sonra 0,111–0,114 arasında hafifçe dalgalanır;
kontrol noktası bu sığ minimumdan seçilir (Bölüm 2.5). L1 → GAN ince ayarında PSNR-Y ilk 2.500
iterasyonda 30,33 dB'den yaklaşık 29,8 dB'ye düşerken LPIPS 0,135'ten 0,12'ye iner; çekişmeli
terim modeli bilinçli olarak L1 optimumundan uzaklaştırır. RGB-D GAN'da LPIPS iterasyon 1.000'de
geçici olarak yükselir ve RGB modelinkinin üzerinde kalır.

**Tablo 4.2. λ taramaları (Town07, RGB, tohum 0, LPIPS ile seçilen kontrol noktası).**

| Kayıp | λ | PSNR-Y (dB) | LPIPS | Seçim kuralını sağlıyor mu? (PSNR kaybı ≤ 1 dB) |
|---|---|---|---|---|
| L1 | 0 | 30,32 | 0,1348 | (başlangıç noktası) |
| L1 + λ·VGG | 0,01 | 30,06 | 0,1107 | evet |
| L1 + λ·VGG | **0,1** | 29,83 | **0,1103** | evet, **seçildi** |
| L1 + λ·VGG | 1 | 29,48 | 0,1147 | evet |
| L1 → GAN | 0,001 | 30,30 | 0,1355 | evet |
| L1 → GAN | 0,01 | 30,31 | 0,1355 | evet |
| L1 → GAN | **0,1** | 29,98 | **0,1272** | evet, **seçildi** |

*Kaynak: `results/sweep/vgg_lambda.csv`, `results/sweep/gan_lambda.csv`; Şekil:
`results/ablation/lambda_curve_tr.png`.*

Tablo 4.2'de VGG için λ = 1, PSNR'dan daha fazla kaybettiği hâlde LPIPS'i de kötüleştirir; λ'yı
artırmak algısal kaliteyi sınırsız iyileştirmez. GAN'da λ_adv ≤ 0,01 modeli L1'den neredeyse hiç
ayırmaz (ilk kontrol noktaları seçilir, LPIPS farkı 0,001'in altında); belirgin bir etki ancak
λ_adv = 0,1'de görülür.

## 4.4 Ablasyon: derinlik kanalı

Derinlik kanalı kazanç sağlamadığı için ağın onu gerçekten kullanıp kullanmadığı, eğitilmiş RGB-D
modellere test anında iki farklı derinlik verilerek sınandı: **sıfır** (normalize derinlik kanalı
0) ve **karıştırılmış** (aynı kare numarasının başka bir diziden derinliği; hiçbir kare kendi
dizisinin derinliğini almaz). Ayrıca L1 RGB-D model, logaritmik yerine doğrusal derinlik
normalizasyonuyla (Denk. 6) üç tohumla yeniden eğitildi.

**Tablo 4.3. Test anında derinlik değişikliğinin etkisi (Town05; Δ = değişik derinlik − gerçek
derinlik, aynı tohumda; tohumlar üzerinden ortalama ± std).**

| Model | Gerçek derinlik: PSNR-Y / LPIPS / ρ | Sıfır: Δ PSNR-Y / Δ LPIPS / Δ ρ | Karıştırılmış: Δ PSNR-Y / Δ LPIPS / Δ ρ |
|---|---|---|---|
| L1 (log derinlik) | 32,583 / 0,1199 / 0,142 | −0,045 ± 0,010 / +0,0018 / −0,008 | −0,006 ± 0,004 / +0,0031 / −0,006 |
| L1 (doğrusal derinlik) | 32,579 / 0,1202 / 0,143 | −0,000 ± 0,005 / +0,0020 / −0,008 | −0,015 ± 0,013 / +0,0046 / −0,006 |
| L1 + VGG | 31,807 / 0,0981 / 0,592 | −0,208 ± 0,531 / −0,0004 / −0,005 | +0,003 ± 0,014 / +0,0064 / +0,000 |
| L1 → GAN | 31,892 / 0,1096 / 0,519 | **+0,281 ± 0,084 / −0,0052 / −0,258** | −0,053 ± 0,031 / **+0,0314** / +0,022 |

*Kaynak: `results/ablation/depth_test.md`, `results/ablation/test/per_image.csv`.*

- **Ağ derinliği kullanır, ama PSNR için değil.** Yanlış (karıştırılmış) derinlik PSNR-Y'yi tohum
  ortalamasında en fazla 0,05 dB değiştirir, LPIPS'i ise kayıp algısallaştıkça daha çok bozar:
  L1'de +0,003, VGG'de +0,006, GAN'da +0,031. Yani algısal modeller dokuyu nereye koyacaklarına
  derinliğe bakarak karar verir.
- **Sıfır derinlikle RGB-D GAN her iki eksende de daha iyidir:** +0,28 dB PSNR ve −0,005 LPIPS,
  üç tohumun üçünde de; ρ ise 0,52'den 0,26'ya iner. Derinlik bu modele gerçekte olmayan doku
  ekletir (Bölüm 5.2, gökyüzü). Bu bir bulgu olarak raporlanır; test anında yapılan bir müdahale
  olduğu ve Town05'te bulunduğu için yöntem seçimi için kullanılmadı.
- VGG'de sıfır derinliğin PSNR etkisi tohuma göre işaret değiştirir (−0,76 ile +0,30 dB arası);
  bu yüzden ortalaması anlamlı değildir.
- **Doğrusal ve logaritmik normalizasyon aynı sonucu verir** (Δ PSNR-Y −0,003 dB, Δ LPIPS
  +0,0003; iki koşu da tohum sapması içinde). Normalizasyon seçimi, derinliğin faydasızlığını
  açıklamaz.

## 4.5 Nitel örnekler

![Şekil 4.3](../../results/failure/test/worst_espcn_l1_rgb_logrho_tr.jpg)

**Şekil 4.3. Girdi, gerçek görüntü ve bütün yöntemlerin çıktıları** (Town05; L1 modelinin ρ'nun
1'den en uzak olduğu beş kare, `results/failure/test/worst_espcn_l1_rgb_logrho_tr.jpg`). Her
satırda: kırpmanın yeri, LR girdi, gerçek görüntü, bikübik, L1, L1 + VGG, L1 → GAN (RGB, tohum 0)
ve L1'in yerel log₂ ρ haritası (mavi: bulanık, kırmızı: fazla yüksek frekans).

Şekil 4.3'teki kaldırım taşı deseni, asfalt dokusu, tuğla duvar ve delikli çit, gerçek görüntüde
net ama LR girdide büyük ölçüde silinmiş ayrıntılardır. Bikübik ve L1 bunları düz bir yüzey olarak
verir (yerel log₂ ρ ≈ −3); L1 + VGG ve L1 → GAN biraz doku ekler, ama desenin kendisini (taş
sınırları, tuğla derzleri) geri getiremez. Bu örnekler Bölüm 5.2'deki başarısızlık analizinin
konusudur.

# 5. Tartışma

## 5.1 Araştırma sorusunun cevabı

Araştırma sorusu, kayıp fonksiyonunun ve G-buffer derinliğinin hafif bir gerçek zamanlı
ölçekleyicide bulanıklık ile halüsinasyon (uydurulmuş doku) arasındaki dengeyi nasıl değiştirdiğiydi.
Sonuçlar üç noktada özetlenir:

1. **Bütün yöntemler bulanıklık tarafında kalır.** RGB modellerde kare başına ρ hiçbir karede 1'i
   geçmez (L1: 0,10–0,20, L1 + VGG: 0,38–0,71, L1 → GAN: 0,21–0,47). Algısal kayıplar eksik
   yüksek frekans enerjisinin bir kısmını üretir, ama hiçbir kayıp onu gerçek görüntünün
   düzeyine getirmez. ρ > 1 yalnızca RGB-D GAN'da ve neredeyse yalnızca gökyüzünde görülür (5.2).
2. **Kayıp fonksiyonu dengeyi belirler.** L1 bozulmayı en aza indirir ama bikübiğe çok az şey
   ekler; L1 + λ·VGG LPIPS'i %19 düşürür ve 0,6 dB PSNR kaybeder; L1 → GAN bu deneyde VGG'ye göre
   daha kötü bir denge ve tohuma daha duyarlı bir eğitim verir.
3. **Derinlik kanalı yardım etmez.** Ağ derinliği kullanır (karıştırılmış derinlik LPIPS'i bozar),
   ama bu kullanım hiçbir kayıpta ölçülebilir bir kazanç getirmez; GAN'da ise gökyüzüne doku
   uydurmaya yol açar.

## 5.2 Başarısızlık analizi

Hatalar, bölütleme ve derinlik haritalarından otomatik çıkarılan bölgelerde ayrı ayrı ölçüldü:
ince yapılar (7 HR pikselden ince direk, levha ve trafik ışığı parçaları), uzak bölgeler (karenin
derinlik dağılımının en uzak %10'u), gökyüzü ve derinlik aralıkları.

**Tablo 5.1. Bölgelere göre PSNR-Y (dB) ve ρ (Town05).**

| Yöntem | Tüm kare | Gökyüzü dışı (%71,5) | İnce yapılar (%0,9) | Uzak (%7,2) | Gökyüzü (%28,5) |
|---|---|---|---|---|---|
| Bikübik | 32,52 / 0,077 | 31,25 / 0,076 | 22,80 / 0,059 | 26,51 / 0,069 | 40,68 / 0,100 |
| L1 (RGB) | 32,58 / 0,136 | 31,33 / 0,134 | 22,86 / 0,126 | 26,60 / 0,121 | 40,42 / 0,174 |
| L1 + VGG (RGB) | 31,99 / 0,535 | 30,79 / 0,529 | 22,45 / 0,513 | 26,16 / 0,481 | 38,74 / 0,651 |
| L1 → GAN (RGB) | 32,11 / 0,314 | 30,87 / 0,304 | 22,48 / 0,240 | 26,18 / 0,272 | 39,59 / 0,525 |
| L1 → GAN (RGB-D) | 31,89 / 0,494 | 30,76 / 0,383 | 22,03 / 0,666 | 26,06 / 0,347 | 37,67 / **2,827** |

*Kaynak: `results/failure/test/regions.md`. ρ bölge içinde kareler üzerinden toplanarak
hesaplanır (Σ E_tahmin / Σ E_gerçek). Yüzdeler bölgenin piksel payıdır.*

![Şekil 5.1](../../results/failure/test/depth_bins_tr.png)

**Şekil 5.1. Derinliğe göre PSNR-Y, Sobel hatası ve ρ** (Town05, gökyüzü hariç;
`results/failure/test/depth_bins_tr.png`).

![Şekil 5.2](../../results/failure/test/worst_espcn_gan_rgb_lpips_tr.jpg)

**Şekil 5.2. L1 → GAN (RGB) için LPIPS'i en yüksek beş kare** (Town05;
`results/failure/test/worst_espcn_gan_rgb_lpips_tr.jpg`).

En kötü durumlar ve nedenleri:

1. **LR karede olmayan geometri (en kötü LPIPS kareleri).** L1, L1 + VGG ve L1 → GAN'ın LPIPS'e
   göre en kötü beş karesinin 15'inden 14'ü aynı diziden gelir (`dynamic_town05_19`; kalan bir kare
   aynı başlangıç noktasının statik dizisidendir): bir üst geçidin altında yol kenarındaki çit
   (Şekil 5.2). Gerçek görüntüde çitin arkasında gri bir beton ayak vardır; LR
   render'da bu ayak hiç görünmez, yerinde çimen ve karanlık bir alan vardır. Bu dizide L1'in
   ortalama LPIPS'i 0,195'tir (Town05 ortalaması 0,120). **Neden:** LR, HR'nin küçültülmüşü değil
   ayrı bir render'dır (Bölüm 3.3); motor bu nesneyi düşük çözünürlükte farklı çizmiştir. Girdide
   olmayan bir nesneyi hiçbir tek kare yöntemi üretemez.
2. **İnce yapılar.** Direk, levha ve trafik ışıkları pikselin %0,9'unu kaplar ve PSNR-Y orada
   gökyüzü dışı ortalamanın yaklaşık 8,5 dB altındadır (L1: 31,33 → 22,86 dB). L1 orada bikübiğe
   yalnızca +0,06 dB kazandırır. 7 HR pikselden ince bir yapı LR'de en fazla 3,5 piksel, çoğu
   zaman 1–2 piksel genişliğindedir ve örtüşme yüzünden kesik çizgilere bölünür. **Neden:**
   alt-piksel geometri LR örneklemede kaybolur; bu bir eğitim sorunu değil, bilgi eksikliğidir.
   Algısal modeller ince yapılarda L1'den 0,4–0,8 dB daha kötüdür; RGB-D GAN'ın ince yapılardaki Sobel
   hatası en yüksektir (0,276), yani kenarı keskinleştirmek yerine kenarın yanına doku ekler.
3. **LR örnekleme hızının altındaki doku (ρ'nun en düşük olduğu kareler).** L1'in |log ρ|'ya göre
   en kötü kareleri (Şekil 4.3) kaldırım taşı deseni, asfalt tanesi ve tuğla derzleridir; hepsinde
   ρ ≪ 1'dir, hiçbirinde ρ ≫ 1 değildir. **Neden:** desenin frekansı LR Nyquist frekansının
   üzerindedir; girdide yoktur ve bütün yöntemler (ρ'su en yüksek olan VGG dahil) neredeyse düz
   bir yüzey üretir.
4. **Uzaklık.** Bütün yöntemler uzak bölgelerde en bulanıktır (Şekil 5.1; L1 + VGG'nin ρ'su
   0–5 m'de 0,61, 160 m üzerinde 0,44). L1'in bikübiğe kazancı ise 0–5 m'de −0,07 dB'den
   40–80 m'de +0,12 dB'ye çıkar: yakında büyütülmüş rastgele doku (asfalt, çimen) vardır ve
   tahmin edilemez; uzakta ise örtüşmüş küçük geometri (çit, ağaç kenarı) vardır ve ağ bunun
   yapısını kısmen öğrenmiştir.
5. **Derinlik + GAN ile gökyüzünde halüsinasyon.** RGB-D GAN gökyüzüne gerçek görüntünün 2,8 katı
   yüksek frekans enerjisi koyar (ρ 2,83 ± 0,60; RGB GAN: 0,53) ve gökyüzü PSNR'ı L1'in 2,8 dB
   altındadır. Gökyüzü, derinlik kanalının sabit olduğu tek bölgedir (uzak düzlem, normalize
   değer 1); model bu düz girdiyi doku ekleme işareti olarak kullanmayı öğrenmiş görünmektedir.
   Derinlik sıfırlandığında bu ρ yarıya iner (Tablo 4.3).

## 5.3 Güçlü ve zayıf yönler

**Güçlü yönler.** (i) Karşılaştırma adildir: üç kayıp aynı mimari, aynı veri, aynı iterasyon
bütçesi ve önceden sabitlenmiş seçim kurallarıyla eğitildi; her öğrenilen yöntem üç tohumla
raporlandı. (ii) ρ metriği, PSNR ve LPIPS'in tek başına ayırt edemediği "bulanık mı, uydurulmuş mu"
sorusuna doğrudan cevap verir; bölgelere ayrılabildiği için gökyüzü halüsinasyonu gibi yerel bir
etkiyi görünür kılar. (iii) Derinlik ablasyonu, "derinlik yardım etmiyor" sonucunu ağın derinliği
görmezden gelmesine bağlamak yerine bunu test eder. (iv) Bütün modeller 1440p'de 110 FPS'in
üzerindedir.

**Zayıf yönler.** (i) ESPCN çok küçük bir modeldir (26.796 parametre); daha büyük bir ağ
(ör. ESRGAN [Wang 2018]) L1 ile bikübik arasındaki farkı büyütebilir, ama gerçek zamanlı bütçeyi
aşar. (ii) Tek kare yöntemi, LR'de olmayan bilgiyi (5.2, durum 1–3) ilke olarak geri getiremez.
(iii) GAN eğitimi kırılgandır: ilk denemede ayırt edici çöktü (Bölüm 2.4) ve tohumlar arası sapma
en büyüktür. (iv) LPIPS kontrol noktası seçiminde de kullanıldı; algısal modellerin LPIPS'teki
avantajının küçük bir kısmı bu seçimden gelebilir (seçim Town07'de yapıldı, raporlanan sayılar
Town05'tendir). (v) Algısal kalite yalnızca LPIPS ve ρ ile ölçüldü; kullanıcı çalışması yapılmadı.

## 5.4 Alternatif yöntemlerle beklenen fark

DLSS, FSR 2+ ve XeSS gibi üretimdeki ölçekleyiciler zamansal yöntemlerdir: kamera her karede
alt-piksel kadar kaydırılır (jitter) ve önceki karelerin örnekleri hareket vektörleriyle yeni
kareye taşınıp birikir [Xiao 2020]. Böyle bir yöntemin, bu projenin en büyük hata kaynakları olan
ince yapılarda ve LR örnekleme hızının altındaki dokuda (5.2, durum 2 ve 3) belirgin biçimde daha
iyi olması beklenir, çünkü farklı karelerde farklı alt-piksel konumları örneklenir ve tek bir LR
karede kaybolan ayrıntı birkaç kare boyunca toplanabilir. Buna karşılık zamansal yöntemler hareket
vektörü hatası olan bölgelerde (açığa çıkan alanlar, saydam nesneler) gölgelenme (ghosting) gibi
yeni hata türleri getirir ve tek kare yöntemine göre daha fazla bellek ve girdi (hareket vektörü,
önceki kare) gerektirir. Daha büyük bir GAN ya da difüzyon tabanlı bir model ise ρ'yu 1'e
yaklaştırabilir, ama bu deneyde görülen gökyüzü örneğindeki gibi uydurulmuş doku riski artar ve
kare başına süre gerçek zamanlı bütçeyi aşar.

## 5.5 Genellenebilirlik

Sıralama, ayarlamanın yapıldığı Town07 ile hiç kullanılmamış Town05 arasında aynıdır; yöntemler
arası farklar da benzer büyüklüktedir. Bu, sonuçların aynı motorun farklı şehirlerine genellendiğini
gösterir. Farklı bir motora, farklı bir sanat yönetimine (ör. çizgi film görünümlü oyunlar) ya da
iç mekân sahnelerine genellemesi sınanmadı; veri kümesi yalnızca CARLA / Unreal Engine 4 ile
üretilmiş gündüz şehir ve sürüş sahnelerini içerir (Bölüm 6.3).

# 6. Test Süreçleri ve Etik

## 6.1 Birim testleri

Kod `gamesr` paketindedir ve `pytest` ile 157 birim testi çalışır (yerelde CPU üzerinde 154'ü
geçer, 3'ü GPU gibi ortam gerektirdiği için atlanır). Her değişiklik, testleri geçtikten ve diğer
ekip üyesinin incelemesinden sonra ana dala alındı. Başlıca testler:

- **Metrikler (`test_metrics.py`):** eşit görüntülerde PSNR = ∞, SSIM = 1, LPIPS = 0, Sobel = 0,
  ρ = 1; sabit bir parlaklık farkında PSNR'ın analitik değeri; SSIM'in `scikit-image` ile aynı
  sonucu vermesi; bulanıklaştırmanın ρ'yu 1'in altına, gürültünün üstüne taşıması; yüksek geçiren
  filtrenin tam LR Nyquist frekansında kesmesi; maskeli metriklerin yalnızca maske içindeki
  pikselleri kullanması; GPU'daki float32 yolunun CPU'daki float64 sonucuna eşitliği.
- **Veri (`test_data.py`, `test_dataset.py`, `test_splits.py`, `test_cache.py`):** CARLA derinlik
  kodlamasının tersinirliği, derinlik normalizasyonu, bölme dosyalarında şehirlerin ve karelerin
  kesişmemesi, LR ve HR yamaların hizalı kesilmesi, yama sırasının (tohum, epok) ile deterministik
  olması, karıştırılmış derinliğin hiçbir zaman aynı diziden gelmemesi.
- **Model ve kayıplar (`test_models.py`, `test_losses.py`):** ESPCN çıktı boyutu ve parametre
  sayısı, PixelShuffle düzeni, ağırlıkların tohuma bağlı başlatılması, VGG'nin `conv5_4`'te ReLU'dan
  önce kesilmesi ve dondurulmuş kalması, GAN kayıplarının doymayan biçimi.
- **Eğitim (`test_train.py`):** yarıda kesilip devam ettirilen bir koşunun kesintisiz koşuyla aynı
  sonucu vermesi (GAN ince ayarı dahil), yapılandırması değişmiş bir koşunun reddedilmesi,
  kontrol noktası seçim ölçütleri.
- **Değerlendirme ve analiz (`test_evaluate.py`, `test_analysis.py`, `test_ablation.py`,
  `test_timing.py`):** anlık hesaplanan metriklerin PNG'den hesaplananlarla aynı olması,
  Town05'in `--freeze` olmadan değerlendirilmemesi, bölge metriklerinin maskeli metriklere eşitliği,
  tohum ortalaması ve standart sapmasının doğru toplanması, MAC sayısının analitik değere eşitliği.

## 6.2 Veri sızıntısının önlenmesi

- **Şehir düzeyinde bölme.** Eğitim Town01–04, 06, 08; doğrulama Town07; test Town05. Aynı
  dizideki kareler aynı sahneden geldiği için kare ya da dizi düzeyinde bölme yapılmadı. Bölme
  dosyaları depodadır ve her oturumda önbellekteki karelerle karşılaştırılır.
- **Bütün seçimler Town07'de.** İterasyon bütçesi, λ ve λ_adv, kontrol noktası, USM parametreleri
  ve yöntem seçimi yalnızca doğrulama şehrinde yapıldı; seçim kuralları sonuçlar görülmeden önce
  sabitlendi (Bölüm 2.5).
- **Town05 bir kez.** Test şehri deney dondurulduktan sonra (11 Aralık 2026, commit `91ea0f1`)
  tek bir oturumda değerlendirildi. Değerlendirme betiği `--freeze` olmadan test kümesini
  çalıştırmayı reddeder ve dondurma kaydını (`results/test/FREEZE.md`) otomatik yazar. Derinlik
  ablasyonundaki "sıfır derinlik" bulgusu (Tablo 4.3) Town05'te görüldüğü için yöntem seçimi için
  kullanılmadı.
- **Tekrarlanabilirlik.** Tohumlar (0, 1, 2) sabittir; eğitilen bütün modeller, eğitim geçmişleri
  ve kare başına sonuçlar depoya işlenmiştir.

## 6.3 Veri lisansı, yanlılık ve gizlilik

- **Lisans.** GameIR veri kümesi [Zhou 2024] MIT lisansıyla yayımlanmıştır; araştırma ve eğitim
  amaçlı kullanıma izin verir. Veri depoya işlenmedi; her ekip üyesi kendi oturumunda kaynağından
  indirdi. Kodumuz depoda açıktır.
- **Yanlılık.** Bütün kareler tek bir motorla (CARLA / Unreal Engine 4 [Dosovitskiy 2017]) üretilmiş
  gündüz, açık hava, şehir ve sürüş sahneleridir. Gökyüzü ve yol pikselin yaklaşık üçte ikisini
  kaplar; ince yapılar %1'in altındadır (Tablo 3.2). Ortalama metrikler bu yüzden kolay bölgelerin
  ağırlığını taşır; bu nedenle sonuçlar bölgelere ayrılarak da raporlandı (Tablo 5.1). Gece, yağmur,
  iç mekân ya da farklı görsel üslupta oyunlar veri kümesinde yoktur ve sonuçlar bu durumlar için
  geçerli sayılmamalıdır.
- **Gizlilik.** Veri tamamen sentetiktir; gerçek kişilere ait görüntü, yüz, plaka ya da konum
  bilgisi içermez. Sahnedeki yayalar ve araçlar motorun ürettiği modellerdir.
- **Kullanım.** Ölçekleyici yalnızca oyun karelerinin görüntü kalitesini artırır. Algısal
  kayıpların uydurduğu doku oyunda zararsızdır, ama aynı yöntem tıbbi ya da adli görüntülere
  uygulanırsa gerçekte olmayan ayrıntı üretebilir; ρ > 1 bölgelerinin gösterdiği gibi bu tür
  modellerin çıktısı ölçüm amaçlı kullanılmamalıdır.
