<!--
Rapor: Özet ve Bölüm 1 (Giriş), issue #15. Taslak: ders .docx şablonuna (rapor.docx) aktarılacak (#18).
Kapak rapor.docx'te dolduruldu (#39). Kaynaklar [Yazar Yıl] biçiminde; numaralar kaynakca.md'de.
Özet: tek paragraf, 200-250 kelime, kaynaksız; sayılar results/test/main.md'den (Town05, dondurulmuş).
-->

# Özet

Gerçek zamanlı oyun ölçekleyicileri kareyi düşük çözünürlükte çizip yapay sinir ağıyla büyütür;
algı–bozulma dengesi nedeniyle bu yöntemler ya ince yapıları bulanıklaştırır ya da gerçekte
olmayan doku uydurur. Bu çalışmada hafif bir tek kare süper çözünürlük ağı olan ESPCN, oyun
karelerinde ×2 ölçekleme (960×720 → 1920×1440) için üç kayıpla eğitildi: L1, L1 + λ·VGG algısal
kaybı ve L1 ön eğitiminden sonra çekişmeli (GAN) ince ayar. Her kayıp, oyun motorunun G-buffer'ından
gelen logaritmik derinlik kanalıyla ve kanalsız denendi; bikübik ve Lanczos-3 + keskinleştirme
temel çizgi olarak kullanıldı. CARLA / Unreal Engine 4 ile üretilmiş GameIR-SR veri kümesi şehir
düzeyinde bölündü ve bütün ayarlamalar doğrulama şehrinde yapıldı; test şehri bir kez
değerlendirildi. PSNR, SSIM, LPIPS ve Sobel kenar hatasının yanında, bulanıklığı (ρ < 1) uydurulmuş
dokudan (ρ > 1) ayıran yüksek frekans enerji oranı ρ tanımlandı ve hatalar ince yapı, uzaklık ve
gökyüzü bölgelerinde ayrıca ölçüldü. Test şehrinde L1 modeli bikübiğe göre PSNR'da yalnızca
0,06 dB kazanır ama LPIPS'i 0,135'ten 0,120'ye düşürür. L1 + VGG en iyi algısal kaliteyi verir
(LPIPS 0,097, %19 iyileşme; PSNR kaybı 0,6 dB) ve ρ'yu 0,14'ten 0,55'e çıkarır; GAN ince ayarı
ikisinin arasında kalır. Bütün yöntemler bulanıklık tarafında kalır; en büyük hatalar düşük
çözünürlüklü karede hiç bulunmayan ince yapılarda ve dokudadır. Derinlik kanalı hiçbir kayıpta
kazanç sağlamaz ve GAN ile gökyüzüne doku uydurmaya yol açar. Bütün ESPCN modelleri NVIDIA L4
üzerinde 1440p'de saniyede 111–117 kare üretir.

**Anahtar kelimeler:** süper çözünürlük, algı–bozulma dengesi, gerçek zamanlı görüntüleme,
algısal kayıp, G-buffer derinliği

# 1. Giriş

## 1.1 Problem ve gerçek dünyadaki önemi

Modern oyunlarda bir karenin yüksek çözünürlükte çizilmesi, kare başına hesap bütçesinin en büyük
kalemidir: 1440p bir kare, 720p bir karenin dört katı piksel içerir. NVIDIA DLSS, AMD FSR ve Intel
XeSS gibi ölçekleyiciler bu yüzden oyunu düşük çözünürlükte çizer ve kareyi gösterilmeden hemen
önce yüksek çözünürlüğe büyütür. Böylece kare hızı artarken görüntünün yüksek çözünürlükte
çizilmiş gibi görünmesi amaçlanır. Öğrenilen ölçekleyiciler bugün oyun motorlarının standart bir
parçasıdır; akademik karşılıkları, düşük çözünürlüklü render'ı derinlik ve hareket vektörleriyle
birlikte kullanan sinirsel süper örnekleme yöntemleridir [Xiao 2020].

Ölçekleme bir ters problemdir: düşük çözünürlüklü (LR) karede kaybolan yüksek frekans ayrıntısı
tek bir doğru cevapla geri getirilemez. Bir ölçekleyici bu belirsizliği iki yoldan biriyle çözer:
olası cevapların ortalamasını verip **bulanık** bir görüntü üretir ya da gerçekçi görünen ama
referansta olmayan bir doku **uydurur** (halüsinasyon). Oyunlarda ikisinin de görünür bir bedeli
vardır: direk, tel ve yazı gibi ince yapılar bulanıklaşır ya da titrer; uydurulmuş doku ise
sahnenin tasarımcının çizdiğinden farklı görünmesine yol açar.

## 1.2 Literatürdeki çözümler

**Evrişimli süper çözünürlük.** SRCNN [Dong 2014], bikübik olarak büyütülmüş görüntüyü üç evrişim
katmanıyla iyileştiren ilk derin öğrenme yöntemidir. ESPCN [Shi 2016] bütün evrişimleri düşük
çözünürlükte yapıp çözünürlüğü yalnızca en sonda alt-piksel evrişimiyle artırarak hesap maliyetini
ölçek çarpanının karesi kadar azaltır ve gerçek zamanlı video ölçeklemeyi mümkün kılar. Bu
yöntemler piksel düzeyinde L1 ya da L2 kaybıyla eğitilir ve PSNR'ı en üst düzeye çıkarır; ancak
piksel kaybı olası çözümlerin ortalamasını ödüllendirdiği için çıktıları bulanıktır.

**Algısal ve çekişmeli kayıplar.** Johnson vd. [Johnson 2016], önceden eğitilmiş bir VGG ağının
[Simonyan 2015] öznitelik uzayında tanımlanan algısal kaybı süper çözünürlüğe uygulamış ve daha
keskin çıktılar elde etmiştir. SRGAN [Ledig 2017] buna bir çekişmeli kayıp [Goodfellow 2014]
ekleyerek doğal görüntü dağılımına yakın doku üretir; ESRGAN [Wang 2018] mimariyi ve kayıpları
iyileştirir ve algısal kaybı ReLU'dan önceki özniteliklerde hesaplar. Bu yöntemlerin güçlü yanı
algısal olarak çok daha inandırıcı sonuçlardır; zayıf yanı ise PSNR'ın düşmesi, eğitimin
kararsızlığı ve üretilen dokunun gerçekte olmayabilmesidir.

**Algı–bozulma dengesi.** Blau ve Michaeli [Blau 2018], bozulmayı (PSNR, SSIM [Wang 2004]) ve
algısal kaliteyi aynı anda en iyi yapan bir yöntemin bulunamayacağını kanıtlamıştır: her yöntem bu
iki eksen arasındaki bir eğrinin üzerindedir. Algısal kalite genellikle öğrenilmiş benzerlik
metrikleriyle ölçülür; LPIPS [Zhang 2018] derin özniteliklerdeki farkın insan yargısıyla PSNR ve
SSIM'den daha uyumlu olduğunu göstermiştir. Ancak ne PSNR ne de LPIPS, bir çıktının referanstan
*eksik* mi yoksa *fazla* mı ayrıntı içerdiğini söyler.

**Oyun içeriği ve G-buffer.** Doğal görüntüler için geliştirilen yöntemler genellikle yüksek
çözünürlüklü görüntünün küçültülmesiyle elde edilen eğitim verisi kullanır. Oyunlarda ise düşük
çözünürlüklü kare ayrı bir render'dır ve motor her pikselin derinliği, nesne sınıfı ve hareketi
gibi ek bilgileri (G-buffer) ücretsiz olarak sağlar. GameIR [Zhou 2024], CARLA [Dosovitskiy 2017] /
Unreal Engine 4 ile aynı sahnenin 720p ve 1440p render'larını ve G-buffer'larını içeren bir veri
kümesi yayımlamış ve derinlik ile bölütleme haritalarını süper çözünürlük ağlarına ek girdi
olarak vermeyi denemiştir.

## 1.3 Neden bu yöntem ve araştırma sorusu

Üretimdeki ölçekleyiciler zamansal ve kapalı kaynaklıdır; hangi kayıp ve girdinin hangi hataya yol
açtığını ayrıştırmak mümkün değildir. Bu çalışma bu yüzden kontrollü bir deney kurar: gerçek
zamanlı bütçeye sığan tek bir hafif mimari (ESPCN) seçilir ve yalnızca kayıp fonksiyonu ile
derinlik girdisi değiştirilir. ESPCN, 1440p çıktıda bile kare başına birkaç milisaniyede çalıştığı
için oyun bağlamına uygundur ve küçük olduğu için her yapılandırma birden çok tohumla eğitilebilir.

**Araştırma sorusu.** Hafif bir evrişimli süper çözünürlük ağında (ESPCN) L1, L1 + λ·VGG ve L1 ön
eğitiminden sonra çekişmeli ince ayar ile eğitim, klasik ölçeklemeye (bikübik, Lanczos-3 +
keskinleştirme) göre bulanıklaştırma ve halüsinasyon eğilimini nasıl değiştirir? Oyun motorunun
G-buffer'ından gelen, logaritmik olarak normalize edilmiş bir derinlik kanalı bu hataları azaltır
mı ve çıkarım süresindeki maliyeti nedir?

## 1.4 Katkılar

1. Altı ESPCN yapılandırmasının (üç kayıp × RGB / RGB-D) ve iki klasik yöntemin, şehir düzeyinde
   bölünmüş oyun karelerinde, üç tohumla ve tek seferlik bir test değerlendirmesiyle kontrollü
   karşılaştırması (Bölüm 4).
2. Bulanıklığı uydurulmuş dokudan ayıran, LR Nyquist frekansının üzerindeki enerjiye dayalı bir
   yüksek frekans enerji oranı ρ ve bunun ince yapı, uzaklık ve gökyüzü bölgelerine ayrılmış
   ölçümü (Bölüm 2.6, 5.2).
3. Derinlik kanalının etkisini ölçmekle kalmayıp ağın onu kullanıp kullanmadığını test anında
   sıfır ve karıştırılmış derinlikle sınayan bir ablasyon (Bölüm 4.4).
4. Bütün yöntemlerin aynı GPU'da (NVIDIA L4) ölçülmüş çıkarım süreleri ve karmaşıklık analizi
   (Bölüm 2.8).
5. Eğitilmiş modeller, kare başına sonuçlar ve birim testleriyle birlikte açık ve tekrar
   üretilebilir bir kod deposu.

Raporun geri kalanı şöyle düzenlenmiştir: Bölüm 2 yöntemi ve metrikleri, Bölüm 3 veri kümesini ve
uygulamayı, Bölüm 4 deney sonuçlarını, Bölüm 5 tartışmayı ve başarısızlık analizini, Bölüm 6 test
süreçlerini ve etik konuları, Bölüm 7 ise sonuçları ve önerileri verir.
