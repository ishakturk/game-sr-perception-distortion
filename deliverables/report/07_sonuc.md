<!--
Rapor Bölüm 7 (Sonuç ve Öneriler), issue #18. Taslak: iki ekip üyesi birlikte gözden geçirir.
Yönerge: 0,5–1 sayfa; ana bulgu sayısal olarak, katkılar, sınırlılıklar, somut gelecek çalışma.
Sayılar results/test/main.md, results/failure/test/regions.md, results/ablation/depth_test.md
ve results/timing.csv'den.
-->

# 7. Sonuç ve Öneriler

Bu çalışmada hafif bir tek kare süper çözünürlük ağı (ESPCN), oyun karelerinde ×2 ölçekleme için üç
kayıpla, derinlik kanalıyla ve kanalsız, üç tohumla eğitildi ve hiç ayarlamada kullanılmamış bir
test şehrinde bir kez değerlendirildi. **Ana bulgu:** kayıp fonksiyonu algı–bozulma dengesini
belirler, derinlik kanalı ise belirlemez. L1 bikübiğe göre PSNR-Y'de yalnızca +0,06 dB kazanır;
L1 + VGG, LPIPS'i L1'e göre %19 düşürür (0,1196 → 0,0974), bedeli 0,59 dB PSNR-Y'dir; L1 → GAN
ikisinin arasında kalır ve tohuma en duyarlı yöntemdir. Bütün yöntemler bulanıklık tarafında kalır
(ρ en fazla 0,59); en büyük hatalar LR karede hiç bulunmayan ince yapılarda ve dokudadır. Derinlik
hiçbir kayıpta kazanç sağlamaz, GAN ile birlikte gökyüzüne doku uydurur (gökyüzünde ρ = 2,83).
Bütün modeller NVIDIA L4'te 1440p'de 111–117 FPS ile gerçek zamanlıdır.

Çalışmanın katkıları, aynı protokolle yapılmış kontrollü karşılaştırma, bulanıklığı uydurulmuş
dokudan ayıran ρ metriği ve onun bölgelere ayrılmış ölçümü ile ağın derinliği kullanıp
kullanmadığını sınayan ablasyondur. Sınırlılıklar: tek kare yöntemi LR'de olmayan bilgiyi geri
getiremez; veri tek bir motorun gündüz şehir sahnelerinden oluşur (gece, yağmur ve başka motorlar
sınanmadı); algısal kalite kullanıcı çalışması olmadan yalnızca LPIPS ve ρ ile ölçüldü.

**Gelecek çalışma önerileri:**

**1. Zamansal birikim.** Motorun verdiği hareket vektörleriyle önceki karelerin örneklerini
biriktirmek, en büyük hata kaynağı olan ince yapıları ve ince dokuyu doğrudan hedefler.

**2. Derinliği girdi yerine yönlendirme olarak kullanmak.** Sıfır derinlikle RGB-D GAN'ın her iki
eksende de iyileşmesi (+0,28 dB, −0,005 LPIPS), derinliğin girdi kanalı olarak zarar verdiğini
gösterir; derinlik ya da gökyüzü maskesi bunun yerine çekişmeli kaybı bölgeye göre ağırlıklandırabilir.

**3. ρ'yu eğitim hedefi yapmak.** ρ'nun 1'den sapmasını cezalandıran bir terim, VGG'nin hâlâ
yarısında kaldığı yüksek frekans enerjisini ölçülü biçimde artırabilir.
