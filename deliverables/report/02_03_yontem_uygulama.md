<!--
Rapor Bölüm 2 (Yöntem) ve Bölüm 3 (Uygulama), issue #13. Taslak: ders .docx şablonuna aktarılacak.
Denklemler LaTeX; tablo ve şekil numaraları rapor bütününde son halde yeniden sıralanacak.
Metrik alt bölümü (2.6) #14'teki metrik metniyle birleştirilecek.
Kaynak numaraları [n] #15'teki ortak kaynakçaya göre güncellenecek.
-->

# 2. Yöntem

## 2.1 Problem tanımı

Oyun motoru her kareyi düşük çözünürlükte (LR) üretir; amaç, bu kareden yüksek çözünürlüklü (HR)
kareyi tek kare üzerinden ve gerçek zamanda kestirmektir. LR RGB karesi
$x \in [0,1]^{3 \times H \times W}$, motorun aynı kare için ürettiği derinlik haritası
$d \in [0, d_{\max}]^{H \times W}$ (metre) ve HR referans karesi
$y \in [0,1]^{3 \times rH \times rW}$ olsun. Ölçek çarpanı $r = 2$, $H \times W = 720 \times 960$,
$rH \times rW = 1440 \times 1920$'dir. Parametreleri $\theta$ olan bir ağ $f_\theta$,

$$
\hat y = f_\theta(x) \quad \text{(RGB)}, \qquad \hat y = f_\theta\big([x;\, \tilde d]\big) \quad \text{(RGB-D)} \tag{1}
$$

kestirimini üretir. Burada $[\cdot\,;\cdot]$ kanal boyutunda birleştirmeyi, $\tilde d$ ise
Denklem (5)'teki normalize derinliği gösterir. Eğitim, eğitim kümesi $\mathcal{D}$ üzerinde
beklenen kaybı en aza indirir:

$$
\theta^\ast = \arg\min_\theta \; \mathbb{E}_{(x, d, y) \sim \mathcal{D}} \big[\, \mathcal{L}(f_\theta(\cdot), y) \,\big] \tag{2}
$$

Burada $\mathcal{L}$, Bölüm 2.4'teki üç kayıptan biridir. Veri kümesinde LR kare, HR karenin
küçültülmüşü değil, motorun 960×720'de ayrıca ürettiği bir karedir (Bölüm 3.3). Bu nedenle LR
karede kendi örtüşmesi (aliasing) vardır ve HR'deki bazı ayrıntılar LR'de hiç bulunmaz; bu,
gerçek zamanlı oyun ölçekleyicilerinin karşılaştığı durumun aynısıdır.

## 2.2 ESPCN mimarisi ve alt-piksel evrişimi

ESPCN [Shi 2016] bütün evrişimleri LR çözünürlükte yapar ve çözünürlüğü yalnızca en sonda, alt-piksel
evrişimiyle (PixelShuffle) artırır. Böylece hesap maliyeti HR piksel sayısıyla değil LR piksel
sayısıyla büyür. Ağ üç evrişim katmanından oluşur:

$$
h_1 = \tanh(W_1 * z + b_1), \quad h_2 = \tanh(W_2 * h_1 + b_2), \quad h_3 = W_3 * h_2 + b_3, \quad \hat y = \mathrm{PS}_r(h_3) \tag{3}
$$

Burada $z$ ağ girdisi ($C_{in} = 3$ kanallı $x$ ya da $C_{in} = 4$ kanallı $[x; \tilde d]$), $*$
sıfır dolgulu (boyutu koruyan) evrişim, $W_l, b_l$ ise $l$. katmanın ağırlıkları ve sapmalarıdır.
Son katman $3r^2 = 12$ kanal üretir ve $\mathrm{PS}_r$ bu kanalları uzamsal konumlara dağıtır:

$$
\mathrm{PS}_r(h)_{c,\, i,\, j} = h_{\, c r^2 + r\,(i \bmod r) + (j \bmod r),\; \lfloor i/r \rfloor,\; \lfloor j/r \rfloor} \tag{4}
$$

Burada $c \in \{0,1,2\}$ çıkış rengi, $(i, j)$ HR piksel konumudur. PixelShuffle'ın öğrenilen bir
parametresi yoktur; yalnızca bellekte yeniden düzenlemedir. Çıkış eğitimde kırpılmaz; çıkarımda
$[0, 1]$ aralığına kırpılır.

**Tablo 2.1. ESPCN katmanları (r = 2).**

| Katman | Çekirdek | Kanallar | Parametre (RGB / RGB-D) | LR piksel başına MAC (RGB / RGB-D) |
|---|---|---|---|---|
| Evrişim + tanh | 5×5 | $C_{in}$ → 64 | 4.864 / 6.464 | 4.800 / 6.400 |
| Evrişim + tanh | 3×3 | 64 → 32 | 18.464 | 18.432 |
| Evrişim | 3×3 | 32 → 12 | 3.468 | 3.456 |
| PixelShuffle | – | 12 → 3, ×2 çözünürlük | 0 | 0 |
| **Toplam** | | | **26.796 / 28.396** | **26.688 / 28.288** |

## 2.3 Derinlik girdisi ve normalizasyon

Derinlik, RGB-D modellerinde dördüncü giriş kanalıdır. Ham derinlik 0–1000 m aralığındadır ve
gökyüzü uzak düzlemde (1000 m) durur; sahnenin dokulu kısmı ise yakındadır (gökyüzü dışında ortanca
derinlik 10–12 m, Bölüm 3.1). Bu nedenle derinlik, bütün kareler için aynı sabit $d_{\max}$ ile
logaritmik ölçekte $[0, 1]$ aralığına taşınır (kare başına normalizasyon yapılmaz):

$$
\tilde d = \frac{\log\!\big(1 + \min(d, d_{\max})\big)}{\log(1 + d_{\max})}, \qquad d_{\max} = 1000 \text{ m} \tag{5}
$$

Böylece ilk 10 m aralığın yaklaşık %35'ini, gökyüzü ise 1 değerini alır. Ablasyonda (Bölüm 4)
karşılaştırılan doğrusal normalizasyon

$$
\tilde d_{\mathrm{lin}} = \min(d, d_{\max}) / d_{\max} \tag{6}
$$

aynı ilk 10 m'yi aralığın yalnızca %1'ine sıkıştırır.

## 2.4 Kayıp fonksiyonları

Üç eğitim hedefi karşılaştırılır. Hepsinde $\hat y = f_\theta(\cdot)$ ve $y$ aynı HR yamadır.

**L1 kaybı.** Piksel düzeyinde ortalama mutlak hata:

$$
\mathcal{L}_{1}(\hat y, y) = \frac{1}{3\, rH\, rW} \sum_{c, i, j} \big|\hat y_{c i j} - y_{c i j}\big| \tag{7}
$$

**Algısal (VGG) kayıp.** ImageNet ile eğitilmiş, dondurulmuş VGG19 ağının $l = $ `conv5_4`
katmanındaki (ReLU'dan önce, ESRGAN'daki gibi [Wang 2018]) öznitelik haritası $\phi_l$ ile:

$$
\mathcal{L}_{\mathrm{VGG}}(\hat y, y) = \frac{1}{C_l H_l W_l} \big\| \phi_l(N(\hat y)) - \phi_l(N(y)) \big\|_1 \tag{8}
$$

Burada $C_l H_l W_l$ öznitelik haritasının boyutu, $N(\cdot)$ ise ImageNet normalizasyonudur
($(u - \mu)/\sigma$, kanal başına). Toplam kayıp

$$
\mathcal{L}_{\mathrm{perc}} = \mathcal{L}_1 + \lambda\, \mathcal{L}_{\mathrm{VGG}}, \qquad \lambda = 0{,}1 \tag{9}
$$

olarak alınır. `conv5_4` en derin evrişim katmanıdır; pikselleri değil doku ve yapıyı karşılaştırır.

**Çekişmeli (adversarial) ince ayar.** L1 ile eğitilmiş model, bir PatchGAN ayırt edicisine
(diskriminatör) $D$ karşı ince ayarlanır [Goodfellow 2014; Isola 2017]. $D(\cdot)$ her biri
38×38 HR'lik bir yamayı değerlendiren lojit haritası, $\sigma$ sigmoid fonksiyonudur; beklenen
değerler lojit haritasının bütün konumları ve yığın üzerinden ortalamadır. Doymayan (non-saturating)
GAN kayıpları:

$$
\mathcal{L}_D = -\,\mathbb{E}\big[\log \sigma(D(y))\big] - \mathbb{E}\big[\log\big(1 - \sigma(D(\hat y))\big)\big] \tag{10}
$$

$$
\mathcal{L}_{\mathrm{adv}} = -\,\mathbb{E}\big[\log \sigma(D(\hat y))\big] \tag{11}
$$

$$
\mathcal{L}_G = \mathcal{L}_1(\hat y, y) + \lambda_{\mathrm{adv}}\, \mathcal{L}_{\mathrm{adv}}, \qquad \lambda_{\mathrm{adv}} = 0{,}1 \tag{12}
$$

Ayırt edici üç adet 4×4, adım 2 evrişim (64, 128, 256 kanal, LeakyReLU 0,2) ve bir 3×3 evrişimden
oluşur; spektral normalizasyon kullanır [Miyato 2018] ve 661.185 parametrelidir. Yalnızca HR RGB
görüntüyü görür, derinliği görmez; bu yüzden RGB ve RGB-D üreteçleri aynı ayırt ediciyi kullanır.
Her iterasyonda önce üreteç, ardından aynı yığın üzerinde ayırt edici bir adım güncellenir.

İlk denemede iki ağ için de Adam ($\beta_1 = 0{,}9$) ve aynı öğrenme oranı (10⁻⁴) kullanıldığında
ayırt edici şans düzeyinde kaldı ve yaklaşık 2.500. iterasyonda çöktü; sabit bir ayırt edici
çekişmeli gradyan vermediği için üreteç L1 modeline geri döndü. Bu nedenle iki zaman ölçekli
güncelleme (TTUR; ayırt edici 4×10⁻⁴, üreteç 10⁻⁴) [Heusel 2017] ve iki ağ için de
$\beta_1 = 0{,}5$ [Radford 2016] kullanıldı. Bu ayarlarla yapılan hiçbir koşuda çöküş olmadı;
iki değişiklikten hangisinin çöküşü önlediği ayrıca denenmedi.

## 2.5 λ ve kontrol noktası seçimi

**λ seçimi.** $\lambda$ ve $\lambda_{\mathrm{adv}}$, taramalar çalıştırılmadan önce sabitlenen tek
bir kurala göre doğrulama kümesinde (Town07; RGB, tohum 0) seçildi: $\lambda \in \{0{,}01;\, 0{,}1;\, 1\}$
ve $\lambda_{\mathrm{adv}} \in \{0{,}001;\, 0{,}01;\, 0{,}1\}$ arasından, PSNR-Y değeri L1 modelinden
en fazla 1 dB düşük olanlar içinde en düşük LPIPS'i veren değer; hiçbiri koşulu sağlamazsa en küçük
değer. Yalnızca "en düşük LPIPS" kuralı yapısı gereği en büyük λ'yı seçerdi; 1 dB sınırı seçilen
modeli algı–bozulma eğrisinde kullanılabilir bir noktada tutar. Her iki tarama da 0,1'i seçti.

**Kontrol noktası seçimi.** Her koşuda doğrulama sırasında en iyi kontrol noktası saklanır.
Seçim ölçütü kayba göre değişir ve bu fark raporlanan sonuçları etkiler:

- **L1:** en yüksek Town07 PSNR-Y (L1'in hedefi bozulmayı azaltmaktır),
- **L1 + λ·VGG ve L1 → GAN:** en düşük Town07 LPIPS (algısal kayıpların hedefi algısal kaliteyi
  artırmaktır). GAN ince ayarında başlangıç noktası (iterasyon 0, yani L1 modeli) seçilemez.

Algısal koşularda LPIPS minimumu sığdır ve eğitim ortasındaki bir kontrol noktasına düşer; seçilen
nokta komşularından genellikle yalnızca 0,001–0,003 LPIPS daha iyidir. Test kümesi (Town05) hiçbir
seçimde kullanılmadı.

## 2.6 Değerlendirme metrikleri

<!-- #14'teki metrik metniyle birleştirilecek; tanımlar gamesr.metrics ile aynıdır. -->

Bütün metrikler HR çözünürlükte, tek kare üzerinde hesaplanır; tahmin, PNG olarak kaydedilecekmiş
gibi 8 bite nicemlenir. Standart süper çözünürlük protokolüne uygun olarak her kenardan $r = 2$
piksel atılır. Sobel ve yüksek geçiren filtre önce bütün kareye uygulanır, kırpma sonra yapılır;
SSIM ise kırpılmış kare üzerinde hesaplanır (aşağıda). $M$, kırpmadan sonra kalan piksel kümesidir (hata analizinde bir bölge maskesi).
PSNR ve SSIM, protokolün BT.601 parlaklık kanalı

$$
Y = \big(16 + 65{,}481\,R + 128{,}553\,G + 24{,}966\,B\big) / 255 \tag{13}
$$

üzerinde; Sobel hatası ve ρ ise tam aralıklı parlaklık $L = 0{,}299\,R + 0{,}587\,G + 0{,}114\,B$
üzerinde hesaplanır.

$$
\mathrm{PSNR}(\hat y, y) = 10 \log_{10} \frac{1}{\mathrm{MSE}}, \qquad
\mathrm{MSE} = \frac{1}{|M|} \sum_{p \in M} \big(Y_{\hat y}(p) - Y_y(p)\big)^2 \tag{14}
$$

$$
\mathrm{SSIM}(\hat y, y) = \frac{1}{|M|} \sum_{p \in M}
\frac{(2\mu_{\hat y}\mu_y + C_1)(2\sigma_{\hat y y} + C_2)}{(\mu_{\hat y}^2 + \mu_y^2 + C_1)(\sigma_{\hat y}^2 + \sigma_y^2 + C_2)} \tag{15}
$$

Burada $\mu$, $\sigma^2$ ve $\sigma_{\hat y y}$, $p$ çevresindeki 11×11 Gauss penceresi
($\sigma = 1{,}5$) üzerindeki yerel ortalama, varyans ve kovaryans; $C_1 = (0{,}01)^2$,
$C_2 = (0{,}03)^2$'dir [Wang 2004]. SSIM kırpılmış kare üzerinde hesaplanır ve yalnızca tamamen
karenin içine sığan pencereler kullanılır; bu nedenle (15)'teki toplam, her kenardan 5 piksel daha
içeride kalan pencere merkezleri üzerindendir [Wang 2004].

$$
\mathrm{LPIPS}(\hat y, y) = \sum_{l} \frac{1}{H_l W_l} \sum_{h,w}
\big\| w_l \odot \big(\hat\phi_l(\hat y)_{hw} - \hat\phi_l(y)_{hw}\big) \big\|_2^2 \tag{16}
$$

Burada $\hat\phi_l$, AlexNet'in $l$. katmanının kanal boyunca birim normlu öznitelikleri, $w_l$
öğrenilmiş kanal ağırlıklarıdır [Zhang 2018].

$$
E_{\mathrm{Sobel}}(\hat y, y) = \frac{1}{|M|} \sum_{p \in M} \big| G(\hat y)(p) - G(y)(p) \big|,
\qquad G = \sqrt{(S_x * L)^2 + (S_y * L)^2} \tag{17}
$$

Burada $S_x, S_y$ 3×3 Sobel çekirdekleridir. Kenar keskinliğindeki farkı ölçer.

**Yüksek frekans enerji oranı ρ.** $r$ katlı bir ölçekleyicide LR ızgaranın Nyquist frekansı HR
piksel başına $f_N = 1/(2r) = 0{,}25$ çevrimdir. $\mathcal{H}$, $|f_x| \le f_N$ ve $|f_y| \le f_N$
karesini (LR geçiş bandını) silen, geri kalan frekansları koruyan ideal yüksek geçiren filtredir;
yani ölçekleyicinin üretmesi gereken bandı ayırır. Filtre, simetrik olarak genişletilmiş görüntüye
Fourier uzayında uygulanır.

$$
\rho(\hat y, y) = \frac{E_{\mathrm{HF}}(\hat y)}{E_{\mathrm{HF}}(y)}, \qquad
E_{\mathrm{HF}}(u) = \sum_{p \in M} \big| (\mathcal{H} * L_u)(p) \big|^2 \tag{18}
$$

$\rho < 1$ eksik ayrıntıyı (bulanıklığı), $\rho > 1$ referanstan fazla yüksek frekans enerjisini
(uydurulmuş doku ya da gürültüyü) gösterir; $\rho = 1$ hedeftir. PSNR ve SSIM bozulmayı, LPIPS
algısal benzerliği ölçer; ρ ise ikisinin arasındaki farkın kaynağını, yani ağın ayrıntı ekleyip
eklemediğini gösterir.

**Raporlama.** Her metrik önce bir (yöntem, tohum) çifti için kareler üzerinden ortalanır;
öğrenilen yöntemler için 0, 1, 2 tohumları üzerinden ortalama ± standart sapma verilir. Klasik
yöntemler deterministik olduğundan, onlar için ± değeri kareler arasındaki standart sapmadır.

## 2.7 Eğitim algoritması ve sistem akışı

**Algoritma 1.** Bir yapılandırma ve bir tohum için eğitim (`gamesr.train`).

```text
Girdi: yapılandırma (girdi: RGB / RGB-D, kayıp ağırlıkları), tohum s,
       eğitim kümesi (Town01–04, 06, 08), doğrulama kümesi (Town07)
Çıktı: seçilen kontrol noktası θ*

 1  Bütün rastgelelikleri s ile başlat (deterministik çekirdekler)
 2  if GAN ince ayarı: θ ← aynı girdi ve aynı tohumlu L1 modeli; D'yi rastgele başlat
    else:             θ'yi rastgele başlat
 3  for t = 1 … T:                                   # T = 30.000 (L1, VGG), 5.000 (GAN)
 4      Her eğitim karesinden 16 kez rastgele, hizalı LR 96×96 / HR 192×192 yama kes;
        0,5 olasılıkla yatay çevir (RGB ve derinlik birlikte); 16 yamalık yığın oluştur
        (sıra yalnızca (s, epok)'a bağlıdır)
 5      ŷ ← f_θ(z)                                    # Denk. (3)–(5)
 6      θ ← Adam adımı, ∇_θ L  (L: Denk. (7), (9) ya da (12))
 7      if GAN: D ← Adam adımı, ∇_D L_D(D(y), D(ŷ))    # Denk. (10), aynı yığın
 8      Öğrenme oranını kosinüs çizelgesiyle azalt
 9      if t mod v = 0:                               # v = 1.000 (L1, VGG), 500 (GAN)
10          240 Town07 karesinin tamamında PSNR-Y (ve gerekiyorsa LPIPS, ρ) hesapla
11          ölçüt iyileştiyse θ* ← θ                   # Bölüm 2.5
12  return θ*
```

![Şekil 2.1](figures/akis.png)

**Şekil 2.1. Sistem akışı.**
Oyun motoru (CARLA/UE4) → LR RGB 960×720 + derinlik (metre) → derinlik normalizasyonu (Denk. 5) →
ESPCN (LR çözünürlükte üç evrişim) → PixelShuffle ×2 → [0, 1] kırpma → HR 1920×1440 kare. Eğitimde
kayıp (L1 / L1 + λ·VGG / L1 + λ_adv·L_adv) HR referansla hesaplanır; değerlendirmede aynı
çıktı 8 bite nicemlenip Bölüm 2.6'daki metriklerle Town05'te bir kez ölçülür.

## 2.8 Karmaşıklık

Bir evrişim katmanının maliyeti $O(H W k^2 C_{in} C_{out})$'tur. ESPCN'nin bütün evrişimleri LR
çözünürlükte çalıştığından toplam maliyet

$$
\mathrm{MAC} = H W \sum_{l=1}^{3} k_l^2\, C_{l-1}\, C_l = H W \cdot 26.688 \;\; (\text{RGB}) \tag{19}
$$

olur; RGB-D'de bu sabit 28.288'dir. Yani maliyet LR piksel sayısıyla doğrusaldır, $O(HW)$.
PixelShuffle ve aktivasyonlar MAC içermez. Klasik yöntemler de $O(HW)$'dir: bikübik her çıkış
değeri için 16 komşu, Lanczos-3 iki ayrılabilir 7 dokunuşlu geçiş, keskinleştirme maskesi (USM)
iki ayrılabilir Gauss geçişi kullanır. Süreler tek bir NVIDIA L4'te, yığın boyutu 1, girdi
GPU'da hazırken, 50 ısınma ve 500 ölçüm çalıştırmasıyla CUDA olaylarıyla (events) ölçülmüştür;
RGB-D süresine derinlik normalizasyonu da dahildir.

**Tablo 2.2. Karmaşıklık ve çıkarım süresi (960×720 → 1920×1440, NVIDIA L4).**

| Yöntem | Parametre | GMAC / kare | FP32 medyan (ms) | FP32 FPS | FP16 medyan (ms) | FP16 FPS |
|---|---|---|---|---|---|---|
| Bikübik | 0 | 0,13 | 0,98 | 1.017 | 0,78 | 1.277 |
| Lanczos-3 + USM | 0 | 0,18 | 3,69 | 271 | 2,18 | 459 |
| ESPCN-RGB | 26.796 | 18,45 | 8,54 | 117 | 5,61 | 178 |
| ESPCN-RGB-D | 28.396 | 19,55 | 9,01 | 111 | 6,11 | 164 |

Üç kayıp aynı mimariyi kullandığından çıkarım süresi kayıptan bağımsızdır. ESPCN, 1440p çıktıda
FP32'de 117 FPS'e ulaşır; 60 FPS'lik bir kare bütçesinin (16,7 ms) yaklaşık yarısını (FP16'da üçte birini) kullanır.

# 3. Uygulama

## 3.1 Veri kümesi

GameIR veri kümesinin [Zhou 2024] süper çözünürlük alt kümesinin "mini" sürümü (GameIR-SR mini)
kullanıldı. Kareler CARLA [Dosovitskiy 2017] / Unreal Engine 4 ile üretilmiştir.

**Tablo 3.1. Veri kümesi.**

| Özellik | Değer |
|---|---|
| Kaynak | Hugging Face `LLLebin/GameIR`, `mini_dataset/{train,test}/GameIR-SR` |
| Lisans | MIT |
| Motor | CARLA / Unreal Engine 4 |
| Çözünürlük | LR 960×720 (720p), HR 1920×1440 (1440p), ×2 |
| Kare başına veri | RGB, derinlik ve anlamsal bölütleme, her iki çözünürlükte ayrı üretilmiş; kamera matrisleri |
| Yapı | 8 şehir × 2 tür (dinamik trafik / statik) × 20 dizi × 6 kare (her 10. kare) = 1.920 kare |
| Eğitim | Town01–04, 06, 08: 240 dizi, 1.440 kare |
| Doğrulama | Town07: 40 dizi, 240 kare |
| Test | Town05: 40 dizi, 240 kare |
| Eksik dosya | yok |

**Tablo 3.2. Sınıf dağılımı (HR piksel payı, %; küme başına rastgele 40 kare).**

| Sınıf | Eğitim | Doğrulama (Town07) | Test (Town05) |
|---|---|---|---|
| Yol | 32,41 | 23,46 | 33,38 |
| Gökyüzü | 32,29 | 32,23 | 28,36 |
| Bitki örtüsü | 9,43 | 22,50 | 7,03 |
| Bina | 8,02 | 5,58 | 13,21 |
| Kaldırım | 5,06 | 3,87 | 6,61 |
| Arazi | 1,50 | 6,05 | 0,98 |
| İnce yapılar (direk + trafik ışığı + trafik levhası) | 1,45 | 0,96 | 0,96 |
| Diğer sınıflar | 9,84 | 5,35 | 9,47 |

Town07 daha kırsal ve yeşildir; Town05'te bina ve köprü payı daha yüksektir. Gökyüzü dışındaki
ortanca derinlik eğitimde 10,7 m, Town07'de 10,8 m, Town05'te 12,2 m'dir.

## 3.2 Bölme ve sızıntının önlenmesi

Bölme şehir düzeyindedir: bir şehrin bütün dizileri tek bir kümededir. Aynı dizideki kareler
neredeyse aynı kamera konumundan ve sahneden geldiği için kare ya da dizi düzeyinde rastgele bir
bölme, eğitim ve test arasında sahne sızıntısına yol açardı. Bölme dosyaları (`splits/*.csv`)
depoya işlenmiştir ve her oturumda önbellekteki karelerin bu listelerle birebir aynı olduğu
denetlenir.

- Bütün ayarlamalar (iterasyon bütçesi, λ ve $\lambda_{\mathrm{adv}}$ taramaları, kontrol noktası
  seçimi, USM parametreleri) yalnızca Town07'de yapıldı.
- Town05 (test) deney dondurulduktan sonra bir kez değerlendirildi (11 Aralık 2026, commit
  `91ea0f1`); değerlendirme betiği `--freeze` olmadan test kümesini çalıştırmayı reddeder ve
  dondurma kaydını (`results/test/FREEZE.md`) otomatik yazar.

## 3.3 Ön işleme ve veri artırma

**Kod çözme ve önbellek.** PNG'lerin her eğitim örneğinde yeniden çözülmesi (bir örnek için
yaklaşık 174 ms) eğitimde darboğaz olacağından bütün kareler bir kez çözülüp NumPy dizileri
olarak önbelleğe alındı (Google Drive'da saklanıp her oturumda yerel diske kopyalanır).
Derinlik, CARLA'nın 24 bitlik kodlamasından metreye çevrilir:

$$
d = 1000 \cdot \frac{R + 256\, G + 256^2\, B}{256^3 - 1} \;\; \text{m} \tag{20}
$$

Anlamsal bölütlemede sınıf kimliği kırmızı kanaldadır (CARLA 0.9.14+).

**LR ayrı bir render'dır.** HR karenin hiçbir küçültmesi LR kareyi üretmez (alan ortalamasıyla
küçültülmüş HR ile LR arasında PSNR yalnızca 29,41 dB; türetilmiş bir LR'de bu değer 40 dB'nin
üzerinde olurdu). Bu nedenle LR yeniden üretilmedi; motorun ürettiği LR kare doğrudan kullanıldı.
En iyi eşleşme alan küçültmesiyle olduğundan LR pikseli $i$, HR piksellerini $2i$ ve $2i+1$'i
kapsar; alt-piksel kaydırma düzeltmesi gerekmez.

**Girdi.** RGB değerleri $[0, 1]$'e ölçeklenir; RGB-D modellerde Denklem (5) ile normalize edilen
LR derinlik dördüncü kanal olur. Derinlik LR çözünürlükte ayrıca üretildiği için küçültme gerekmez.

**Veri artırma.** Her epokta her eğitim karesinden 16 kez rastgele, hizalı yama kesilir (LR 96×96,
HR 192×192) ve 0,5 olasılıkla yatay çevrilir; derinlik aynı kesim ve çevirmeyi alır. Dikey çevirme
ve döndürme kullanılmadı (sürüş sahnelerinde gökyüzü hep yukarıda, yol aşağıdadır). Kesim
konumları ve çevirmeler yalnızca (tohum, epok, örnek) üçlüsüne bağlıdır; böylece yarıda kesilip
devam ettirilen bir koşu, kesintisiz bir koşuyla aynı yığınları görür.

## 3.4 Hiperparametreler

**Tablo 3.3. Hiperparametreler.**

| | L1 | L1 + λ·VGG | L1 → GAN |
|---|---|---|---|
| Başlangıç | rastgele | rastgele | aynı tohumlu L1 modeli |
| Kayıp | Denk. (7) | Denk. (9), λ = 0,1, VGG19 `conv5_4` | Denk. (12), λ_adv = 0,1 |
| Yama (LR / HR) | 96×96 / 192×192 | aynı | aynı |
| Yığın boyutu | 16 | 16 | 16 |
| İterasyon | 30.000 | 30.000 | 5.000 |
| Optimizasyon (üreteç) | Adam (0,9; 0,999), 10⁻³ → 10⁻⁵ kosinüs | aynı | Adam (0,5; 0,999), 10⁻⁴ → 10⁻⁶ kosinüs |
| Optimizasyon (ayırt edici) | – | – | Adam (0,5; 0,999), 4×10⁻⁴ sabit |
| Ağırlık azaltma | 0 | 0 | 0 |
| Aktivasyon | tanh | tanh | tanh |
| Doğrulama | 1.000 iterasyonda bir, 240 Town07 karesi | aynı | 500 iterasyonda bir ve iterasyon 0 |
| Kontrol noktası seçimi | en yüksek PSNR-Y | en düşük LPIPS | en düşük LPIPS (iterasyon 0 hariç) |
| Tohumlar | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 |
| Koşu süresi (L4, 3 koşu paralel) | ~15 dk | ~1 sa 50 dk | ~13 dk |

İterasyon bütçesi L1 koşuları bitmeden önce belirlenen bir kurala bağlandı: son 5.000 iterasyonda
Town07 PSNR-Y yükselmeye devam ederse 100.000 iterasyonla yeniden eğitilecekti. PSNR-Y 25.000–30.000
arasında 0,026 dB'den az değiştiği için 30.000 iterasyon korundu.

## 3.5 Donanım, yazılım ve tekrarlanabilirlik

| | |
|---|---|
| Eğitim ve süre ölçümü | Google Colab, NVIDIA L4 (24 GB), sürücü 580.82.07 |
| Değerlendirme (Town07, Town05) | Google Colab, NVIDIA T4; metrikler donanımdan bağımsızdır, süreler yalnızca L4'te ölçüldü |
| Yazılım | Python 3.13, PyTorch 2.14.1, CUDA 13.0, cuDNN 9.29, torchvision (VGG19 ImageNet ağırlıkları), `lpips` 0.1 (AlexNet) |
| Kod | `github.com/ishakturk/game-sr-perception-distortion`, `gamesr` paketi, pytest birim testleri |
| Tekrarlanabilirlik | 3 tohum (0, 1, 2); deterministik çekirdekler; veri sırası yalnızca (tohum, epok)'a bağlı; yapılandırması değişmiş bir koşunun devam ettirilmesi reddedilir |

Tekrarlanabilirliğin bir sınaması olarak, λ taramalarındaki 0,1'lik koşu ile ana deneydeki
tohum 0 koşusu (aynı yapılandırma, aynı tohum) aynı kontrol noktasını ve aynı doğrulama
değerlerini verdi. Eğitilen bütün modeller (kontrol noktası başına ~115 KB) ve eğitim geçmişleri
depoya işlenmiştir.

**Denklemler ve kod.** Her denklemin karşılığı `gamesr` paketindedir ve teslim not defterinde (#16)
bir kod hücresiyle gösterilir:

| Denklem | Kod |
|---|---|
| (3), (4) | `gamesr.models.ESPCN` (`nn.PixelShuffle`) |
| (5), (6) | `gamesr.data.normalize_depth` |
| (7)–(9) | `gamesr.losses.L1Loss`, `VGGLoss`, `CompositeLoss` |
| (10)–(12) | `gamesr.losses.discriminator_loss`, `generator_adv_loss`; `gamesr.models.PatchDiscriminator` |
| (13)–(18) | `gamesr.metrics.rgb_to_y`, `psnr`, `ssim`, `lpips`, `sobel_edge_error`, `highpass`, `hf_energy_ratio` |
| (19) | `gamesr.timing.espcn_macs` |
| (20) | `gamesr.data.decode_depth` |
