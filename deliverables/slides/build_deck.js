// Builds the Turkish presentation (issue #17): deliverables/slides/sunum.pptx
// Usage (from the repository root, with pptxgenjs installed: npm install pptxgenjs; set
// PPTX_APPLY_THEME to the pptx skill's scripts/apply_theme.js to write the theme colours):
//   node deliverables/slides/build_deck.js
// Numbers come from results/test/main.md, results/ablation/depth_test.md,
// results/failure/test/regions.md, results/test/per_image.csv and results/timing.csv (Town05,
// after the freeze). Slide 8 uses the strips of examples.py (img/iyi_ornek.png, img/kotu_ornek.png).

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const OUT = path.join(__dirname, "sunum.pptx");
const img = (p) => path.join(ROOT, p);

// Loss colours match the figures (gamesr.figures.COLORS): L1 blue, VGG orange, GAN green.
const THEME = {
  name: "GameSR",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2430", lt1: "FFFFFF", dk2: "4A5568", lt2: "EEF2F6",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "6B6B6B",
    accent5: "F2B705", accent6: "7C5CC4", hlink: "257DE0", folHlink: "7C5CC4",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Oyun karelerinde gerçek zamanlı süper çözünürlük";
pres.subject = "BİL458 dönem projesi";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const FOOTER = "BİL458 Bilgisayarla Görme · Algı–bozulma dengesi, oyun karelerinde ×2 süper çözünürlük";

pres.defineSlideMaster({
  title: "BASLIK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9,
      fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 1.6,
      fontSize: 18, color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "ICERIK",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85,
      fontSize: 32, bold: true, color: C.text1, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
    { text: { text: FOOTER, options: { x: 0.6, y: 7.0, w: 10.5, h: 0.3, fontSize: 10, color: C.text2 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});
pres.defineSlideMaster({
  title: "KAPANIS",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85,
      fontSize: 32, bold: true, color: C.background1, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.background2, align: "right" },
});

// --- helpers --------------------------------------------------------------------------------
function card(slide, name, x, y, w, h, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: 0.12,
    fill: { color: fill || C.background2 }, line: { type: "none" } });
}
function dot(slide, name, x, y, color, d = 0.22) {
  slide.addShape(pres.shapes.OVAL, { objectName: name, x, y, w: d, h: d, fill: { color }, line: { type: "none" } });
}
function text(slide, name, t, opts) {
  slide.addText(t, { objectName: name, isTextBox: true, margin: 0, color: C.text1, fontSize: 16, valign: "top", ...opts });
}
function stat(slide, name, x, y, w, big, label, color) {
  text(slide, `${name}-num`, big, { x, y, w, h: 0.85, fontSize: 40, bold: true, color: color || C.text1,
    fontFace: THEME.headFontFace, valign: "bottom" });
  text(slide, `${name}-label`, label, { x, y: y + 0.9, w, h: 0.7, fontSize: 13, color: C.text2 });
}

// --- 1. Title ---------------------------------------------------------------------------------
pres.addSection({ title: "Giriş" });
let s = pres.addSlide({ masterName: "BASLIK", sectionTitle: "Giriş" });
s.addText("Oyun karelerinde gerçek zamanlı süper çözünürlükte algı–bozulma dengesi", { placeholder: "title" });
s.addText([
  { text: "Kayıp fonksiyonu ve G-buffer derinliği bulanıklığı mı, uydurulmuş dokuyu mu artırıyor?", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 10 } },
  { text: "İshak Türk · Burak Can Öztolan", options: { bold: true, breakLine: true } },
  { text: "BİL458 Bilgisayarla Görme · Güz 2026", options: { fontSize: 14 } },
], { placeholder: "body" });
s.addNotes("Konuşmacı: İshak (yaklaşık 0,5 dk). Kendimizi ve konuyu tanıtıyoruz: oyun motorunun düşük çözünürlükte ürettiği kareyi tek kare üzerinden 2 kat büyütüyoruz ve farklı kayıp fonksiyonlarının bulanıklık ile uydurulmuş doku arasındaki dengeyi nasıl değiştirdiğini ölçüyoruz.");

// --- 2. Problem and research question -------------------------------------------------------
s = pres.addSlide({ masterName: "ICERIK", sectionTitle: "Giriş" });
s.addText("Problem: hız için düşük çözünürlük, kalite için ölçekleme", { placeholder: "title" });
// pipeline: 720p render -> network -> 1440p
const px = [0.6, 4.75, 8.9];
const pipe = [["960×720 render", "motor düşük çözünürlükte üretir"], ["Ölçekleyici ağ", "tek kare, ×2, kare başına birkaç ms"], ["1920×1440 çıktı", "ekrana giden kare"]];
pipe.forEach(([a, b], i) => {
  card(s, `pipe-${i}`, px[i], 1.45, 3.75, 1.25, i === 1 ? C.accent1 : C.background2);
  text(s, `pipe-${i}-t`, a, { x: px[i] + 0.25, y: 1.6, w: 3.3, h: 0.45, fontSize: 18, bold: true, color: i === 1 ? C.background1 : C.text1 });
  text(s, `pipe-${i}-s`, b, { x: px[i] + 0.25, y: 2.05, w: 3.3, h: 0.5, fontSize: 13, color: i === 1 ? C.background1 : C.text2 });
});
[4.35, 8.5].forEach((x, i) => text(s, `pipe-arrow-${i}`, "→", { x, y: 1.75, w: 0.4, h: 0.6, fontSize: 28, color: C.text2, align: "center" }));
// rho scale
text(s, "rho-title", "Algı–bozulma dengesi: eksik ayrıntı mı, uydurulmuş doku mu?", { x: 0.6, y: 3.05, w: 12, h: 0.4, fontSize: 18, bold: true });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: "rho-blur", x: 0.6, y: 3.6, w: 5.6, h: 0.55, rectRadius: 0.1, fill: { color: C.accent1, transparency: 70 }, line: { type: "none" } });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: "rho-halluc", x: 7.1, y: 3.6, w: 5.6, h: 0.55, rectRadius: 0.1, fill: { color: C.accent2, transparency: 70 }, line: { type: "none" } });
text(s, "rho-blur-t", "ρ < 1  bulanıklık: ince yapı ve doku kaybolur", { x: 0.8, y: 3.68, w: 5.3, h: 0.4, fontSize: 14 });
text(s, "rho-one", "ρ = 1", { x: 6.2, y: 3.62, w: 0.9, h: 0.5, fontSize: 16, bold: true, align: "center", valign: "middle" });
text(s, "rho-halluc-t", "ρ > 1  halüsinasyon: gerçekte olmayan doku", { x: 7.3, y: 3.68, w: 5.3, h: 0.4, fontSize: 14 });
text(s, "rho-def", "ρ = yüksek frekans enerjisi (çıktı) / yüksek frekans enerjisi (gerçek), LR Nyquist frekansının üstünde", { x: 0.6, y: 4.25, w: 12, h: 0.35, fontSize: 12, color: C.text2 });
// research question
card(s, "rq", 0.6, 4.85, 12.1, 1.55);
text(s, "rq-label", "Araştırma sorusu", { x: 0.9, y: 5.0, w: 4, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
text(s, "rq-text", "Hafif bir ESPCN ağında L1, L1 + λ·VGG ve L1 → çekişmeli ince ayar, klasik ölçeklemeye (bikübik, Lanczos + USM) göre bulanıklık ve halüsinasyon eğilimini nasıl değiştirir? G-buffer'dan gelen derinlik kanalı bu hataları azaltır mı ve süre maliyeti nedir?",
  { x: 0.9, y: 5.45, w: 11.5, h: 1.1, fontSize: 16 });
s.addNotes("Konuşmacı: İshak (yaklaşık 1 dk). DLSS, FSR, XeSS gibi ölçekleyiciler oyunu düşük çözünürlükte çizip ağla büyütür. Algı–bozulma dengesi (Blau ve Michaeli 2018) nedeniyle bir yöntem ya ince yapıları bulanıklaştırır ya da gerçekte olmayan doku uydurur. Bunu ölçmek için yüksek frekans enerji oranı ρ'yu kullanıyoruz: 1'in altı bulanıklık, üstü halüsinasyon. Araştırma sorusunu okuyalım.");

// --- 3. Method -----------------------------------------------------------------------------
pres.addSection({ title: "Yöntem" });
s = pres.addSlide({ masterName: "ICERIK", sectionTitle: "Yöntem" });
s.addText("Yöntem: ESPCN, üç kayıp, iki girdi", { placeholder: "title" });
s.addImage({ objectName: "flow", path: img("deliverables/report/figures/akis.png"), x: 0.6, y: 1.4, w: 7.6, h: 2.99,
  altText: "Sistem akışı: LR RGB ve derinlik, ESPCN, PixelShuffle, HR çıktı; eğitim ve değerlendirme" });
const losses = [
  [C.accent1, "L1", "ℒ = ‖ŷ − y‖₁ · 30 bin iterasyon, en iyi PSNR-Y"],
  [C.accent2, "L1 + λ·VGG", "ℒ = ℒ₁ + 0,1·ℒ_VGG (VGG19 conv5_4) · en iyi LPIPS"],
  [C.accent3, "L1 → GAN", "L1 modelinden: ℒ₁ + 0,1·ℒ_adv, PatchGAN · TTUR, β₁ = 0,5"],
];
losses.forEach(([col, name, eq], i) => {
  const y = 1.4 + i * 1.02;
  card(s, `loss-${i}`, 8.55, y, 4.15, 0.88);
  dot(s, `loss-${i}-dot`, 8.75, y + 0.14, col);
  text(s, `loss-${i}-name`, name, { x: 9.1, y: y + 0.08, w: 3.5, h: 0.35, fontSize: 16, bold: true });
  text(s, `loss-${i}-eq`, eq, { x: 9.1, y: y + 0.43, w: 3.5, h: 0.4, fontSize: 12, color: C.text2 });
});
const facts = [
  ["26,8 bin", "parametre (RGB-D: 28,4 bin)"],
  ["18,4 GMAC", "kare başına; bütün evrişimler LR'de"],
  ["d̃ = log(1+d) / log(1001)", "derinlik, 4. kanal (RGB-D)"],
];
facts.forEach(([a, b], i) => {
  const x = 0.6 + i * 4.1;
  text(s, `fact-${i}-a`, a, { x, y: 4.75, w: 3.9, h: 0.6, fontSize: i === 2 ? 20 : 28, bold: true, fontFace: THEME.headFontFace, valign: "bottom" });
  text(s, `fact-${i}-b`, b, { x, y: 5.4, w: 3.9, h: 0.4, fontSize: 13, color: C.text2 });
});
text(s, "method-note", "Her model 3 tohumla (0, 1, 2) eğitildi; λ ve kontrol noktası yalnızca Town07'de seçildi. İlk GAN denemesinde ayırt edici çöktü; TTUR (ayırt edici 4× öğrenme oranı) ve β₁ = 0,5 ile çözüldü.",
  { x: 0.6, y: 6.05, w: 12.1, h: 0.7, fontSize: 14 });
s.addNotes("Konuşmacı: İshak (yaklaşık 2 dk). ESPCN bütün evrişimleri düşük çözünürlükte yapar, en sonda PixelShuffle ile çözünürlüğü iki katına çıkarır; bu yüzden çok hafiftir. Aynı mimariyi üç kayıpla eğittik. L1 piksel hatasını, VGG kaybı doku ve yapıyı, GAN ise gerçekçiliği hedefler. GAN'ı sıfırdan değil, aynı tohumlu L1 modelinden ince ayarladık. RGB-D modellerinde derinlik logaritmik normalize edilip dördüncü kanal olur. λ değerleri taramadan önce sabitlenen bir kuralla seçildi: L1'den en fazla 1 dB düşük PSNR veren ve en düşük LPIPS'i veren değer.");

// --- 4. Data and split -------------------------------------------------------------------------
s = pres.addSlide({ masterName: "ICERIK", sectionTitle: "Yöntem" });
s.addText("Veri: GameIR-SR mini, şehir bazlı bölme", { placeholder: "title" });
const towns = [["Town01", "e"], ["Town02", "e"], ["Town03", "e"], ["Town04", "e"], ["Town05", "t"], ["Town06", "e"], ["Town07", "d"], ["Town08", "e"]];
const splitCol = { e: C.text2, d: C.accent5, t: C.accent6 };
towns.forEach(([n, k], i) => {
  const x = 0.6 + (i % 4) * 1.75, y = 1.5 + Math.floor(i / 4) * 1.15;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `town-${i}`, x, y, w: 1.55, h: 0.95, rectRadius: 0.12,
    fill: { color: splitCol[k] }, line: { type: "none" } });
  text(s, `town-${i}-t`, n, { x, y, w: 1.55, h: 0.95, fontSize: 16, bold: true, color: k === "d" ? C.text1 : C.background1, align: "center", valign: "middle" });
});
const legend = [["e", "Eğitim · 6 şehir · 1.440 kare"], ["d", "Doğrulama · Town07 · 240 kare"], ["t", "Test · Town05 · 240 kare"]];
legend.forEach(([k, l], i) => {
  dot(s, `legend-${i}`, 0.6, 4.0 + i * 0.5, splitCol[k], 0.25);
  text(s, `legend-${i}-t`, l, { x: 1.0, y: 3.97 + i * 0.5, w: 5.8, h: 0.35, fontSize: 15 });
});
const dataPts = [
  ["Kaynak", "CARLA / Unreal Engine 4, MIT lisansı; 960×720 → 1920×1440"],
  ["LR ayrı bir render", "HR'nin küçültülmüşü değil (alan küçültmesiyle yalnızca 29,4 dB): LR'deki bilginin bir kısmı hiç yok"],
  ["Sızıntı yok", "Aynı dizideki kareler aynı sahneden; bu yüzden bölme şehir düzeyinde"],
  ["Test bir kez", "Bütün ayarlar Town07'de; Town05, deney dondurulduktan sonra (11 Aralık) tek seferde"],
];
dataPts.forEach(([h, b], i) => {
  const y = 1.5 + i * 1.3;
  card(s, `data-${i}`, 7.75, y, 4.95, 1.15);
  text(s, `data-${i}-h`, h, { x: 7.95, y: y + 0.12, w: 4.6, h: 0.35, fontSize: 16, bold: true });
  text(s, `data-${i}-b`, b, { x: 7.95, y: y + 0.47, w: 4.6, h: 0.62, fontSize: 13, color: C.text2 });
});
text(s, "data-aug", "Eğitim: rastgele hizalı yamalar (LR 96×96 / HR 192×192), yatay çevirme, yığın 16.", { x: 0.6, y: 5.75, w: 6.8, h: 0.7, fontSize: 14, color: C.text2 });
s.addNotes("Konuşmacı: İshak (yaklaşık 1,5 dk). Veri GameIR'ın süper çözünürlük alt kümesi: 8 şehir, her şehirde 240 kare. Aynı dizideki kareler neredeyse aynı sahneden geldiği için rastgele bölme sızıntı yaratırdı; bu yüzden şehir bazında böldük. Önemli bir gözlem: LR kare HR'nin küçültülmüşü değil, motorun ayrıca ürettiği bir kare. Yani LR'de olmayan ayrıntılar var ve hiçbir yöntem onları geri getiremez. Test şehri Town05'e yalnızca bir kez, her şey dondurulduktan sonra baktık.");

// --- 5. Main results ---------------------------------------------------------------------------
pres.addSection({ title: "Sonuçlar" });
s = pres.addSlide({ masterName: "ICERIK", sectionTitle: "Sonuçlar" });
s.addText("Ana sonuçlar: Town05 (test), 240 kare", { placeholder: "title" });
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 }, align: "center" } });
const rows = [
  [["Klasik", "Bikübik"], "32,52", "0,9236", "0,1353", "0,078", "0,98"],
  [["Klasik", "Lanczos-3 + USM"], "32,29", "0,9213", "0,1300", "0,114", "3,69"],
  [["L1", "ESPCN L1 · RGB"], "32,582 ± 0,001", "0,9242", "0,1196", "0,140", "8,54"],
  [["L1", "ESPCN L1 · RGB-D"], "32,583 ± 0,005", "0,9242", "0,1199", "0,142", "9,01"],
  [["VGG", "ESPCN L1+VGG · RGB"], "31,99 ± 0,11", "0,9161", "0,0974", "0,546", "8,54"],
  [["VGG", "ESPCN L1+VGG · RGB-D"], "31,81 ± 0,23", "0,9148", "0,0981", "0,592", "9,01"],
  [["GAN", "ESPCN L1→GAN · RGB"], "32,11 ± 0,07", "0,9118", "0,1059", "0,319", "8,54"],
  [["GAN", "ESPCN L1→GAN · RGB-D"], "31,89 ± 0,04", "0,9103", "0,1096", "0,519", "9,01"],
];
const famCol = { Klasik: C.accent4, L1: C.accent1, VGG: C.accent2, GAN: C.accent3 };
const table = [[hdr(""), hdr("Yöntem"), hdr("PSNR-Y (dB) ↑"), hdr("SSIM ↑"), hdr("LPIPS ↓"), hdr("ρ (→ 1)"), hdr("ms (L4) ↓")]];
rows.forEach(([[fam, name], ...vals], r) => {
  const bestPsnr = r === 2 || r === 3, bestLp = r === 4;
  table.push([
    { text: "", options: { fill: { color: famCol[fam] } } },
    { text: name, options: { align: "left" } },
    ...vals.map((v, j) => ({ text: v, options: { align: "center", bold: (j <= 1 && bestPsnr) || (j === 2 && bestLp) } })),
  ]);
});
s.addTable(table, { objectName: "main-table", x: 0.6, y: 1.4, w: 12.1, colW: [0.2, 3.5, 1.9, 1.5, 1.6, 1.6, 1.8],
  rowH: 0.45, fontSize: 14, color: C.text1, border: { type: "solid", pt: 0.5, color: "D5DBE3" }, valign: "middle" });
text(s, "table-note", "Öğrenilen yöntemler: 0, 1, 2 tohumlarının ortalaması ± standart sapma. Süre: FP32 medyan, NVIDIA L4, yığın 1. Kalın: en iyi değer.",
  { x: 0.6, y: 5.6, w: 12.1, h: 0.35, fontSize: 12, color: C.text2 });
text(s, "table-take", "L1, PSNR'da bikübiği yalnızca 0,06 dB geçiyor ama LPIPS'te açık ara önde. En iyi algısal kalite L1 + VGG'de (−%19 LPIPS), bedeli 0,6 dB. Derinlik kanalı hiçbir kayıpta kazanç sağlamıyor.",
  { x: 0.6, y: 6.05, w: 12.1, h: 0.75, fontSize: 15 });
s.addNotes("Konuşmacı: Burak (yaklaşık 1,5 dk). Tablo test şehri Town05'te, 240 kare üzerinde. Sıralama doğrulama şehri Town07 ile aynı çıktı, yani sonuçlar genelleşiyor. L1 modeli PSNR'da bikübiği çok az geçiyor; asıl fark LPIPS'te. L1 + VGG en iyi LPIPS'i veriyor, GAN ikinci. ρ sütununa dikkat: bütün yöntemler 1'in altında, yani gerçek görüntüden daha az ayrıntı üretiyor; algısal kayıplar bu açığı kapatmaya çalışıyor. Derinlik kanalı hiçbir kayıpta iyileştirme getirmiyor ve yaklaşık 0,5 ms ekliyor.");

// --- 6. Perception-distortion plane ------------------------------------------------------------
s = pres.addSlide({ masterName: "ICERIK", sectionTitle: "Sonuçlar" });
s.addText("Algı–bozulma düzlemi ve hız", { placeholder: "title" });
s.addImage({ objectName: "pd-plane", path: img("results/test/figures/pd_plane_tr.png"), x: 0.6, y: 1.35, w: 7.8, h: 5.4,
  altText: "Algı-bozulma düzlemi, Town05: PSNR'a karşı LPIPS, yöntem başına bir nokta" });
stat(s, "pd-1", 8.9, 1.35, 3.8, "−%19", "LPIPS, L1 + VGG (RGB) ile L1'e göre", C.accent2);
stat(s, "pd-2", 8.9, 3.05, 3.8, "0,55", "ρ, L1 + VGG: ayrıntı enerjisi 4 kat (L1: 0,14), hâlâ 1'in altında", C.accent2);
stat(s, "pd-3", 8.9, 4.75, 3.8, "117 FPS", "ESPCN, 1440p çıktı, L4 FP32 (FP16: 178 FPS)", C.accent1);
s.addNotes("Konuşmacı: Burak (yaklaşık 1,5 dk). Sağ alt köşe daha iyi. Klasik yöntemler ve L1 bir uçta, yüksek PSNR ve kötü LPIPS. L1 + VGG diğer uçta: LPIPS'i yüzde 19 düşürüyor, PSNR'dan 0,6 dB veriyor. GAN ikisinin arasında ama tohumlar arası sapması büyük. Hız açısından üç kayıp aynı mimariyi kullandığı için aynı sürede çalışıyor: 1440p çıktıda kare başına 8,5 ms, yani 117 FPS; 60 FPS bütçesinin yaklaşık yarısı.");

// --- 7. Depth ablation -------------------------------------------------------------------------
s = pres.addSlide({ masterName: "ICERIK", sectionTitle: "Sonuçlar" });
s.addText("Ablasyon: ağ derinliği kullanıyor mu?", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Karıştırılmış derinlik", labels: ["L1", "L1 + VGG", "L1 → GAN"], values: [0.0031, 0.0064, 0.0314] },
  { name: "Sıfır derinlik", labels: ["L1", "L1 + VGG", "L1 → GAN"], values: [0.0018, -0.0004, -0.0052] },
], {
  objectName: "ablation-chart", x: 0.6, y: 1.35, w: 7.4, h: 5.35, barDir: "col", barGrouping: "clustered",
  chartColors: [HEX.accent6, HEX.accent4], showLegend: true, legendPos: "b", legendFontSize: 13, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
  showTitle: true, title: "RGB-D modellerde Δ LPIPS (test anında, gerçek derinliğe göre)", titleFontSize: 14, titleFontFace: "+mn-lt", titleColor: HEX.dk1,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.0000;-0.0000", dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1,
  catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelColor: HEX.dk2, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt", valAxisLabelFormatCode: "0.00",
  valGridLine: { color: "E2E6EC", size: 0.5 }, catGridLine: { style: "none" }, valAxisMinVal: -0.01, valAxisMaxVal: 0.04, valAxisMajorUnit: 0.01,
});
card(s, "abl-card", 8.4, 1.35, 4.3, 2.75);
text(s, "abl-h", "L1 → GAN · RGB-D, sıfır derinlikle", { x: 8.65, y: 1.5, w: 3.9, h: 0.4, fontSize: 16, bold: true });
text(s, "abl-num", "ρ 0,52 → 0,26", { x: 8.65, y: 1.95, w: 3.9, h: 0.7, fontSize: 32, bold: true, color: C.accent3, fontFace: THEME.headFontFace });
text(s, "abl-b", "+0,28 dB PSNR ve −0,005 LPIPS; üç tohumda da. Derinlik GAN'a fazladan doku ekletiyor (gökyüzünde ρ 2,83). Test anında bir müdahale olduğu için yöntem olarak seçilmedi.",
  { x: 8.65, y: 2.7, w: 3.9, h: 1.7, fontSize: 13, color: C.text2 });
text(s, "abl-pts", [
  { text: "Yanlış derinlik PSNR'ı neredeyse değiştirmiyor (en fazla 0,08 dB); LPIPS'i kayıp algısallaştıkça daha çok bozuyor.", options: { bullet: true, breakLine: true, paraSpaceAfter: 6 } },
  { text: "Logaritmik ve doğrusal normalizasyon aynı sonucu veriyor (−0,003 dB).", options: { bullet: true } },
], { x: 8.4, y: 4.4, w: 4.3, h: 2.2, fontSize: 14 });
s.addNotes("Konuşmacı: İshak (yaklaşık 1,5 dk). Derinlik kanalı fayda sağlamadığı için ağın onu gerçekten kullanıp kullanmadığını test ettik: test anında derinliği sıfırladık ya da başka bir diziden derinlik verdik. Yanlış derinlik PSNR'ı neredeyse hiç değiştirmiyor ama LPIPS'i bozuyor, ve bu etki L1'den VGG'ye, VGG'den GAN'a büyüyor: ağ derinliği dokuyu nereye koyacağına karar vermek için kullanıyor. En ilginç sonuç: GAN RGB-D modeli derinlik sıfırlanınca her iki metrikte de daha iyi oluyor, ρ yarıya iniyor. Hata analizi bunun gökyüzüne uydurulan dokudan geldiğini gösteriyor. Bunu bulgu olarak raporluyoruz, yöntem olarak seçmiyoruz.");

// --- 8. Good and bad example, failure analysis -------------------------------------------------
s = pres.addSlide({ masterName: "ICERIK", sectionTitle: "Sonuçlar" });
s.addText("Nerede işe yarıyor, nerede yaramıyor?", { placeholder: "title" });
// Slide 8's good example is chosen on Colab by examples.py, which writes img/iyi_ornek.json.
const GOOD_META = path.join(__dirname, "img", "iyi_ornek.json");
const good = fs.existsSync(GOOD_META) ? JSON.parse(fs.readFileSync(GOOD_META, "utf8")) : null;
const BAD_VGG = 0.2068; // frame LPIPS of L1 + VGG (seed 0) on the bad frame, results/test/per_image.csv
const dec = (v, n = 3) => v.toFixed(n).replace(".", ",");
let goodBody = "L1 + VGG ayrıntıyı keskinleştiriyor ve gerçek görüntüye yaklaşıyor.";
let badBody = "Beton ayak girdide hiç görünmüyor; hiçbir yöntem onu üretemiyor.";
if (good) {
  const b = good.frame_lpips.bicubic, v = good.frame_lpips.espcn_vgg_rgb;
  goodBody = `L1 + VGG gerçeğe en çok yaklaşıyor: bu karede LPIPS bikübiğe göre %${Math.round(100 * (b - v) / b)} düşük (${dec(b)} → ${dec(v)}).`;
  badBody += ` En iyi LPIPS bile ${dec(BAD_VGG)}, iyi örneğin ${dec(BAD_VGG / v, 1)} katı.`;
}
const goodHead = good && good.label ? `İyi örnek (${good.label}): ayrıntı LR girdide var` : "İyi örnek: ayrıntı LR girdide var";
const examples = [
  ["good", 1.3, C.accent3, goodHead, goodBody,
   "deliverables/slides/img/iyi_ornek.png",
   "Town05'te L1 + VGG'nin bikübiğe göre en çok iyileştiği karelerden bir nesne: kırpma, LR girdi, yöntemlerin çıktıları ve gerçek görüntü"],
  ["bad", 4.05, C.accent2, "Kötü örnek: ayrıntı LR girdide yok", badBody,
   "deliverables/slides/img/kotu_ornek.png",
   "Town05'te L1 → GAN için en yüksek LPIPS'li kare: kırpma, LR girdi, yöntemlerin çıktıları ve gerçek görüntü"],
];
examples.forEach(([key, y, col, head, body, file, alt]) => {
  dot(s, `${key}-dot`, 0.6, y + 0.07, col, 0.22);
  text(s, `${key}-label`, [
    { text: head + "  ", options: { bold: true, color: C.text1 } },
    { text: body, options: { color: C.text2 } },
  ], { x: 0.95, y, w: 11.75, h: 0.36, fontSize: 14, valign: "middle" });
  if (fs.existsSync(img(file))) {
    s.addImage({ objectName: `${key}-strip`, path: img(file), x: 0.6, y: y + 0.42, w: 12.1, h: 2.2, altText: alt });
  } else {
    card(s, `${key}-strip`, 0.6, y + 0.42, 12.1, 2.2);
    text(s, `${key}-missing`, `${path.basename(file)} henüz üretilmedi: python deliverables/slides/examples.py ${key}`,
      { x: 0.9, y: y + 1.3, w: 11.5, h: 0.4, fontSize: 14, color: C.text2, align: "center" });
  }
});
s.addNotes("Konuşmacı: Burak (yaklaşık 1,5 dk). Önce yöntemin çalıştığı bir örnek: L1 + VGG'nin bikübiğe göre en çok iyileştiği karelerden, tanınabilir bir nesnenin üzerinde. Burada ayrıntı LR girdide zaten var, yalnızca bulanık; ağ onu keskinleştiriyor ve sonuç gerçek görüntüye gözle görülür biçimde yaklaşıyor. Alttaki kare ise test setinin en kötü karesi: gerçek görüntüdeki beton ayak LR girdide hiç yok, çünkü LR kare ayrı çizilmiş bir kare. Tek kareden büyütme, girdide olmayan bilgiyi geri getiremez; bütün yöntemler aynı hatayı yapıyor. Hata analizini bölütleme ve derinlik maskeleriyle otomatik yaptık: ince yapılarda (direk, levha, ışık) bütün yöntemler yaklaşık 8,5 dB kaybediyor ve L1 bikübiğe göre yalnızca 0,06 dB kazanıyor. GAN RGB-D gökyüzüne gerçekte olmayan doku ekliyor, ρ 2,83; derinlik ablasyonundaki bulgunun kaynağı bu.");

// --- 9. Conclusion -----------------------------------------------------------------------------
pres.addSection({ title: "Kapanış" });
s = pres.addSlide({ masterName: "KAPANIS", sectionTitle: "Kapanış" });
s.addText("Sonuç", { placeholder: "title" });
const concl = [
  [C.accent1, "L1 bulanık kalıyor", "PSNR'da bikübiğe yakın, LPIPS'te daha iyi; ρ 0,14."],
  [C.accent2, "L1 + VGG en iyi algısal denge", "−%19 LPIPS, −0,6 dB; ρ 0,55'e çıkıyor ama 1'e ulaşmıyor."],
  [C.accent3, "GAN arada ve kırılgan", "TTUR olmadan çöküyor; tohumlar arası sapma en büyük."],
  [C.accent5, "Derinlik yardım etmiyor", "Hiçbir kayıpta kazanç yok; GAN ile gökyüzüne doku uyduruyor."],
];
concl.forEach(([col, h, b], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 1.75;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `concl-${i}`, x, y, w: 5.95, h: 1.5, rectRadius: 0.12, fill: { color: "2B3242" }, line: { type: "none" } });
  dot(s, `concl-${i}-dot`, x + 0.25, y + 0.3, col, 0.28);
  text(s, `concl-${i}-h`, h, { x: x + 0.7, y: y + 0.22, w: 5.0, h: 0.45, fontSize: 18, bold: true, color: C.background1 });
  text(s, `concl-${i}-b`, b, { x: x + 0.7, y: y + 0.72, w: 5.0, h: 0.65, fontSize: 14, color: C.background2 });
});
text(s, "concl-speed", "Bütün ESPCN modelleri 1440p'de 111–117 FPS: gerçek zamanlı.", { x: 0.6, y: 5.15, w: 12.1, h: 0.45, fontSize: 18, bold: true, color: C.background1 });
text(s, "concl-limit", "Sınırlar: tek motor ve sentetik sürüş sahneleri, yalnızca ×2, tek kare (hareket vektörleri ve zamansal bilgi yok); LR ayrı render olduğu için kaybolan bilginin bir kısmı hiçbir yöntemle geri gelmez.",
  { x: 0.6, y: 5.75, w: 12.1, h: 0.9, fontSize: 14, color: C.background2 });
s.addNotes("Konuşmacı: Burak ve İshak (yaklaşık 1,5 dk). Araştırma sorusuna cevap: L1 bulanık kalıyor, L1 + VGG en iyi algısal dengeyi veriyor ama ρ hâlâ 1'in altında, yani halüsinasyondan çok eksik ayrıntı var. GAN ikisinin arasında ve kararsız. Derinlik kanalı yardım etmiyor, GAN ile birlikte zarar veriyor. Sınırlar: tek oyun motoru, yalnızca 2 kat ölçek, tek kare. DLSS gibi yöntemler önceki karelerden hareket vektörleriyle bilgi topluyor; bizim yöntemimizde bu yok.");

// --- 10. Task division and demo ---------------------------------------------------------------
s = pres.addSlide({ masterName: "ICERIK", sectionTitle: "Kapanış" });
s.addText("Görev dağılımı ve demo", { placeholder: "title" });
const team = [
  ["İshak Türk", C.accent1, ["Veri indirme, önbellek, şehir bazlı bölme", "ESPCN; L1, VGG ve GAN eğitimleri (3 tohum)", "λ taramaları, derinlik ablasyonu, Town05 değerlendirmesi", "Rapor: Yöntem ve Uygulama; sunum"]],
  ["Burak Can Öztolan", C.accent3, ["Metrik kütüphanesi (PSNR, SSIM, LPIPS, Sobel, ρ)", "Klasik yöntemler ve L4 süre ölçümü", "Değerlendirme, tablolar ve figürler; hata analizi", "Rapor: Giriş, Sonuçlar, Tartışma; teslim not defteri"]],
];
team.forEach(([n, col, items], i) => {
  const x = 0.6 + i * 4.15;
  card(s, `team-${i}`, x, 1.4, 3.95, 3.6);
  dot(s, `team-${i}-dot`, x + 0.25, 1.62, col, 0.28);
  text(s, `team-${i}-n`, n, { x: x + 0.65, y: 1.55, w: 3.15, h: 0.45, fontSize: 18, bold: true });
  text(s, `team-${i}-l`, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1, paraSpaceAfter: 6 } })),
    { x: x + 0.25, y: 2.2, w: 3.5, h: 3.2, fontSize: 14 });
});
card(s, "demo", 8.9, 1.4, 3.8, 3.6, C.accent1);
text(s, "demo-h", "Canlı demo", { x: 9.15, y: 1.6, w: 3.3, h: 0.45, fontSize: 20, bold: true, color: C.background1 });
text(s, "demo-b", [
  { text: "Town05'ten bir kare: bikübik, L1, L1 + VGG, L1 → GAN yan yana, yakınlaştırılmış", options: { bullet: true, breakLine: true, paraSpaceAfter: 6 } },
  { text: "Kare başına süre ölçümü", options: { bullet: true, breakLine: true, paraSpaceAfter: 6 } },
  { text: "Yedek: ~1 dakikalık kayıtlı video", options: { bullet: true } },
], { x: 9.15, y: 2.2, w: 3.35, h: 3.2, fontSize: 14, color: C.background1 });
text(s, "repo", "Kod, modeller ve bütün sonuçlar: github.com/ishakturk/game-sr-perception-distortion", { x: 0.6, y: 5.35, w: 12.1, h: 0.4, fontSize: 14, color: C.text2 });
s.addNotes("Konuşmacı: İshak (yaklaşık 0,5 dk), ardından demo (yaklaşık 1,5 dk). Görev dağılımını kısaca söyleyip teslim not defterindeki demo hücresine geçiyoruz: test şehrinden bir kareyi dört yöntemle büyütüp yakınlaştırılmış olarak gösteriyoruz ve süreyi ölçüyoruz. Canlı demo çalışmazsa kayıtlı videoyu açıyoruz.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  const applyThemePath = process.env.PPTX_APPLY_THEME;
  if (applyThemePath) {
    const { applyTheme } = require(applyThemePath);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
