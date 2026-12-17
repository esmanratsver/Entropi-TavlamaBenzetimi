# Gezgin Satıcı Problemi (`kroA100`) — Tavlama Benzetimi (Simulated Annealing)

## Grup Bilgileri
* **Grup Adı:** Entropi
* **Grup Üyeleri:**
  * Esma Nur Atasever — Öğrenci No: `251108006` — GitHub: `https://github.com/<kullanici-adi>/<depo-adi>`
  * Ezel Sude Sarıoğlu — Öğrenci No: `251108019` — GitHub: `https://github.com/<kullanici-adi>/<depo-adi>`
  * *(Üçüncü üye varsa buraya Ad Soyad, Öğrenci No ve GitHub depo linki eklenir)*

## Algoritma ve Çalışma Özeti
Bu projede TSPLIB kütüphanesindeki **kroA100** (100 şehir, kanıtlanmış optimum: `21282`) problemi **Tavlama Benzetimi (Simulated Annealing)** algoritması ile çözülmüş; farklı komşuluk yapıları (`swap`, `2-opt`), soğutma çizelgeleri (`geometrik`, `doğrusal`), soğutma çarpanları (`alpha`) ve yeniden ısıtma (`reheat`) ayarları 10'ar koşu ile test edilmiştir. Elde edilen sonuçlar **En Yakın Komşu (NN)**, **NN + 2-opt** ve **Genetik Algoritma (GA)** ile karşılaştırılmıştır[cite: 6].

## Kütüphaneler
* `matplotlib`
* `pandas`

*(Standart kütüphaneler: `math`, `random`, `time`, `pathlib`)*

## Kodun Nasıl Çalıştırılacağı
1. Veri dosyalarının (`berlin52.tsp`, `berlin52.opt.tour`, `kroA100.tsp`, `kroA100.opt.tour`) `data/` klasörü altında bulunduğundan emin olun.
2. Terminali proje klasöründe açın ve ana Python dosyasını çalıştırın:
   ```bash
   python tavlama_benzetimi.py
