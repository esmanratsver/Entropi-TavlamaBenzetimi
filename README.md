# Gezgin Satıcı Problemi (`kroA100`) — Tavlama Benzetimi (Simulated Annealing)

## Grup Bilgileri
* **Grup Adı:** Entropi
* **Grup Üyeleri:**
  * Esma Nur Atasever — Öğrenci No: `251108006` — GitHub: https://github.com/esmanratsver/Entropi-TavlamaBenzetimi
  * Ezel Sude Sarıoğlu — Öğrenci No: `251108019` — GitHub: https://github.com/ezelsarioglu1-arch/Entropi-TavlamaBenzetimi

## Algoritma ve Çalışma Özeti
Bu projede TSPLIB kütüphanesindeki **kroA100** (100 şehir, kanıtlanmış optimum: `21282`) problemi **Tavlama Benzetimi (Simulated Annealing)** algoritması ile çözülmüş; farklı komşuluk yapıları (`swap`, `2-opt`), soğutma çizelgeleri (`geometrik`, `doğrusal`), soğutma çarpanları (`alpha`) ve yeniden ısıtma (`reheat`) ayarları 10'ar koşu ile test edilmiştir. Elde edilen sonuçlar **En Yakın Komşu (NN)**, **NN + 2-opt** ve **Genetik Algoritma (GA)** ile karşılaştırılmıştır.

## Kütüphaneler
* `matplotlib`
* `pandas`

*(Standart kütüphaneler: `math`, `random`, `time`, `pathlib`)*

## Kodun Nasıl Çalıştırılacağı
1. Veri dosyalarının (`berlin52.tsp`, `berlin52.opt.tour`, `kroA100.tsp`, `kroA100.opt.tour`) `data/` klasörü altında bulunduğundan emin olun.
2. Terminali proje klasöründe açın ve ana Python dosyasını çalıştırın:
   ```bash
   python tavlama_benzetimi.py
## Ek analizler (berlin52 ön deneme ve açıklayıcı grafikler)

`tavlama_benzetimi.py` çalıştırıldıktan sonra (kroA100_sonuclar_ga_dahil.csv üretilir) aşağıdaki betik çalıştırılır:

```bash
python ek_analizler.py
```

Betik `tavlama_benzetimi.py` içindeki fonksiyonları değiştirmeden kullanır ve şunları üretir:

* `berlin52_sonuclar.csv` ve `grafikler/10_berlin52_on_deneme.png`: aynı yedi konfigürasyonun berlin52 üzerinde 10'ar koşusu
* `grafikler/05_sicaklik_ve_kabul_olasiligi.png`: soğutma çizelgeleri ve Metropolis kabul olasılığı
* `grafikler/06_tur_iyilesmesi.png`: turun dört andaki hâli
* `grafikler/07_bulunan_tur_ve_optimum.png`: bulunan tur ile optimum turun kenar karşılaştırması
* `grafikler/08_tum_konfigurasyonlar_yakinsama.png`: yedi konfigürasyonun ortalama yakınsaması
* `grafikler/09_sapma_ve_sure_ozeti.png`: ortalama sapma ve süre özeti
