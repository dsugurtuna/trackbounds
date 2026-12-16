# her1 sinyalinde geri dönüş

**Soru** — Bir filmin her karesindeki pozitif, negatif ve eksik kayıt sayıları, kaç izde yeniden sinyal görüldüğünü ne kadar belirliyor?

101 elle denetlenmiş çekirdek izinde 179 kullanılabilir kare var. En az üç gözlenmiş sessiz karenin iki yanında pozitif sinyal aradığımda 89 iz bu koşulu sağladı. Her karenin sayımlarını aynen koruyan bir başka eşleştirmede bu sayı **sıfır**. Bu iki farklı geçmiş arasındaki fark, tek genin anonim kare sayımlarında görünmüyor. Kurulmuş diziler birer matematiksel karşı örnek. Biyolojik olarak eşit derecede olası olduklarını varsaymıyorum.

## Bulgular

| İncelenen panel | B ham | B eksiklere karşı | B alt, %95 bandı | Tek sessiz karede minimum / gözlenen | Üç sessiz karede minimum / gözlenen |
|---|---:|---:|---:|---:|---:|
| 101 iz, tek havuz | 2,173 | 1,040 | 0,334 | 2 / 93 | 0 / 89 |
| 101 iz, sabit konum grupları | — | 1,683 | 0,238 | 24 / 93 | 17 / 89 |
| Konumu bilinen 98 iz, tek havuz | 2,062 | 1,143 | 0,387 | 5 / 90 | 0 / 86 |
| Aynı 98 iz, dört konum grubu | 3,002 | 1,622 | 0,248 | 22 / 90 | 15 / 86 |
| 90 karede eksiksiz 45 iz, tek havuz | 1,756 | 1,756 | 0,383 | 8 / 41 | 3 / 40 |
| Aynı 45 iz, dört konum grubu | 2,667 | 2,667 | 0,187 | 18 / 41 | 16 / 40 |

Minimum ve gözlenen sütunları iz sayısıdır. Üç sessiz kare koşulunda 17/89 oranı %19,1, 16/40 oranı %40'tır. Eşzamanlı örneklem belirsizliği eklendiğinde her satır için tekrarlayanların oranına ait alt sınır sıfırdır. Bu sınırın genelleme koşulları aşağıda açıklanıyor.

### Beş karenin doğrudan gösterdiği sonuç

23, 43, 55, 74, 82 numaralı taramalarda, pozitif terimlerde sadece bilinen pozitifleri, negatif terimlerde pozitifler ve bilinmeyenleri saydım. Böylece işaretli toplam en az 50 − 14 + 50 − 9 + 27 = 104 oluyor. Her tek dönemli iz en çok 1 puan, diğer her iz en çok 3 puan verebilir. Toplam 101 izde en az ⌈(104 − 101)/2⌉ = 2 dönüşlü iz gerekir. En iyi üç kare yalnız 86 puan veriyor. Bunlar taranan tüm alt diziler içindeki kesin sayım sonuçları. Zaman seçimi keşifseldir.

## Kaynak ve kararlar

- Kaynak [Eck ve arkadaşları, Cell Systems, her1-MS2](https://pmc.ncbi.nlm.nih.gov/articles/PMC13522979/). Yayıncıdaki mmc3, mmc4, mmc5 ve mmc7, PMC'deki 2, 3, 4 ve 6 numaralı veri eklerine karşılık geliyor. Makalenin [analiz kodu](https://github.com/GarciaLab/zebrafish-ms2-paper/tree/fa35f5c1b9d93ccf18d14dea558f40a6f7284f4c) yöntemleri kontrol etmek için kullanıldı.
- Pozitif, çekirdeğin izlendiği karede elle denetlenmiş spotun gauss3d_dog yoğunluğunun pozitif olmasıdır. Çekirdeğin izi yoksa değer bilinmiyor. 2.279 spot kaydının 26'sında yoğunluk sıfır, 22 pozitif kayıtta eşleşen çekirdek satırı yok. Ana analizde 2.231 pozitif, 9.972 negatif ve 5.876 bilinmeyen hücre-kare var. 198 taramadan 19 boş görüntü atlandı. Bunlar sessizlik sayılmadı.
- Ölçüt, aynı izde iki pozitif arasında en az 1 veya 3 ardışık gözlenmiş sıfır bulunmasıdır. Bilinmeyen değer sessizlik kanıtı sağlamaz. Üç kare koşulu yazarların konservatif ayrımından ilham alıyor. Burada hücre kimliğini gerektiren iz bazlı yumuşatma uygulanmadı. Sonuçlar raporlayıcı sinyaline aittir. Promotörün biyokimyasal durumunu doğrudan ölçmüyor. Arka arkaya gelen kullanılabilir kareler arasındaki süre değişebilir.
- Tüm film boyunca yalnız 5 iz eksiksizdi. Tam panel kontrolünde sinyale bakılmadan 90 ardışık kullanılabilir karede en çok çekirdeğin kesintisiz izlendiği ilk pencere seçildi. Bu, 10–111 taramalarında 45 iz verdi. Pencere seçimi ve analiz kararları önceden kaydedilmedi.
- A–P konumu, bir referans karesinde çekirdek merkezinin ön–arka eksen eğrisi üzerindeki en yakın noktaya izdüşümünden hesaplandı. Z, Y, X ölçekleri 1, 0,485, 0,485. Tüm filmde en fazla kapsama sahip ilk tarama 67, eksiksiz pencerede ilk tarama 10 kullanıldı. Konuma göre sıralanan izler dört eşit büyüklüğe yakın gruba ayrıldı. İlk panelde 98 konum biliniyor. Geriye kalan 3 iz ayrı bir gruba alındı. Bu grupta hiç gözlem olmayan kareler yüzünden birleşik ham B tanımsız. Referans etiketini sonraki karelere taşımak iz kimliği gerektirir. Bu sonuç, sabit bir etiketin değeri için yardımcı bir kontroldür. Uzamsal faz doğrudan ölçülmedi.
- Sınırlar sadece toplam sayılara göre hesaplanır. Film içinde kimlikler yalnızca panel ve sabit grupların oluşturulması ile sonucun kontrolünde kullanılır. Bütün 101 izden eşit ağırlıklı 101 satır oluşturuldu. İzlerin başlangıç ve bitişlerinin farklı olması sebebiyle bilinmeyen değerlerin tüm tamamlamaları kabul edildi. Bu yaklaşım doğum, ölüm veya bölünme geçmişini belirlemez. Sonuçları embriyonun tüm hücrelerine genellemek mümkün değildir.

## Hesap ve kontrol

1. Her zamanda a pozitif, m eksik gözlem ve n iz için kabul edilebilir aralık [a/n, (a+m)/n]. B, ilk orana ardışık artışların pozitif kısımlarını ekler. Ham B mevcut karedeki payda ile hesaplanır ve payda değiştiğinde yalnızca betimseldir. B_missing bu aralıklara uyan tüm olası dizilerdeki minimum B değeridir. Sıfırdan başlanır ve önceki değer her adımda yeni aralığın içine en yakın noktaya taşınır. Bu işlem artışların gereken en küçük toplamını verir. Alternatif olarak tek sayıda seçili zaman üzerinden artı ve eksi işaretli toplamın en büyüğü aynısını verir.
2. Tek sessiz kare kuralında, sıralı 2k+1 kare için artı konumlarda alt uçları, eksi konumlarda üst uçları kullanan toplam S olsun. En az iki dönemi olan oran r için S ≤ 1 + kr. Bütün k ≥ 1 ve tüm alt dizilerde (S−1)/k ile sıfırın maksimumu keskin sürekli alt sınırdır. Yeterliliği, r kütlesini serbest bırakıp kalan kısmı tek dönemli dizilerle doldurarak da kontrol edebiliriz. Kalan aralıklar [max(0,L−r), min(U,1−r)] ve minimum B en çok 1−r olmalıdır. Grupların sınırları kendi büyüklükleri ile ağırlıklandırılır. Tam sayılı minimum için her grupta ayrı yukarı yuvarlama gerekir.
3. Üç kareli ölçütte her zaman adımında hiç başlamayan, aktif, bir veya iki sessiz kare geçirmiş ve artık tekrar başlayamayacak durumda olan kayıtlar izlenir. Bu durumlar arasında taşınan iz sayıları tam sayı, geçişler her karedeki sayımlarla uyumlu ve kısıttan muaf tutulan iz sayısı minimum olmalıdır. Optimum, en az kaç izin dönmek zorunda olduğunu verir. Kod ayrıca her iki kuralı ayrı bir hızlı algoritmayla hesaplar. Hızlı algoritma son g karedeki toplam kapasiteye göre artık etkin olamayacak izleri ayırır ve kaç izin muaf tutulması gerektiğini ikili aramayla bulur. Ana panellerde tam sayılı optimizasyonla karşılaştırılır. check_math.py ayrıca 1.000 rastgele testi denetler.
4. B_band95 sütunu her grup ve her zaman için iki yönlü Clopper–Pearson aralıkları kullanır. Bonferroni düzeltmesi her analiz satırı için zaman × grup sayısına göre uygulanır. Eksikler alt sınırda negatif, üst sınırda pozitif alınır. Aralıklara uyan B'nin minimumu ve tekrar oranının alt sınırı hesaplanır. Bu, her karede bağımsız ve temsili hücre örneklemesi varsayan bir duyarlılık hesabıdır. Aynı embriyodan seçilmiş 101 iz, bağımsız biyolojik tekrarlar değildir. Sabit film sayımları için bu istatistiksel bandı kullanmak gerekmez.
5. Konum etiketleri 10.000 kez karıştırıldı. Bütün izler ve eksikleri birlikte taşındı. Grup boyları ve konumu bilinmeyen üç iz sabit tutuldu. p değeri (1 + en az gözlenen kadar büyük sonuç sayısı) / 10.001. İkinci kontrolde yalnızca ilk ve son izlenme karesi aynı 30 karelik dilimlere düşenler arasında karıştırma yapıldı. Bunlar keşif amaçlı grup karşılaştırmaları. Farklı pencere, tanım ve testler üzerinden çokluk düzeltmesi yapılmadı.
6. resampling.csv, 2.000 sanal tekrar içerir. Her zamanda toplam 100 bağımsız Bernoulli gözlemi, sabit yarım olasılıktan veya 45 izlik panelin gözlenen kare oranlarından üretilir. Gruplu örnekleme 27, 25, 24, 24 gözlem kullanır. Tek sessiz kareli ölçüt için band_power, güven bandının r > 0 sonucunu verdiği tekrarların oranıdır. split_power ek bir karşılaştırmadır. Her gruptaki örneklerin yaklaşık yarısında en iyi tek sayıda kareden oluşan alt dizi seçilir. Diğer yarıda aynı zamanlar, Hoeffding'in tek taraflı %95 sınırı ile değerlendirilir. Her grup için ortak k değeri 1 ile 8 arasından eğitim yarısında seçilir. Grup ağırlıkları w ve doğrulama sayıları n için cezayı sqrt(log(20) (2k+1) Σ w²/n / 2) olarak kullandım. Bu denemeler ölçülmüş yeni hücre örnekleri içermez ve üç sessiz kare için bir güç iddiası taşımaz.

## Dosyalar ve yeniden üretim

Python 3.9.6 ile çalıştırıldı. Sistemde curl gerekir. Yayıncıdan yaklaşık 99 MB veri indirir ve dosyaların SHA-256 özetlerini doğrular. Yalnızca beklenen sürüm okunur. Ham ekler pakete dahil edilmedi.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_audit.py --out reproduced
.venv/bin/python check_math.py
.venv/bin/python verify_counts.py
```

results/ klasöründe results.csv özet, groups.csv grup ayrıntıları, witnesses.csv en güçlü tek sayıda kare içeren zaman dizileri, permutations.csv rastgele gruplar, sensitivity.csv alternatif kayıt kuralları, marginal_counts.csv kare sayımlarını içerir. Grup 0 bütün panel, 1–4 konum grupları, 5 varsa konumu bilinmeyenlerdir.

constructed ile başlayan dosyalar üç sessiz kare kuralının minimumuna ulaşan sentetik eşleştirmelerdir. Partial dosyalarında 1 pozitif, 0 negatif, −1 bilinmeyen. Complete dosyaları aynı satırlardaki bilinmeyenlere verilen uyumlu değerleri içerir. Eşleştirmeler tekil değildir. Çözücüye göre değişebilirler. Önemli olan her sütunun sayımları ve sağlanan minimumdur. verify_counts.py standart Python ile bu tabloları bağımsız biçimde kontrol eder.

Kod ve verilerin kaynağı ayrıca [Cell Systems makale sayfasında](https://www.sciencedirect.com/science/article/pii/S2405471226001900) listelenmiştir. İlgili matematiksel çalışma [Buchheim ve Hügging (2023)](https://doi.org/10.1016/j.disopt.2023.100776) için Crossref kaydındaki yayıncı kodu S157252862300018X'tir.

### Eksik gözlemlerin rolü

101 iz için kurulan karşı örnek her taramadaki açık, kapalı ve bilinmeyen sayılarını birebir korur. Eksiklerin orijinal çekirdek kimliğine göre yerini korumaz. 101 izde orijinal eksiklik maskesini de sabitleyen daha kısıtlı bir çözüm araması süre sınırında sonuçlanmadı. Buradan o ek kısıt altında sıfırın mümkün olduğu ya da imkânsız olduğu çıkmaz. Eksiksiz 45 izde bu belirsizlik yoktur. Orada aynı 90 sütunun hem 40 hem 3 dönüşle uyumlu olması doğrudan bir karşı örnektir.

Sıfır yoğunluklu 26 kaydı da pozitif alırsak 101 izde gözlenen üç kareli sayı 89, tek havuz için minimum 0 kalıyor. Kayıtların yalnızca ilk ve son pozitif arasındaki kısmını biliniyor saymak, sabit konum gruplarında 17 olan zorunlu sayıyı 1'e indiriyor. Bu yüzden konum sonucu gözleme penceresinin nasıl tanımlandığına duyarlıdır. Konum bilgisinin bağımsız örneklerde benzer fayda sağlayacağı gösterilmedi.
