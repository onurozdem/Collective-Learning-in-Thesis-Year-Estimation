# Collective-Learning-in-Thesis-Year-Estimation

## Çalışma Kapsamı
https://huggingface.co/datasets/umutertugrul/turkish-academic-theses-dataset adresinde yer alan Türkçe tez özetleri, Türkçe Tez başlıkları ve
yılları bilgilerini alınız.

2001-2025 yıllarının her biri için 500’er tezi seçiniz. Üniversiteler ya da
tez konuları arasında rasgele seçim yapınız. Toplamda 500*25=12500 tez
bilgisi olacak.

Her yıl için 250 tezi eğitim, 250 tezi test için ayırınız.
https://huggingface.co/ytu-ce-cosmos/turkish-e5-large ile tez başlık ve
özetlerinin temsillerini elde ediniz.

Temsilleri ayrı ayrı ve yan yana birleştirerek 2 veri kümesi (başlıktan yıl
tahmini, özetten yıl tahmini) için 3 farklı temsil elde ediniz (başlık,
özet, başlık özet).

Toplamda 6 veri kümesini Bagging, Random Subspace, Random Forest
algoritmaları ile modelleyip performans karşılaştırması yapınız.

Algoritmaların hiper parametre optimizasyonlarını en az 2 hiper parametre
için yapınız.

## Requirements
Proje Python 3.12.12 versiyonunda geliştirilmiştir. Gerekli kütüphanelerin kurulumu için: 

`pip install -r req.txt`

## Çalıştırma
projenin ana dizininde `python main.py` ile tetiklenmektedir.

## Dosya Yapısı
```
/dataset
/rapor 
/results
get_dataset.py
get_embeddings.py
main.py
models.py
README.md
req.txt
```

## Rapor
/rapor dizini altında bulunmaktadır

