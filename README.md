# IMDB Duygu Analizi (GRU)
 
IMDB film yorumlarını **pozitif** veya **negatif** olarak sınıflandıran, TensorFlow/Keras ile yazılmış GRU tabanlı bir model.
 
## Veri Seti
 
Keras ile gelen IMDB veri seti kullanılır (25.000 eğitim, 25.000 test yorumu). İlk çalıştırmada otomatik olarak indirilir.
 
## Model
 
| Katman | Ayar |
|---|---|
| Embedding | 10.000 kelime, 100 boyutlu vektör |
| GRU | 64 birim |
| Dense | 1 nöron, sigmoid |
 
- Yorum uzunluğu: 200 token (padding / kırpma)
- Optimizer: Adam
- Kayıp fonksiyonu: binary crossentropy
- Epoch: 3, batch size: 128, validation split: 0.2
 
## Kurulum
 
```bash
pip install -r requirements.txt
```
 
## Çalıştırma
 
```bash
python gru.py
```
 
Script sırasıyla:
 
1. Veri setini yükler ve padding uygular
2. Modeli oluşturup eğitir
3. Test verisi üzerinde loss ve accuracy değerlerini yazdırır
4. Test setindeki ilk yorumu metne çevirip tahmin sonucunu gösterir
 
## Geliştirme Fikirleri
 
- Kullanıcının yazdığı yeni bir yorumu sınıflandırma
- Eğitilen modeli kaydedip tekrar yükleme