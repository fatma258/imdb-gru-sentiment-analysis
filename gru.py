"""
Amaç:
-IMDB  film yorumları veri seti üzerinden GRU tabanlı
bir duygu analizi (sentiment analysis) modeli oluşturalım.
-IMDB veri seti keras kütüphanesinin kullanalım.

Plan/Program :
    1.gerekli kütüphanelerin içeri aktarılması 
    2.IMDB  veri setinin yüklenmesi
    3.padding 
    4.GRU modelinin oluşturulması 
    5.Modelin derlenmesi ve eğitilmesi(compile-training)
    6.Modelin testlerinin yapılması
    7.Kullanıcı testleri: kullanıcı yeni bir yorum yazar ve test eder.

Kurulumlar:
pip install numpy pandas tensorflow keras 
"""
#1.gerekli kütüphanelerin içeri aktarılması
import numpy as np  
from tensorflow.keras.datasets import imdb 
from tensorflow.keras.preprocessing.sequence import pad_sequences #padding  
from tensorflow.keras.models import Sequential #model kurma için 
from tensorflow.keras.layers import Embedding, GRU, Dense #katmanlar

#2. imdb veri seti yüklenmesi 
num_words = 10000 #imdb veri setinde en sık geçen 10.000 kelime kullanılsın 
max_sequence_length = 200 #her yorum 200 token ile sınırlı olsun.

# x -> yorumlar
# y -> etiketler (0 = negatif , 1 = pozitif)

(X_train , y_train), (X_test, y_test) = imdb.load_data(num_words  = num_words)

print(f"Train boyutu: {X_train.shape}, test boyutu: {len(X_test)}")


#3. padding 
X_train_padded = pad_sequences(X_train, maxlen = max_sequence_length)
X_test_padded = pad_sequences(X_test, maxlen = max_sequence_length)

print(f"X_train shape: {X_train_padded.shape}") #(25000 , 200)


#4. GRU modelinin oluşturulması 
embedding_dim = 100 #kelimeler 100 boyutlu vektörler ile temsil edilir.

model = Sequential()

model.add(Embedding(
    input_dim = num_words, #sözlükteki kelime sayısı
    output_dim = embedding_dim, #kelimelerin vektör boyutu(100)
    input_length = max_sequence_length #her yorumun uzunluğu(200)
))

model.add(GRU(
    units = 64, #GRU hücrelerinin durum boyutu
    return_sequences = False

))
model.add(Dense(
    1,
    activation = "sigmoid" #ikili sınıflandırma için aktivasyon fonksiyonu

))
#5.model compile (derlenmesi ) ve training ( eğitilmesi)
model.compile(
    optimizer= "adam",
    loss = "binary_crossentropy", #ikili sınıflandırma için kayıp fonksiyonu
    metrics = ["accuracy"]
)
print(model.summary())

#training

model.fit(
    X_train_padded, y_train,#eğitim verisi
    epochs = 3,#tüm verinin toplam kaç kez training için kullanılacağı 
    batch_size = 128, #tüm verilerin kaçarlı paketler halinde işleneceği
    validation_split = 0.2,#eğitim verisinin ½20 sinin validasyon için kullanılması
    verbose = 1#progress barı gösterir
    )
   
#modelin testlerinin yapılması 
loss , accuracy = model.evaluate(X_test_padded,
                                y_test,
                                verbose = 1)
print(f"Test loss: {loss}")
print(f"Test accuracy: {accuracy}")


#7. kullanıcı testleri
# kullanıcı yeni bir cümle yazar, model bu cümlenin pozitif mi yoksa negatif mi olduğunu tahmin eder.
#imdb veri seti sayısal index kullandığı için doğrudan metin ile test edemiyoruz.
#metin -> tokenlar -> vektörler ->gru 

word_index = imdb.get_word_index()#kelimelerin index sözlüğünü al
#indexleri kelimeye çevirmek için test mapping
index_to_word = {v + 3: k for k, v in word_index.items()} #indexler 3 ile başlar
index_to_word[0] = "<PAD>"#padding 
index_to_word[1] = "<START>"#cümle başlangıcı için
index_to_word[2] = "<UNK>"#bilinmeyen cümle

def decode_review(encoded_review):
    """
    sayısal bir yorumu tekrar kelimelere çevirir

    """
    return " ".join([index_to_word.get(i, "?") for i in encoded_review])
def classify_review(review_sequence):
    """
    sayısal imdb yorumunu sınıflandırır.
    """
    padded = pad_sequences([review_sequence], maxlen = max_sequence_length)
    prob = model.predict(padded)[0][0]
    label = "pozitif" if prob > 0.5 else "negatif"
    return label , prob


decoded = decode_review(X_test[0])
print(decoded)
pred_label, prob = classify_review(X_test[0])
print(f"Tahmin : {pred_label}, olasılık: {prob}")