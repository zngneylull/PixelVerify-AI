"""!
@file ela.py
@brief ELA (Error Level Analysis - Hata Seviyesi Analizi) Modülü.
@details Görüntülerin JPEG sıkıştırma oranlarındaki lokal değişimleri inceleyerek 
manipülasyon, montaj ve piksel anomalilerini tespit eder ve skora döker.
"""

from PIL import Image, ImageChops, ImageEnhance
import numpy as np
import cv2
import tempfile
import os

def generate_ela_image(image_bgr, quality=90):
    """!
    @brief Kaynak görsel için Error Level Analysis (ELA) hata haritası üretir.
    @param image_bgr OpenCV formatında (BGR) kaynak görüntü array'i.
    @param quality Yeniden sıkıştırma kalitesi (Varsayılan: 90).
    @return numpy.ndarray ELA analiz çıktısı olan RGB formatında görsel matrisi.
    """
    # SonarQube kalitesi için null kontrolü
    if image_bgr is None:
        return np.zeros((100, 100, 3), dtype=np.uint8)

    # OpenCV BGR -> RGB dönüşümü
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    # SonarQube Güvenliği: Çakışmaları önlemek için işletim sisteminin geçici dizinini kullanıyoruz
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
        temp_path = tmp_file.name

    try:
        # Görseli geçici olarak JPEG kalitesinde kaydet ve geri yükle
        pil_image.save(temp_path, "JPEG", quality=quality)
        recompressed = Image.open(temp_path)

        # Orijinal ve yeniden sıkıştırılan görsel arasındaki farkı hesapla
        diff = ImageChops.difference(pil_image, recompressed)

        # Kontrastı ve parlaklığı maksimize etmek için ekstremum pikselleri ölçekle
        extrema = diff.getextrema()
        max_diff = max([ex[1] for ex in extrema])
        
        if max_diff == 0:
            max_diff = 1

        scale = 255.0 / max_diff
        diff = ImageEnhance.Brightness(diff).enhance(scale)
        
        # NumPy dizisine geri dönüştür
        ela_array = np.array(diff)
    finally:
        # İşlem bitince geçici dosyayı temizle (Çöp dosya bırakmamak SonarQube için önemlidir)
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return ela_array

def calculate_ela_score(ela_array):
    """!
    @brief ELA matrisindeki parlak piksel anomalilerine göre orijinallik skoru hesaplar.
    @param ela_array ELA çıktısı olan RGB görüntü matrisi.
    @return int 0 ile 100 arasında hesaplanan nihai orijinallik skoru.
    """
    if ela_array is None:
        return 100

    # Analiz için gri tonlamaya geçiş
    gray = cv2.cvtColor(ela_array, cv2.COLOR_RGB2GRAY)

    # Tüm görselin ortalama parlaklık değeri
    mean_intensity = np.mean(gray)

    # Tehdit oluşturabilecek yüksek parlaklıktaki anomaliler (Eşik: 180)
    suspicious_pixels = np.sum(gray > 180)
    total_pixels = gray.shape[0] * gray.shape[1]
    
    suspicious_ratio = suspicious_pixels / total_pixels

    # Manipülasyon skoru formülasyonu
    manipulation_score = (mean_intensity * 1.5) + (suspicious_ratio * 1000)
    
    # Skorlama sınırlandırması ve orijinallik yüzdesi
    originality_score = max(0, 100 - int(manipulation_score))

    return originality_score