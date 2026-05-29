"""!
@file sift_detector.py
@brief SIFT (Scale-Invariant Feature Transform) Algoritması ile Sahtecilik Tespit Modülü.
@details Görüntü üzerindeki ölçekten ve döndürmeden bağımsız öznitelik noktalarını çıkararak,
görüntü içi kopyalama-yapıştırma (Copy-Move) manipülasyonlarını analiz eder.
"""

import cv2
import numpy as np

def detect_sift_features(image, tolerance=0.60):
    """!
    @brief Kaynak görsel üzerinde SIFT özniteliklerini tespit eder ve klonlama analizi yapar.
    @param image OpenCV formatındaki kaynak (BGR) görüntü matrisi.
    @param tolerance Eşleşme kalitesini filtrelemek için kullanılan eşik değeri (0.30 - 0.90).
    @return tuple (Görsel_Çıktı, Tespit_Edilen_Anahtar_Nokta_Sayısı)
    """
    # SonarQube kalitesi için girdi kontrolü
    if image is None:
        return np.zeros((100, 100, 3), dtype=np.uint8), 0

    # Görüntüyü gri tonlamaya çeviriyoruz
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # SIFT Nesnesini başlatıyoruz
    sift = cv2.SIFT_create()
    
    # Anahtar noktaları (keypoints) ve betimleyicileri (descriptors) buluyoruz
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    
    # Eğer yeterli öznitelik noktası yoksa orijinal görüntüyü döndür
    if descriptors is None or len(keypoints) < 10:
        return image.copy(), len(keypoints)
        
    output_image = image.copy()
    
    # Klonlanmış bölgeleri bulmak için FLANN tabanlı Eşleştirici (FLANN Matcher) kullanıyoruz
    # SIFT için FLANN, Brute-Force eşleştirmeye göre çok daha optimize çalışır
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    try:
        # Her bir anahtar noktayı kendisi dışındaki en yakın komşularıyla eşleştirmek için k=3 seçiyoruz
        matches = flann.knnMatch(descriptors, descriptors, k=3)
        
        good_matches = []
        for match in matches:
            # İlk eşleşme noktanın kendisi olacağı için 2. ve 3. en yakın komşuları karşılaştırıyoruz
            if len(match) >= 3:
                m, n = match[1], match[2]
                # Arayüzden (app.py) gelen tolerance slider değerini Lowe's Ratio Testi için kullanıyoruz
                if m.distance < tolerance * n.distance:
                    # Noktaların birbirine olan geometrik uzaklığını hesapla (Yanyana pikselleri elemek için)
                    pt1 = keypoints[m.queryIdx].pt
                    pt2 = keypoints[m.trainIdx].pt
                    spatial_dist = np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)
                    
                    # Eğer noktalar birbirinden uzak ama içerik olarak çok benziyorsa bu bir klonlamadır
                    if spatial_dist > 30:
                        good_matches.append(m)
                        
        # Şüpheli eşleşmeleri görsel üzerinde çizgilerle bağlıyoruz
        if len(good_matches) > 0:
            output_image = cv2.drawMatches(
                image, keypoints, image, keypoints, 
                good_matches[:50], None, 
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )
            
    except Exception:
        # Hata durumunda korumalı mod: Sadece bulunan anahtar noktaları çiz
        output_image = cv2.drawKeypoints(
            image, keypoints, None, 
            color=(255, 0, 0), 
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

    return output_image, len(keypoints)