"""!
@file orb_detector.py
@brief ORB (Oriented FAST and Rotated BRIEF) Algoritması ile Sahtecilik Tespit Modülü.
@details Görüntü üzerindeki anahtar noktaları (keypoints) ve betimleyicileri (descriptors) 
çıkartarak piksel manipülasyonlarını ve klonlanmış bölgeleri analiz eder.
"""

import cv2
import numpy as np

def detect_orb_features(image, tolerance=0.60):
    """!
    @brief Kaynak görsel üzerinde ORB özniteliklerini tespit eder ve sahtecilik analizi yapar.
    @param image OpenCV formatındaki kaynak (BGR) görüntü.
    @param tolerance Eşleşme kalitesini filtrelemek için kullanılan eşik değeri (0.30 - 0.90).
    @return tuple (Görsel_Çıktı, Tespit_Edilen_Anahtar_Nokta_Sayısı)
    """
    # Kod kalitesi ve SonarQube için null kontrolü
    if image is None:
        return np.zeros((100, 100, 3), dtype=np.uint8), 0

    # ORB algoritması için görüntüyü gri tonlamaya çeviriyoruz
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # ORB Nesnesini başlatıyoruz (Maksimum 2000 öznitelik noktası)
    orb = cv2.ORB_create(nfeatures=2000)
    
    # Anahtar noktaları ve betimleyicileri buluyoruz
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    
    # Eğer yeterli öznitelik noktası bulunamadıysa orijinal görüntüyü döndür
    if descriptors is None or len(keypoints) < 10:
        return image.copy(), len(keypoints)
        
    # Çıktı görüntüsünü hazırlıyoruz
    output_image = image.copy()
    
    # Klonlama / Sahtecilik Tespiti (Self-Matching / Copy-Move Forgery)
    # Görüntünün kendi içindeki benzer yapıları bulmak için k-en yakın komşu (KNN) eşleştirmesi yapıyoruz
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    try:
        # Her noktayı kendisine en yakın 2 nokta ile eşleştiriyoruz
        matches = bf.knnMatch(descriptors, descriptors, k=3)
        
        good_matches = []
        for match in matches:
            # İlk eşleşme noktanın kendisi olacağı için match[1] ve match[2]'yi kontrol ediyoruz
            if len(match) >= 3:
                m, n = match[1], match[2]
                # Arayüzden gelen tolerance slider değerini burada hassasiyet filtresi olarak kullanıyoruz
                if m.distance < tolerance * n.distance:
                    # Eşleşen noktaların uzamsal mesafesini kontrol et (Çok yakın noktaları eliyoruz)
                    pt1 = keypoints[m.queryIdx].pt
                    pt2 = keypoints[m.trainIdx].pt
                    dist = np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)
                    
                    if dist > 20:  # 20 pikselden uzaksa bu bir klonlama (copy-move) şüphesidir
                        good_matches.append(m)
                        
        # Şüpheli eşleşmeleri görselleştirmek için çizgiler çiziyoruz
        if len(good_matches) > 0:
            # Eşleşen noktaları görsel üzerinde işaretle
            output_image = cv2.drawMatches(
                image, keypoints, image, keypoints, 
                good_matches[:50], None, 
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )
    except Exception:
        # Olası bir OpenCV kütüphane hatasında güvenli modda sadece keypoint'leri çiz
        output_image = cv2.drawKeypoints(
            image, keypoints, None, 
            color=(0, 255, 0), 
            flags=0
        )

    return output_image, len(keypoints)