"""!
@file akaze_detector.py
@brief AKAZE (Accelerated-KAZE) Algoritması ile Sahtecilik Tespit Modülü.
@details Doğrusal olmayan ölçek uzayı kullanarak görüntü üzerindeki lokal öznitelikleri çıkarır,
görsel üzerindeki montaj ve klonlama (Copy-Move) manipülasyonlarını analiz eder.
"""

import cv2
import numpy as np

def detect_akaze_features(image, tolerance=0.60):
    """!
    @brief Kaynak görsel üzerinde AKAZE özniteliklerini tespit eder ve sahtecilik analizi yapar.
    @param image OpenCV formatındaki kaynak (BGR) görüntü matrisi.
    @param tolerance Eşleşme kalitesini filtrelemek için kullanılan eşik değeri (0.30 - 0.90).
    @return tuple (Görsel_Çıktı, Tespit_Edilen_Anahtar_Nokta_Sayısı)
    """
    # SonarQube kalitesi için girdi kontrolü
    if image is None:
        return np.zeros((100, 100, 3), dtype=np.uint8), 0

    # Görüntüyü gri tonlamaya çeviriyoruz
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # AKAZE Nesnesini başlatıyoruz
    akaze = cv2.AKAZE_create()
    
    # Anahtar noktaları (keypoints) ve betimleyicileri (descriptors) buluyoruz
    keypoints, descriptors = akaze.detectAndCompute(gray, None)
    
    # Eğer yeterli öznitelik noktası yoksa orijinal görüntüyü döndür
    if descriptors is None or len(keypoints) < 10:
        return image.copy(), len(keypoints)
        
    output_image = image.copy()
    
    # AKAZE betimleyicileri ikili (binary) yapıda olduğu için NORM_HAMMING kullanıyoruz
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    try:
        # Görüntünün kendi içindeki klonları bulmak için KNN eşleştirmesi (k=3)
        matches = bf.knnMatch(descriptors, descriptors, k=3)
        
        good_matches = []
        for match in matches:
            # Kendisi dışındaki en yakın komşuları kontrol et
            if len(match) >= 3:
                m, n = match[1], match[2]
                # Arayüzden gelen hassasiyet oranına göre filtreleme
                if m.distance < tolerance * n.distance:
                    pt1 = keypoints[m.queryIdx].pt
                    pt2 = keypoints[m.trainIdx].pt
                    spatial_dist = np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)
                    
                    # Birbirinden uzak ama içeriksel olarak aynı olan şüpheli pikseller
                    if spatial_dist > 25:
                        good_matches.append(m)
                        
        # Şüpheli noktaları görselleştir
        if len(good_matches) > 0:
            output_image = cv2.drawMatches(
                image, keypoints, image, keypoints, 
                good_matches[:50], None, 
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )
            
    except Exception:
        # Hata koruma modu: Sadece anahtar noktaları çiz
        output_image = cv2.drawKeypoints(
            image, keypoints, None, 
            color=(0, 0, 255), 
            flags=0
        )

    return output_image, len(keypoints)