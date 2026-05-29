"""!
@file app.py
@brief PixelVerify-AI Pro Ana Giriş Noktası ve Streamlit Arayüz Yönetimi.
@details Kullanıcıdan alınan görüntülerin adli bilişim ve bilgisayarlı görü algoritmalarıyla 
manipülasyon analizini yapan web arayüz modülü.
"""

import streamlit as st
import cv2
import numpy as np
from utils.orb_detector import detect_orb_features
from utils.ela import generate_ela_image, calculate_ela_score
from utils.sift_detector import detect_sift_features
from utils.akaze_detector import detect_akaze_features
from ai_models.cnn_model import extract_cnn_features
from ai_models.lstm_model import process_lstm_sequence

def init_page_config():
    """!
    @brief Streamlit sayfa ayarlarını ve özel CSS tasarımlarını yükler.
    """
    st.set_page_config(
        page_title="PixelVerify-AI Pro",
        page_icon="🛡️",
        layout="wide"
    )

    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
        html, body, [class*="css"], .stMarkdown, p, h1, h2, h3, h4, h5, h6, label {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }
        .stApp { background-color: #f8fafc !important; }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 12px !important;
            padding: 18px !important;
            box-shadow: 0 4px 12px rgba(0,0,0,0.02) !important;
        }
        .card-heading {
            color: #0f172a !important;
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 12px;
            border-bottom: 2px solid #f1f5f9;
            padding-bottom: 6px;
        }
        [data-testid="stSidebar"] { background-color: #111827 !important; border-right: 1px solid #1f2937 !important; }
        [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: white !important; font-weight: 600 !important; }
        .filter-explain { background-color: #1f2937; color: #38bdf8; padding: 8px 12px; border-radius: 6px; font-size: 0.8rem; margin-top: -10px; margin-bottom: 15px; border-left: 3px solid #3b82f6; }
        .log-container { font-family: 'Fira Code', monospace !important; background-color: #0f172a !important; color: #34d399 !important; padding: 12px; border-radius: 8px; font-size: 0.8rem; line-height: 1.4; height: 110px; overflow-y: auto; }
        .info-row { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #f1f5f9; font-size: 0.85rem; }
        .info-label { color: #64748b; font-weight: 500; }
        .info-value { color: #0f172a; font-weight: 600; }
        .stButton>button { width: 100%; background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important; color: white !important; border: none !important; padding: 12px !important; border-radius: 8px !important; font-weight: 600 !important; font-size: 0.9rem !important; }
        </style>
    """, unsafe_allow_html=True)

def render_header():
    """!
    @brief Uygulama başlık ve alt başlık bileşenlerini ekrana basar.
    """
    st.markdown('<h1 style="text-align:center; color:#0f172a; font-size:2.2rem; font-weight:800;">🛡️ PIXELVERIFY-AI PRO</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center; color:#64748b; margin-bottom:25px; font-size:0.95rem;">Gerçek Zamanlı Fotoğraf Analiz ve Doğrulama Konsolu</p>', unsafe_allow_html=True)

def run_analysis(image, algorithm_name, tolerance_val):
    """!
    @brief Seçilen algoritmaya göre görüntüyü analiz eder ve skor döndürür.
    @param image OpenCV formatındaki kaynak görüntü.
    @param algorithm_name Arayüzden seçilen algoritmanın string adı.
    @param tolerance_val Eşleşme hassasiyeti slider değeri.
    @return tuple (işlenmiş_görsel, görsel_skoru, ela_görseli, ela_skoru)
    """
    # Her durumda temel ELA analizini önden gerçekleştiriyoruz
    ela_img = generate_ela_image(image)
    ela_score = calculate_ela_score(ela_img)
    
    # Varsayılan geri dönüş değerleri
    processed_img = image.copy()
    algo_score = 100

    # Algoritma Seçim Kontrolleri (User Story 2 & User Story 3)
    if algorithm_name == "ORB Analizi":
        # İleride tolerance_val parametresini de detector fonksiyonuna geçirerek slider'ı aktif edebilirsin.
        processed_img, feature_count = detect_orb_features(image, tolerance_val)
        height, width = image.shape[:2]
        feature_density = feature_count / (height * width)
        algo_score = 95 if feature_density > 0.0015 else (80 if feature_density > 0.0010 else 50)
        
    elif algorithm_name == "SIFT Algoritması":
       processed_img, feature_count = detect_sift_features(image, tolerance_val)
       height, width = image.shape[:2]
       feature_density = feature_count / (height * width)
       # SIFT için yoğunluk skorlaması
       algo_score = 90 if feature_density > 0.0020 else (75 if feature_density > 0.0010 else 50)
        
    elif algorithm_name == "AKAZE Analizi":
       processed_img, feature_count = detect_akaze_features(image, tolerance_val)
       height, width = image.shape[:2]
       feature_density = feature_count / (height * width)
       # AKAZE için yoğunluk skorlaması
       algo_score = 92 if feature_density > 0.0018 else (78 if feature_density > 0.0010 else 50)
        
    elif algorithm_name == "CNN + LSTM Yapay Zeka":
        # 1. Aşama: CNN ile uzamsal öznitelik haritası çıkarılır
        cnn_features, cnn_anomali_skoru = extract_cnn_features(image)

        # 2. Aşama: Çıkan harita LSTM ile dizisel bağlam testine sokulur
        lstm_anomali_skoru = process_lstm_sequence(cnn_features)

        # İki modelin hata/anomali skorlarının ortalamasını alıyoruz
        toplam_anomali_skoru = (cnn_anomali_skoru * 0.5) + (lstm_anomali_skoru * 0.5)

        # Anomali ne kadar yüksekse orijinallik o kadar düşüktür (Güvenli Sınır: 100 üzerinden)
        algo_score = max(0, 100 - int(toplam_anomali_skoru))

        # Arayüzde çıktı olarak gösterilmek üzere CNN öznitelik haritasını görselleştirilebilir formata getiriyoruz
        processed_img = cv2.normalize(cnn_features, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        processed_img = cv2.applyColorMap(processed_img, cv2.COLORMAP_JET)

    return processed_img, algo_score, ela_img, ela_score

def main():
    """!
    @brief Uygulamanın ana akış şemasını ve Streamlit render döngüsünü yönetir.
    """
    init_page_config()
    render_header()

    # --- SIDEBAR PANELİ ---
    with st.sidebar:
        st.markdown("<h3 style='margin-bottom:15px;'>⚙️ ANALİZ SEÇENEKLERİ</h3>", unsafe_allow_html=True)
        algoritma = st.selectbox("Kullanılacak Metot:", ["SIFT Algoritması", "AKAZE Analizi", "ORB Analizi", "CNN + LSTM Yapay Zeka"])
        st.markdown("<br><hr><br>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#ffffff;'>🎛️ GELİŞMİŞ FİLTRELER</h4>", unsafe_allow_html=True)
        tolerance = st.slider("Eşleşme Hassasiyeti", 0.30, 0.90, 0.60, step=0.05)
        st.markdown('<div class="filter-explain">💡 Piksel yoğunluğu ve doku analizi.</div>', unsafe_allow_html=True)

    # --- DOSYA YÜKLEME ALANI (User Story-1) ---
    with st.container(border=True):
        st.markdown('<div class="card-heading">📁 FOTOĞRAF SEÇİM VE YÜKLEME ALANI</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Fotoğraf seçin", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        file_name = uploaded_file.name
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        opencv_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        original_rgb = cv2.cvtColor(opencv_img, cv2.COLOR_BGR2RGB)

        col1, col2, col3 = st.columns([0.9, 1.1, 1.2])

        # --- SOL PANEL: Bilgiler & Sistem Logları ---
        with col1:
            with st.container(border=True):
                st.markdown('<div class="card-heading">🔍 Fotoğraf Bilgileri</div>', unsafe_allow_html=True)
                st.markdown(f"""
                    <div class="info-row"><span class="info-label">Görsel Adı</span><span class="info-value">{file_name[:14]}</span></div>
                    <div class="info-row"><span class="info-label">Boyutlar</span><span class="info-value">{opencv_img.shape[1]}x{opencv_img.shape[0]}</span></div>
                    <div class="info-row"><span class="info-label">Algoritma</span><span class="info-value">{algoritma[:12]}</span></div>
                """, unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                analiz_baslat = st.button("⚡ ANALİZİ BAŞLAT")

            st.markdown("<br>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown('<div class="card-heading">🖥️ İşlem Adımları</div>', unsafe_allow_html=True)
                if analiz_baslat:
                    st.markdown(f'<div class="log-container">[BAŞLADI] Tetiklendi...<br>[BİLGİ] {algoritma[:10]} motoru aktif.<br>[BAŞARILI] Bitti.</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="log-container">[BEKLEMEDE] Emir bekleniyor...</div>', unsafe_allow_html=True)

        # --- ORTA PANEL: Orijinal Önizleme ---
        with col2:
            with st.container(border=True):
                st.markdown('<div class="card-heading">📸 İnceleme Altındaki Fotoğraf</div>', unsafe_allow_html=True)
                st.image(original_rgb, use_container_width=True)

        # --- SAĞ PANEL: Sonuç Çıktıları ---
        with col3:
            with st.container(border=True):
                st.markdown('<div class="card-heading">📊 Analiz Sonuçları</div>', unsafe_allow_html=True)
                
                if analiz_baslat:
                    # Dinamik Analiz Motorunun Çağrılması
                    proc_img, algo_score, ela_res, ela_score = run_analysis(opencv_img, algoritma, tolerance)
                    
                    # Birleşik Nihai Skor Hesabı (Doğallık Oranı)
                    originality_score = int((ela_score * 0.5) + (algo_score * 0.5))
                    manipulation_score = 100 - originality_score
                    
                    # Genel Durum Mesajı Belirleme
                    msg = "Orijinal / Temiz" if originality_score >= 70 else "Şüpheli / Oynanmış"

                    if originality_score < 70:
                        st.error(f"⚠️ Manipülasyon Şüphesi! (Şüphe: %{manipulation_score})")
                    else:
                        st.success(f"✅ Görüntü Doğal Görünüyor. (Doğallık: %{originality_score})")

                    # --- KUTULARIN ALT ALTA SIKIŞMASINI ÖNLEYEN YENİ METRİK TASARIMI ---
                    st.markdown(f"""
                        <div style="display: flex; justify-content: space-between; gap: 10px; margin-bottom: 15px;">
                            <div style="flex: 1; background-color: #f1f5f9; padding: 12px; border-radius: 8px; border-left: 4px solid #10b981; text-align: center;">
                                <div style="font-size: 0.8rem; color: #475569; font-weight: 600;">🍃 Doğallık Oranı</div>
                                <div style="font-size: 1.4rem; color: #0f172a; font-weight: 700;">%{originality_score}</div>
                            </div>
                            <div style="flex: 1; background-color: #f1f5f9; padding: 12px; border-radius: 8px; border-left: 4px solid #ef4444; text-align: center;">
                                <div style="font-size: 0.8rem; color: #475569; font-weight: 600;">🚨 Şüphe Oranı</div>
                                <div style="font-size: 1.4rem; color: #0f172a; font-weight: 700;">%{manipulation_score}</div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

                    # Görsel çıktıların gösterimi
                    if algoritma in ["ORB Analizi", "SIFT Algoritması", "AKAZE Analizi"]:
                        st.image(cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB), caption=f"{algoritma} Öznitelik Analizi", use_container_width=True)
                    
                    st.image(ela_res, caption="ELA Hata Haritası", use_container_width=True)

                    # Rapor İndirme Butonu
                    pdf_content = f"PixelVerify-AI Raporu\nDosya: {file_name}\nMetot: {algoritma}\nDoğallık: %{originality_score}\nŞüphe: %{manipulation_score}\nDurum: {msg}"
                    st.download_button(label="📥 RAPORU İNDİR (.TXT)", data=pdf_content, file_name="analiz_raporu.txt", mime="text/plain")
                else:
                    st.info("Fotoğraf seçip 'ANALİZİ BAŞLAT' butonuna basın.")
    else:
        with st.container(border=True):
            st.markdown('<div style="text-align:center; color:#94a3b8; padding:20px;">🔬 Başlamak için bir fotoğraf yükleyin.</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()