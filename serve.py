import gradio as gr
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os
import json
from model import LSTMModel, GRUModel, BiLSTMModel, CNNLSTMModel

class PM25Predictor:
    def __init__(self, model_type='LSTM'):
        self.model_type = model_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.load_model()
        self.load_scalers()
        
    def load_model(self):
        """Model dosyasını yükler"""
        model_path = f'best_{self.model_type.lower()}_model.pth'
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")
        
        # Model oluştur
        input_size = 6  # pm2.5, DEWP, TEMP, PRES, Iws, Is
        
        if self.model_type == 'LSTM':
            self.model = LSTMModel(input_size=input_size)
        elif self.model_type == 'GRU':
            self.model = GRUModel(input_size=input_size)
        elif self.model_type == 'BiLSTM':
            self.model = BiLSTMModel(input_size=input_size)
        elif self.model_type == 'CNN-LSTM':
            self.model = CNNLSTMModel(input_size=input_size)
        
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
    def load_scalers(self):
        """Scaler parametrelerini yükler veya oluşturur"""
        # Örnek veri ile scaler'ları fit et
        # Gerçek uygulamada bu parametreler eğitim sırasında kaydedilmeli
        sample_X = np.array([[50, 0, 15, 1015, 10, 0]] * 100)
        sample_y = np.array([[50]] * 100)
        self.scaler_X.fit(sample_X)
        self.scaler_y.fit(sample_y)
        
    def predict(self, pm25_values, dewp_values, temp_values, pres_values, 
                wind_speed_values, snow_values):
        """
        Girilen değerleri kullanarak PM2.5 tahmini yapar
        """
        try:
            # Girdileri parse et
            pm25 = [float(x.strip()) for x in pm25_values.split(',')]
            dewp = [float(x.strip()) for x in dewp_values.split(',')]
            temp = [float(x.strip()) for x in temp_values.split(',')]
            pres = [float(x.strip()) for x in pres_values.split(',')]
            wind = [float(x.strip()) for x in wind_speed_values.split(',')]
            snow = [int(x.strip()) for x in snow_values.split(',')]
            
            # Uzunluk kontrolü
            if not all(len(x) == 24 for x in [pm25, dewp, temp, pres, wind, snow]):
                return "❌ Hata: Tüm özellikler için 24 değer girmelisiniz!"
            
            # Veri matrisi oluştur
            X = np.column_stack([pm25, dewp, temp, pres, wind, snow])
            
            # Normalize et
            X_scaled = self.scaler_X.transform(X)
            
            # Tensor'a dönüştür (batch_size=1, seq_len=24, features=6)
            X_tensor = torch.FloatTensor(X_scaled).unsqueeze(0).to(self.device)
            
            # Tahmin yap
            with torch.no_grad():
                prediction = self.model(X_tensor)
            
            # Ters normalize et
            prediction_value = self.scaler_y.inverse_transform(
                prediction.cpu().numpy()
            )[0, 0]
            
            # Hava kalitesi kategorisi
            category = self.get_air_quality_category(prediction_value)
            
            result = f"""
📊 **Tahmin Sonucu**

🔮 **Sonraki Saat PM2.5 Tahmini:** {prediction_value:.2f} μg/m³

{category}

📈 **Girilen Son Değer:** {pm25[-1]:.2f} μg/m³
📉 **Değişim:** {prediction_value - pm25[-1]:.2f} μg/m³

⚙️ **Kullanılan Model:** {self.model_type}
"""
            return result
            
        except ValueError as e:
            return f"❌ Hata: Geçersiz veri formatı! Lütfen sayısal değerler girin.\n{str(e)}"
        except Exception as e:
            return f"❌ Hata: {str(e)}"
    
    def get_air_quality_category(self, pm25):
        """PM2.5 değerine göre hava kalitesi kategorisi döndürür"""
        if pm25 <= 35:
            return "🟢 **Hava Kalitesi:** İyi (Güvenli)"
        elif pm25 <= 75:
            return "🟡 **Hava Kalitesi:** Orta (Hassas gruplar dikkatli olmalı)"
        elif pm25 <= 115:
            return "🟠 **Hava Kalitesi:** Hassas Gruplar için Sağlıksız"
        elif pm25 <= 150:
            return "🔴 **Hava Kalitesi:** Sağlıksız"
        elif pm25 <= 250:
            return "🟣 **Hava Kalitesi:** Çok Sağlıksız"
        else:
            return "🟤 **Hava Kalitesi:** Tehlikeli"


def create_interface():
    """Gradio arayüzü oluşturur"""
    
    # Model seçimi
    available_models = []
    for model_type in ['LSTM', 'GRU', 'BiLSTM', 'CNN-LSTM']:
        model_path = f'best_{model_type.lower()}_model.pth'
        if os.path.exists(model_path):
            available_models.append(model_type)
    
    if not available_models:
        raise FileNotFoundError("Hiçbir eğitilmiş model bulunamadı! Önce train.py'yi çalıştırın.")
    
    # Varsayılan model
    predictor = PM25Predictor(model_type=available_models[0])
    
    def predict_with_model(model_choice, pm25, dewp, temp, pres, wind, snow):
        predictor.model_type = model_choice
        predictor.load_model()
        return predictor.predict(pm25, dewp, temp, pres, wind, snow)
    
    # Örnek veriler
    example_data = [
        ["50,52,54,56,58,60,62,64,66,68,70,72,74,76,78,80,82,84,86,88,90,92,94,96",
         "-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18",
         "10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,24,23,22,21,20,19,18,17",
         "1015,1015,1016,1016,1016,1017,1017,1017,1018,1018,1018,1019,1019,1019,1020,1020,1020,1019,1019,1018,1018,1017,1017,1016",
         "5,6,7,8,9,10,11,12,13,14,15,14,13,12,11,10,9,8,7,6,5,4,3,2",
         "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"]
    ]
    
    # Arayüz
    with gr.Blocks(title="Hava Kirliliği Tahmin Sistemi", theme=gr.themes.Soft()) as interface:
        gr.Markdown(
            """
            # 🌍 Hava Kirliliği (PM2.5) Tahmin Sistemi
            
            Bu sistem, son 24 saatlik meteorolojik verileri kullanarak **sonraki saatteki PM2.5 seviyesini** tahmin eder.
            
            ### 📝 Kullanım Talimatları:
            - Her özellik için **virgülle ayrılmış 24 değer** girin
            - Değerler son 24 saati temsil eder (en eski → en yeni)
            - Tüm alanları doldurun
            
            ### 📊 Özellik Açıklamaları:
            - **PM2.5:** Partikül madde konsantrasyonu (μg/m³)
            - **DEWP:** Çiğ noktası sıcaklığı (°C)
            - **TEMP:** Hava sıcaklığı (°C)
            - **PRES:** Atmosferik basınç (hPa)
            - **Iws:** Rüzgar hızı (m/s)
            - **Is:** Kar yağışı (0: yok, 1: var)
            """
        )
        
        with gr.Row():
            model_selector = gr.Dropdown(
                choices=available_models,
                value=available_models[0],
                label="🤖 Model Seçimi",
                info="Tahmin için kullanılacak deep learning modelini seçin"
            )
        
        with gr.Row():
            with gr.Column():
                pm25_input = gr.Textbox(
                    label="PM2.5 (μg/m³)",
                    placeholder="50,52,54,...",
                    lines=2
                )
                dewp_input = gr.Textbox(
                    label="Çiğ Noktası - DEWP (°C)",
                    placeholder="-5,-4,-3,...",
                    lines=2
                )
                temp_input = gr.Textbox(
                    label="Sıcaklık - TEMP (°C)",
                    placeholder="10,11,12,...",
                    lines=2
                )
            
            with gr.Column():
                pres_input = gr.Textbox(
                    label="Basınç - PRES (hPa)",
                    placeholder="1015,1015,1016,...",
                    lines=2
                )
                wind_input = gr.Textbox(
                    label="Rüzgar Hızı - Iws (m/s)",
                    placeholder="5,6,7,...",
                    lines=2
                )
                snow_input = gr.Textbox(
                    label="Kar Yağışı - Is (0/1)",
                    placeholder="0,0,0,...",
                    lines=2
                )
        
        predict_btn = gr.Button("🔮 Tahmin Yap", variant="primary", size="lg")
        
        output = gr.Markdown(label="Sonuç")
        
        predict_btn.click(
            fn=predict_with_model,
            inputs=[model_selector, pm25_input, dewp_input, temp_input, 
                   pres_input, wind_input, snow_input],
            outputs=output
        )
        
        gr.Markdown("### 💡 Örnek Veri")
        gr.Examples(
            examples=example_data,
            inputs=[pm25_input, dewp_input, temp_input, pres_input, wind_input, snow_input],
        )
        
        gr.Markdown(
            """
            ---
            ### ℹ️ Bilgi
            
            **Hava Kalitesi İndeksi (PM2.5):**
            - 🟢 0-35: İyi
            - 🟡 36-75: Orta
            - 🟠 76-115: Hassas Gruplar için Sağlıksız
            - 🔴 116-150: Sağlıksız
            - 🟣 151-250: Çok Sağlıksız
            - 🟤 251+: Tehlikeli
            
            **Geliştirici:** Deep Learning Proje Ekibi | **Veri Kaynağı:** Beijing PM2.5 Dataset
            """
        )
    
    return interface


if __name__ == "__main__":
    interface = create_interface()
    interface.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860
    )