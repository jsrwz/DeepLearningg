import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from model import LSTMModel, GRUModel, BiLSTMModel, CNNLSTMModel
import os

# Rastgelelik kontrolü
torch.manual_seed(42)
np.random.seed(42)

class AirPollutionPredictor:
    def __init__(self, model_type='LSTM', seq_length=24):
        """
        model_type: 'LSTM', 'GRU', 'BiLSTM', veya 'CNN-LSTM'
        seq_length: Kaç saatlik geçmiş veri kullanılacak
        """
        self.model_type = model_type
        self.seq_length = seq_length
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Cihaz: {self.device}")
        
    def load_and_prepare_data(self, file_path='beijing_pm25_data.csv'):
        """
        Veri setini yükler ve hazırlar.
        Eğer veri seti yoksa, sentetik veri üretir.
        """
        if os.path.exists(file_path):
            print(f"Veri seti yükleniyor: {file_path}")
            df = pd.read_csv(file_path)
        else:
            print("Veri seti bulunamadı, sentetik veri üretiliyor...")
            df = self.generate_synthetic_data()
            df.to_csv('synthetic_pm25_data.csv', index=False)
            
        # Eksik değerleri doldur
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # Özellikler ve hedef
        features = ['pm2.5', 'DEWP', 'TEMP', 'PRES', 'Iws', 'Is']
        
        # Eğer bazı sütunlar yoksa, temel özellikleri kullan
        available_features = [f for f in features if f in df.columns]
        print(f"Kullanılan özellikler: {available_features}")
        
        X = df[available_features].values
        y = df['pm2.5'].values.reshape(-1, 1)
        
        return X, y
    
    def generate_synthetic_data(self, n_samples=10000):
        """
        Gerçekçi sentetik hava kirliliği verisi üretir
        """
        print("Sentetik veri üretiliyor...")
        hours = np.arange(n_samples)
        
        # PM2.5 - mevsimsel ve günlük paternler
        seasonal = 30 * np.sin(2 * np.pi * hours / (24 * 365)) + 50
        daily = 20 * np.sin(2 * np.pi * hours / 24)
        noise = np.random.normal(0, 15, n_samples)
        pm25 = np.maximum(seasonal + daily + noise, 0)
        
        # Çiğ noktası (DEWP)
        dewp = 5 * np.sin(2 * np.pi * hours / (24 * 365)) + np.random.normal(0, 5, n_samples)
        
        # Sıcaklık (TEMP)
        temp = 15 * np.sin(2 * np.pi * hours / (24 * 365)) + 10 + np.random.normal(0, 3, n_samples)
        
        # Basınç (PRES)
        pres = 1015 + 10 * np.sin(2 * np.pi * hours / (24 * 365)) + np.random.normal(0, 5, n_samples)
        
        # Rüzgar hızı (Iws)
        iws = np.abs(np.random.normal(10, 5, n_samples))
        
        # Kar yağışı (Is) - binary
        is_snow = (np.random.random(n_samples) > 0.95).astype(int)
        
        df = pd.DataFrame({
            'pm2.5': pm25,
            'DEWP': dewp,
            'TEMP': temp,
            'PRES': pres,
            'Iws': iws,
            'Is': is_snow
        })
        
        return df
    
    def create_sequences(self, X, y):
        """
        Zaman serisi verilerini sequence'lara dönüştürür
        """
        X_seq, y_seq = [], []
        
        for i in range(len(X) - self.seq_length):
            X_seq.append(X[i:i + self.seq_length])
            y_seq.append(y[i + self.seq_length])
            
        return np.array(X_seq), np.array(y_seq)
    
    def prepare_data(self, X, y, test_size=0.2, val_size=0.1):
        """
        Veriyi train, validation ve test setlerine böler
        """
        # Normalizasyon
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)
        
        # Sequence oluştur
        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled)
        
        # Train-test split
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X_seq, y_seq, test_size=test_size, shuffle=False
        )
        
        # Train-validation split
        val_samples = int(len(X_train_val) * val_size)
        X_train, X_val = X_train_val[:-val_samples], X_train_val[-val_samples:]
        y_train, y_val = y_train_val[:-val_samples], y_train_val[-val_samples:]
        
        # Tensor'lara dönüştür
        X_train = torch.FloatTensor(X_train).to(self.device)
        y_train = torch.FloatTensor(y_train).to(self.device)
        X_val = torch.FloatTensor(X_val).to(self.device)
        y_val = torch.FloatTensor(y_val).to(self.device)
        X_test = torch.FloatTensor(X_test).to(self.device)
        y_test = torch.FloatTensor(y_test).to(self.device)
        
        print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def create_model(self, input_size):
        """
        Seçilen model tipine göre model oluşturur
        """
        if self.model_type == 'LSTM':
            model = LSTMModel(input_size=input_size)
        elif self.model_type == 'GRU':
            model = GRUModel(input_size=input_size)
        elif self.model_type == 'BiLSTM':
            model = BiLSTMModel(input_size=input_size)
        elif self.model_type == 'CNN-LSTM':
            model = CNNLSTMModel(input_size=input_size)
        else:
            raise ValueError(f"Geçersiz model tipi: {self.model_type}")
            
        return model.to(self.device)
    
    def train(self, train_data, val_data, epochs=100, lr=0.001, patience=15):
        """
        Modeli eğitir
        """
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        input_size = X_train.shape[2]
        self.model = self.create_model(input_size)
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience_counter = 0
        
        print(f"\n{self.model_type} modeli eğitiliyor...")
        print(f"Model parametreleri: {sum(p.numel() for p in self.model.parameters())}")
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            optimizer.zero_grad()
            output = self.model(X_train)
            loss = criterion(output, y_train)
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_output = self.model(X_val)
                val_loss = criterion(val_output, y_val)
                val_losses.append(val_loss.item())
            
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # En iyi modeli kaydet
                torch.save(self.model.state_dict(), f'best_{self.model_type.lower()}_model.pth')
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\nErken durdurma: {epoch + 1}. epoch'ta")
                break
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}")
        
        # En iyi modeli yükle
        self.model.load_state_dict(torch.load(f'best_{self.model_type.lower()}_model.pth'))
        
        return train_losses, val_losses
    
    def evaluate(self, test_data):
        """
        Test setinde modeli değerlendirir
        """
        X_test, y_test = test_data
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_test)
        
        # CPU'ya taşı ve numpy'a dönüştür
        y_test_np = y_test.cpu().numpy()
        predictions_np = predictions.cpu().numpy()
        
        # Ters normalizasyon
        y_test_original = self.scaler_y.inverse_transform(y_test_np)
        predictions_original = self.scaler_y.inverse_transform(predictions_np)
        
        # Metrikler
        mse = mean_squared_error(y_test_original, predictions_original)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_original, predictions_original)
        r2 = r2_score(y_test_original, predictions_original)
        
        print(f"\n{self.model_type} Model Değerlendirme Sonuçları:")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"R² Score: {r2:.4f}")
        
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'predictions': predictions_original,
            'actual': y_test_original
        }
    
    def plot_results(self, train_losses, val_losses, results, save_path='results'):
        """
        Sonuçları görselleştirir
        """
        os.makedirs(save_path, exist_ok=True)
        
        # Loss grafiği
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{self.model_type} - Training History')
        plt.legend()
        plt.grid(True)
        
        # Tahmin grafiği
        plt.subplot(1, 2, 2)
        actual = results['actual'][:200].flatten()
        pred = results['predictions'][:200].flatten()
        plt.plot(actual, label='Gerçek', alpha=0.7)
        plt.plot(pred, label='Tahmin', alpha=0.7)
        plt.xlabel('Zaman')
        plt.ylabel('PM2.5 (μg/m³)')
        plt.title(f'{self.model_type} - Tahmin vs Gerçek (İlk 200 örnek)')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/{self.model_type.lower()}_results.png', dpi=300)
        plt.close()
        
        # Scatter plot
        plt.figure(figsize=(6, 6))
        plt.scatter(results['actual'], results['predictions'], alpha=0.5)
        plt.plot([results['actual'].min(), results['actual'].max()],
                 [results['actual'].min(), results['actual'].max()],
                 'r--', lw=2)
        plt.xlabel('Gerçek PM2.5 (μg/m³)')
        plt.ylabel('Tahmin Edilen PM2.5 (μg/m³)')
        plt.title(f'{self.model_type} - Scatter Plot')
        plt.grid(True)
        plt.savefig(f'{save_path}/{self.model_type.lower()}_scatter.png', dpi=300)
        plt.close()
        
        print(f"Grafikler '{save_path}' klasörüne kaydedildi.")


def main():
    """
    Ana fonksiyon - Tüm modelleri eğit ve karşılaştır
    """
    # Veri yükle
    print("="*60)
    print("HAVA KİRLİLİĞİ TAHMİN PROJESİ")
    print("="*60)
    
    predictor = AirPollutionPredictor()
    X, y = predictor.load_and_prepare_data()
    train_data, val_data, test_data = predictor.prepare_data(X, y)
    
    # Tüm modelleri test et
    model_types = ['LSTM', 'GRU', 'BiLSTM', 'CNN-LSTM']
    all_results = {}
    
    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"Model: {model_type}")
        print(f"{'='*60}")
        
        predictor = AirPollutionPredictor(model_type=model_type, seq_length=24)
        predictor.scaler_X = AirPollutionPredictor().scaler_X.fit(X)
        predictor.scaler_y = AirPollutionPredictor().scaler_y.fit(y)
        
        # Eğit
        train_losses, val_losses = predictor.train(train_data, val_data, epochs=100)
        
        # Değerlendir
        results = predictor.evaluate(test_data)
        all_results[model_type] = results
        
        # Görselleştir
        predictor.plot_results(train_losses, val_losses, results)
    
    # Karşılaştırma tablosu
    print(f"\n{'='*60}")
    print("MODEL KARŞILAŞTIRMASI")
    print(f"{'='*60}")
    print(f"{'Model':<15} {'RMSE':<10} {'MAE':<10} {'R² Score':<10}")
    print("-"*60)
    for model_type, results in all_results.items():
        print(f"{model_type:<15} {results['rmse']:<10.2f} {results['mae']:<10.2f} {results['r2']:<10.4f}")
    
    # En iyi model
    best_model = min(all_results.items(), key=lambda x: x[1]['rmse'])
    print(f"\nEn iyi model (RMSE'ye göre): {best_model[0]}")


if __name__ == "__main__":
    main()