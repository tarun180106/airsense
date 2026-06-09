import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

# Load data
df = pd.read_csv('data/bengaluru_features.csv', index_col=0, parse_dates=True)

# Use only key features for LSTM
lstm_features = [
    'PM2.5', 'NO2', 'CO', 'O3', 'NH3',
    'hour', 'day_of_week', 'month',
    'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_6h',
    'pm25_lag_24h', 'pm25_rolling_24h', 'pm25_std_24h'
]
target = 'PM2.5'

# Train/test split
split_date = '2019-01-01'
train_df = df[df.index < split_date][lstm_features]
test_df  = df[df.index >= split_date][lstm_features]

# Scale features
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_df)
test_scaled  = scaler.transform(test_df)

# Save scaler
joblib.dump(scaler, 'data/scaler.pkl')

# Create sequences
def create_sequences(data, seq_len=24):
    X, y = [], []
    target_idx = lstm_features.index('PM2.5')
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i, target_idx])
    return np.array(X), np.array(y)

SEQ_LEN = 24
X_train, y_train = create_sequences(train_scaled, SEQ_LEN)
X_test,  y_test  = create_sequences(test_scaled,  SEQ_LEN)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape:  {X_test.shape}")

# Dataset
class AirDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(AirDataset(X_train, y_train), batch_size=64, shuffle=False)
test_loader  = DataLoader(AirDataset(X_test,  y_test),  batch_size=64, shuffle=False)

# LSTM Model
class AirLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(AirLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc   = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze()

# Train
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

model = AirLSTM(input_size=len(lstm_features)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

EPOCHS = 20
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch+1) % 5 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} — Loss: {total_loss/len(train_loader):.4f}")

# Evaluate
model.eval()
preds, actuals = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        pred = model(X_batch)
        preds.extend(pred.cpu().numpy())
        actuals.extend(y_batch.numpy())

# Inverse scale PM2.5 only
def inverse_pm25(scaled_vals):
    dummy = np.zeros((len(scaled_vals), len(lstm_features)))
    dummy[:, 0] = scaled_vals
    return scaler.inverse_transform(dummy)[:, 0]

preds_actual   = inverse_pm25(np.array(preds))
actuals_actual = inverse_pm25(np.array(actuals))

mae  = mean_absolute_error(actuals_actual, preds_actual)
rmse = np.sqrt(mean_squared_error(actuals_actual, preds_actual))
mape = (abs((actuals_actual - preds_actual) / actuals_actual).mean()) * 100

print(f"\nLSTM Performance:")
print(f"MAE:  {mae:.2f} µg/m³")
print(f"RMSE: {rmse:.2f} µg/m³")
print(f"MAPE: {mape:.2f}%")

# Plot
plt.figure(figsize=(14, 4))
plt.plot(actuals_actual[:500], label='Actual', alpha=0.7)
plt.plot(preds_actual[:500],   label='Predicted', alpha=0.7)
plt.title('LSTM — Actual vs Predicted PM2.5')
plt.ylabel('PM2.5 (µg/m³)')
plt.legend()
plt.tight_layout()
plt.savefig('data/lstm_predictions.png')
plt.show()
plt.close()

# Save model
torch.save(model.state_dict(), 'data/lstm_model.pth')
print("\nLSTM model saved!")