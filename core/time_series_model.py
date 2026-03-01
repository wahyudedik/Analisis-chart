import torch
import torch.nn as nn
import numpy as np
import logging

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

class TimeSeriesAnalyzer:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = 1  # Assuming univariate time series (price)
        self.hidden_size = self.config['models']['lstm_hidden_size']
        self.num_layers = self.config['models']['lstm_layers']
        self.output_size = 1
        
        self.model = LSTMModel(self.input_size, self.hidden_size, self.num_layers, self.output_size).to(self.device)
        self.logger.info(f"Initialized LSTM model on {self.device}")

    def predict_next_price(self, sequence):
        """Predicts the next price point based on a sequence of historical prices."""
        self.model.eval()
        with torch.no_grad():
            sequence_tensor = torch.FloatTensor(sequence).view(1, -1, self.input_size).to(self.device)
            prediction = self.model(sequence_tensor)
            return prediction.item()

    def train_model(self, data_loader, criterion, optimizer, epochs):
        """Trains the LSTM model."""
        self.model.train()
        for epoch in range(epochs):
            for i, (sequences, targets) in enumerate(data_loader):
                sequences = sequences.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(sequences)
                loss = criterion(outputs, targets)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
            if (epoch+1) % 10 == 0:
                self.logger.info(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
