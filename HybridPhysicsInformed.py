

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import chirp, welch, butter, filtfilt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import warnings
import copy
import time

warnings.filterwarnings('ignore')

output_dir = 'figures_final'
os.makedirs(output_dir, exist_ok=True)

seeds = [42, 123, 456]

fs = 1000.0
seq_len = 500
window = 20

n_train = 1000
n_val = 200
n_test = 400

batch_size = 32
epochs = 70
learning_rate = 1e-3
patience = 15

lpf_cutoff = 300  

colors = {
    'Kalman': '#009988',
    'ARX': '#0077BB',
    'LPF': '#44AA99',
    'MLP': '#33BBEE',
    'CNN': '#EE7733',
    'LSTM': '#CC3311',
    'Hybrid-LPF-CNN': '#AA3377',
    'Clean': '#111111',
    'Distorted': '#888888',
}


def colored_noise(n, alpha=1.0, std=0.01):

    freq = np.fft.rfftfreq(n, d=1.0/fs)
    freq[0] = freq[1]

    spectrum = (1.0 / freq ** (alpha/2.0)) * np.exp(
        1j * np.random.uniform(0, 2*np.pi, len(freq))
    )

    signal = np.fft.irfft(spectrum, n=n)

    return (signal * std / (signal.std() + 1e-10)).astype(np.float32)


class MEMSSensor:

    def __init__(self, sat=0.9, dz=0.02, hw=0.02, noise_std=0.01, noise_alpha=1.0):
        self.sat = sat
        self.dz = dz
        self.hw = hw
        self.noise_std = noise_std
        self.noise_alpha = noise_alpha

    def transform(self, x):
        x = x.copy().astype(np.float64)

        x = np.where(np.abs(x) < self.dz, 0.0, x - np.sign(x) * self.dz)

        out = np.zeros_like(x)
        prev = 0.0
        hw2 = self.hw / 2.0

        for i in range(len(x)):
            if x[i] > prev + hw2:
                out[i] = x[i] - hw2
            elif x[i] < prev - hw2:
                out[i] = x[i] + hw2
            else:
                out[i] = prev
            prev = out[i]

        out = self.sat * np.tanh(out / self.sat)

        out += colored_noise(len(out), self.noise_alpha, self.noise_std)
        out += np.random.normal(0, self.noise_std * 0.5, len(out))

        return out.astype(np.float32)


def produce_vibration_signal():


    signal_type = np.random.choice(
        ['multisine', 'chirp', 'damped', 'combo'],
        p=[0.50, 0.20, 0.15, 0.15]
    )

    if signal_type == 'multisine':
        n_components = np.random.randint(2, 6)
        signal = 0.0
        for _ in range(n_components):
            amp = np.random.uniform(0.1, 1.0)
            freq = np.random.uniform(5, 450)
            phase = np.random.uniform(0, 2*np.pi)
            signal += amp * np.sin(2*np.pi*freq*t + phase)

    elif signal_type == 'chirp':
        f0 = np.random.uniform(5, 50)
        f1 = np.random.uniform(100, 450)
        signal = chirp(t, f0=f0, f1=f1, t1=t[-1])

    elif signal_type == 'damped':
        fn = np.random.uniform(10, 300)
        zeta = np.random.uniform(0.01, 0.20)
        signal = np.exp(-zeta * 2*np.pi*fn*t) * np.sin(
            2*np.pi*fn*np.sqrt(1-zeta**2)*t
        )

    else:
        signal = 0.0
        for _ in range(np.random.randint(1, 3)):
            amp = np.random.uniform(0.1, 0.8)
            freq = np.random.uniform(5, 200)
            phase = np.random.uniform(0, 2*np.pi)
            signal += amp * np.sin(2*np.pi*freq*t + phase)

        fn = np.random.uniform(20, 200)
        zeta = np.random.uniform(0.05, 0.15)
        signal += 0.4 * np.exp(-zeta * 2*np.pi*fn*t) * np.sin(
            2*np.pi*fn*np.sqrt(1-zeta**2)*t
        )

    amp_scale = np.random.uniform(0.3, 1.0)
    signal = amp_scale * signal / (np.abs(signal).max() + 1e-8)

    return signal.astype(np.float32)


def create_dataset(params, seed=42):
    np.random.seed(seed)

    sensor = MEMSSensor(
        sat=params['sat'],
        dz=params['dz'],
        hw=params['hw'],
        noise_std=params['noise_std'],
        noise_alpha=params['noise_alpha']
    )

    n_total = n_train + n_val + n_test

    clean = np.zeros((n_total, 1, seq_len), dtype=np.float32)
    distorted = np.zeros_like(clean)

    for i in range(n_total):
        clean_signal = produce_vibration_signal()
        clean[i, 0, :] = clean_signal
        distorted[i, 0, :] = sensor.transform(clean_signal)
    train_slice = slice(0, n_train)
    val_slice = slice(n_train, n_train + n_val)
    test_slice = slice(n_train + n_val, n_total)

    return {
        'tr_cl': clean[train_slice],
        'tr_di': distorted[train_slice],
        'va_cl': clean[val_slice],
        'va_di': distorted[val_slice],
        'te_cl': clean[test_slice],
        'te_di': distorted[test_slice],
    }


class EKF:

    def __init__(self, sat, dz, Q, R):
        self.sat = sat
        self.dz = dz
        self.Q = Q
        self.R = R

    def _h(self, x):
        if abs(x) < self.dz:
            return 0.0
        return float(self.sat * np.tanh((x - np.sign(x)*self.dz) / self.sat))

    def _H(self, x):
        if abs(x) < self.dz:
            return 0.0
        th = np.tanh((x - np.sign(x)*self.dz) / self.sat)
        return float(1.0 - th**2)

    def filter(self, y):

        y = np.asarray(y, dtype=np.float64).ravel()
        n = len(y)
        xh = np.zeros(n, dtype=np.float64)

        x = float(y[0])
        P = 1.0

        for k in range(n):
            xp = x
            Pp = P + self.Q

            H = self._H(xp)
            S = H * Pp * H + self.R
            K = Pp * H / (S + 1e-14)
            x = xp + K * (float(y[k]) - self._h(xp))
            P = max((1.0 - K*H) * Pp, 1e-12)

            xh[k] = x

        return xh.astype(np.float32)

    def filter_batch(self, data):
        out = np.zeros_like(data)
        for i in range(data.shape[0]):
            out[i, 0, :] = self.filter(data[i, 0, :])
        return out



#ARX Model (FIR with Ridge Regularisation)

class ARX:
    def __init__(self, w=window, alpha=1e-2):
        self.w = w
        self.alpha = alpha
        self.coef = None

    def fit(self, clean, distorted):
        X_list = []
        y_list = []

        for i in range(clean.shape[0]):
            c_seq = clean[i, 0, :]
            d_seq = distorted[i, 0, :]

            for t in range(self.w, seq_len):
                X_list.append(d_seq[t-self.w:t])
                y_list.append(c_seq[t])

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
        XTX = X.T @ X
        XTy = X.T @ y
        reg = self.alpha * np.eye(XTX.shape[0])
        self.coef = np.linalg.solve(XTX + reg, XTy)

        return self

    def predict(self, distorted):
        if self.coef is None:
            raise ValueError("Model not fitted yet.")

        w = self.w
        d = distorted[0, :]
        pred = np.zeros_like(d)

        for t in range(w, len(pred)):
            pred[t] = np.dot(d[t-w:t], self.coef)

        return pred[np.newaxis, :]

    def predict_batch(self, distorted):
        out = np.zeros_like(distorted)
        for i in range(distorted.shape[0]):
            out[i, 0, :] = self.predict(distorted[i:i+1, 0, :])
        return out



# Low-Pass Filter

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

# Neural Network Models

class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = dilation * (kernel_size // 2)

        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size,
                      padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size,
                      padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class MLP(nn.Module):
    def __init__(self, input_dim=window):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CNN(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, 7, padding=3),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
        )

        self.body = nn.Sequential(
            ResidualBlock(hidden_channels, 3, 1),
            ResidualBlock(hidden_channels, 3, 2),
            ResidualBlock(hidden_channels, 5, 1),
            ResidualBlock(hidden_channels, 3, 4),
        )

        self.head = nn.Sequential(
            nn.Conv1d(hidden_channels, 8, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(8, 1, 1),
        )

        self.skip = nn.Conv1d(in_channels, 1, 1) if in_channels > 1 else None
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        skip = self.skip(x) if self.skip is not None else x
        h = self.stem(x)
        h = self.body(h)
        h = self.head(h)
        return skip + torch.sigmoid(self.alpha) * (h - skip)


class LSTM(nn.Module):
    def __init__(self, in_channels=1, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden_size, 1,
                            batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size*2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.skip = nn.Linear(in_channels, 1) if in_channels > 1 else None
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        xp = x.permute(0, 2, 1)

        skip = self.skip(xp).permute(0, 2, 1) if self.skip is not None else x

        out, _ = self.lstm(xp)
        out = self.proj(out).permute(0, 2, 1)

        return skip + torch.sigmoid(self.alpha) * (out - skip)


class HybridLPFCNN(nn.Module):
    def __init__(self, hidden_channels=16):
        super().__init__()

        def encoder():
            return nn.Sequential(
                nn.Conv1d(1, hidden_channels, 7, padding=3),
                nn.BatchNorm1d(hidden_channels),
                nn.GELU(),
                ResidualBlock(hidden_channels, 5, 1),
                ResidualBlock(hidden_channels, 3, 2),
            )

        self.enc_raw = encoder()
        self.enc_lpf = encoder()

        self.gate = nn.Sequential(
            nn.Conv1d(hidden_channels*2, hidden_channels, 1),
            nn.GELU(),
            nn.Conv1d(hidden_channels, 1, 1),
            nn.Sigmoid(),
        )

        self.refine = nn.Sequential(
            ResidualBlock(hidden_channels*2, 5, 1),
            ResidualBlock(hidden_channels*2, 3, 2),
            ResidualBlock(hidden_channels*2, 3, 1),
            nn.Conv1d(hidden_channels*2, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_channels, 1, 1),
        )

        self.blend = nn.Parameter(torch.tensor(-1.0))

    def forward(self, x):
        raw = x[:, 0:1, :]
        lpf = x[:, 1:2, :]

        fr = self.enc_raw(raw)
        fl = self.enc_lpf(lpf)

        fc = torch.cat([fr, fl], dim=1)
        g = self.gate(fc)

        fused = torch.cat([fr, g * fl], dim=1)
        out = self.refine(fused)

        return lpf + torch.sigmoid(self.blend) * (out - lpf)

class EarlyStopping:
    def __init__(self, patience=patience):
        self.patience = patience
        self.best = float('inf')
        self.counter = 0
        self.best_state = None

    def __call__(self, val_loss, model):
        if val_loss < self.best - 1e-8:
            self.best = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def train_model(model, train_loader, val_loader, epochs=epochs,
                lr=learning_rate, device='cpu', name=''):
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                      eta_min=lr*0.02)
    early_stopping = EarlyStopping()

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item() * xb.size(0)

        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                loss = criterion(model(xb), yb)
                val_loss += loss.item() * xb.size(0)

        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        scheduler.step()

        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(f'    [{name:20s}] ep{epoch+1:3d}  tr={epoch_loss:.5f}  va={val_loss:.5f}')

        if early_stopping(val_loss, model):
            print(f'    [{name:20s}] early-stop ep{epoch+1}')
            break

    if early_stopping.best_state is not None:
        model.load_state_dict(early_stopping.best_state)

    return train_losses, val_losses


def compute_metrics(true, pred, trim=8):
    t = true[:, :, trim:-trim].ravel()
    p = pred[:, :, trim:-trim].ravel()

    rmse = float(np.sqrt(np.mean((t - p)**2)))
    nrmse = float(100.0 * rmse / (t.max() - t.min() + 1e-8))
    r2 = float(1.0 - np.sum((t - p)**2) / (np.sum((t - np.mean(t))**2) + 1e-12))
    mae = float(np.mean(np.abs(t - p)))

    return {'RMSE': rmse, 'NRMSE': nrmse, 'R2': r2, 'MAE': mae}


def prepare_mlp_data(clean, distorted, stride=5):

    X = []
    y = []

    for i in range(clean.shape[0]):
        c = clean[i, 0, :]
        d = distorted[i, 0, :]

        for t in range(window, seq_len, stride):
            X.append(d[t-window:t])
            y.append(c[t])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def mlp_predict_batch(model, clean_test, distorted_test, device):

    model.eval()
    out = distorted_test.copy()
    n_seq = distorted_test.shape[0]
    n_t = seq_len - window

    with torch.no_grad():
        for i in range(n_seq):
            d = distorted_test[i, 0, :]
            X = np.lib.stride_tricks.sliding_window_view(d, window)[:n_t]
            X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

            preds = model(X_tensor).cpu().numpy()
            out[i, 0, window:] = preds

    return out


# Visualization

def save_figure(fig, name):
    fig.savefig(f'{output_dir}/{name}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  \u2713  {name}')


def figure_sensor_model(params_a, params_b):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    t = np.linspace(0, seq_len/fs, seq_len, endpoint=False)

    for row_idx, (params, label) in enumerate([
        (params_a, 'Track A \u2014 Noise-Dominant'),
        (params_b, 'Track B \u2014 Nonlinear-Dominant')
    ]):
        sensor = MEMSSensor(
            sat=params['sat'], dz=params['dz'], hw=params['hw'],
            noise_std=params['noise_std'], noise_alpha=params['noise_alpha']
        )

        x_s = (0.8 * np.sin(2*np.pi*5*t)).astype(np.float32)
        np.random.seed(0)
        y_s = sensor.transform(x_s)

        t2 = np.linspace(0, 4, 4000, endpoint=False)
        x2 = np.sin(2*np.pi*1.2*t2).astype(np.float32)
        np.random.seed(0)
        y2 = sensor.transform(x2)
        ax = axes[row_idx, 0]
        ax.plot(x2[200:], x2[200:], 'k--', alpha=0.45, lw=1.2, label='Ideal')
        ax.scatter(x2[200:], y2[200:], s=1, alpha=0.22, color=colors['Hybrid-LPF-CNN'])
        ax.set_xlabel('Input (g)')
        ax.set_ylabel('Output (g)')
        ax.set_title(f'{label}\nI\u2013O Characteristic & Hysteresis', fontweight='bold')
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.05, 1.05)

        ax = axes[row_idx, 1]
        seg = slice(0, int(0.30*fs))
        ax.plot(t[seg], x_s[seg], color=colors['Clean'], lw=1.5, label='Clean')
        ax.plot(t[seg], y_s[seg], color=colors['Distorted'], lw=1.0, alpha=0.8, label='Distorted')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude (g)')
        ax.set_title('Time-Domain Response', fontweight='bold')
        ax.legend()

        ax = axes[row_idx, 2]
        f_clean, p_clean = welch(x_s, fs, nperseg=256)
        f_dist, p_dist = welch(y_s, fs, nperseg=256)
        ax.semilogy(f_clean, p_clean, color=colors['Clean'], lw=1.5, label='Clean')
        ax.semilogy(f_dist, p_dist, color=colors['Distorted'], lw=1.0, alpha=0.8, label='Distorted')
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('PSD (g\u00b2/Hz)')
        ax.set_title('Power Spectral Density', fontweight='bold')
        ax.legend()
        ax.set_xlim(0, fs//2)

    fig.suptitle('MEMS Sensor Nonlinearity Characterisation', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_figure(fig, 'fig01_sensor_model.png')


def figure_time_domain(clean, distorted, predictions, track_name, fig_id, idx=5):

    methods = list(predictions.keys())
    n_methods = len(methods)

    ncols = 3
    nrows = (n_methods + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 3.5))
    axes = axes.ravel()

    t = np.arange(seq_len) / fs
    seg = slice(0, int(0.30 * fs))

    for ax_idx, method_name in enumerate(methods):
        ax = axes[ax_idx]

        ax.fill_between(
            t[seg],
            clean[idx, 0, seg],
            distorted[idx, 0, seg],
            alpha=0.10,
            color=colors['Distorted']
        )

        ax.plot(t[seg], clean[idx, 0, seg], color=colors['Clean'], lw=1.5, label='Clean')
        ax.plot(t[seg], distorted[idx, 0, seg], color=colors['Distorted'], lw=0.8, alpha=0.55, label='Distorted')
        ax.plot(t[seg], predictions[method_name][idx, 0, seg],
                color=colors.get(method_name, '#E91E63'), lw=1.9, ls='--', label=method_name)

        metrics = compute_metrics(clean[[idx]], predictions[method_name][[idx]])
        ax.set_title(f'{method_name}   R²={metrics["R2"]:.4f}', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude (g)')
        ax.legend(fontsize=8)

    for ax_idx in range(n_methods, len(axes)):
        axes[ax_idx].set_visible(False)

    fig.suptitle(f'Time-Domain Signal Reconstruction — {track_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, f'fig{fig_id:02d}_time_{track_name}.png')


def figure_spectra(clean, distorted, predictions, track_name, fig_id, idx=5):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    groups = [
        ('Physics-informed', ['Kalman', 'ARX', 'LPF']),
        ('Deep & Hybrid', ['MLP', 'CNN', 'LSTM', 'Hybrid-LPF-CNN'])
    ]

    for ax_idx, (title, method_list) in enumerate(groups):
        ax = axes[ax_idx]

        f_clean, p_clean = welch(clean[idx, 0, :], fs, nperseg=256)
        ax.semilogy(f_clean, p_clean, color=colors['Clean'], lw=2.0, label='Clean', zorder=5)

        f_dist, p_dist = welch(distorted[idx, 0, :], fs, nperseg=256)
        ax.semilogy(f_dist, p_dist, color=colors['Distorted'], lw=1.0, alpha=0.5, label='Distorted')

        for method_name in method_list:
            if method_name in predictions:
                f_pred, p_pred = welch(predictions[method_name][idx, 0, :], fs, nperseg=256)
                ax.semilogy(f_pred, p_pred, color=colors.get(method_name, '#999'),
                           lw=1.5, label=method_name, alpha=0.88)

        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('PSD (g\u00b2/Hz)')
        ax.set_title(title, fontweight='bold')
        ax.legend(fontsize=8)
        ax.set_xlim(0, fs//2)

    fig.suptitle(f'Power Spectral Density \u2014 {track_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, f'fig{fig_id:02d}_spectra_{track_name}.png')


def figure_training_curves(histories, track_name, fig_id):
    method_names = list(histories.keys())
    n_methods = len(method_names)

    fig, axes = plt.subplots(1, n_methods, figsize=(4.5*n_methods, 4))
    if n_methods == 1:
        axes = [axes]

    for ax_idx, method_name in enumerate(method_names):
        ax = axes[ax_idx]
        train_loss, val_loss = histories[method_name]
        epochs_plot = np.arange(1, len(train_loss) + 1)

        ax.plot(epochs_plot, train_loss, color='#1565C0', lw=1.5, label='Train')
        ax.plot(epochs_plot, val_loss, color='#C62828', lw=1.5, ls='--', label='Validation')
        ax.set_title(method_name, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MSE Loss')
        ax.set_yscale('log')
        ax.legend()

    fig.suptitle(f'Training Convergence \u2014 {track_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, f'fig{fig_id:02d}_training_{track_name}.png')


def figure_metrics_bars(seeds_results):
    tracks = list(next(iter(seeds_results.values())).keys())
    methods = list(next(iter(next(iter(seeds_results.values())).values())).keys())

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    for col_idx, track in enumerate(tracks):
        for row_idx, metric in enumerate(['RMSE', 'R2']):
            ax = axes[row_idx, col_idx]

            means = []
            stds = []

            for method_name in methods:
                values = [seeds_results[seed][track][method_name][metric] for seed in seeds_results]
                means.append(np.mean(values))
                stds.append(np.std(values))

            bar_colors = [colors.get(m, '#888') for m in methods]
            bars = ax.bar(methods, means, yerr=stds, color=bar_colors,
                          alpha=0.85, capsize=5,
                          error_kw={'ecolor': '#222', 'lw': 1.5, 'capthick': 1.5})

            for bar, mu, sg in zip(bars, means, stds):
                delta = sg + (0.003 if metric == 'RMSE' else 0.006)
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + delta,
                       f'{mu:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

            label = 'RMSE (g)' if metric == 'RMSE' else 'R\u00b2 Score'
            ax.set_title(f'{label} \u2014 {track}', fontweight='bold')
            ax.set_ylabel(label)
            ax.tick_params(axis='x', rotation=35)

            if metric == 'R2':
                ax.set_ylim(max(0, min(means) - 0.15), 1.05)
                ax.axhline(1.0, color='k', ls=':', alpha=0.3, lw=1)

    fig.suptitle(f'Model Performance (Mean \u00b1 Std, N={len(seeds_results)} seeds)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, 'fig07_metrics_bars.png')


def figure_scatter(clean, predictions, track_name, fig_id):
    methods = list(predictions.keys())
    n_methods = len(methods)

    ncols = 3
    nrows = (n_methods + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 4.0))
    axes = axes.ravel()

    np.random.seed(0)

    for ax_idx, method_name in enumerate(methods):
        ax = axes[ax_idx]

        true_vals = clean[:, :, 8:-8].ravel()
        pred_vals = predictions[method_name][:, :, 8:-8].ravel()

        n_points = min(6000, len(true_vals))
        idx = np.random.choice(len(true_vals), n_points, replace=False)
        ts, ps = true_vals[idx], pred_vals[idx]

        r2 = 1 - np.sum((ts - ps)**2) / (np.sum((ts - np.mean(ts))**2) + 1e-12)
        rmse = np.sqrt(np.mean((ts - ps)**2))

        ax.scatter(ts, ps, alpha=0.12, s=5, color=colors.get(method_name, '#888'))
        ax.plot([-1.1, 1.1], [-1.1, 1.1], 'k--', lw=1.5)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect('equal')
        ax.set_xlabel('True (g)')
        ax.set_ylabel('Predicted (g)')
        ax.set_title(method_name, fontweight='bold')
        ax.text(0.05, 0.93, f'R²={r2:.4f}\nRMSE={rmse:.4f}',
                transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(boxstyle='round', fc='wheat', alpha=0.55))

    for ax_idx in range(n_methods, len(axes)):
        axes[ax_idx].set_visible(False)

    fig.suptitle(f'Predicted vs. True — {track_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, f'fig{fig_id:02d}_scatter_{track_name}.png')


def figure_hybrid_decomposition(clean, distorted, lpf_pred, predictions, track_name, fig_id, idx=5):
    t = np.arange(seq_len) / fs
    seg = slice(0, int(0.40*fs))

    fig, axes = plt.subplots(3, 1, figsize=(13, 11))

    ax = axes[0]
    ax.plot(t[seg], clean[idx, 0, seg], color=colors['Clean'], lw=1.8, label='Ground truth')
    ax.plot(t[seg], distorted[idx, 0, seg], color=colors['Distorted'], lw=0.8, alpha=0.5, label='Distorted input')
    ax.plot(t[seg], lpf_pred[idx, 0, seg], color=colors['LPF'], lw=1.5, ls='--', label='LPF baseline')
    if 'Hybrid-LPF-CNN' in predictions:
        ax.plot(t[seg], predictions['Hybrid-LPF-CNN'][idx, 0, seg],
                color=colors['Hybrid-LPF-CNN'], lw=2.0, ls='-.', label='Hybrid-LPF-CNN (proposed)')
    ax.set_ylabel('Amplitude (g)')
    ax.legend(ncol=2, fontsize=9)
    ax.set_title('Signal Reconstruction Comparison', fontweight='bold')

    ax = axes[1]
    lpf_error = lpf_pred[idx, 0, seg] - clean[idx, 0, seg]
    ax.plot(t[seg], lpf_error, color=colors['LPF'], lw=1.5, label='LPF error (residual nonlinearity)')
    if 'Hybrid-LPF-CNN' in predictions:
        cnn_correction = predictions['Hybrid-LPF-CNN'][idx, 0, seg] - lpf_pred[idx, 0, seg]
        ax.plot(t[seg], cnn_correction, color=colors['Hybrid-LPF-CNN'], lw=1.5,
                ls='--', label='CNN correction added by Hybrid')
    ax.axhline(0, color='k', lw=0.8, ls=':')
    ax.set_ylabel('Error / Correction (g)')
    ax.legend(fontsize=9)
    ax.set_title('LPF Residual vs. CNN Correction Term', fontweight='bold')

    ax = axes[2]
    for method_name, ls in [('LPF', '--'), ('CNN', '-.'), ('LSTM', ':'), ('Hybrid-LPF-CNN', '-')]:
        if method_name in predictions:
            error = predictions[method_name][idx, 0, seg] - clean[idx, 0, seg]
            rmse = np.sqrt(np.mean(error**2))
            ax.plot(t[seg], error, color=colors.get(method_name, '#888'),
                    lw=1.7, ls=ls, label=f'{method_name}   RMSE={rmse:.4f}')
    ax.axhline(0, color='k', lw=0.8, ls=':')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (g)')
    ax.set_title('Final Error vs. Ground Truth', fontweight='bold')
    ax.legend(fontsize=9)

    fig.suptitle(f'Hybrid Model Decomposition \u2014 {track_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, f'fig{fig_id:02d}_hybrid_{track_name}.png')


def figure_error_distribution(clean, predictions, track_name, fig_id, idx=5):
    t = np.arange(seq_len) / fs

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    for method_name, pred in predictions.items():
        ax.plot(t, pred[idx, 0, :] - clean[idx, 0, :],
                color=colors.get(method_name, '#888'), alpha=0.85, lw=1.3, label=method_name)
    ax.axhline(0, color='k', lw=1, ls=':')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (g)')
    ax.set_title('Reconstruction Error (single test signal)', fontweight='bold')
    ax.legend(fontsize=9)

    ax = axes[1]
    for method_name, pred in predictions.items():
        error = (pred[:, :, 8:-8] - clean[:, :, 8:-8]).ravel()
        ax.hist(error, bins=100, alpha=0.45, color=colors.get(method_name, '#888'),
                label=f'{method_name}  \u03c3={error.std():.4f}',
                density=True, histtype='stepfilled')
    ax.set_xlabel('Error (g)')
    ax.set_ylabel('Probability Density')
    ax.set_title('Error Distribution (all test samples)', fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_xlim(-0.55, 0.55)

    fig.suptitle(f'Error Analysis \u2014 {track_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, f'fig{fig_id:02d}_errordist_{track_name}.png')


def figure_boxplots(seeds_results, fig_id):
    tracks = list(next(iter(seeds_results.values())).keys())
    methods = list(next(iter(next(iter(seeds_results.values())).values())).keys())

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax_idx, track in enumerate(tracks):
        ax = axes[ax_idx]

        data = []
        for method_name in methods:
            values = [seeds_results[seed][track][method_name]['R2'] for seed in seeds_results]
            data.append(values)

        bp = ax.boxplot(data, patch_artist=True, notch=False,
                       medianprops=dict(color='black', lw=2.2),
                       whiskerprops=dict(lw=1.5), capprops=dict(lw=1.5))

        for patch, method_name in zip(bp['boxes'], methods):
            patch.set_facecolor(colors.get(method_name, '#888'))
            patch.set_alpha(0.75)

        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels(methods, rotation=32, ha='right')
        ax.set_ylabel('R\u00b2 Score')
        ax.set_title(f'R\u00b2 Distribution \u2014 {track}', fontweight='bold')

        y_min = max(0.0, min(min(d) for d in data) - 0.06)
        ax.set_ylim(y_min, 1.02)

    fig.suptitle(f'Statistical R\u00b2 Distribution (N={len(seeds_results)} seeds)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, f'fig{fig_id:02d}_boxplots.png')



def evaluate_hybrid_on_params(hybrid_model, params, device, num_samples=n_test):

    np.random.seed(0)
    data = create_dataset(params, seed=0)
    te_cl = data['te_cl'][:num_samples]
    te_di = data['te_di'][:num_samples]

    te_lpf = butter_lowpass_filter(te_di.reshape(-1, seq_len), lpf_cutoff, fs, order=4).reshape(te_di.shape)

    te_hybrid = np.concatenate([te_di, te_lpf], axis=1)

    hybrid_model.eval()
    with torch.no_grad():
        pred = hybrid_model(torch.tensor(te_hybrid, dtype=torch.float32).to(device)).cpu().numpy()

    metrics = compute_metrics(te_cl, pred)
    return metrics

# Main 
def main():
    start_time = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print('='*65)
    print('  Hybrid Nonlinear MEMS Vibration Sensor Model')
    print('  Physics priors: Kalman, ARX (FIR), LPF')
    print(f'  Device: {device}   |   Seeds: {seeds}')
    print('='*65)

    tracks = {
        'TrackA-Noise': {
            'sat': 0.97,
            'dz': 0.005,
            'hw': 0.006,
            'noise_std': 0.12,
            'noise_alpha': 1.0,
            'ekf_Q': 0.18,
            'ekf_R': 0.015,
        },
        'TrackB-Nonlinear': {
            'sat': 0.85,
            'dz': 0.030,
            'hw': 0.042,
            'noise_std': 0.007,
            'noise_alpha': 1.0,
            'ekf_Q': 0.020,
            'ekf_R': 5e-5,
        },
    }

    print('\n Sensor characterisation figure...')
    figure_sensor_model(tracks['TrackA-Noise'], tracks['TrackB-Nonlinear'])

    seeds_results = {}
    first_predictions = {tk: {} for tk in tracks}
    first_histories = {tk: {} for tk in tracks}
    first_data = {}

    trained_hybrid_models = {}

    for seed_idx, seed in enumerate(seeds):
        print(f'\n{"="*65}')
        print(f'  SEED {seed}  ({seed_idx+1}/{len(seeds)})')
        print('='*65)

        torch.manual_seed(seed)
        np.random.seed(seed)
        seeds_results[seed] = {}

        for track_name, params in tracks.items():
            print(f'\n  \u2500\u2500 {track_name} \u2500\u2500')

            data = create_dataset(params, seed=seed)
            tr_cl = data['tr_cl']
            tr_di = data['tr_di']
            va_cl = data['va_cl']
            va_di = data['va_di']
            te_cl = data['te_cl']
            te_di = data['te_di']

            print('  [Kalman] filtering ...')
            ekf = EKF(params['sat'], params['dz'], params['ekf_Q'], params['ekf_R'])
            tr_kalman = ekf.filter_batch(tr_di)
            va_kalman = ekf.filter_batch(va_di)
            te_kalman = ekf.filter_batch(te_di)

            print('  [ARX] fitting ...')
            arx = ARX(w=window, alpha=1e-2)
            arx.fit(tr_cl, tr_di)
            tr_arx = arx.predict_batch(tr_di)
            va_arx = arx.predict_batch(va_di)
            te_arx = arx.predict_batch(te_di)

            print('  [LPF] applying low-pass filter...')
            def apply_lpf(data):
                return butter_lowpass_filter(data.reshape(-1, seq_len), lpf_cutoff, fs, order=4).reshape(data.shape)
            tr_lpf = apply_lpf(tr_di)
            va_lpf = apply_lpf(va_di)
            te_lpf = apply_lpf(te_di)

            def make_loader(x, y, shuffle=True):
                return DataLoader(
                    TensorDataset(torch.tensor(x, dtype=torch.float32),
                                  torch.tensor(y, dtype=torch.float32)),
                    batch_size=batch_size, shuffle=shuffle
                )

            tr_loader = make_loader(tr_di, tr_cl)
            va_loader = make_loader(va_di, va_cl, shuffle=False)

            tr_hybrid = np.concatenate([tr_di, tr_lpf], axis=1)
            va_hybrid = np.concatenate([va_di, va_lpf], axis=1)
            te_hybrid = np.concatenate([te_di, te_lpf], axis=1)
            tr_hybrid_loader = make_loader(tr_hybrid, tr_cl)
            va_hybrid_loader = make_loader(va_hybrid, va_cl, shuffle=False)

            predictions = {}
            histories = {}

            predictions['Kalman'] = te_kalman.copy()
            predictions['ARX'] = te_arx.copy()
            predictions['LPF'] = te_lpf.copy()

            print('  [MLP] training ...')
            X_tr, y_tr = prepare_mlp_data(tr_cl, tr_di)
            X_va, y_va = prepare_mlp_data(va_cl, va_di)
            mlp_train = DataLoader(
                TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                              torch.tensor(y_tr, dtype=torch.float32)),
                batch_size=128, shuffle=True
            )
            mlp_val = DataLoader(
                TensorDataset(torch.tensor(X_va, dtype=torch.float32),
                              torch.tensor(y_va, dtype=torch.float32)),
                batch_size=128
            )
            mlp_model = MLP()
            h1, h2 = train_model(mlp_model, mlp_train, mlp_val, epochs=epochs,
                                 lr=learning_rate, device=device, name=f'MLP/{track_name[:6]}')
            histories['MLP'] = (h1, h2)
            predictions['MLP'] = mlp_predict_batch(mlp_model, te_cl, te_di, device)

            print('  [CNN] training ...')
            cnn_model = CNN(in_channels=1, hidden_channels=16)
            h1, h2 = train_model(cnn_model, tr_loader, va_loader, epochs=epochs,
                                 lr=learning_rate, device=device, name=f'CNN/{track_name[:6]}')
            histories['CNN'] = (h1, h2)
            cnn_model.eval()
            with torch.no_grad():
                predictions['CNN'] = cnn_model(torch.tensor(te_di, dtype=torch.float32).to(device)).cpu().numpy()

            print('  [LSTM] training ...')
            lstm_model = LSTM(in_channels=1, hidden_size=64)
            h1, h2 = train_model(lstm_model, tr_loader, va_loader, epochs=epochs,
                                 lr=learning_rate, device=device, name=f'LSTM/{track_name[:6]}')
            histories['LSTM'] = (h1, h2)
            lstm_model.eval()
            with torch.no_grad():
                predictions['LSTM'] = lstm_model(torch.tensor(te_di, dtype=torch.float32).to(device)).cpu().numpy()

            print('  [Hybrid-LPF-CNN] training ...')
            hybrid_model = HybridLPFCNN(hidden_channels=16)
            h1, h2 = train_model(hybrid_model, tr_hybrid_loader, va_hybrid_loader,
                                 epochs=epochs, lr=learning_rate,
                                 device=device, name=f'Hybrid/{track_name[:6]}')
            histories['Hybrid-LPF-CNN'] = (h1, h2)
            hybrid_model.eval()
            with torch.no_grad():
                predictions['Hybrid-LPF-CNN'] = hybrid_model(
                    torch.tensor(te_hybrid, dtype=torch.float32).to(device)
                ).cpu().numpy()

            if seed_idx == 0:
                trained_hybrid_models[track_name] = hybrid_model

            print(f'\n  {"\u2500"*57}')
            print(f'  Results \u2014 {track_name}  (seed={seed})')
            print(f'  {"Method":<18} {"RMSE":>8} {"NRMSE%":>8} {"R\u00b2":>8} {"MAE":>8}')
            print(f'  {"\u2500"*57}')

            metrics_dict = {}
            for method_name, pred in predictions.items():
                m = compute_metrics(te_cl, pred)
                metrics_dict[method_name] = m
                print(f'  {method_name:<18} {m["RMSE"]:>8.4f} {m["NRMSE"]:>7.2f}% '
                      f'{m["R2"]:>8.4f} {m["MAE"]:>8.4f}')
            print(f'  {"\u2500"*57}')

            seeds_results[seed][track_name] = metrics_dict

            if seed_idx == 0:
                first_predictions[track_name] = predictions.copy()
                first_histories[track_name] = histories.copy()
                first_data[track_name] = {
                    'te_cl': te_cl,
                    'te_di': te_di,
                    'te_lpf': te_lpf,
                }

    print(f'\n\n{"="*65}')
    print(f'AGGREGATE RESULTS  (mean \u00b1 std, N={len(seeds)} seeds)')
    print('='*65)

    for track_name in tracks:
        print(f'\n  {track_name}')
        for method_name in list(seeds_results[seeds[0]][track_name].keys()):
            r2_values = [seeds_results[s][track_name][method_name]['R2'] for s in seeds]
            rmse_values = [seeds_results[s][track_name][method_name]['RMSE'] for s in seeds]
            print(f'    {method_name:<18}: R\u00b2={np.mean(r2_values):.4f}\u00b1{np.std(r2_values):.4f}  '
                  f'RMSE={np.mean(rmse_values):.4f}\u00b1{np.std(rmse_values):.4f}')

    print('\n Figures visualiztion ...')

    fig_id = 2
    for track_name in tracks:
        d = first_data[track_name]
        p = first_predictions[track_name]
        figure_time_domain(d['te_cl'], d['te_di'], p, track_name, fig_id)
        fig_id += 1
        figure_spectra(d['te_cl'], d['te_di'], p, track_name, fig_id)
        fig_id += 1

    for track_name in tracks:
        figure_training_curves(first_histories[track_name], track_name, fig_id)
        fig_id += 1

    figure_metrics_bars(seeds_results)
    fig_id += 1

    for track_name in tracks:
        d = first_data[track_name]
        p = first_predictions[track_name]
        figure_scatter(d['te_cl'], p, track_name, fig_id)
        fig_id += 1
        figure_hybrid_decomposition(d['te_cl'], d['te_di'], d['te_lpf'], p, track_name, fig_id)
        fig_id += 1
        figure_error_distribution(d['te_cl'], p, track_name, fig_id)
        fig_id += 1

    figure_boxplots(seeds_results, fig_id)

    print('\n\n' + '='*65)
    print('Mixed and Random Perturbation Tests')
    print('='*65)

    if 'TrackB-Nonlinear' in trained_hybrid_models:
        hybrid_model_B = trained_hybrid_models['TrackB-Nonlinear']
        hybrid_model_B.to(device)

        mixed_params = {
            'sat': 0.91,
            'dz': 0.0175,
            'hw': 0.024,
            'noise_std': 0.0635,
            'noise_alpha': 1.0,
        }
        print('\n  Mixed-track test (intermediate parameters):')
        mixed_metrics = evaluate_hybrid_on_params(hybrid_model_B, mixed_params, device, num_samples=n_test)
        print(f'    R² = {mixed_metrics["R2"]:.4f}, RMSE = {mixed_metrics["RMSE"]:.4f} g')


        print('\n  Random perturbation test (50 draws):')
        r2_values = []
        rmse_values = []
        np.random.seed(0)
        n_draws = 50
        for draw in range(n_draws):
            sat = np.random.uniform(0.80, 0.95)
            dz = np.random.uniform(0.01, 0.05)
            hw = np.random.uniform(0.02, 0.06)
            noise_std = np.random.uniform(0.005, 0.10)
            rand_params = {
                'sat': sat,
                'dz': dz,
                'hw': hw,
                'noise_std': noise_std,
                'noise_alpha': 1.0,
            }
            metrics = evaluate_hybrid_on_params(hybrid_model_B, rand_params, device, num_samples=100)
            r2_values.append(metrics['R2'])
            rmse_values.append(metrics['RMSE'])

        r2_mean = np.mean(r2_values)
        r2_std = np.std(r2_values)
        r2_min = np.min(r2_values)
        r2_max = np.max(r2_values)
        rmse_mean = np.mean(rmse_values)
        rmse_std = np.std(rmse_values)

        print(f'    R² = {r2_mean:.4f} ± {r2_std:.4f}  (min={r2_min:.4f}, max={r2_max:.4f})')
        print(f'    RMSE = {rmse_mean:.4f} ± {rmse_std:.4f} g')

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.boxplot(r2_values, patch_artist=True,
                   boxprops=dict(facecolor=colors['Hybrid-LPF-CNN'], alpha=0.7),
                   medianprops=dict(color='black', lw=2))
        ax.set_ylabel('R² Score')
        ax.set_title('Random Parameter Perturbation (50 draws)', fontweight='bold')
        ax.set_xticklabels(['Hybrid-LPF-CNN'])
        ax.set_ylim(0.93, 1.01)
        ax.axhline(1.0, color='k', ls=':', alpha=0.3)
        ax.text(0.05, 0.05, f'mean={r2_mean:.4f}\nstd={r2_std:.4f}\nmin={r2_min:.4f}\nmax={r2_max:.4f}',
                transform=ax.transAxes, va='bottom', fontsize=10,
                bbox=dict(boxstyle='round', fc='white', alpha=0.8))
        plt.tight_layout()
        save_figure(fig, 'fig_random_perturbation_boxplot.png')

        with open(os.path.join(output_dir, 'results_2.txt'), 'w') as f:
            f.write('Mixed and Random Perturbation Test Results\n')
            f.write('='*50 + '\n')
            f.write(f'Mixed track (intermediate parameters): R² = {mixed_metrics["R2"]:.4f}, RMSE = {mixed_metrics["RMSE"]:.4f} g\n')
            f.write(f'Random perturbation (N={n_draws}): R² = {r2_mean:.4f} ± {r2_std:.4f}, RMSE = {rmse_mean:.4f} ± {rmse_std:.4f} g\n')
            f.write(f'  min R² = {r2_min:.4f}, max R² = {r2_max:.4f}\n')
        print(f'\n  Results saved to {output_dir}/mix and random')

    else:
        print('\n  Warning: Track B hybrid model not found.')


    elapsed = time.time() - start_time
    print(f'\n{"="*65}')
    print(f'All figures saved to: {output_dir}/')
    print(f'Total runtime: {elapsed/60:.1f} min')
    print('='*65)


if __name__ == '__main__':
    main()

