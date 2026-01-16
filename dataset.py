import torch
from torch.utils.data import Dataset

class VibrationSTFTDataset(Dataset):
    def __init__(self, df, n_fft=N_FFT, hop_length=HOP, normalize=True):
        self.segments = df["segment"].values
        self.labels   = df["label"].values
        self.normalize = normalize

        self.n_fft = n_fft
        self.hop_length = hop_length

        # Tạo window HANN chuẩn (dùng lại cho mọi stft → nhanh hơn)
        self.window = torch.hann_window(n_fft)

        # Mapping label → index
        unique_labels = sorted(list(set(self.labels)))
        self.label2idx = {lb: i for i, lb in enumerate(unique_labels)}
        self.idx2label = {i: lb for lb, i in self.label2idx.items()}

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        # ====== Load waveform ======
        x = torch.tensor(self.segments[idx], dtype=torch.float32)

        # ====== Normalize waveform ======
        if self.normalize:
            x = (x - x.mean()) / (x.std() + 1e-8)

        # ====== STFT mới (return_complex=True) ======
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
            center=True #thêm padding
        )

        # ====== Magnitude ======
        spec = torch.abs(spec)  # [freq, time]

        # ====== Chuẩn hóa spectrogram để phù hợp ViT / CNN ======
        spec = (spec - spec.mean()) / (spec.std() + 1e-8)

        # ====== Thêm channel dimension ======
        spec = spec.unsqueeze(0)  # shape: [1, freq, time]

        # ====== Label ======
        y = torch.tensor(self.label2idx[self.labels[idx]], dtype=torch.long)

        return spec, y
