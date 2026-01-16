def get_label(fname):
    f = fname.lower()
    if "normal" in f: return "Normal"
    if "misalign" in f: return "Misalign"
    if "unbalance" in f: return "Unbalance"
    if "bpfo" in f: return "BPFO"
    if "bpfi" in f: return "BPFI"
    raise ValueError(f"Không nhận diện được nhãn: {fname}")
def load_csv_signal(path):
    df = pd.read_csv(path, header=None)
    return df.iloc[:, 0].values.astype(float)
def split_signal(signal, seg_len, overlap):
    step = seg_len - overlap
    segments = []

    for start in range(0, len(signal) - seg_len + 1, step):
        segments.append(signal[start:start + seg_len])

    return segments