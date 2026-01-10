import os
import librosa
import numpy as np

def extract_mfcc(file_path, n_mfcc=40):
    y, sr = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc, axis=1)

def load_audio_features(audio_dir):
    features = []
    filenames = []

    for file in os.listdir(audio_dir):
        if file.endswith(".wav"):
            path = os.path.join(audio_dir, file)
            mfcc = extract_mfcc(path)
            features.append(mfcc)
            filenames.append(file)

    return np.array(features), filenames
