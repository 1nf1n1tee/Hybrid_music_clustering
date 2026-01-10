# src/dataset.py (Update)
import os
import librosa
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def extract_mfcc(file_path, n_mfcc=40):
    # Load with a specific duration to ensure consistency if needed, else default
    y, sr = librosa.load(file_path, sr=22050, duration=10) 
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc, axis=1)

def load_hybrid_data(audio_dir, lyrics_dir, n_text_features=50):
    audio_features = []
    lyrics_corpus = []
    filenames = []
    
    # 1. Align Audio and Lyrics files
    audio_files = sorted([f for f in os.listdir(audio_dir) if f.endswith('.wav')])
    
    for wav_file in audio_files:
        # Construct corresponding lyric path (assuming same basename)
        basename = os.path.splitext(wav_file)[0]
        txt_path = os.path.join(lyrics_dir, basename + ".txt")
        
        # Only proceed if both exist
        if os.path.exists(txt_path):
            # Extract Audio
            wav_path = os.path.join(audio_dir, wav_file)
            audio_features.append(extract_mfcc(wav_path))
            
            # Extract Lyrics
            with open(txt_path, 'r', encoding='utf-8') as f:
                text = f.read().replace('\n', ' ')
                lyrics_corpus.append(text)
                
            filenames.append(basename)
    
    # 2. Vectorize Lyrics (TF-IDF)
    vectorizer = TfidfVectorizer(max_features=n_text_features, stop_words='english')
    text_features = vectorizer.fit_transform(lyrics_corpus).toarray()
    
    # 3. Concatenate (Audio + Text)
    # Shape: (N_samples, 40 + 50)
    X_audio = np.array(audio_features)
    X_hybrid = np.hstack((X_audio, text_features))
    
    return X_hybrid, filenames, vectorizer
