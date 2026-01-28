import cv2
import librosa
import numpy as np


# =====================================================
# VIDEO FEATURE EXTRACTION (FOR LIVE IMAGE UPLOAD)
# =====================================================

def extract_video_features(img):
    """
    Extract handcrafted visual features from a single video frame.
    These features MUST match the type of features used during training.

    Parameters:
        img (numpy array): BGR image loaded using OpenCV

    Returns:
        list: 2D feature vector [[f1, f2, f3]]
    """

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Feature 1: Average brightness
    brightness = np.mean(gray)

    # Feature 2: Edge density using Canny Edge Detector
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.mean(edges)

    # Feature 3: Face count using Haar Cascade
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    face_count = len(faces)

    # Return features in 2D format for sklearn
    return [[brightness, edge_density, face_count]]


# =====================================================
# AUDIO FEATURE EXTRACTION (FOR LIVE AUDIO UPLOAD)
# =====================================================

def extract_audio_features(audio_path):
    """
    Extract handcrafted acoustic features from an audio file.
    These features MUST match the training feature format.

    Parameters:
        audio_path (str): Path to .wav audio file

    Returns:
        list: 2D feature vector [[f1, f2, f3, f4]]
    """

    # Load audio file at fixed sampling rate
    y, sr = librosa.load(audio_path, sr=16000)

    # Feature 1 & 2: MFCC mean and standard deviation
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc)
    mfcc_std = np.std(mfcc)

    # Feature 3: Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = np.mean(zcr)

    # Feature 4: Signal energy
    energy = np.mean(y ** 2)

    # Return features in 2D format for sklearn
    return [[mfcc_mean, mfcc_std, zcr_mean, energy]]
