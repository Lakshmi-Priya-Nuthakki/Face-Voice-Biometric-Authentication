#!/usr/bin/env python
# coding: utf-8

"""
CAP6101 Final Project – Multimodal Feature-Level Fusion (Face + Voice)
Author: <Your Name>
File: cap6101_project_final.py

Project modalities:
    - Face: Caltech Face Dataset 1999 (or any similar face dataset with folder-per-person structure)
    - Voice: AudioMNIST (or similar speaker-digit dataset with folder-per-speaker structure)

Folder structure expected:
    project_root/
        cap6101_project_final.py   <-- this file
        data/
            caltech_faces/
                user_01/
                    img1.jpg
                    img2.jpg
                    ...
                user_02/
                    ...
                ...
            audioMNIST/
                01/
                    0_01_0.wav
                    1_01_0.wav
                    ...
                02/
                    ...
                ...

You can change FACE_DATA_DIR and VOICE_DATA_DIR below to your actual paths.

----------------------------------------------------------------------
RESEARCH QUESTIONS (FEATURE-LEVEL FUSION)
----------------------------------------------------------------------

RQ1 – Effect of feature-level fusion weighting on performance
    Question:
        How do different weighting strategies when combining face and voice
        embeddings at the feature level influence authentication performance
        (Equal Error Rate, EER, and d′)?

    Hypothesis (2–3 lines):
        Giving more weight to either the face or voice embedding before
        feature-level fusion will shift the system’s performance toward the
        stronger modality. When face quality is high, increasing the
        face-embedding weight should reduce EER, while higher voice weight
        should help when face quality declines. Therefore, a balanced
        weighting is expected to outperform unweighted fusion.

RQ2 – Effect of separate vs joint normalization on feature-level fusion
    Question:
        How does normalizing face and voice embeddings separately versus
        jointly (after concatenation) influence authentication accuracy and EER?

    Hypothesis:
        Separately normalizing each modality’s embeddings prior to fusion is
        expected to improve authentication accuracy and reduce EER, because
        it preserves each modality’s internal scale and prevents one modality
        from dominating. Joint normalization after concatenation may mix
        scale disparities, weakening class separability and leading to higher
        EER.

This script implements:
    1. Data loading for face (Caltech) and voice (AudioMNIST) given user paths.
    2. Dataset alignment and user mapping (N = min(#face users, #voice users),
       random mapping, paired samples) as described in the CAP6101 project PDF.
    3. Simple feature extraction:
        - Face: grayscale, resize, flatten.
        - Voice: MFCC mean features.
    4. Feature-level fusion for RQ1 and RQ2:
        - RQ1: sweep w_face in [0.0, 0.1, ..., 1.0] with separate normalization.
        - RQ2: compare separate vs joint normalization with w_face = 0.5.
    5. Multi-class classifier:
        - One-vs-Rest KNN (k=5), same style as PPA3.
    6. Performance evaluation using PPA3-style Evaluator:
        - d-prime (d′)
        - Equal Error Rate (EER)
        - Score distribution plots
        - ROC curve
        - DET curve
    7. Results are summarized in results_summary.csv.

NOTE: This is a single-file implementation for submission, as required.
"""

# ======================
#   IMPORT LIBRARIES
# ======================

import os
import glob
import csv
import warnings

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import librosa
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier

warnings.filterwarnings("ignore")


# ======================
#   DATA PATHS (EDIT)
# ======================

# >>>>>>>>>>>> EDIT THESE TO YOUR OWN PATHS <<<<<<<<<<<<
FACE_DATA_DIR = r"C:/path/to/caltech_faces"   # e.g., "C:/Users/you/Downloads/caltech_faces"
VOICE_DATA_DIR = r"C:/path/to/audioMNIST"     # e.g., "C:/Users/you/Downloads/AudioMNIST"
# Make sure each has one subfolder per user/speaker


# ===========================================================
#               EVALUATION (From PPA3 – REQUIRED)
# ===========================================================
# This section implements the Evaluator class and separate_scores
# as provided in PPA3, so we are following the HW3 evaluation
# requirements exactly (EER, d-prime, ROC, DET, score distribution).

class Evaluator:
    """
    Evaluates biometric systems using genuine / impostor scores.
    Computes:
      - d-prime
      - EER (Equal Error Rate)
      - Score distribution histogram
      - DET and ROC curves

    This class is adapted from the PPA3 evaluator to satisfy the
    requirement of using the HW3 evaluation script.
    """

    def __init__(self, genuine_scores, impostor_scores, title="System"):
        # convert to numpy arrays
        self.genuine = np.array(genuine_scores, dtype=float)
        self.impostor = np.array(impostor_scores, dtype=float)
        self.title = title

        # threshold range for sweeping decision boundaries
        self.thresholds = np.linspace(-0.1, 1.1, 200)
        self.epsilon = 1e-12

    def d_prime(self):
        """Compute d-prime (separation between genuine and impostor distributions)."""
        mu_g = self.genuine.mean()
        mu_i = self.impostor.mean()
        var_g = self.genuine.var()
        var_i = self.impostor.var()
        return (mu_g - mu_i) / np.sqrt(0.5 * (var_g + var_i) + self.epsilon)

    def compute_rates(self):
        """
        Compute FPR, FNR, and TPR for a range of thresholds.
        Returns:
            FPR, FNR, TPR (as numpy arrays)
        """
        FPR, FNR, TPR = [], [], []
        for t in self.thresholds:
            fp = np.mean(self.impostor >= t)  # impostor accepted as genuine
            fn = np.mean(self.genuine < t)    # genuine rejected as impostor
            FPR.append(fp)
            FNR.append(fn)
            TPR.append(1 - fn)
        return np.array(FPR), np.array(FNR), np.array(TPR)

    def compute_eer(self, FPR, FNR):
        """
        Compute Equal Error Rate (EER) and threshold where FPR ~ FNR.
        """
        idx = np.argmin(np.abs(FPR - FNR))
        eer = 0.5 * (FPR[idx] + FNR[idx])
        thr = self.thresholds[idx]
        return eer, thr

    def plot_score_dist(self, out="score_distribution.png"):
        """
        Plot and save the score distribution for genuine and impostor scores.
        """
        plt.figure(figsize=(8, 6))
        bins = np.linspace(0, 1, 50)
        plt.hist(self.impostor, bins=bins, alpha=0.6, label="Impostor", density=True)
        plt.hist(self.genuine, bins=bins, alpha=0.6, label="Genuine", density=True)
        plt.xlabel("Score")
        plt.ylabel("Density")
        plt.title(f"Score Distribution\n{self.title}\nd' = {self.d_prime():.3f}")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(out, dpi=300)
        plt.close()

    def plot_roc(self, FPR, TPR, out="roc_curve.png"):
        """
        Plot and save ROC curve.
        """
        plt.figure(figsize=(7, 7))
        plt.plot(FPR, TPR, lw=2)
        plt.plot([0, 1], [0, 1], '--', color='gray')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve\n{self.title}")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(out, dpi=300)
        plt.close()

    def plot_det(self, FPR, FNR, out="det_curve.png"):
        """
        Plot and save DET curve.
        """
        eps = 1e-6  # avoid infinities
        fpr_nd = stats.norm.ppf(np.clip(FPR, eps, 1 - eps))
        fnr_nd = stats.norm.ppf(np.clip(FNR, eps, 1 - eps))

        plt.figure(figsize=(7, 7))
        plt.plot(fpr_nd, fnr_nd, lw=2)

        # Standard DET ticks
        ticks = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
        tick_locs = stats.norm.ppf(ticks)
        plt.xticks(tick_locs, ticks)
        plt.yticks(tick_locs, ticks)
        plt.xlabel("False Positive Rate")
        plt.ylabel("False Negative Rate")
        eer, _ = self.compute_eer(FPR, FNR)
        plt.title(f"DET Curve\n{self.title}\nEER = {eer:.4f}")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(out, dpi=300)
        plt.close()

    def evaluate(self, prefix=""):
        """
        Compute metrics and generate plots. Returns dict with d-prime and EER.
        """
        FPR, FNR, TPR = self.compute_rates()
        self.plot_score_dist(out=f"{prefix}score_distribution.png")
        self.plot_det(FPR, FNR, out=f"{prefix}det_curve.png")
        self.plot_roc(FPR, TPR, out=f"{prefix}roc_curve.png")
        eer, thr = self.compute_eer(FPR, FNR)
        return {
            "dprime": self.d_prime(),
            "eer": eer,
            "threshold": thr
        }


def separate_scores(prob, y_true, classes):
    """
    Separate genuine and impostor scores from classifier probability outputs.
    - prob   : (n_samples, n_classes) array of probabilities
    - y_true : true labels for each sample (shape (n_samples,))
    - classes: label list in the same order as prob columns

    Genuine score for a sample  = probability assigned to the true class.
    Impostor scores for a sample = probabilities assigned to all other classes.
    """
    genuine = []
    impostor = []
    class_to_idx = {c: i for i, c in enumerate(classes)}

    for i in range(len(y_true)):
        true_lbl = y_true[i]
        idx = class_to_idx[true_lbl]

        # Genuine score for this sample
        genuine.append(prob[i, idx])

        # Impostor scores for all other classes
        for j in range(prob.shape[1]):
            if j != idx:
                impostor.append(prob[i, j])

    return np.array(genuine), np.array(impostor)


# ===========================================================
#               NORMALIZATION & FUSION (RQ1 & RQ2)
# ===========================================================

def l2_normalize(X, eps=1e-12):
    """L2-normalize each row vector in X."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norms + eps)


def zscore_normalize(X, eps=1e-12):
    """Z-score normalize each feature dimension in X."""
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    return (X - mean) / (std + eps)


def fuse_features_feature_level(
    X_face,
    X_voice,
    w_face=0.5,
    normalization_mode="separate",
    norm_type="l2"
):
    """
    Feature-level fusion for face and voice embeddings according to your RQs.

    RQ1: vary w_face in [0,1] to reweight modalities before concatenation.
         w_voice = 1 - w_face.

    RQ2: compare normalization strategies:
        - "separate": normalize X_face and X_voice separately, then weight + concat.
        - "joint": weight + concat, then normalize fused vector.

    Parameters
    ----------
    X_face            : (n_samples, d_face)
    X_voice           : (n_samples, d_voice)
    w_face            : weight for face embeddings (voice weight = 1 - w_face)
    normalization_mode: "separate" or "joint"
    norm_type         : "l2" or "zscore"

    Returns
    -------
    X_fused           : (n_samples, d_face + d_voice) fused feature matrix
    """
    assert X_face.shape[0] == X_voice.shape[0], "Face and voice must have same # samples"
    w_voice = 1.0 - w_face

    if normalization_mode == "separate":
        # Normalize each modality independently (RQ2 condition 1)
        if norm_type == "l2":
            X_face_norm = l2_normalize(X_face)
            X_voice_norm = l2_normalize(X_voice)
        elif norm_type == "zscore":
            X_face_norm = zscore_normalize(X_face)
            X_voice_norm = zscore_normalize(X_voice)
        else:
            raise ValueError("norm_type must be 'l2' or 'zscore'")

        # RQ1 weighting before concatenation
        X_face_weighted = w_face * X_face_norm
        X_voice_weighted = w_voice * X_voice_norm

        X_fused = np.concatenate([X_face_weighted, X_voice_weighted], axis=1)

    elif normalization_mode == "joint":
        # Concatenate weighted embeddings first, then normalize fused representation
        X_concat = np.concatenate([w_face * X_face, w_voice * X_voice], axis=1)

        if norm_type == "l2":
            X_fused = l2_normalize(X_concat)
        elif norm_type == "zscore":
            X_fused = zscore_normalize(X_concat)
        else:
            raise ValueError("norm_type must be 'l2' or 'zscore'")
    else:
        raise ValueError("normalization_mode must be 'separate' or 'joint'")

    return X_fused


# ===========================================================
#        DATA LOADING & USER ALIGNMENT (CALTECH + AudioMNIST)
# ===========================================================

def load_face_dataset(root_dir, img_size=(128, 128)):
    """
    Loads face data.
    Supports TWO structures:

    1) Folder-per-user:
        root_dir/
            user_01/*.jpg
            user_02/*.jpg

    2) Flat folder (your case):
        root_dir/
            file1.jpg
            file2.jpg
    In this case, each image becomes its own user.

    Returns:
        X_images : (n_samples, H, W)
        y_ids    : list of user IDs
    """
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(
            f"Face dataset directory not found: {root_dir}"
        )

    # ---------------------------------------------
    # Check if folder contains subfolders (Case 1)
    # ---------------------------------------------
    subfolders = [
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ]

    X_images = []
    y_ids = []

    if len(subfolders) > 0:
        # ---------- CASE 1: folder-per-user ----------
        print("[Face] Using folder-per-user structure.")

        for class_id in sorted(subfolders):
            class_path = os.path.join(root_dir, class_id)
            img_files = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                img_files.extend(glob.glob(os.path.join(class_path, ext)))

            if len(img_files) == 0:
                continue

            for f in img_files:
                img = Image.open(f).convert("L")
                img = img.resize(img_size)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                X_images.append(arr)
                y_ids.append(class_id)

    else:
        # ---------- CASE 2: FLAT FOLDER (your case) ----------
        print("[Face] Flat folder detected — assigning each image its own user.")

        img_files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            img_files.extend(glob.glob(os.path.join(root_dir, ext)))

        if len(img_files) == 0:
            raise RuntimeError(f"No image files found in {root_dir}")

        for f in img_files:
            filename = os.path.basename(f)
            user_id = os.path.splitext(filename)[0]  # identity = filename

            img = Image.open(f).convert("L")
            img = img.resize(img_size)
            arr = np.asarray(img, dtype=np.float32) / 255.0

            X_images.append(arr)
            y_ids.append(user_id)

    X_images = np.array(X_images)
    y_ids = np.array(y_ids)

    print(f"[Face] Loaded {X_images.shape[0]} images from {len(np.unique(y_ids))} users.")
    return X_images, y_ids

def face_images_to_embeddings(X_images):
    """
    Convert (n, H, W) face images to flattened embeddings (n, H*W).
    Simple intensity-based feature representation.
    """
    n, h, w = X_images.shape
    X_flat = X_images.reshape(n, h * w).astype(np.float32)
    return X_flat


def load_audio_dataset(root_dir, sr=16000, n_mfcc=13, max_len=300):
    """
    Load voice data from AudioMNIST-style folder structure:

        root_dir/
            01/*.wav
            02/*.wav
            ...

    Each subfolder is assumed to represent a distinct speaker.
    For each audio file:
        - load audio
        - compute MFCCs
        - flatten and pad/truncate to max_len features

    Returns:
        X_audio : (n_samples, max_len) audio embedding matrix
        y_ids   : (n_samples,) raw speaker IDs (folder names)
    """
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(
            f"Voice dataset directory not found: {root_dir}\n"
            "Please set VOICE_DATA_DIR to the correct path."
        )

    X_audio = []
    y_ids = []

    speaker_dirs = [
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ]
    speaker_dirs = sorted(speaker_dirs)

    if len(speaker_dirs) == 0:
        raise RuntimeError(
            f"No subfolders found in {root_dir}. "
            "Each speaker should have their own folder."
        )

    for spk_id in speaker_dirs:
        spk_path = os.path.join(root_dir, spk_id)
        wav_files = glob.glob(os.path.join(spk_path, "*.wav"))
        if len(wav_files) == 0:
            continue

        for f in wav_files:
            try:
                y, _ = librosa.load(f, sr=sr)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).flatten()

                # Pad / truncate to fixed length
                if len(mfcc) < max_len:
                    mfcc = np.pad(mfcc, (0, max_len - len(mfcc)), mode="constant")
                elif len(mfcc) > max_len:
                    mfcc = mfcc[:max_len]

                X_audio.append(mfcc.astype(np.float32))
                y_ids.append(spk_id)
            except Exception as e:
                print(f"[Voice] Error processing {f}: {e}")

    X_audio = np.array(X_audio)
    y_ids = np.array(y_ids)

    print(f"[Voice] Loaded {X_audio.shape[0]} audio samples from {len(np.unique(y_ids))} users.")
    return X_audio, y_ids


def build_simulated_multimodal_dataset(
    face_dir,
    voice_dir,
    img_size=(128, 128),
    random_seed=42
):
    """
    Implements dataset alignment + user mapping as described in the project PDF:

        1. Determine number of users in each modality.
        2. Let N = min(#face users, #voice users).
        3. Randomly select N users from each dataset.
        4. Map them onto unified user IDs (0..N-1).
        5. For each mapped user, pair face and voice samples up to the
           minimum samples per user.

    Returns:
        X_face : (n_samples, d_face) face embeddings
        X_voice: (n_samples, d_voice) voice embeddings
        y      : (n_samples,) integer user IDs in [0, N-1]
    """
    # 1. Load raw modality data
    X_face_img, y_face_ids = load_face_dataset(face_dir, img_size=img_size)
    X_face_flat = face_images_to_embeddings(X_face_img)

    X_voice_emb, y_voice_ids = load_audio_dataset(voice_dir)

    face_users = np.unique(y_face_ids)
    voice_users = np.unique(y_voice_ids)

    num_face_users = len(face_users)
    num_voice_users = len(voice_users)
    print(f"[Alignment] #face users: {num_face_users}, #voice users: {num_voice_users}")

    # 2. Determine N
    N = min(num_face_users, num_voice_users)
    print(f"[Alignment] Using N = {N} users across both modalities.")

    # 3. Randomly select N users from each set and map to unified IDs
    rng = np.random.RandomState(random_seed)
    face_users_sel = rng.permutation(face_users)[:N]
    voice_users_sel = rng.permutation(voice_users)[:N]

    user_id_mapping = {}  # new_user_id -> (face_user_id, voice_user_id)
    for new_id, (fid, vid) in enumerate(zip(face_users_sel, voice_users_sel)):
        user_id_mapping[new_id] = (fid, vid)

    # 4–5. Build aligned multimodal samples
    X_face_list = []
    X_voice_list = []
    y_list = []

    for new_uid, (fid, vid) in user_id_mapping.items():
        face_idx = np.where(y_face_ids == fid)[0]
        voice_idx = np.where(y_voice_ids == vid)[0]
        if len(face_idx) == 0 or len(voice_idx) == 0:
            continue

        k = min(len(face_idx), len(voice_idx))

        for j in range(k):
            X_face_list.append(X_face_flat[face_idx[j]])
            X_voice_list.append(X_voice_emb[voice_idx[j]])
            y_list.append(new_uid)

    X_face = np.vstack(X_face_list)
    X_voice = np.vstack(X_voice_list)
    y = np.array(y_list, dtype=int)

    print(f"[Alignment] Final multimodal dataset shapes:")
    print(f"  X_face : {X_face.shape}")
    print(f"  X_voice: {X_voice.shape}")
    print(f"  y      : {y.shape}")

    return X_face, X_voice, y


# ===========================================================
#              CLASSIFIER & CONDITION EVALUATION
# ===========================================================

def train_classifier(X_train, y_train):
    """
    Train One-vs-Rest KNN (k=5) classifier.
    This is consistent with the PPA3 multi-class setup.
    """
    clf = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5))
    clf.fit(X_train, y_train)
    return clf


def evaluate_condition(
    X_face,
    X_voice,
    y,
    w_face,
    normalization_mode,
    norm_type,
    title,
    make_plots=True,
    prefix=""
):
    """
    Runs the full pipeline for a single experimental condition:
        1. Feature-level fusion using fuse_features_feature_level()
        2. Stratified train/test split
        3. Train One-vs-Rest KNN classifier
        4. Use separate_scores() to compute genuine and impostor scores
        5. Evaluate using Evaluator (d-prime, EER, ROC, DET, score distribution)
    """

    # 1. Feature-level fusion
    X_fused = fuse_features_feature_level(
        X_face=X_face,
        X_voice=X_voice,
        w_face=w_face,
        normalization_mode=normalization_mode,
        norm_type=norm_type
    )

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_fused, y, test_size=0.33, random_state=42, stratify=y
    )

    # 3. Train classifier
    clf = train_classifier(X_train, y_train)

    # 4. Get probabilities and separate genuine/impostor scores
    prob = clf.predict_proba(X_test)
    gen_scores, imp_scores = separate_scores(prob, y_test, clf.classes_)

    # 5. Evaluate with Evaluator
    evaluator = Evaluator(gen_scores, imp_scores, title=title)
    results = evaluator.evaluate(prefix=prefix) if make_plots else evaluator.evaluate(prefix=prefix)

    print(f"\n===== CONDITION: {title} =====")
    print(f"w_face        : {w_face:.2f}")
    print(f"norm_mode     : {normalization_mode}")
    print(f"norm_type     : {norm_type}")
    print(f"d-prime (d′)  : {results['dprime']:.4f}")
    print(f"EER           : {results['eer']:.4f}")
    print(f"Threshold     : {results['threshold']:.4f}")

    return results


# ===========================================================
#                            MAIN
# ===========================================================

def main():
    # 0. Build multimodal dataset from paths
    X_face, X_voice, y = build_simulated_multimodal_dataset(
        face_dir=FACE_DATA_DIR,
        voice_dir=VOICE_DATA_DIR,
        img_size=(128, 128),
        random_seed=42
    )

    # Prepare CSV summary
    results_rows = [["RQ", "condition_name", "w_face",
                     "normalization_mode", "norm_type",
                     "dprime", "EER", "threshold"]]

    # -------------------------------------------------------
    # RQ1 – Feature-level weighting
    # -------------------------------------------------------
    # Fix normalization to "separate" L2 and sweep w_face ∈ [0.0, 0.1, ..., 1.0].
    weights = np.linspace(0.0, 1.0, 11)
    normalization_mode_rq1 = "separate"
    norm_type_rq1 = "l2"

    for w_face in weights:
        cond_name = f"RQ1_wFace_{w_face:.1f}_{normalization_mode_rq1}_{norm_type_rq1}"
        prefix = f"RQ1_w{int(w_face*10)}_"

        # To avoid too many plots, only plot for some representative weights
        make_plots = w_face in [0.0, 0.5, 1.0]

        res = evaluate_condition(
            X_face=X_face,
            X_voice=X_voice,
            y=y,
            w_face=w_face,
            normalization_mode=normalization_mode_rq1,
            norm_type=norm_type_rq1,
            title=cond_name,
            make_plots=make_plots,
            prefix=prefix
        )

        results_rows.append([
            "RQ1",
            cond_name,
            f"{w_face:.2f}",
            normalization_mode_rq1,
            norm_type_rq1,
            f"{res['dprime']:.6f}",
            f"{res['eer']:.6f}",
            f"{res['threshold']:.6f}"
        ])

    # -------------------------------------------------------
    # RQ2 – Separate vs Joint normalization
    # -------------------------------------------------------
    # Fix w_face = 0.5, compare normalization_mode in {"separate", "joint"}
    w_face_rq2 = 0.5
    norm_type_rq2 = "l2"

    for normalization_mode_rq2 in ["separate", "joint"]:
        cond_name = f"RQ2_{normalization_mode_rq2}_norm_wFace_{w_face_rq2:.1f}"
        prefix = f"RQ2_{normalization_mode_rq2}_"

        res = evaluate_condition(
            X_face=X_face,
            X_voice=X_voice,
            y=y,
            w_face=w_face_rq2,
            normalization_mode=normalization_mode_rq2,
            norm_type=norm_type_rq2,
            title=cond_name,
            make_plots=True,
            prefix=prefix
        )

        results_rows.append([
            "RQ2",
            cond_name,
            f"{w_face_rq2:.2f}",
            normalization_mode_rq2,
            norm_type_rq2,
            f"{res['dprime']:.6f}",
            f"{res['eer']:.6f}",
            f"{res['threshold']:.6f}"
        ])

    # -------------------------------------------------------
    # Save results summary
    # -------------------------------------------------------
    out_csv = "results_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(results_rows)

    print("\n===== ALL EXPERIMENTS COMPLETE =====")
    print(f"Results saved to: {out_csv}")
    print("All plots saved in the current directory with prefixes RQ1_*, RQ2_*.")


if __name__ == "__main__":
    main()
