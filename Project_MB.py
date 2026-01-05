"""
Generalized Multimodal Feature-Level Fusion System (Face + Voice)

RQ1- How different weighting strategies applied to face and voice embeddings 
impact authentication performance, specifically Equal Error Rate (EER) and d-prime (d′).

RQ1 Hypothesis- Weighting face and voice embeddings will shift performance toward the stronger
modality, improving accuracy. Higher face weight should yield lower EER and higher d′ when facial 
data is reliable, while voice weight helps when face input is noisy. Overall, a balanced 
weighting strategy should outperform unweighted fusion.

RQ2- How normalization when done separately for each modality versus joint normalization 
after fusion, affects multimodal matching accuracy.

RQ2 Hypothesis- Separately normalizing face and voice embeddings should improve accuracy by 
preserving each modality’s natural scale, leading to better balance and stronger class separation. 
Joint normalization may distort these distributions, resulting in higher EER and weaker separability
between genuine and impostor scores.

This script performs:

- Face loading (flat folder or folder-per-user)
- AudioMNIST loading (speaker folders with .wav)
- User alignment between modalities
- Guaranteed minimum 2 samples per user
- Feature extraction (image flattening + MFCC)
- Feature-level fusion with:
      * Weight sweeping (0.0 → 1.0)
      * Normalization comparison (separate vs joint)
- One-vs-Rest KNN classification
- Evaluation using:
      * d-prime (d')
      * EER
      * ROC curve
      * DET curve
      * Score distributions
- Results saved to results_summary.csv

"""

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

# ================
#   DATA PATHS
# ================
#user editable paths for dataset
FACE_DATA_DIR = r"C:/Users/priya/Downloads/Project/faces"
VOICE_DATA_DIR = r"C:/Users/priya/Downloads/Project/audioMNIST"

# ===========================================================
#               EVALUATION UTILITIES
# ===========================================================

class Evaluator:
    def __init__(self, genuine_scores, impostor_scores, title="Sys"):
        self.genuine = np.array(genuine_scores, dtype=float)
        self.impostor = np.array(impostor_scores, dtype=float)
        self.title = title
        self.thresholds = np.linspace(-0.1, 1.1, 200)
        self.epsilon = 1e-12

    def d_prime(self):
        mu_g = self.genuine.mean()
        mu_i = self.impostor.mean()
        var_g = self.genuine.var()
        var_i = self.impostor.var()
        return (mu_g - mu_i) / np.sqrt(0.5 * (var_g + var_i) + self.epsilon)

    def compute_rates(self):
        FPR, FNR, TPR = [], [], []
        for t in self.thresholds:
            fp = np.mean(self.impostor >= t)
            fn = np.mean(self.genuine < t)
            FPR.append(fp)
            FNR.append(fn)
            TPR.append(1 - fn)
        return np.array(FPR), np.array(FNR), np.array(TPR)

    def compute_eer(self, FPR, FNR):
        #finds threshold where FPR and FNR are closest
        idx = np.argmin(np.abs(FPR - FNR))
        return 0.5 * (FPR[idx] + FNR[idx]), self.thresholds[idx]

    def plot_score_dist(self, out):
        plt.figure(figsize=(8, 6))
        bins = np.linspace(0, 1, 50)
        plt.hist(self.impostor, bins=bins, alpha=0.6, label="Impostor", density=True)
        plt.hist(self.genuine, bins=bins, alpha=0.6, label="Genuine", density=True)
        plt.title(f"Score Distribution\n{self.title}")
        plt.xlabel("Score")
        plt.ylabel("Density")
        plt.legend()
        plt.grid(True)
        plt.savefig(out)
        plt.close()

    def plot_roc(self, FPR, TPR, out):
        plt.figure(figsize=(7, 7))
        plt.plot(FPR, TPR, lw=2)
        plt.plot([0, 1], [0, 1], "--", color="gray")
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title(f"ROC Curve\n{self.title}")
        plt.grid(True)
        plt.savefig(out)
        plt.close()

    def plot_det(self, FPR, FNR, out):
        eps = 1e-6
        fpr_nd = stats.norm.ppf(np.clip(FPR, eps, 1-eps))
        fnr_nd = stats.norm.ppf(np.clip(FNR, eps, 1-eps))

        plt.figure(figsize=(7, 7))
        plt.plot(fpr_nd, fnr_nd, lw=2)
        ticks = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
        tick_locs = stats.norm.ppf(ticks)
        plt.xticks(tick_locs, ticks)
        plt.yticks(tick_locs, ticks)
        plt.xlabel("FPR")
        plt.ylabel("FNR")
        eer, _ = self.compute_eer(FPR, FNR)
        plt.title(f"DET Curve\n{self.title}\nEER = {eer:.4f}")
        plt.grid(True)
        plt.savefig(out)
        plt.close()

    def evaluate(self, prefix):
        FPR, FNR, TPR = self.compute_rates()
        self.plot_score_dist(prefix + "scores.png")
        self.plot_det(FPR, FNR, prefix + "det.png")
        self.plot_roc(FPR, TPR, prefix + "roc.png")
        eer, thr = self.compute_eer(FPR, FNR)
        return {
            "dprime": self.d_prime(),
            "eer": eer,
            "threshold": thr
        }


def separate_scores(prob, y_true, classes):
    genuine = []
    impostor = []
    class_to_idx = {c: i for i, c in enumerate(classes)}

    for i in range(len(y_true)):
        true_idx = class_to_idx[y_true[i]]
        genuine.append(prob[i, true_idx])
        for j in range(prob.shape[1]):
            if j != true_idx:
                impostor.append(prob[i, j])

    return np.array(genuine), np.array(impostor)

# ===========================================================
#       NORMALIZATION + FEATURE-LEVEL FUSION
# ===========================================================

def l2_normalize(X, eps=1e-12):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)

def zscore_normalize(X, eps=1e-12):
    return (X - X.mean(0)) / (X.std(0) + eps)

def fuse_features(X_face, X_voice, w_face, normalization_mode, norm_type):
    w_voice = 1 - w_face

    # separate normalization
    if normalization_mode == "separate":
        if norm_type == "l2":
            Xf = l2_normalize(X_face)
            Xv = l2_normalize(X_voice)
        else:
            Xf = zscore_normalize(X_face)
            Xv = zscore_normalize(X_voice)

        return np.concatenate([w_face * Xf, w_voice * Xv], axis=1)

    # joint normalization
    Xcat = np.concatenate([w_face * X_face, w_voice * X_voice], axis=1)
    if norm_type == "l2":
        return l2_normalize(Xcat)
    return zscore_normalize(Xcat)

# ===========================================================
#          FACE + AUDIO DATASET LOADING
# ===========================================================

def load_face_dataset(root_dir, img_size=(128,128)):
    subfolders = [d for d in os.listdir(root_dir)
                  if os.path.isdir(os.path.join(root_dir, d))]
    X, y = [], []

    #flat floder case
    if len(subfolders) == 0:
        print("[Face] Flat folder detected — each image = one user.")
        img_files = []
        for e in ("*.jpg","*.jpeg","*.png","*.bmp"):
            img_files.extend(glob.glob(os.path.join(root_dir, e)))
        for f in img_files:
            img = Image.open(f).convert("L").resize(img_size)
            arr = np.asarray(img, dtype=np.float32)/255.0
            uid = os.path.splitext(os.path.basename(f))[0]
            X.append(arr)
            y.append(uid)

    #floder-per-user case        
    else:
        print("[Face] Folder-per-user detected.")
        for class_id in sorted(subfolders):
            files=[]
            for e in ("*.jpg","*.jpeg","*.png","*.bmp"):
                files.extend(glob.glob(os.path.join(root_dir,class_id,e)))
            for f in files:
                img = Image.open(f).convert("L").resize(img_size)
                X.append(np.asarray(img, dtype=np.float32)/255.)
                y.append(class_id)

    X = np.array(X)
    y = np.array(y)
    print(f"[Face] Loaded {X.shape[0]} images from {len(np.unique(y))} users.")
    return X, y

def load_audio_dataset(root_dir, sr=16000, n_mfcc=13, max_len=300):
    X, y = [], []
    speakers = [d for d in os.listdir(root_dir)
                if os.path.isdir(os.path.join(root_dir, d))]
    speakers = sorted(speakers)

    print(f"[Voice] Speakers detected: {len(speakers)}")

    for spk in speakers:
        wavs = glob.glob(os.path.join(root_dir, spk, "*.wav"))
        for f in wavs:
            try:
                sig, _ = librosa.load(f, sr=sr)
                mf = librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=n_mfcc).flatten()
                if len(mf) < max_len:
                    mf = np.pad(mf, (0, max_len-len(mf)))
                else:
                    mf = mf[:max_len]
                X.append(mf)
                y.append(spk)
            except:
                pass

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    print(f"[Voice] Loaded {X.shape[0]} audio samples from {len(np.unique(y))} users.")
    return X, y

# ===========================================================
#          DATASET ALIGNMENT + MINIMUM 2 SAMPLES FIX
# ===========================================================

def build_multimodal_dataset(face_dir, voice_dir):
    Xf_img, y_face = load_face_dataset(face_dir)
    Xv, y_voice = load_audio_dataset(voice_dir)

    # flatten face
    n, h, w = Xf_img.shape
    Xf = Xf_img.reshape(n, h*w)

    face_users = np.unique(y_face)
    voice_users = np.unique(y_voice)

    #no.of users available in both modalities
    N = min(len(face_users), len(voice_users))
    print(f"[Alignment] Using N = {N} users.")

    # random alignment between modalities
    np.random.seed(42)
    sel_face = np.random.permutation(face_users)[:N]
    sel_voice = np.random.permutation(voice_users)[:N]

    mapping = {}
    for i,(fu,vu) in enumerate(zip(sel_face, sel_voice)):
        mapping[i] = (fu,vu)

    #collect aligned samples
    Xf_list, Xv_list, y_list = [], [], []
    for new_id,(fu,vu) in mapping.items():
        fidx = np.where(y_face == fu)[0]
        vidx = np.where(y_voice == vu)[0]
        k = min(len(fidx), len(vidx))
        for j in range(k):
            Xf_list.append(Xf[fidx[j]])
            Xv_list.append(Xv[vidx[j]])
            y_list.append(new_id)

    Xf = np.array(Xf_list)
    Xv = np.array(Xv_list)
    y = np.array(y_list)

    print(f"Final dataset shapes:")
    print(f"  X_face  = {Xf.shape}")
    print(f"  X_voice = {Xv.shape}")
    print(f"  y       = {y.shape}")

    # -------------------------------------------
    #  Guarantee at least 2 samples per user
    # -------------------------------------------
    Xf_new, Xv_new, y_new = [], [], []
    unique_ids = np.unique(y)

    for uid in unique_ids:
        idx = np.where(y == uid)[0]

        #add all existing samples
        Xf_new.extend(Xf[idx])
        Xv_new.extend(Xv[idx])
        y_new.extend(y[idx])

        if len(idx) == 1:
            # if only one sample exists then duplicate sample
            Xf_new.append(Xf[idx][0])
            Xv_new.append(Xv[idx][0])
            y_new.append(uid)

    return np.array(Xf_new), np.array(Xv_new), np.array(y_new)

# ===========================================================
#          CLASSIFICATION + EVALUATION WRAPPER
# ===========================================================

def train_clf(X, y):
    return OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5)).fit(X, y)

def evaluate_experiment(Xf, Xv, y, w_face, norm_mode, norm_type, name, make_plots, prefix):
    Xfused = fuse_features(Xf, Xv, w_face, norm_mode, norm_type)

    #test-train split
    Xtr, Xte, ytr, yte = train_test_split(
        Xfused, y, test_size=0.33, random_state=42, stratify=y
    )

    clf = train_clf(Xtr, ytr)
    prob = clf.predict_proba(Xte)

    # ---------classifier accuracy for fused system ---------
    y_pred = clf.predict(Xte)
    acc = float(np.mean(y_pred == yte))
    # ---------------------------------------------------------------

    genuine, impostor = separate_scores(prob, yte, clf.classes_)

    evaluator = Evaluator(genuine, impostor, title=name)
    results = evaluator.evaluate(prefix)
    results["accuracy"] = acc

    print(f"\n=== Condition: {name} ===")
    print(f"weight_face   = {w_face:.2f}")
    print(f"norm_mode     = {norm_mode}")
    print(f"d'            = {results['dprime']:.4f}")
    print(f"EER           = {results['eer']:.4f}")
    print(f"accuracy      = {results['accuracy']:.4f}")

    return results

# --------- unimodal baseline evaluation ---------

def evaluate_unimodal_baseline(X, y, name, prefix):
    """
    Train and evaluate a unimodal baseline using the
    same classifier and evaluator.
    """
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.33, random_state=42, stratify=y
    )

    clf = train_clf(Xtr, ytr)
    prob = clf.predict_proba(Xte)

    y_pred = clf.predict(Xte)
    acc = float(np.mean(y_pred == yte))

    genuine, impostor = separate_scores(prob, yte, clf.classes_)

    evaluator = Evaluator(genuine, impostor, title=name)
    results = evaluator.evaluate(prefix)
    results["accuracy"] = acc

    print(f"\n=== Baseline: {name} ===")
    print(f"d'            = {results['dprime']:.4f}")
    print(f"EER           = {results['eer']:.4f}")
    print(f"accuracy      = {results['accuracy']:.4f}")

    return results

# ===========================================================
#                           MAIN
# ===========================================================

def main():
    #build-multimodal dataset
    Xf, Xv, y = build_multimodal_dataset(FACE_DATA_DIR, VOICE_DATA_DIR)

    results = [["Experiment", "Condition", "w_face",
                "norm_mode", "norm_type", "dprime", "EER", "threshold"]]

    # --------------------------
    # Baseline Experiments (Unimodal)
    # --------------------------
    # Face-only-baseline
    face_baseline = evaluate_unimodal_baseline(
        Xf, y,
        name="Baseline_FaceOnly",
        prefix="BASE_face_"
    )
    results.append([
        "Baseline", "Baseline_FaceOnly", "",
        "face_only", "",
        f"{face_baseline['dprime']:.6f}",
        f"{face_baseline['eer']:.6f}",
        f"{face_baseline['threshold']:.6f}"
    ])

    # Voice-only-baseline
    voice_baseline = evaluate_unimodal_baseline(
        Xv, y,
        name="Baseline_VoiceOnly",
        prefix="BASE_voice_"
    )
    results.append([
        "Baseline", "Baseline_VoiceOnly", "",
        "voice_only", "",
        f"{voice_baseline['dprime']:.6f}",
        f"{voice_baseline['eer']:.6f}",
        f"{voice_baseline['threshold']:.6f}"
    ])

    # --------------------------
    # Experiment 1: Weight Sweep
    # --------------------------
    weights = np.linspace(0, 1, 11) #weights from 0.0 to 1.0
    for wf in weights:
        name = f"WeightSweep_w{wf:.1f}"
        prefix = f"WS_{int(wf*10)}_"
        make_plots = wf in [0.0, 0.5, 1.0]
        
        #evaluate weight under the current weight setting
        res = evaluate_experiment(
            Xf, Xv, y,
            w_face=wf,
            norm_mode="separate",
            norm_type="l2",
            name=name,
            make_plots=make_plots,
            prefix=prefix
        )
        results.append([
            "WeightSweep", name, f"{wf:.2f}",
            "separate", "l2",
            f"{res['dprime']:.6f}",
            f"{res['eer']:.6f}",
            f"{res['threshold']:.6f}"
        ])

    # -------------------------------
    # Experiment 2: Normalization Mode
    # -------------------------------
    norm_options = ["separate", "joint"]
    for mode in norm_options:
        name = f"NormCompare_{mode}"
        prefix = f"NC_{mode}_"

        #Run evaluation for this normalization mode
        res = evaluate_experiment(
            Xf, Xv, y,
            w_face=0.5,
            norm_mode=mode,
            norm_type="l2",
            name=name,
            make_plots=True,
            prefix=prefix
        )
        results.append([
            "Normalization", name, "0.50",
            mode, "l2",
            f"{res['dprime']:.6f}",
            f"{res['eer']:.6f}",
            f"{res['threshold']:.6f}"
        ])

    # Save results
    with open("results_summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(results)

    print("\n=== ALL EXPERIMENTS COMPLETED ===")
    print("Results saved to results_summary.csv")


if __name__ == "__main__":
    main()
