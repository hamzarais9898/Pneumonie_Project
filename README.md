# 🫁 Pneumonie_Project

![Deep Learning](https://img.shields.io/badge/Deep%20Learning-PyTorch-orange?style=for-the-badge&logo=pytorch)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
![Status](https://img.shields.io/badge/Status-En%20cours-yellow?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> **Détection automatique de la pneumonie à partir de radiographies thoraciques par Deep Learning**  
> Comparaison de CNN from scratch vs VGG16 vs ResNet50 (Transfer Learning)

---

## 📋 Table des Matières

- [Description du Projet](#-description-du-projet)
- [Datasets Utilisés](#-datasets-utilisés)
- [Architecture du Projet](#-architecture-du-projet)
- [Installation](#-installation)
- [Pipeline de Données](#-pipeline-de-données)
- [Modèles Implémentés](#-modèles-implémentés)
- [Entraînement](#-entraînement)
- [Évaluation & Métriques](#-évaluation--métriques)
- [Résultats](#-résultats)
- [Structure des Fichiers](#-structure-des-fichiers)
- [Équipe](#-équipe)
- [Références](#-références)

---

## 🎯 Description du Projet

Ce projet s'inscrit dans le cadre d'un cours de **Deep Learning appliqué à l'imagerie médicale**. L'objectif est de concevoir, entraîner et comparer plusieurs architectures de réseaux de neurones convolutifs (CNN) pour la **détection automatique de la pneumonie** à partir de radiographies thoraciques (Chest X-Ray).

### Objectifs Principaux

- Construire un pipeline complet de traitement de données médicales
- Implémenter un **CNN from scratch** comme baseline
- Appliquer le **Transfer Learning** avec VGG16 et ResNet50
- Comparer les performances des 3 approches de manière rigoureuse
- Analyser l'impact de la taille du dataset sur la fiabilité du modèle

### Problème Médical

La pneumonie est une infection pulmonaire grave qui touche des millions de personnes chaque année. Le diagnostic précoce par analyse radiologique est crucial mais nécessite l'expertise d'un radiologue qualifié. L'automatisation de cette tâche par l'IA peut accélérer considérablement le diagnostic, notamment dans les zones avec peu de spécialistes.

---

## 📦 Datasets Utilisés

Ce projet combine **3 datasets Kaggle** pour maximiser la robustesse et la fiabilité du modèle.

| # | Dataset | Source | Images | Classes | Lien |
|---|---------|--------|--------|---------|------|
| 1 | **Chest X-Ray Pneumonia** | Paul Mooney | ~5 800 | Normal / Pneumonie | [Kaggle](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) |
| 2 | **RSNA Pneumonia Detection** | RSNA Challenge | ~30 000 | Normal / Pneumonie | [Kaggle](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) |
| 3 | **COVID-19 Radiography Database** | Tawsifur Rahman | ~21 000 | Normal / Pneumonie / COVID | [Kaggle](https://www.kaggle.com/tawsifurrahman/covid19-radiography-database) |

> ⚠️ **Note importante** : Les 3 datasets sont fusionnés après nettoyage et normalisation. Les doublons potentiels sont supprimés via hashing des images.

### Téléchargement des Datasets

```bash
# Installer Kaggle CLI
pip install kaggle

# Configurer votre API key Kaggle (~/.kaggle/kaggle.json)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/raw/
kaggle competitions download -c rsna-pneumonia-detection-challenge -p data/raw/
kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p data/raw/

# Extraire les archives
cd data/raw && unzip "*.zip"
```

---

## 🗂️ Architecture du Projet

```
Pneumonie_Project/
│
├── 📁 data/
│   ├── raw/                    # Données brutes (non versionnées)
│   │   ├── chest_xray/
│   │   ├── rsna/
│   │   └── covid19_radiography/
│   ├── processed/              # Données après nettoyage
│   │   ├── train/
│   │   │   ├── normal/
│   │   │   └── pneumonie/
│   │   ├── val/
│   │   │   ├── normal/
│   │   │   └── pneumonie/
│   │   └── test/
│   │       ├── normal/
│   │       └── pneumonie/
│   └── README_data.md          # Documentation des données
│
├── 📁 notebooks/
│   ├── 01_exploration.ipynb    # EDA et visualisation des données
│   ├── 02_preprocessing.ipynb  # Nettoyage et préparation
│   ├── 03_cnn_scratch.ipynb    # CNN from scratch
│   ├── 04_vgg16.ipynb          # VGG16 Transfer Learning
│   ├── 05_resnet50.ipynb       # ResNet50 Transfer Learning
│   └── 06_comparaison.ipynb    # Comparaison des modèles
│
├── 📁 src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py          # Classes Dataset PyTorch
│   │   ├── preprocessing.py    # Fonctions de nettoyage
│   │   └── augmentation.py     # Data augmentation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── cnn_scratch.py      # Architecture CNN custom
│   │   ├── vgg16.py            # VGG16 fine-tuning
│   │   └── resnet50.py         # ResNet50 fine-tuning
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py          # Boucle d'entraînement
│   │   └── callbacks.py        # Early stopping, LR scheduler
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py          # Métriques personnalisées
│       └── visualization.py    # Courbes, confusion matrix
│
├── 📁 models/
│   ├── saved/                  # Checkpoints des modèles (.pth)
│   └── exports/                # Modèles exportés (ONNX, TorchScript)
│
├── 📁 results/
│   ├── figures/                # Graphiques et visualisations
│   ├── logs/                   # Logs d'entraînement (TensorBoard)
│   └── reports/                # Rapports de comparaison
│
├── 📁 configs/
│   ├── cnn_scratch.yaml        # Hyperparamètres CNN scratch
│   ├── vgg16.yaml              # Hyperparamètres VGG16
│   └── resnet50.yaml           # Hyperparamètres ResNet50
│
├── requirements.txt
├── environment.yml             # Environnement Conda
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Prérequis

- Python 3.9+
- CUDA 11.8+ (GPU recommandé)
- Anaconda ou Miniconda

### Via Conda (Recommandé)

```bash
# Cloner le repo
git clone https://github.com/votre-equipe/Pneumonie_Project.git
cd Pneumonie_Project

# Créer l'environnement
conda env create -f environment.yml
conda activate pneumonie

# Vérifier l'installation GPU
python -c "import torch; print(torch.cuda.is_available())"
```

### Via pip

```bash
git clone https://github.com/votre-equipe/Pneumonie_Project.git
cd Pneumonie_Project

python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

### Dépendances Principales

```txt
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
Pillow>=10.0.0
tqdm>=4.65.0
PyYAML>=6.0
tensorboard>=2.13.0
opencv-python>=4.8.0
kaggle>=1.5.16
```

---

## 🔧 Pipeline de Données

### 1. Nettoyage et Fusion des Datasets

```bash
python src/data/preprocessing.py \
  --raw_dir data/raw/ \
  --output_dir data/processed/ \
  --remove_duplicates True \
  --min_size 224
```

### Étapes de Prétraitement

```
Données Brutes (56 800 images totales)
        ↓
Suppression des doublons (hash MD5)
        ↓
Vérification intégrité des images (non corrompues)
        ↓
Filtrage des images de mauvaise qualité (trop sombres, floues)
        ↓
Uniformisation des labels (Normal / Pneumonie)
        ↓
Split Train / Val / Test (70% / 15% / 15%)
        ↓
Stratified Split (conservation des proportions par classe)
        ↓
Dataset Final Propre (~50 000+ images)
```

### 2. Data Augmentation (Training uniquement)

| Transformation | Paramètres |
|---------------|------------|
| RandomHorizontalFlip | p=0.5 |
| RandomRotation | degrees=10 |
| RandomZoom | scale=(0.9, 1.1) |
| ColorJitter | brightness=0.2, contrast=0.2 |
| GaussianNoise | std=0.01 |
| Normalize | mean=[0.485, 0.456, 0.406] / std=[0.229, 0.224, 0.225] |

---

## 🧠 Modèles Implémentés

### Modèle 1 — CNN from Scratch (Baseline)

Architecture personnalisée entraînée entièrement sur nos données.

```
Input (224×224×3)
    → Conv2D(32, 3×3) + BN + ReLU + MaxPool
    → Conv2D(64, 3×3) + BN + ReLU + MaxPool
    → Conv2D(128, 3×3) + BN + ReLU + MaxPool
    → Conv2D(256, 3×3) + BN + ReLU + MaxPool
    → GlobalAvgPool
    → FC(512) + Dropout(0.5)
    → FC(2) + Softmax
```

### Modèle 2 — VGG16 (Transfer Learning)

```
VGG16 (pré-entraîné ImageNet)
    → Gel des couches convolutives (features)
    → Remplacement du classifier :
        FC(4096) → FC(1024) + Dropout(0.5) → FC(2) + Softmax
    → Fine-tuning progressif (dégelage des derniers blocs)
```

### Modèle 3 — ResNet50 (Transfer Learning)

```
ResNet50 (pré-entraîné ImageNet)
    → Gel des couches initiales
    → Remplacement de la couche finale :
        AvgPool → FC(2048) → Dropout(0.3) → FC(2) + Softmax
    → Fine-tuning avec learning rate différentiel
```

---

## 🏋️ Entraînement

### Lancer l'entraînement

```bash
# CNN from scratch
python src/training/trainer.py --config configs/cnn_scratch.yaml

# VGG16
python src/training/trainer.py --config configs/vgg16.yaml

# ResNet50
python src/training/trainer.py --config configs/resnet50.yaml
```

### Hyperparamètres par défaut

| Paramètre | CNN Scratch | VGG16 | ResNet50 |
|-----------|-------------|-------|----------|
| Optimizer | Adam | SGD | Adam |
| Learning Rate | 1e-3 | 1e-4 | 5e-5 |
| Batch Size | 32 | 32 | 32 |
| Epochs | 50 | 30 | 30 |
| Loss | CrossEntropy | CrossEntropy | CrossEntropy |
| LR Scheduler | ReduceLROnPlateau | StepLR | CosineAnnealing |
| Early Stopping | patience=10 | patience=7 | patience=7 |

### Monitoring avec TensorBoard

```bash
tensorboard --logdir results/logs/
# Ouvrir http://localhost:6006
```

---

## 📊 Évaluation & Métriques

Étant donné le contexte médical, nous utilisons des métriques adaptées aux problèmes de classification déséquilibrée et à coût d'erreur asymétrique.

| Métrique | Description | Priorité |
|----------|-------------|---------|
| **AUC-ROC** | Aire sous la courbe ROC | ⭐⭐⭐ Haute |
| **Sensibilité (Recall)** | Taux de vrais positifs (Pneumonie détectée) | ⭐⭐⭐ Haute |
| **Spécificité** | Taux de vrais négatifs | ⭐⭐ Moyenne |
| **F1-Score** | Moyenne harmonique Précision/Rappel | ⭐⭐⭐ Haute |
| **Accuracy** | Exactitude globale | ⭐ Basse |
| **Matrice de Confusion** | Analyse détaillée des erreurs | ⭐⭐⭐ Haute |

> ⚕️ **Priorité médicale** : Dans un contexte clinique, un **Faux Négatif** (pneumonie non détectée) est bien plus grave qu'un **Faux Positif**. La **Sensibilité** est donc notre métrique principale.

```bash
# Évaluer un modèle sur le test set
python src/evaluation/metrics.py \
  --model_path models/saved/resnet50_best.pth \
  --test_dir data/processed/test/ \
  --output_dir results/
```

---

## 📈 Résultats

*Les résultats seront mis à jour au fil de l'entraînement.*

| Modèle | Accuracy | AUC-ROC | Sensibilité | F1-Score | Temps/Epoch |
|--------|----------|---------|-------------|----------|-------------|
| CNN Scratch | — | — | — | — | — |
| VGG16 | — | — | — | — | — |
| ResNet50 | — | — | — | — | — |

---

## 👥 Équipe

| Nom | Rôle | GitHub |
|-----|------|--------|
| [Membre 1] | Lead ML / Modélisation | [@username](https://github.com/) |
| [Membre 2] | Data Engineering / Preprocessing | [@username](https://github.com/) |
| [Membre 3] | Évaluation / Visualisation | [@username](https://github.com/) |

---

## 📚 Références

- **Datasets**
  - Mooney, P. (2018). *Chest X-Ray Images (Pneumonia)*. Kaggle.
  - RSNA (2018). *RSNA Pneumonia Detection Challenge*. Kaggle.
  - Rahman, T. (2021). *COVID-19 Radiography Database*. Kaggle.

- **Modèles & Architecture**
  - Simonyan, K. & Zisserman, A. (2014). *Very Deep Convolutional Networks for Large-Scale Image Recognition*. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
  - He, K. et al. (2015). *Deep Residual Learning for Image Recognition*. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)

- **Articles Médicaux**
  - Rajpurkar, P. et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays*. [arXiv:1711.05225](https://arxiv.org/abs/1711.05225)

---

## 📄 Licence

Ce projet est sous licence MIT — voir le fichier [LICENSE](LICENSE) pour plus de détails.

---

<p align="center">
  Projet réalisé dans le cadre d'un cours de Deep Learning — 2024/2025
</p>
