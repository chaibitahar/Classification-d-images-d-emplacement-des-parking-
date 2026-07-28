# 🅿️ Classification de Places de Stationnement (CNN + Transfer Learning)

Ce projet consiste à classifier automatiquement l'état d'une place de stationnement à partir d'une image, en 3 catégories :

| Classe | Description |
|---|---|
| **0** | Place occupée — une voiture y est stationnée |
| **1** | Place libre — aucune restriction, on peut s'y garer |
| **2** | Place libre mais réglementée — ex. place handicapée, réservée aux livraisons/express, etc. |

L'objectif est d'entraîner un modèle capable de distinguer non seulement une place libre d'une place occupée, mais aussi de repérer les places libres soumises à une condition d'accès particulière — le vrai défi du projet.

---

## 📊 Dataset

- **1 165 images** réparties en 3 classes (dossiers `0/`, `1/`, `2/`), organisées avec `torchvision.datasets.ImageFolder`
- Split : 80% train/val (932 images) / 20% test (233 images), puis 80/20 sur le train/val → 745 train / 187 validation
- Jeu d'entraînement doublé à **1 490 images** en combinant les données originales et augmentées, pour améliorer la robustesse du modèle

---

## 🧠 Méthodologie

Le projet compare plusieurs approches, de la plus simple à la plus performante :

1. **CNN maison (baseline)** — architecture convolutive simple entraînée à partir de zéro
2. **CNN + Data Augmentation** — ajout de transformations (rotation, flip, etc.) pour réduire le surapprentissage
3. **CNN + Random Erasing** — technique d'augmentation supplémentaire simulant des occlusions
4. **Combinaison des jeux augmentés** — doublement du jeu d'entraînement (745 → 1 490 images)
5. **Transfer Learning (ResNet50, feature extraction)** — ResNet50 pré-entraîné sur ImageNet, seule la dernière couche (`fc`) est entraînée
6. **Fine-tuning (ResNet50)** — dégel de `layer4` en plus de la couche finale, avec un taux d'apprentissage réduit

Chaque modèle utilise l'**early stopping** (patience configurable) pour éviter le surapprentissage et sauvegarder automatiquement les meilleurs poids.

---

## 📈 Résultats

![Tableau comparatif des modèles](images/tableau_comparatif_modeles.png)

Le meilleur modèle est le **ResNet50 fine-tuné**, entraîné sur le jeu de données augmenté combiné (1 490 images) avec dégel du `layer4` :

- Meilleur compromis précision / temps d'entraînement (~42 minutes)
- Tous les F1-scores par classe dépassent 95%

![Matrice de confusion - ResNet50 fine-tuné](images/matrice_confusion_resnet50_finetune.png)

### Analyse des erreurs

L'examen des images mal classées a permis d'identifier plusieurs causes récurrentes d'erreur :
- Marquages au sol usés ou peu visibles, confondus avec des symboles d'interdiction
- Panneaux de restriction trop petits, hauts ou uniquement textuels (non symboliques)
- Quelques erreurs d'étiquetage lors de la collecte des données (classe 0 vs classe 2)
- Distinction classe 1 / classe 2 = le principal défi du projet (place libre simple vs. place libre réglementée)

![Exemples d'erreurs de classification](images/exemples_erreurs_classification.png)

---

## 🚧 Défis rencontrés

- Distinguer la classe 1 (libre) de la classe 2 (libre mais réglementée) est la tâche la plus difficile — la différence tient souvent à un petit symbole ou panneau
- Une augmentation de données trop simple a d'abord dégradé les performances
- Le vrai gain est venu du **doublement du jeu d'entraînement** (données originales + augmentées combinées), plutôt que de l'augmentation seule
- Le transfer learning en feature extraction pure (tête seule) n'a pas suffi (précision proche du CNN simple, ~71%) — c'est le **fine-tuning** du `layer4` qui a permis le saut de performance

---

## ⚙️ Installation et utilisation

```bash
# Cloner le dépôt
git clone https://github.com/chaibitahar/<nom-du-depot>.git
cd <nom-du-depot>

# Installer les dépendances
pip install -r requirements.txt

# Lancer le notebook
jupyter notebook classification_places_parking.ipynb
```

> ⚠️ Le dataset d'images (dossier `extracted/` avec sous-dossiers `0/`, `1/`, `2/`) n'est pas inclus dans ce dépôt en raison de sa taille. Placez vos propres images dans cette structure pour reproduire l'entraînement.

---

## 🛠️ Stack technique

- **Python**, **PyTorch**, **Torchvision**
- **ResNet50** (transfer learning & fine-tuning)
- **scikit-learn** (matrice de confusion, rapport de classification)
- **Matplotlib / Seaborn** (visualisation)

---

## 👤 Auteur

**Tahar Chaibi** — [github.com/chaibitahar](https://github.com/chaibitahar)
