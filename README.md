# WWW2025 MM-CTR Challenge : Task 1 + Task 2

Prédiction de CTR multimodale en cascade sur **MicroLens-1M (x2)**, pour le challenge
[WWW2025 EReL@MIR MM-CTR](https://erel-mir.github.io/challenge/mmctr-track2) (CodaBench 5372).

Le projet tient dans **un seul notebook** exécutable de haut en bas sur Kaggle (GPU Tesla T4) :
`MMCTR_Task1_Task2_COMPLETE.ipynb`.

![Architecture générale](docs/architecture_generale.png)

## Le challenge en bref

Pour chaque ligne `(utilisateur, item)`, prédire la probabilité de clic (**CTR**). La métrique est l'**AUC**.
Chaque item (vidéo) possède un embedding de texte BERT (768 dim), un embedding d'image CLIP RN50 (1024 dim) et des tags.

| Tâche | Objectif |
|---|---|
| **Task 1** | Produire un embedding de 128 dimensions par item. Il est jugé en l'injectant dans un DIN officiel fixe. |
| **Task 2** | Prédire le clic avec un modèle libre, à partir d'embeddings d'items. |
| **Task 1&2** (ce projet) | Faire les deux, avec **deux modèles séparés** reliés par un fichier d'embeddings. |

### Règles respectées

- Aucune feature supplémentaire : **pas d'`user_id`, de `timestamp` ni de `hist_seq_ts`** comme features
  (seulement pour des contrôles de fuite).
- Un seul réseau de neurones, pas d'ensemble de modèles, pas d'arbres.
- Aucune donnée externe.
- Task 1 n'utilise **aucun label** de clic.
- Les labels de validation ne servent jamais à calculer les gradients.

## Solution

### Task 1 : encodeur multimodal sans label

- Trois encodeurs : texte (768 → 512 → 128), image (1024 → 512 → 128) et tags (embedding de 64 dim pondéré par l'IDF → 128).
- Fusion à porte masquée : poids appris par modalité, jetons « manquant », connexion résiduelle.
  La sortie est un vecteur de 128 dimensions, normalisé en L2. L'item 0 (padding) vaut zéro.
- Cinq pertes combinées : alignement texte ↔ image (InfoNCE symétrique), alignement fusion ↔ modalités,
  deux vues bruitées (uniformité), reconstruction par cosinus, régularisation variance/covariance.
- Robustesse aux modalités manquantes ou invalides : modality dropout de 20 %, bruit d'entrée, NaN/Inf/vecteurs nuls traités comme manquants.
- Les projecteurs sont entraînés (pas de projection aléatoire figée).

### Task 2 : prédiction du clic

- **Référence** : réplique PyTorch du DIN officiel (FuxiCTR 2.3.10), avec le même nombre de paramètres que le code officiel
  (4 567 298 pour `embedding_dim=32`, vérifié).
- **Modèle amélioré (MM-DIN-Transformer)** : Transformer pré-norm de 2 couches sur l'historique (jusqu'à 64 items),
  positions par récence, jeton ancre (jamais de NaN, même avec un historique vide), deux attentions cibles
  (DIN sur les représentations brutes et sur les sorties du Transformer), MLP 1024-512-256 avec BatchNorm.
- **Lutte contre le surapprentissage** : dropout sur l'embedding d'`item_id`, régularisation L2 des embeddings,
  EMA des poids, évaluation 3 fois par epoch.
- **Entraînement** : AMP fp16, gradient clipping, scheduler, early stopping, checkpoints avec reprise.
- Features : `item_id`, `item_tags`, `item_emb_d128` (embeddings Task 1, figés), `likes_level`, `views_level`, `hist_seq`.

## Résultats

AUC de **validation** (340 220 lignes), obtenues sur Kaggle T4 :

| Modèle | AUC | LogLoss | PR-AUC |
|---|---|---|---|
| DIN (réplique) + embeddings organisateurs | 0,7635 | 0,4266 | 0,4547 |
| DIN (réplique) + embeddings Task 1 | 0,7616 | 0,4282 | 0,4524 |
| Transformer A (reg 1e-6, dropout d'id 0,1) | 0,7663 | 0,4254 | 0,4604 |
| **Transformer B (reg 1e-5, dropout d'id 0,2), soumis** | **0,7839** | 0,4164 | 0,4848 |
| Transformer C (E=32, reg 3e-5) | 0,7745 | 0,4240 | 0,4698 |
| Transformer D (E=32, reg 3e-5, 14 epochs) | 0,7808 | 0,4222 | 0,4804 |

Évaluation Task 1 avec le **code officiel** (FuxiCTR 2.3.10, DIN fixe) sur nos embeddings : AUC de validation **0,7586**.

### Lecture des résultats

- Le Transformer régularisé apporte **+0,022 d'AUC** face au DIN, à embeddings identiques.
- Nos embeddings Task 1 ne battent **pas** ceux des organisateurs (−0,0019 avec le même DIN, dans le bruit). Le gain vient de Task 2, pas de Task 1.
- Le bruit entre exécutions identiques est d'environ **±0,005** (la config B a donné 0,7842, 0,7794 puis 0,7839).
  Les différences plus petites que cela ne sont pas interprétables.
- Ce sont des AUC de validation, avec un meilleur point choisi sur la validation : elles sont légèrement optimistes.
  Elles ne sont **pas** le score du leaderboard.

Score CodaBench : à renseigner après évaluation de `submission.zip`.

## Reproduire

1. Sur Kaggle, importer le notebook, choisir **GPU T4** et activer **Internet** (nécessaire pour la section 15, qui récupère le code officiel).
2. Ajouter en entrée un dataset contenant les 5 fichiers `train.parquet`, `valid.parquet`, `test_unlabeled.parquet`,
   `item_info.parquet`, `item_raw_feature.parquet` de **MicroLens_1M_x2**.
   Le notebook les cherche automatiquement dans `/kaggle/input/`.
3. Test rapide : définir `MMCTR_DEBUG=1` (échantillon réduit, résultats non valides pour une soumission).
4. Exécution complète : **Save Version → Save & Run All (Commit)**. La session complète de ce projet a duré environ 6,3 h.

Fichiers produits dans `/kaggle/working/` : `task1_model.pt`, `task1_embeddings.npy`, `item_info_task1.parquet`,
`submission.csv`, `submission.zip` (contient `prediction.csv` à la racine, colonnes `ID` et `Task1&2`).

### Structure du dépôt

```
.
├── MMCTR_Task1_Task2_COMPLETE.ipynb
├── README.md
├── docs/architecture_generale.png
├── results/            # CSV, JSON et graphiques de l'exécution
└── presentation/       # support de présentation
```

## Limites

- Résultats obtenus avec une seule graine par configuration : le bruit entre exécutions est important.
- Le nom de colonne `Task1&2` vient du README officiel. Le script officiel `prediction.py` écrit encore `Task1` ;
  vérifier le schéma exact sur la page de soumission CodaBench.
- Vérifier que le dataset vient bien de **MicroLens_1M_x2** : la version x1 contenait une fuite de label (d'après le README officiel).
- Les poids, embeddings et données ne sont pas versionnés dans ce dépôt (voir `.gitignore`).

## Références

- Dépôt officiel : https://github.com/reczoo/WWW2025_MMCTR_Challenge
- FuxiCTR : https://github.com/reczoo/FuxiCTR
- Page du challenge : https://erel-mir.github.io/challenge/mmctr-track2

Les données MicroLens ont leur propre licence : elles ne sont pas redistribuées ici.
