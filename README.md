# Approximation en NLP — Expressivité et Stabilité

Ce projet explore une question en apprentissage automatique au cœur de nombreux travaux, tant académiques qu’applicatifs :

Pourquoi les modèles de NLP, en particulier les architectures de type Transformers, combinent-ils une forte capacité d’approximation dans des espaces de grande dimension avec une instabilité locale des représentations, et comment cette propriété se manifeste-t-elle dans la structure et la robustesse des embeddings ?

Il s’inscrit dans le cadre d’un travail de recherche portant sur le lien entre théorie de l’approximation, géométrie des embeddings et robustesse des modèles de traitement du langage.

---

## 🎯 Objectif

L’objectif est d’analyser les modèles de NLP (comme BERT) en tant qu’approximateurs de fonctions, et de mettre en évidence un compromis fondamental :

- des modèles plus expressifs capturent des structures complexes  
- mais ils deviennent également plus sensibles aux perturbations  

Je peux le formuler également ainsi : la performance s’accompagne d’une forme de fragilité.

---

## 💡 Idée centrale

Les modèles de NLP manipulent des représentations vectorielles continues appelées *embeddings*, plutôt que des mots discrets.

Cela permet de traiter le langage dans un espace continu. Cependant, cela implique que l’espace des embeddings peut être globalement structuré, mais localement instable.

---

## 🧪 Expériences

Trois expériences illustrent ce phénomène :

### 1. Expressivité vs Fragilité
Un petit réseau de neurones ne parvient pas à approximer une fonction complexe, tandis qu’un réseau plus large y parvient.  
Cependant, ce dernier devient nettement plus sensible à de petites perturbations en entrée.

---

### 2. Géométrie des embeddings
À partir des embeddings de BERT, on compare des projections :

- PCA (linéaire)  
- UMAP (non linéaire)  

On observe que la structure globale reste cohérente, mais que les voisinages locaux sont instables.

---

### 3. Instabilité adversariale (BERT)
De faibles perturbations sont appliquées aux embeddings, puis on mesure les changements dans les plus proches voisins.

Résultat : même des perturbations minimes entraînent des modifications importantes, révélant une instabilité de la similarité sémantique.

---

## 🧠 Interprétation

Ces observations traduisent une idée théorique profonde :

> il existe un compromis intrinsèque entre expressivité et stabilité.

Les modèles très expressifs créent des régions où de faibles variations en entrée produisent de grands effets en sortie.  
Cette instabilité n’est donc pas uniquement liée à l’entraînement, mais constitue une propriété structurelle des modèles.

---

## 📁 Structure du projet
articles/ # articles de recherche
experiments/ # scripts expérimentaux
figures/ # figures générées
images/ # visuels finaux
src/ # modèles et code d'entraînement


---

## ⚙️ Utilisation

### Installation des dépendances

pip install -r requirements.txt

---

## Exécution manuelle 

python experiments/exp_expressivity.py
python experiments/exp_geometry_embeddings.py
python experiments/exp_adversarial.py


---

## Via Makefile

make expressivity
make geometry
make adversarial
make all


---

## 📦 Dépendances principales


PyTorch
Transformers (Hugging Face)
NumPy
Matplotlib
Scikit-learn
UMAP


