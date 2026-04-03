# 📘 NLP Approximation — Expressivity and Stability

This project explores a fundamental question in modern machine learning :

> Why are NLP models both highly expressive and surprisingly unstable ?

It is based on a research thesis investigating the link between approximation theory, embedding geometry, and robustness in NLP.

---

## 🎯 Objective

The goal is to analyze NLP models (such as BERT) as function approximators and to understand a key trade-off :

- more expressive models capture complex patterns  
- but they are also more sensitive to small perturbations  

In short : **performance comes with fragility**.

---

## 🧠 Core Idea

NLP models operate on continuous vector representations called *embeddings*, rather than directly on words.

This allows discrete language to be processed in a continuous space.  
However, this comes with a critical consequence :

> the embedding space can be globally structured, yet locally unstable.

This local instability plays a key role in the behavior and robustness of modern models.

---

## 🧪 Experiments

Three experiments illustrate this phenomenon :

### 1. Expressivity vs Fragility
A small neural network fails to approximate a complex function, while a larger one succeeds. However, the larger model is significantly more sensitive to small input perturbations.

### 2. Geometry of Embeddings
Using BERT embeddings, we compare PCA (linear) and UMAP (non-linear) projections. While the global structure remains organized, local neighborhoods are unstable.

### 3. Adversarial Instability (BERT)
Small perturbations are applied to embeddings, and changes in nearest neighbors are measured. Even minor perturbations lead to significant changes, revealing instability in semantic similarity.

---

## 🔬 Interpretation

These results reflect a fundamental theoretical insight :

> there is an inherent trade-off between expressivity and stability.

Highly expressive models create regions where small variations can produce large effects.  
This instability is therefore not only a training issue, but a structural property of the models.

---

## 🗂️ Project Structure
articles/ # research papers
experiments/ # experimental scripts
figures/ # generated figures
images/ # final visuals
src/ # models and training code

articles/ # research papers
experiments/ # experimental scripts
figures/ # generated figures
images/ # final visuals
src/ # models and training code

---

## ⚙️ Usage

Install dependencies :
pip install -r requirements.txt

Run experiments manually :
python experiments/exp_expressivity.py
python experiments/exp_geometry_embeddings.py
python experiments/exp_adversarial.py

Or using the Makefile :
make expressivity
make geometry
make adversarial
make all

---

## 📦 Main Dependencies

- PyTorch  
- Transformers (Hugging Face)  
- NumPy  
- Matplotlib  
- Scikit-learn  
- UMAP  

---

## 🚀 Conclusion

This project shows that :

- NLP models act as high-dimensional function approximators  
- their internal geometry strongly influences their behavior  
- their instability is, to some extent, unavoidable  
