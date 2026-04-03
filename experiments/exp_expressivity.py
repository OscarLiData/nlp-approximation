import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from src.models import Net
from src.train import train
from src.utils import set_seed

# On fixe la graine pour que les résultats soient reproductibles
# (important pour comparer les modèles)
set_seed(0)

# Données

# On crée une fonction cible oscillante (non triviale à approximer)
x = np.linspace(-1, 1, 200)
y = np.sin(10 * x)

# Passage en tenseurs PyTorch (format attendu par le modèle)
x_tensor = torch.tensor(x, dtype=torch.float32).view(-1, 1)
y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# Modèles

# Petit réseau :  faible capacité (risque de sous-apprentissage)
small_model = Net(hidden_size=2, activation='tanh')

# Grand réseau : forte capacité (peut approximer des fonctions complexes)
large_model = Net(hidden_size=100, activation='tanh')

# Entraînement des deux modèles sur les mêmes données
train(small_model, x_tensor, y_tensor, epochs=3000)
train(large_model, x_tensor, y_tensor, epochs=3000)

# Prédictions

# On désactive les gradients (on est en phase d'évaluation)
with torch.no_grad():
    y_small = small_model(x_tensor).numpy()
    y_large = large_model(x_tensor).numpy()


# Perturbation

# Petite perturbation sur l'entrée
epsilon = 0.1
x_perturbed = x_tensor + epsilon

# On regarde comment la sortie change après perturbation
with torch.no_grad():
    y_small_pert = small_model(x_perturbed).numpy()
    y_large_pert = large_model(x_perturbed).numpy()

# Palette de couleurs

ORANGE_FONCE = "#7C3A00"
ORANGE_MED   = "#E8750A"
ORANGE_CLAIR = "#FFBB6B"
BG           = "#FFFFFF"
GRID         = "#F0D9C0"

# Paramètres graphiques globaux
mpl.rcParams.update({
    "font.family":        "serif",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
})

# Création de la figure
fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)

fig.suptitle(
    "Expressivité et stabilité des réseaux de neurones",
    fontsize=14, fontweight="bold", color=ORANGE_FONCE, y=1.02
)

# Graphique 1 — Expressivité

ax1 = axes[0]
ax1.set_facecolor(BG)
ax1.grid(True, color=GRID, linewidth=0.8, linestyle="--")

# Fonction cible (vérité terrain)
ax1.plot(x, y, color=ORANGE_FONCE, linewidth=2.5, label="Fonction cible")

# Approximation par petit réseau (capacité limitée)
ax1.plot(x, y_small, color=ORANGE_MED, linestyle="--",
         linewidth=1.8, label="Petit modèle (h=2)")

# Approximation par grand réseau (beaucoup plus flexible)
ax1.plot(x, y_large, color=ORANGE_CLAIR, linestyle="--",
         linewidth=1.8, label="Grand modèle (h=100)")

ax1.set_title("Expressivité", fontsize=13, fontweight="bold",
              color=ORANGE_FONCE, pad=12)
ax1.set_xlabel("x", fontsize=11, color=ORANGE_FONCE)
ax1.set_ylabel("f(x)", fontsize=11, color=ORANGE_FONCE)
ax1.tick_params(colors=ORANGE_FONCE)
ax1.legend(framealpha=0.6, fontsize=10)

# Graphique 2 — Fragilité

ax2 = axes[1]
ax2.set_facecolor(BG)
ax2.grid(True, color=GRID, linewidth=0.8, linestyle="--")

# Variation de la sortie après perturbation
# mesure de la sensibilité locale du modèle
ax2.plot(x, np.abs(y_small - y_small_pert),
         color=ORANGE_MED, linewidth=1.8,
         label="Petit modèle (h=4)")

ax2.plot(x, np.abs(y_large - y_large_pert),
         color=ORANGE_CLAIR, linewidth=1.8,
         label="Grand modèle (h=100)")

ax2.set_title(f"Fragilité (ε = {epsilon})",
              fontsize=13, fontweight="bold",
              color=ORANGE_FONCE, pad=12)

ax2.set_xlabel("x", fontsize=11, color=ORANGE_FONCE)
ax2.set_ylabel("|f(x) − f(x+ε)|", fontsize=11, color=ORANGE_FONCE)
ax2.tick_params(colors=ORANGE_FONCE)
ax2.legend(framealpha=0.6, fontsize=10)

# Ajustement automatique des marges
plt.tight_layout()

# Sauvegarde de la figure
plt.savefig("figures/expressivity_fragility.png",
            dpi=300, bbox_inches="tight", facecolor=BG)

plt.show()