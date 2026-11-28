# ==== À MODIFIER SELON LA MACHINE : dossier qui contient les images .tif ====
CHEMIN_IMAGES = r"C:\Users\pontr\OneDrive - polymtl\Lenovo IdeaPAD\Ecole\A2026\GBM3610\Rapport 2\Photos Microscope\GBM3610\Lab 7\TP7_eq3"
# ============================================================================

"""
Comptage automatique de la transfection – Labo 7 GBM3610
- Noyaux : maxima locaux sur l'image bleue (Hoechst), seuil d'Otsu
- Cellules vertes : objets au-dessus de k × le bruit du puits 3 (contrôle négatif)
- Correction de l'éclairage inégal : signal divisé par l'éclairage local
Dépendances : pip install numpy pillow scipy scikit-image
"""
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from skimage import feature, filters, measure, morphology

DOSSIER = Path(CHEMIN_IMAGES)
K_SEUILS = (5, 6, 8)   # seuils testés ; 6 = valeur retenue
K_RETENU = 6
TAILLE_MIN = 60        # aire minimale d'une cellule verte (pixels)


def charger(nom):
    return np.array(Image.open(DOSSIER / nom).convert("RGB")).astype(float)


def fond_local(x):
    """Image lissée et estimation du fond (médiane à grande échelle)."""
    lisse = nd.gaussian_filter(x, 2)
    fond = nd.median_filter(lisse[::4, ::4], size=25)
    fond = nd.zoom(fond, 4, order=1)[: x.shape[0], : x.shape[1]]
    return lisse, fond


def retirer_petits(masque):
    """Compatible avec les anciennes et nouvelles versions de scikit-image."""
    try:
        return morphology.remove_small_objects(masque, max_size=TAILLE_MIN)
    except TypeError:
        return morphology.remove_small_objects(masque, min_size=TAILLE_MIN + 1)


# 1) Prétraitement des trois puits
R = {}
for i in (1, 2, 3):
    vert = charger(f"Vert_10x_puit{i}.tif")[:, :, 1]
    bleu = charger(f"Blue_10x_puit{i}.tif")[:, :, 2]

    v_lisse, v_fond = fond_local(vert)
    eclairage = nd.gaussian_filter(vert, 40)
    masque = eclairage > 0.4 * np.percentile(eclairage, 95)   # exclut les coins sombres

    vert_norm = (v_lisse - v_fond) / np.maximum(v_fond, 1)
    b_lisse = nd.gaussian_filter(bleu, 1.5)
    b_fond = nd.gaussian_filter(bleu, 25)
    bleu_norm = (b_lisse - b_fond) / np.maximum(b_fond, 1)

    R[i] = dict(vert=vert, bleu=bleu, vn=vert_norm, bn=bleu_norm, M=masque)

# 2) Bruit de référence : puits 3 (aucun ADN)
bruit = np.std(R[3]["vn"][R[3]["M"]])

# 3) Comptage
resultats = {}
for i in (1, 2, 3):
    r = R[i]
    M = r["M"]
    seuil_noyaux = filters.threshold_otsu(r["bn"][M])
    avant_plan = (r["bn"] > seuil_noyaux) & M
    noyaux = feature.peak_local_max(r["bn"], min_distance=7, labels=avant_plan.astype(int))

    nb_verts = {}
    for k in K_SEUILS:
        m = retirer_petits((r["vn"] > k * bruit) & M)
        nb_verts[k] = measure.label(m).max()
    masque_vert = retirer_petits((r["vn"] > K_RETENU * bruit) & M)
    resultats[i] =
