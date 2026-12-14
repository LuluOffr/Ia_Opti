"""
Module de prédiction pour l'app Streamlit — contrôle qualité de pièces de fonderie.

Ne fait AUCUN entraînement : il charge le modèle entraîné sur Colab
(dossier export_app/ issu du notebook controle_qualite_fonderie.ipynb)
et reproduit exactement le prétraitement de l'entraînement.

Utilisation :
    from controle_qualite import Inspecteur
    insp = Inspecteur("modeles/export_app")
    res = insp.inspecter(fichier_image)        # chemin ou fichier uploadé Streamlit
    res["decision"], res["p_defaut"]
    carte = insp.gradcam(fichier_image)        # heatmap 224x224 entre 0 et 1
"""
import json
import os

import numpy as np
from PIL import Image

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
import keras  # noqa: E402
from keras.applications.vgg16 import preprocess_input  # noqa: E402

ACCEPTE, REJET, DOUTE = "ACCEPTÉ", "REJET", "CONTRÔLE HUMAIN"


class Inspecteur:
    def __init__(self, dossier_export):
        with open(os.path.join(dossier_export, "config.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        self._verifier_versions()
        self.model = keras.models.load_model(
            os.path.join(dossier_export, self.config["modele"]), compile=False)
        self.img_size = tuple(self.config["img_size"])
        self.seuil = float(self.config["seuil"])
        self.marge = float(self.config["marge_doute"])
        self._preparer_gradcam()

    # ---------- prétraitement : IDENTIQUE à l'entraînement ----------
    def charger_image(self, source):
        """Chemin ou fichier (ex. st.file_uploader) -> (image uint8 224x224x3, tenseur modèle 1x224x224x3)."""
        if hasattr(source, "seek"):
            source.seek(0)
        arr = np.asarray(Image.open(source).convert("RGB"), dtype=np.float32)
        redim = tf.image.resize(arr, self.img_size, method="bilinear")
        return redim.numpy().astype("uint8"), preprocess_input(redim[None, ...])

    # ---------- décision à 3 issues ----------
    def decider(self, p_defaut, seuil=None, marge=None):
        seuil = self.seuil if seuil is None else seuil
        marge = self.marge if marge is None else marge
        if abs(p_defaut - seuil) < marge:
            return DOUTE
        return REJET if p_defaut >= seuil else ACCEPTE

    def inspecter(self, source, seuil=None, marge=None):
        img, x = self.charger_image(source)
        p = float(self.model(x, training=False).numpy()[0, 0])
        return {"image": img, "p_defaut": p, "decision": self.decider(p, seuil, marge)}

    def inspecter_lot(self, sources, seuil=None, marge=None, taille_batch=16):
        """Liste de chemins/fichiers -> liste de résultats (sans les images, pour économiser la mémoire)."""
        resultats = []
        for i in range(0, len(sources), taille_batch):
            paquet = sources[i:i + taille_batch]
            x = tf.concat([self.charger_image(s)[1] for s in paquet], axis=0)
            p = self.model(x, training=False).numpy()[:, 0]
            for s, pi in zip(paquet, p):
                nom = getattr(s, "name", None) or os.path.basename(str(s))
                resultats.append({"fichier": nom, "p_defaut": float(pi),
                                  "decision": self.decider(float(pi), seuil, marge)})
        return resultats

    # ---------- Grad-CAM ----------
    def _preparer_gradcam(self):
        noms = [c.name for c in self.model.layers]
        self._vgg = self.model.get_layer(self.config.get("backbone", "vgg16"))
        couche = self.config.get("derniere_couche_conv", "block5_conv3")
        self._conv = keras.Model(self._vgg.inputs, self._vgg.get_layer(couche).output)
        # couches de VGG16 après block5_conv3 (block5_pool), puis la tête du modèle
        idx = [c.name for c in self._vgg.layers].index(couche)
        self._suite = self._vgg.layers[idx + 1:] + self.model.layers[noms.index(self._vgg.name) + 1:]

    def gradcam(self, source):
        img, x = self.charger_image(source)
        with tf.GradientTape() as tape:
            conv = self._conv(x, training=False)
            tape.watch(conv)
            h = conv
            for couche in self._suite:
                h = couche(h, training=False)
            p = h[:, 0]
        g = tape.gradient(p, conv)
        poids = tf.reduce_mean(g, axis=(1, 2))
        carte = tf.nn.relu(tf.reduce_sum(conv * poids[:, None, None, :], axis=-1))[0]
        carte = carte / (tf.reduce_max(carte) + 1e-8)
        carte = tf.image.resize(carte[..., None], self.img_size).numpy()[..., 0]
        return img, carte, float(p[0])

    # ---------- divers ----------
    def _verifier_versions(self):
        v = self.config.get("versions", {}).get("keras")
        if v and v.split(".")[:2] != keras.__version__.split(".")[:2]:
            print(f"[controle_qualite] Attention : modèle sauvé avec Keras {v}, "
                  f"Keras local {keras.__version__}. Installer requirements_app.txt en cas d'erreur.")
