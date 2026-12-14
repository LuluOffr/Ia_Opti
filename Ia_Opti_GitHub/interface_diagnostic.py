"""
=============================================================================
 DIAGNOSTIC DE DEFAUTS MOTEUR PAR IMAGES THERMIQUES - Interface graphique
=============================================================================
Version bureau (hors Colab) du projet : un CNN (VGG16 / ResNet50 en transfer
learning) classe des images thermiques de moteur en plusieurs types de defauts.

L'interface reprend le pipeline en onglets :
    1. Donnees      -> choisir le dataset (dossier de classes ou .zip)
    2. Nettoyage    -> recadrer pour enlever barre d'echelle / logo / texte
    3. Entrainement -> lancer l'apprentissage, courbes en direct
    4. Evaluation   -> matrice de confusion + rapport par classe
    5. Prediction   -> tester une image et verifier la classe

-----------------------------------------------------------------------------
 INSTALLATION (une seule fois, dans un terminal) :
    pip install customtkinter tensorflow scikit-learn matplotlib seaborn pillow
 LANCEMENT :
    python interface_diagnostic.py
-----------------------------------------------------------------------------
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # reduit les logs TensorFlow

import shutil
import random
import threading
import queue
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import customtkinter as ctk
from tkinter import filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_pre
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_pre
from sklearn.metrics import classification_report, confusion_matrix

tf.get_logger().setLevel("ERROR")

# --------------------------------------------------------------------------
# Constantes & theme
# --------------------------------------------------------------------------
IMG_SIZE = (224, 224)
IMG_EXT  = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SEED     = 42
PRE_FN   = {"VGG16": vgg_pre, "ResNet50": resnet_pre}

PANEL   = "#2b2b2b"
TXT     = "#dddddd"
ACCENT  = "#3a7ebf"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# --------------------------------------------------------------------------
# Fonctions utilitaires (identiques au notebook)
# --------------------------------------------------------------------------
def trouver_dossier_classes(base):
    """Renvoie le dossier qui contient directement les sous-dossiers de classes."""
    base = Path(base)
    for d in [base, *base.rglob("*")]:
        if d.is_dir():
            sous = [s for s in d.iterdir() if s.is_dir()]
            if len(sous) >= 2 and all(
                any(f.suffix.lower() in IMG_EXT for f in s.iterdir() if f.is_file())
                for s in sous):
                return d
    return None


def style_ax(ax, fig):
    """Applique le theme sombre a un graphique matplotlib."""
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color("#555555")
    ax.tick_params(colors=TXT, labelsize=8)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color("#ffffff")


# --------------------------------------------------------------------------
# Callback Keras -> envoie la progression a l'interface via une file
# --------------------------------------------------------------------------
class GuiCallback(tf.keras.callbacks.Callback):
    def __init__(self, q, total):
        super().__init__()
        self.q = q
        self.total = total

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.q.put(("epoch", {"e": epoch + 1, **logs}))
        self.q.put(("progress", (epoch + 1) / self.total))


# ==========================================================================
# APPLICATION
# ==========================================================================
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Diagnostic de defauts moteur - Images thermiques")
        self.geometry("1040x720")
        self.minsize(900, 640)

        # Etat
        self.source_dir = None
        self.work       = Path("projet_thermique_work")
        self.clean_dir  = self.work / "images_propres"
        self.dataset_dir = self.work / "dataset"
        self.coupe = {"haut": 0.06, "bas": 0.06, "gauche": 0.0, "droite": 0.15}
        self.sample_img = None
        self.model = None
        self.class_names = None
        self.preprocess_fn = None
        self.hist = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}

        self.q = queue.Queue()

        # En-tete
        header = ctk.CTkLabel(
            self, text="  Diagnostic thermique de defauts moteur",
            font=ctk.CTkFont(size=22, weight="bold"), anchor="w")
        header.pack(fill="x", padx=20, pady=(16, 4))

        self.tabs = ctk.CTkTabview(self, width=1000, height=640)
        self.tabs.pack(fill="both", expand=True, padx=16, pady=10)
        for name in ["1. Donnees", "2. Nettoyage", "3. Entrainement",
                     "4. Evaluation", "5. Prediction"]:
            self.tabs.add(name)

        self._build_tab_donnees()
        self._build_tab_nettoyage()
        self._build_tab_entrainement()
        self._build_tab_evaluation()
        self._build_tab_prediction()

        self.after(150, self._poll)   # boucle qui lit la file de messages

    # ----------------------------------------------------------------------
    # ONGLET 1 : DONNEES
    # ----------------------------------------------------------------------
    def _build_tab_donnees(self):
        t = self.tabs.tab("1. Donnees")
        ctk.CTkLabel(t, text="Choisis le dataset : un dossier contenant un "
                     "sous-dossier par classe, ou une archive .zip.",
                     wraplength=900, justify="left").pack(anchor="w", padx=16, pady=(14, 8))

        bar = ctk.CTkFrame(t, fg_color="transparent")
        bar.pack(fill="x", padx=16)
        ctk.CTkButton(bar, text="Choisir un dossier...",
                      command=self.choisir_dossier).pack(side="left", padx=(0, 10))
        ctk.CTkButton(bar, text="Choisir un .zip...",
                      command=self.choisir_zip).pack(side="left")

        self.info_box = ctk.CTkTextbox(t, height=380, font=ctk.CTkFont(family="monospace", size=12))
        self.info_box.pack(fill="both", expand=True, padx=16, pady=14)
        self.info_box.insert("end", "Aucun dataset charge pour l'instant.\n")
        self.info_box.configure(state="disabled")

    def choisir_dossier(self):
        path = filedialog.askdirectory(title="Dossier du dataset")
        if path:
            self._charger_source(path)

    def choisir_zip(self):
        path = filedialog.askopenfilename(
            title="Archive .zip du dataset", filetypes=[("Archives zip", "*.zip")])
        if not path:
            return
        dest = self.work / "images_brutes"
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(path, "r") as z:
                z.extractall(dest)
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible d'ouvrir le zip :\n{e}")
            return
        self._charger_source(dest)

    def _charger_source(self, path):
        src = trouver_dossier_classes(path)
        if src is None:
            messagebox.showerror(
                "Dataset invalide",
                "Aucun sous-dossier de classes trouve.\n"
                "Le dataset doit contenir un dossier par classe (HFL, HML, ...).")
            return
        self.source_dir = src
        classes = [d for d in src.iterdir() if d.is_dir()]

        self.info_box.configure(state="normal")
        self.info_box.delete("1.0", "end")
        self.info_box.insert("end", f"Dossier des classes :\n  {src}\n\n")
        self.info_box.insert("end", f"{len(classes)} classes detectees :\n\n")
        total = 0
        for c in sorted(classes, key=lambda x: x.name):
            n = len([f for f in c.iterdir() if f.suffix.lower() in IMG_EXT])
            total += n
            self.info_box.insert("end", f"   {c.name:<10}  {n:>4} images\n")
        self.info_box.insert("end", f"\n   {'TOTAL':<10}  {total:>4} images\n")
        self.info_box.configure(state="disabled")

        # Prepare une image d'apercu pour l'onglet nettoyage
        for c in classes:
            imgs = [f for f in c.iterdir() if f.suffix.lower() in IMG_EXT]
            if imgs:
                self.sample_img = imgs[0]
                break
        self.status_net.configure(text="Dataset charge. Regle le recadrage puis applique.")

    # ----------------------------------------------------------------------
    # ONGLET 2 : NETTOYAGE (recadrage)
    # ----------------------------------------------------------------------
    def _build_tab_nettoyage(self):
        t = self.tabs.tab("2. Nettoyage")
        left = ctk.CTkFrame(t, width=300)
        left.pack(side="left", fill="y", padx=(14, 8), pady=14)
        right = ctk.CTkFrame(t, fg_color=PANEL)
        right.pack(side="right", fill="both", expand=True, padx=(8, 14), pady=14)

        ctk.CTkLabel(left, text="Fraction a couper sur chaque bord",
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=12, pady=(12, 8))

        self.sliders = {}
        for bord in ["haut", "bas", "gauche", "droite"]:
            row = ctk.CTkFrame(left, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=4)
            lab = ctk.CTkLabel(row, text=f"{bord:<7} {self.coupe[bord]:.2f}", width=110, anchor="w")
            lab.pack(side="left")
            s = ctk.CTkSlider(row, from_=0, to=0.4, number_of_steps=40,
                              command=lambda v, b=bord, l=lab: self._maj_slider(b, v, l))
            s.set(self.coupe[bord])
            s.pack(side="left", fill="x", expand=True)
            self.sliders[bord] = s

        ctk.CTkButton(left, text="Apercu avant / apres",
                      command=self.apercu_recadrage).pack(fill="x", padx=12, pady=(16, 6))
        ctk.CTkButton(left, text="Appliquer le recadrage",
                      command=self.appliquer_recadrage).pack(fill="x", padx=12, pady=6)
        ctk.CTkButton(left, text="Creer train / val / test",
                      fg_color="#2d6a4f", hover_color="#1b4332",
                      command=self.creer_split).pack(fill="x", padx=12, pady=6)

        self.status_net = ctk.CTkLabel(left, text="Charge d'abord un dataset (onglet 1).",
                                       wraplength=260, justify="left", text_color="#9ad0ec")
        self.status_net.pack(anchor="w", padx=12, pady=14)

        self.fig_net = Figure(figsize=(6, 4.2), dpi=100)
        self.ax_net1 = self.fig_net.add_subplot(1, 2, 1)
        self.ax_net2 = self.fig_net.add_subplot(1, 2, 2)
        self.canvas_net = FigureCanvasTkAgg(self.fig_net, master=right)
        self.canvas_net.get_tk_widget().pack(fill="both", expand=True)

    def _maj_slider(self, bord, val, label):
        self.coupe[bord] = float(val)
        label.configure(text=f"{bord:<7} {self.coupe[bord]:.2f}")

    def recadrer(self, im):
        L, H = im.size
        g = int(L * self.coupe["gauche"]); d = int(L * (1 - self.coupe["droite"]))
        h = int(H * self.coupe["haut"]);   b = int(H * (1 - self.coupe["bas"]))
        return im.crop((g, h, max(d, g + 1), max(b, h + 1)))

    def apercu_recadrage(self):
        if not self.sample_img:
            messagebox.showwarning("Attention", "Charge d'abord un dataset (onglet 1).")
            return
        im = Image.open(self.sample_img).convert("RGB")
        self.ax_net1.clear(); self.ax_net2.clear()
        self.ax_net1.imshow(im); self.ax_net1.set_title("AVANT")
        self.ax_net2.imshow(self.recadrer(im)); self.ax_net2.set_title("APRES")
        for ax in (self.ax_net1, self.ax_net2):
            ax.axis("off"); style_ax(ax, self.fig_net)
        self.fig_net.tight_layout()
        self.canvas_net.draw()

    def appliquer_recadrage(self):
        if not self.source_dir:
            messagebox.showwarning("Attention", "Charge d'abord un dataset (onglet 1).")
            return
        if self.clean_dir.exists():
            shutil.rmtree(self.clean_dir)
        n = 0
        for cls in [d for d in self.source_dir.iterdir() if d.is_dir()]:
            out = self.clean_dir / cls.name
            out.mkdir(parents=True, exist_ok=True)
            for f in cls.iterdir():
                if f.suffix.lower() in IMG_EXT:
                    self.recadrer(Image.open(f).convert("RGB")).save(out / f.name)
                    n += 1
            self.update_idletasks()
        self.status_net.configure(text=f"{n} images recadrees -> images_propres/.\n"
                                        "Tu peux creer le split.")

    def creer_split(self):
        if not self.clean_dir.exists():
            messagebox.showwarning("Attention", "Applique d'abord le recadrage.")
            return
        random.seed(SEED)
        if self.dataset_dir.exists():
            shutil.rmtree(self.dataset_dir)
        recap = []
        for cls in [d for d in self.clean_dir.iterdir() if d.is_dir()]:
            imgs = [f for f in cls.iterdir() if f.suffix.lower() in IMG_EXT]
            random.shuffle(imgs)
            nt, nv = int(len(imgs) * 0.70), int(len(imgs) * 0.15)
            subsets = {"train": imgs[:nt], "val": imgs[nt:nt + nv], "test": imgs[nt + nv:]}
            for sub, fs in subsets.items():
                dd = self.dataset_dir / sub / cls.name
                dd.mkdir(parents=True, exist_ok=True)
                for f in fs:
                    shutil.copy2(f, dd / f.name)
            recap.append((cls.name, len(subsets["train"]), len(subsets["val"]), len(subsets["test"])))
        txt = "Split cree (70/15/15) :\n" + "\n".join(
            f"  {c:<6} train {a}  val {b}  test {d}" for c, a, b, d in recap)
        self.status_net.configure(text=txt)
        messagebox.showinfo("OK", "Dataset pret. Passe a l'onglet Entrainement.")

    # ----------------------------------------------------------------------
    # ONGLET 3 : ENTRAINEMENT
    # ----------------------------------------------------------------------
    def _build_tab_entrainement(self):
        t = self.tabs.tab("3. Entrainement")
        left = ctk.CTkFrame(t, width=300)
        left.pack(side="left", fill="y", padx=(14, 8), pady=14)
        right = ctk.CTkFrame(t, fg_color=PANEL)
        right.pack(side="right", fill="both", expand=True, padx=(8, 14), pady=14)

        ctk.CTkLabel(left, text="Modele", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=12, pady=(12, 2))
        self.modele_var = ctk.CTkOptionMenu(left, values=["VGG16", "ResNet50"])
        self.modele_var.pack(fill="x", padx=12, pady=4)

        ctk.CTkLabel(left, text="Nombre d'epoques", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=12, pady=(12, 2))
        self.epoques_lab = ctk.CTkLabel(left, text="20")
        self.epoques_lab.pack(anchor="w", padx=12)
        self.epoques = ctk.CTkSlider(left, from_=5, to=50, number_of_steps=45,
                                     command=lambda v: self.epoques_lab.configure(text=str(int(v))))
        self.epoques.set(20)
        self.epoques.pack(fill="x", padx=12, pady=4)

        self.btn_train = ctk.CTkButton(left, text="Lancer l'entrainement",
                                       fg_color="#2d6a4f", hover_color="#1b4332",
                                       command=self.lancer_entrainement)
        self.btn_train.pack(fill="x", padx=12, pady=(18, 6))

        self.progress = ctk.CTkProgressBar(left)
        self.progress.set(0)
        self.progress.pack(fill="x", padx=12, pady=(8, 4))
        self.status_train = ctk.CTkLabel(left, text="En attente.", wraplength=260,
                                         justify="left", text_color="#9ad0ec")
        self.status_train.pack(anchor="w", padx=12, pady=6)

        self.log_box = ctk.CTkTextbox(left, height=150, font=ctk.CTkFont(family="monospace", size=11))
        self.log_box.pack(fill="both", expand=True, padx=12, pady=10)

        self.fig_tr = Figure(figsize=(6, 4.4), dpi=100)
        self.ax_acc = self.fig_tr.add_subplot(1, 2, 1)
        self.ax_loss = self.fig_tr.add_subplot(1, 2, 2)
        self._init_courbes()
        self.canvas_tr = FigureCanvasTkAgg(self.fig_tr, master=right)
        self.canvas_tr.get_tk_widget().pack(fill="both", expand=True)

    def _init_courbes(self):
        for ax, titre in [(self.ax_acc, "Precision"), (self.ax_loss, "Perte")]:
            ax.clear(); ax.set_title(titre); ax.set_xlabel("Epoque")
            style_ax(ax, self.fig_tr)
        self.fig_tr.tight_layout()

    def _log(self, txt):
        self.log_box.insert("end", txt + "\n")
        self.log_box.see("end")

    def lancer_entrainement(self):
        if not (self.dataset_dir / "train").exists():
            messagebox.showwarning("Attention", "Cree d'abord le split (onglet 2).")
            return
        self.btn_train.configure(state="disabled", text="Entrainement en cours...")
        self.hist = {k: [] for k in self.hist}
        self._init_courbes(); self.canvas_tr.draw()
        self.log_box.delete("1.0", "end")
        self.progress.set(0)

        nom = self.modele_var.get()
        epochs = int(self.epoques.get())
        threading.Thread(target=self._train_worker, args=(nom, epochs), daemon=True).start()

    def _train_worker(self, nom, epochs):
        try:
            pre = PRE_FN[nom]
            self.q.put(("log", f"Modele : {nom}  |  epoques max : {epochs}"))
            self.q.put(("status", "Chargement des images..."))

            train_datagen = ImageDataGenerator(
                preprocessing_function=pre, rotation_range=15, width_shift_range=0.1,
                height_shift_range=0.1, zoom_range=0.1, horizontal_flip=True)
            eval_datagen = ImageDataGenerator(preprocessing_function=pre)
            train_gen = train_datagen.flow_from_directory(
                str(self.dataset_dir / "train"), target_size=IMG_SIZE,
                batch_size=32, class_mode="categorical")
            val_gen = eval_datagen.flow_from_directory(
                str(self.dataset_dir / "val"), target_size=IMG_SIZE,
                batch_size=32, class_mode="categorical")

            class_names = list(train_gen.class_indices.keys())
            self.q.put(("log", f"{train_gen.num_classes} classes : {class_names}"))
            self.q.put(("status", f"Construction de {nom} (telechargement des poids au 1er lancement)..."))

            base = (VGG16 if nom == "VGG16" else ResNet50)(
                weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
            base.trainable = False
            model = models.Sequential([
                base,
                layers.GlobalAveragePooling2D(),
                layers.Dense(256, activation="relu"),
                layers.Dropout(0.5),
                layers.Dense(train_gen.num_classes, activation="softmax"),
            ])
            model.compile(optimizer="adam", loss="categorical_crossentropy",
                          metrics=["accuracy"])

            self.q.put(("status", "Entrainement..."))
            cb = [
                tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(
                    str(self.work / "meilleur_modele.h5"), save_best_only=True),
                GuiCallback(self.q, epochs),
            ]
            model.fit(train_gen, validation_data=val_gen, epochs=epochs,
                      callbacks=cb, verbose=0)

            self.model = model
            self.class_names = class_names
            self.preprocess_fn = pre
            self.q.put(("train_done", None))
        except Exception as e:
            self.q.put(("error", str(e)))

    # ----------------------------------------------------------------------
    # ONGLET 4 : EVALUATION
    # ----------------------------------------------------------------------
    def _build_tab_evaluation(self):
        t = self.tabs.tab("4. Evaluation")
        left = ctk.CTkFrame(t, width=320)
        left.pack(side="left", fill="y", padx=(14, 8), pady=14)
        right = ctk.CTkFrame(t, fg_color=PANEL)
        right.pack(side="right", fill="both", expand=True, padx=(8, 14), pady=14)

        ctk.CTkButton(left, text="Evaluer sur le jeu de test",
                      command=self.evaluer).pack(fill="x", padx=12, pady=(14, 8))
        self.acc_lab = ctk.CTkLabel(left, text="", font=ctk.CTkFont(size=16, weight="bold"),
                                    text_color="#9ad0ec")
        self.acc_lab.pack(anchor="w", padx=12, pady=6)
        self.report_box = ctk.CTkTextbox(left, font=ctk.CTkFont(family="monospace", size=11))
        self.report_box.pack(fill="both", expand=True, padx=12, pady=10)

        self.fig_cm = Figure(figsize=(5.5, 5), dpi=100)
        self.ax_cm = self.fig_cm.add_subplot(1, 1, 1)
        style_ax(self.ax_cm, self.fig_cm)
        self.canvas_cm = FigureCanvasTkAgg(self.fig_cm, master=right)
        self.canvas_cm.get_tk_widget().pack(fill="both", expand=True)

    def evaluer(self):
        if self.model is None:
            messagebox.showwarning("Attention", "Entraine d'abord un modele (onglet 3).")
            return
        self.acc_lab.configure(text="Evaluation en cours...")
        threading.Thread(target=self._eval_worker, daemon=True).start()

    def _eval_worker(self):
        try:
            eval_datagen = ImageDataGenerator(preprocessing_function=self.preprocess_fn)
            test_gen = eval_datagen.flow_from_directory(
                str(self.dataset_dir / "test"), target_size=IMG_SIZE,
                batch_size=32, class_mode="categorical", shuffle=False)
            loss, acc = self.model.evaluate(test_gen, verbose=0)
            y_pred = np.argmax(self.model.predict(test_gen, verbose=0), axis=1)
            y_true = test_gen.classes
            labels = list(test_gen.class_indices.keys())
            rapport = classification_report(y_true, y_pred, target_names=labels)
            cm = confusion_matrix(y_true, y_pred)
            self.q.put(("eval_done", {"acc": acc, "rapport": rapport,
                                      "cm": cm, "labels": labels}))
        except Exception as e:
            self.q.put(("error", str(e)))

    def _afficher_eval(self, data):
        self.acc_lab.configure(text=f"Precision test : {data['acc']:.1%}")
        self.report_box.delete("1.0", "end")
        self.report_box.insert("end", data["rapport"])
        self.ax_cm.clear()
        sns.heatmap(data["cm"], annot=True, fmt="d", cmap="Blues", ax=self.ax_cm,
                    xticklabels=data["labels"], yticklabels=data["labels"],
                    cbar=False, annot_kws={"size": 9})
        self.ax_cm.set_xlabel("Prediction"); self.ax_cm.set_ylabel("Verite")
        self.ax_cm.set_title("Matrice de confusion")
        style_ax(self.ax_cm, self.fig_cm)
        self.fig_cm.tight_layout()
        self.canvas_cm.draw()

    # ----------------------------------------------------------------------
    # ONGLET 5 : PREDICTION
    # ----------------------------------------------------------------------
    def _build_tab_prediction(self):
        t = self.tabs.tab("5. Prediction")
        left = ctk.CTkFrame(t, width=360)
        left.pack(side="left", fill="y", padx=(14, 8), pady=14)
        right = ctk.CTkFrame(t, fg_color=PANEL)
        right.pack(side="right", fill="both", expand=True, padx=(8, 14), pady=14)

        ctk.CTkButton(left, text="Choisir une image a tester...",
                      command=self.predire_image).pack(fill="x", padx=12, pady=(14, 10))
        self.img_label = ctk.CTkLabel(left, text="(aucune image)", width=300, height=220)
        self.img_label.pack(padx=12, pady=6)
        self.pred_lab = ctk.CTkLabel(left, text="", font=ctk.CTkFont(size=16, weight="bold"),
                                     wraplength=320, justify="left")
        self.pred_lab.pack(anchor="w", padx=12, pady=8)
        self.verdict_lab = ctk.CTkLabel(left, text="", font=ctk.CTkFont(size=14, weight="bold"))
        self.verdict_lab.pack(anchor="w", padx=12, pady=2)

        self.fig_pr = Figure(figsize=(5.5, 4.5), dpi=100)
        self.ax_pr = self.fig_pr.add_subplot(1, 1, 1)
        style_ax(self.ax_pr, self.fig_pr)
        self.canvas_pr = FigureCanvasTkAgg(self.fig_pr, master=right)
        self.canvas_pr.get_tk_widget().pack(fill="both", expand=True)

    def predire_image(self):
        if self.model is None:
            messagebox.showwarning("Attention", "Entraine d'abord un modele (onglet 3).")
            return
        path = filedialog.askopenfilename(
            title="Image a tester",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")])
        if not path:
            return

        # Meme pretraitement que l'entrainement : recadrage -> resize -> preprocess
        img = self.recadrer(Image.open(path).convert("RGB")).resize(IMG_SIZE)
        x = self.preprocess_fn(np.array(img).astype("float32"))
        probs = self.model.predict(np.expand_dims(x, 0), verbose=0)[0]
        idx = int(np.argmax(probs))
        pred = self.class_names[idx]; conf = probs[idx]

        # Vraie classe deduite du prefixe du nom de fichier (ex. CFL_012.jpg)
        nom = Path(path).name.upper()
        vraie = next((c for c in self.class_names if nom.startswith(c.upper())), None)

        # Apercu de l'image
        preview = img.resize((300, 220))
        self._ctk_img = ctk.CTkImage(light_image=preview, dark_image=preview, size=(300, 220))
        self.img_label.configure(image=self._ctk_img, text="")

        self.pred_lab.configure(text=f"Prediction : {pred}  ({conf:.1%})")
        if vraie:
            ok = vraie == pred
            self.verdict_lab.configure(
                text=f"Vraie classe : {vraie}  ->  {'CORRECT' if ok else 'FAUX'}",
                text_color="#5cd65c" if ok else "#ff6b6b")
        else:
            self.verdict_lab.configure(text="(vraie classe inconnue)", text_color=TXT)

        # Barres de probabilites
        ordre = np.argsort(probs)[::-1]
        noms = [self.class_names[i] for i in ordre]
        vals = [probs[i] * 100 for i in ordre]
        self.ax_pr.clear()
        couleurs = [ACCENT if i == idx else "#555b66" for i in ordre]
        self.ax_pr.barh(noms[::-1], vals[::-1], color=couleurs[::-1])
        self.ax_pr.set_xlim(0, 100); self.ax_pr.set_xlabel("Probabilite (%)")
        self.ax_pr.set_title("Confiance par classe")
        style_ax(self.ax_pr, self.fig_pr)
        self.fig_pr.tight_layout()
        self.canvas_pr.draw()

    # ----------------------------------------------------------------------
    # BOUCLE DE MESSAGES (thread d'entrainement -> interface)
    # ----------------------------------------------------------------------
    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "log":
                    self._log(data)
                elif kind == "status":
                    self.status_train.configure(text=data)
                elif kind == "progress":
                    self.progress.set(data)
                elif kind == "epoch":
                    for k in self.hist:
                        if k in data:
                            self.hist[k].append(data[k])
                    self._log(f"Epoque {data['e']:>2} - "
                              f"acc {data.get('accuracy', 0):.3f}  "
                              f"val_acc {data.get('val_accuracy', 0):.3f}")
                    self._redraw_courbes()
                elif kind == "train_done":
                    self.progress.set(1)
                    self.status_train.configure(text="Entrainement termine. "
                                                     "Passe a l'evaluation.")
                    self.btn_train.configure(state="normal", text="Relancer l'entrainement")
                elif kind == "eval_done":
                    self._afficher_eval(data)
                elif kind == "error":
                    self.btn_train.configure(state="normal", text="Lancer l'entrainement")
                    messagebox.showerror("Erreur", data)
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def _redraw_courbes(self):
        self.ax_acc.clear(); self.ax_loss.clear()
        ep = range(1, len(self.hist["accuracy"]) + 1)
        self.ax_acc.plot(ep, self.hist["accuracy"], label="train", color=ACCENT)
        self.ax_acc.plot(ep, self.hist["val_accuracy"], label="val", color="#f4a261")
        self.ax_acc.set_title("Precision"); self.ax_acc.set_xlabel("Epoque")
        self.ax_acc.legend(fontsize=8, facecolor=PANEL, labelcolor=TXT)
        self.ax_loss.plot(ep, self.hist["loss"], label="train", color=ACCENT)
        self.ax_loss.plot(ep, self.hist["val_loss"], label="val", color="#f4a261")
        self.ax_loss.set_title("Perte"); self.ax_loss.set_xlabel("Epoque")
        self.ax_loss.legend(fontsize=8, facecolor=PANEL, labelcolor=TXT)
        for ax in (self.ax_acc, self.ax_loss):
            style_ax(ax, self.fig_tr)
        self.fig_tr.tight_layout()
        self.canvas_tr.draw()


if __name__ == "__main__":
    print("Chargement de TensorFlow, merci de patienter quelques secondes...")
    App().mainloop()
