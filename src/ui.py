"""Éléments d'interface communs aux pages Prédiction et Tri d'un lot."""
from pathlib import Path

import numpy as np
import streamlit as st

from src.repositories.artifacts import ModelBundle, crop_from_metadata, list_models, load_model_bundle
from src.schemas import ACCEPTED, HUMAN_CHECK, REJECTED
from src.services.decision import doubt_bounds, doubt_factor
from src.theme import section

# Vert, rouge et orange assombris : contraste AA (≥ 4,5:1) sur le fond clair, taches de couleur comprises.
DECISION_STYLE = {ACCEPTED: ("#1C7533", "✓"), REJECTED: ("#C2000F", "✕"), HUMAN_CHECK: ("#B32D00", "?")}


@st.cache_resource(max_entries=3, show_spinner="Chargement du modèle…")
def _cached_bundle(path: str, modified: float) -> ModelBundle:
    return load_model_bundle(Path(path))


def get_bundle(path: Path) -> ModelBundle:
    return _cached_bundle(str(path), path.stat().st_mtime)


# Clés de session SANS widget : elles survivent au changement de page (les clés de widget, elles, sont effacées).
CHOSEN_MODEL, SHOW_ALL_VERSIONS = "modele_choisi", "modeles_toutes_versions"


def choose_model(models: list[Path], container=None, prefix: str = "") -> Path:
    """Liste « Modèle » : un modèle par architecture (noms lisibles, conseillé en premier), ou toutes les versions
    si la case est cochée. Le choix est mémorisé d'une page à l'autre. `container` : barre latérale par défaut ;
    `prefix` : clés à part (ex. courbes de la page Évaluation, sans toucher au choix des pages Contrôle et Tri)."""
    container = container or st.sidebar
    chosen_key, show_all_key = f"{prefix}{CHOSEN_MODEL}", f"{prefix}{SHOW_ALL_VERSIONS}"
    from src.repositories.artifacts import load_metadata
    from src.services.model_catalog import (RECOMMENDED_ARCHITECTURE, all_models, default_models, entry,
                                            long_labels, short_label)

    entries = [entry(p, load_metadata(p) or {}) for p in models]
    show_all = container.checkbox("Afficher toutes les versions", value=st.session_state.get(show_all_key, False),
                                  key=f"{prefix}widget_toutes_versions",
                                   help="Décoché : un modèle par architecture, le plus récent entraîné sur le dataset "
                                        "complet (sinon le plus récent). Coché : tous les modèles (seeds, tailles de "
                                        "dataset, appareils).")
    st.session_state[show_all_key] = show_all
    if show_all:
        shown = all_models(entries)
        labels = {str(p): label for p, label in long_labels(shown).items()}
    else:
        shown = default_models(entries)
        labels = {str(e.path): short_label(e) + (" · conseillé" if i == 0 and e.architecture ==
                                                 RECOMMENDED_ARCHITECTURE else "")
                  for i, e in enumerate(shown)}
    options = [str(e.path) for e in shown]
    remembered = st.session_state.get(chosen_key)
    if remembered not in options:
        # Version masquée par la vue simple : on garde au moins son architecture.
        arch = next((e.architecture for e in entries if str(e.path) == remembered), None)
        remembered = next((str(e.path) for e in shown if e.architecture == arch), options[0])
    choice = container.selectbox("Modèle", options, index=options.index(remembered), format_func=labels.get,
                                 key=f"{prefix}widget_modele_{'tous' if show_all else 'simple'}")
    st.session_state[chosen_key] = choice
    return Path(choice)


def model_and_settings() -> tuple[Path, ModelBundle, float, float]:
    """Choix du modèle + curseurs seuil et marge (barre latérale), initialisés depuis les métadonnées."""
    models = list_models()
    if not models:
        st.info("Aucun modèle disponible. Entraînez-en un d’abord.")
        st.stop()
    path = choose_model(models)
    bundle = get_bundle(path)
    meta = bundle.metadata
    seed = meta.get("train_seed", meta.get("seed"))
    images = meta.get("max_per_class")
    st.sidebar.caption(f"`{path.name}`  \n{meta['architecture']} · "
                       f"{f'{images} img/classe' if images else 'dataset complet'} · seed {seed} · "
                       f"{str(meta.get('training_device') or 'CPU').split(' (')[0]}")
    st.sidebar.markdown("**Réglage du tri**")
    # Une clé par modèle : changer de modèle repart de SON seuil enregistré.
    threshold = st.sidebar.slider("Seuil de tri", 0.0, 1.0, float(meta["threshold"]), 0.005, format="%.3f",
                                  key=f"seuil_{path.name}",
                                  help="Rejet si P(défaut) ≥ seuil. Plus bas = plus sévère.")
    saved_factor = doubt_factor(meta)
    factor = st.sidebar.slider("Facteur de doute", 1.0, 5.0, saved_factor, 0.1, key=f"facteur_{path.name}",
                               help="Contrôle humain si la cote de défaut P/(1−P) est entre cote(seuil) ÷ facteur "
                                    "et cote(seuil) × facteur. 1 = pas de zone de doute.")
    st.sidebar.caption(f"Valeurs enregistrées : seuil {meta['threshold']:.3f} "
                       f"(rappel visé {meta.get('target_recall', 0.995):.1%}), facteur {saved_factor:.1f}")
    low, high = doubt_bounds(threshold, factor)
    st.sidebar.caption(f"Accepté si P < {low:.3f} · contrôle humain entre {low:.3f} et {high:.3f} · "
                       f"rejet si P ≥ {high:.3f}")
    return path, bundle, threshold, factor


@st.cache_data(max_entries=100, show_spinner="Calcul de la carte de localisation…")
def localization_maps(model_path: str, modified: float, digest: str, _source) -> dict | None:
    """Carte de chaleur d'une pièce : Grad-CAM (Keras) ou carte d'anomalie (PatchCore). None pour YOLO-cls.

    Mise en cache par (modèle, contenu de l'image) : les curseurs de cadres ne relancent pas le modèle."""
    bundle = get_bundle(Path(model_path))
    fmt = bundle.metadata.get("format")
    if fmt == "keras":
        from src.services.gradcam import gradcam

        image, heatmap, _ = gradcam(bundle, _source)
        return {"kind": "gradcam", "image": image, "map": heatmap}
    if fmt == "patchcore":
        from src.services.patchcore import anomaly_map

        image, raw, _, _ = anomaly_map(bundle, _source, crop_from_metadata(bundle.metadata))
        return {"kind": "patchcore", "image": image, "map": raw, "raw_threshold": bundle.metadata["raw_threshold"]}
    return None


def show_localization(path: Path, bundle: ModelBundle, source, digest: str, key: str) -> None:
    """Image, carte (Grad-CAM ou anomalie) et cadres issus de la carte, avec curseurs de réglage."""
    from src.services.gradcam import overlay
    from src.services.localization import draw_boxes, heatmap_boxes

    maps = localization_maps(str(path), path.stat().st_mtime, digest, source)
    if maps is None:
        st.info("Carte de localisation non disponible pour YOLO-cls : seule la décision est affichée. "
                "Choisissez un modèle Keras (Grad-CAM) ou PatchCore (carte d’anomalie).")
        return
    c1, c2 = st.columns(2)
    if maps["kind"] == "gradcam":
        ratio = c1.slider("Seuil des cadres (% du maximum de la carte)", 20, 95, 50, 5, key=f"ratio_{key}",
                          help="Les zones au-dessus de ce pourcentage du point le plus chaud deviennent des cadres.")
        boxes = heatmap_boxes(maps["map"], ratio=ratio / 100,
                              min_area=c2.slider("Taille minimale d’une zone (% de l’image)", 0.0, 10.0, 1.0, 0.5,
                                                 key=f"area_{key}") / 100)
        colored = overlay(maps["image"], maps["map"])
        caption = "Grad-CAM : en rouge, les zones qui font monter P(défaut)"
    else:
        from src.services.patchcore import PATCHCORE_BOX_RATIO, map_overlay

        ratio = c1.slider("Seuil des cadres (% du maximum de la carte)", 50, 99, PATCHCORE_BOX_RATIO, 1,
                          key=f"ratio_{key}",
                          help="Une zone est encadrée si elle dépasse ce pourcentage du point le plus anormal de "
                               "l’image ET le niveau d’anomalie du seuil de tri (une pièce jugée bonne n’a donc "
                               "pas de cadre).")
        boxes = heatmap_boxes(maps["map"], ratio=ratio / 100, absolute_threshold=maps["raw_threshold"],
                              min_area=c2.slider("Taille minimale d’une zone (% de l’image)", 0.0, 5.0, 0.2, 0.1,
                                                 key=f"area_{key}") / 100)
        colored = map_overlay(maps["image"], maps["map"], maps["raw_threshold"])
        caption = "Carte d’anomalie PatchCore : rouge = très différent des pièces bonnes (échelle fixe)"
    left, middle, right = st.columns(3)
    left.image(maps["image"], caption="Image vue par le modèle (224×224)", width="stretch")
    middle.image(colored, caption=caption, width="stretch")
    right.image(draw_boxes(maps["image"], boxes), caption=f"{len(boxes)} zone(s) suspecte(s) encadrée(s)",
                width="stretch")
    st.caption("Ces cadres montrent où le modèle « regarde ». Ils ne sont pas vérifiés par un humain : "
               "aucun score de localisation n’est calculé (le dataset n’a pas de cadres annotés).")


def show_detection(source, key: str) -> None:
    """Cadres + type + confiance du modèle de détection YOLO (entraîné sur les annotations de l'équipe)."""
    from src.services.detection import detect, detector_info, latest_detector
    from src.services.imaging import load_rgb
    from src.services.localization import Box, draw_boxes

    detector = latest_detector()
    if detector is None:
        return
    info = detector_info(detector)
    section("Type de défaut", "détection YOLO11n entraînée sur les annotations de l’équipe")
    if info.get("annotations_factices"):
        st.error("Modèle entraîné sur des annotations FACTICES : affichage de démonstration sans valeur.")
    conf = st.slider("Confiance minimale", 0.05, 0.95, 0.25, 0.05, key=f"conf_{key}")
    boxes = detect(detector, [source], conf)[0]
    image = np.asarray(load_rgb(source))
    drawn = draw_boxes(image, [Box(round(b["x0"]), round(b["y0"]), round(b["x1"]), round(b["y1"]), b["confidence"],
                                   0, b["label"]) for b in boxes])
    left, right = st.columns([1, 1])
    left.image(drawn, caption=f"{len(boxes)} défaut(s) détecté(s) — {detector.name}", width="stretch")
    if boxes:
        right.dataframe([{"type": b["label"], "confiance": round(b["confidence"], 3)} for b in boxes],
                        hide_index=True)
    else:
        right.caption("Aucun défaut détecté au-dessus de ce seuil de confiance.")


def decision_banner(decision: str, p_defect: float, low: float | None = None, high: float | None = None) -> None:
    """Carte de décision : pastille lumineuse, verdict, jauge P(défaut) avec la zone de doute [low, high]."""
    color, icon = DECISION_STYLE[decision]
    zone = (f"<div class='qc-zone' style='left:{low:.1%};width:{max(high - low, 0.004):.1%}'></div>"
            if low is not None and high is not None else "")
    st.html(f"""
<div class='qc-decision' style='--c:{color}'>
  <div class='qc-orb'>{icon}</div>
  <div><div class='qc-label'>Décision</div><div class='qc-verdict'>{decision}</div></div>
  <div class='qc-gauge'>
    <div class='qc-p'>P(défaut) <b>{p_defect:.3f}</b></div>
    <div class='qc-track'>{zone}<div class='qc-dot' style='left:{min(max(p_defect, 0), 1):.1%}'></div></div>
    <div class='qc-scale'><span>0 · conforme</span><span>zone de doute en pointillés</span><span>1 · défaut</span></div>
  </div>
</div>""")
