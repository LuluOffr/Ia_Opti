"""Habillage visuel commun : feuille de style (theme.css), intro vidéo, petits composants HTML."""
from html import escape
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
CSS_FILE = HERE / "theme.css"
INTRO_FILE = HERE.parent / "static" / "intro.mp4"   # servi à l'adresse app/static/intro.mp4
INTRO_URL = "app/static/intro.mp4"
INTRO_POSTER = HERE.parent / "static" / "intro_poster.jpg"

# Filtre SVG de réfraction (option « Liquid Glass ») + détection de Chrome/Edge, seuls navigateurs qui
# l'appliquent dans backdrop-filter. Ailleurs, la classe n'est pas posée : simple flou (repli propre).
_REFRACTION = """
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <filter id="qc-glass-refraction" x="0" y="0" width="100%" height="100%">
    <feTurbulence type="fractalNoise" baseFrequency="0.008 0.012" numOctaves="2" seed="7" result="noise"/>
    <feGaussianBlur in="noise" stdDeviation="2" result="soft"/>
    <feDisplacementMap in="SourceGraphic" in2="soft" scale="18" xChannelSelector="R" yChannelSelector="G"/>
  </filter>
</svg>
<script>
(() => {
  const brands = (navigator.userAgentData && navigator.userAgentData.brands) || [];
  if (brands.some(b => /Chromium/.test(b.brand))) document.documentElement.classList.add("qc-refract");
})();
</script>
"""

# Script de l'intro. Le calque est créé directement dans <body> : placé dans la zone principale de Streamlit,
# il resterait sous la barre latérale (contexte d'empilement). Il gère Échap, clic, « Passer », fin de la vidéo,
# erreur de chargement et mouvement réduit, puis se retire du document. Sans JavaScript : pas d'intro.
# Attention : aucun « < » suivi d'une lettre dans ce script, sinon le nettoyeur HTML de Streamlit (DOMPurify)
# supprime la balise <script> entière. D'où createElement plutôt que innerHTML.
_INTRO_SCRIPT = """
<script>
(() => {
  // Moins d'animations demandé (réglage du système) : pas d'intro automatique ; « Revoir l'intro » la joue quand même.
  if (!__FORCE__ && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  document.querySelectorAll(".qc-intro").forEach((old) => old.remove());
  const el = document.createElement("div");
  el.className = "qc-intro";
  el.setAttribute("role", "dialog");
  el.setAttribute("aria-label", "Introduction animée (clic ou Échap pour passer)");
  const video = document.createElement("video");
  video.autoplay = true; video.muted = true; video.playsInline = true; video.preload = "auto";
  video.setAttribute("muted", ""); video.setAttribute("playsinline", "");
  if ("__POSTER__") video.poster = "__POSTER__";
  const source = document.createElement("source");
  source.src = "__SRC__"; source.type = "video/mp4";
  video.appendChild(source);
  const skip = document.createElement("button");
  skip.type = "button"; skip.className = "qc-intro-skip"; skip.textContent = "Passer";
  el.append(video, skip);
  document.body.appendChild(el);
  let done = false;
  const onKey = (e) => { if (e.key === "Escape") finish(true); };
  function finish(fade) {
    if (done) return;
    done = true;
    document.removeEventListener("keydown", onKey, true);
    try { video.pause(); } catch (e) {}
    if (!fade) { el.remove(); return; }
    el.classList.add("qc-intro--out");
    setTimeout(() => el.remove(), 450);
  }
  document.addEventListener("keydown", onKey, true);
  el.addEventListener("click", () => finish(true));
  video.addEventListener("ended", () => finish(true));
  video.addEventListener("error", () => finish(false));
  source.addEventListener("error", () => finish(false));
  const playing = video.play();
  if (playing && playing.catch) playing.catch(() => finish(false));
  // Vidéo absente, trop lente ou format non lu : pas d'intro plutôt qu'un écran blanc.
  setTimeout(() => { if (2 > video.readyState) finish(false); }, 2500);
  // Filet de sécurité : jamais plus de 10 s de calque, quoi qu'il arrive.
  setTimeout(() => finish(true), 10000);
})();
</script>
"""


def apply_theme() -> None:
    """Injecte la feuille de style et le filtre de réfraction (à chaque exécution, avant les pages)."""
    st.html(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>")
    st.html(_REFRACTION, unsafe_allow_javascript=True)


def brand() -> None:
    """Logo et nom de l'application en tête de la barre latérale, au-dessus du menu."""
    st.logo(str(HERE / "logo.svg"), size="large", icon_image=str(HERE / "logo_icon.svg"))


def intro_overlay() -> None:
    """Intro vidéo plein écran au premier affichage de la session (puis sur « Revoir l'intro »).

    Clic, Échap ou « Passer » l'interrompent ; fondu de 0,4 s à la fin ; rien si la vidéo manque,
    ne se charge pas ou si l'utilisateur a demandé moins d'animations. `?intro=0` dans l'adresse la désactive."""
    if st.session_state.get("qc_intro_seen") or st.query_params.get("intro") == "0" or not INTRO_FILE.is_file():
        st.session_state["qc_intro_seen"] = True
        return
    st.session_state["qc_intro_seen"] = True
    poster = "app/static/intro_poster.jpg" if INTRO_POSTER.is_file() else ""
    forced = st.session_state.pop("qc_intro_forced", False)   # demandé par « Revoir l'intro »
    script = (_INTRO_SCRIPT.replace("__SRC__", INTRO_URL).replace("__POSTER__", poster)
              .replace("__FORCE__", "true" if forced else "false"))
    # Repère invisible (le CSS annule la place de son conteneur) + script qui pose le calque.
    st.html(f"<span class='qc-intro-anchor' hidden></span>{script}", unsafe_allow_javascript=True)


def replay_intro_button() -> None:
    """Lien discret « Revoir l'intro », placé en bas de la barre latérale par le CSS."""
    if INTRO_FILE.is_file():
        st.sidebar.button("Revoir l’intro", key="qc_replay", icon=":material/replay:",
                          on_click=lambda: st.session_state.update(qc_intro_seen=False, qc_intro_forced=True))


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    """En-tête de page : petite étiquette, grand titre, sous-titre gris."""
    sub = f"<div class='qc-sub'>{subtitle}</div>" if subtitle else ""
    st.html(f"<div class='qc-eyebrow'>{escape(eyebrow)}</div><h1 class='qc-title'>{escape(title)}</h1>{sub}")


def section(title: str, hint: str = "") -> None:
    """Titre de section avec indication facultative à droite."""
    st.html(f"<div class='qc-section'><h3>{escape(title)}</h3>"
            f"{f'<span>{escape(hint)}</span>' if hint else ''}</div>")


def cards(items: list[tuple[str, str, str]], numbered: bool = False) -> None:
    """Grille de cartes en verre : (icône, titre, texte HTML)."""
    html = "".join(
        f"<div class='qc-card'><span class='qc-ico'>{icon}</span>"
        f"{f'<div class=qc-num>ÉTAPE {i}</div>' if numbered else ''}"
        f"<h4>{escape(title)}</h4><p>{text}</p></div>"
        for i, (icon, title, text) in enumerate(items, 1))
    st.html(f"<div class='qc-grid'>{html}</div>")
