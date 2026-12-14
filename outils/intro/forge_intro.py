"""
forge_intro.py — Intro animée « Fonderie QC » (esprit Apple / Netflix).

Déroulé (~7,4 s) :
    1. Un lopin brut apparaît dans le noir et chauffe.
    2. Le pilon descend vers la pièce (vue de dessus) : l'écran s'assombrit,
       le bord de la matrice s'allume, impact → éclair, gerbe d'étincelles, onde de choc.
    3. La roue forgée apparaît incandescente, puis refroidit jusqu'à l'acier.
    4. L'icône se compose : fond blanc, viseur rouge ; le scan balaie la pièce et
       se cale sur la bande du logo ; reflet sur l'icône, « Fonderie QC ».
    5. Zoom continu, puis plongée dans l'alésage du moyeu : tunnel de lumière
       rouge, l'interface émerge et prend tout l'écran.

Intégration (PySide6) :

    from forge_intro import play_intro
    win = MainWindow()
    win.resize(1400, 850)     # taille finale AVANT play_intro
    play_intro(win)           # capture l'interface et pose l'intro par-dessus
    win.show()

Clic ou Échap : passe l'intro.

Ligne de commande :
    python forge_intro.py                      démo dans une fenêtre Qt
    python forge_intro.py --render intro.mp4   rendu vidéo (aperçu)
    python forge_intro.py --ui capture.png     intro seule révélant une capture
                                               (interface non Qt : Tkinter, etc.)
    options : --size 1280x720 --fps 60
"""

from __future__ import annotations

import math
import random
import sys

from PySide6.QtCore import QEvent, QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
    QRadialGradient, QTransform,
)
from PySide6.QtWidgets import QApplication, QWidget

# --------------------------------------------------------------------------- #
#  Minutage (secondes) — tout se règle ici                                     #
# --------------------------------------------------------------------------- #
DURATION = 7.4
T = dict(
    appear=(0.0, 0.6),        # le lopin apparaît
    heat=(0.2, 1.2),          # il chauffe
    die=(1.0, 1.75),          # le pilon descend (fin = impact)
    lift=(1.78, 2.05),        # le pilon remonte
    cool=(2.0, 3.1),          # la roue refroidit
    tile=(3.0, 3.55),         # fond blanc de l'icône
    corners=(3.15, 3.6),      # viseur rouge
    scan=(3.35, 3.95),        # balayage vers le bas
    settle=(3.95, 4.35),      # remontée sur la position du logo
    sheen=(4.35, 4.95),       # reflet
    title=(4.25, 4.65),       # « Fonderie QC »
    dive=(4.85, 6.85),        # plongée dans l'alésage
    ui_in=(5.15, 5.8),        # l'interface apparaît dans le tunnel
    ui_grow=(5.2, 7.3),       # ... et grandit jusqu'au plein écran
)
T_HIT = T["die"][1]
APP_NAME = "Fonderie QC"

RED = QColor(192, 0, 0)
BLACK = QColor(0, 0, 0)

# Géométrie de la pièce (unités monde : 1 = côté de l'icône)
R_OUT, R_BEVEL, R_DISC, R_HUB, R_HOLE = 0.3125, 0.238, 0.216, 0.097, 0.046
TILE_HALF, TILE_RADIUS = 0.5, 0.225
BAND_TOP, BAND_LOGO, BAND_HALF_W = -0.275, 0.119, 0.36


# --------------------------------------------------------------------------- #
#  Outils                                                                      #
# --------------------------------------------------------------------------- #
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def seg(t, a, b=None):
    if b is None:
        a, b = a
    return clamp((t - a) / (b - a))


def ease_in_out(u):
    return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def ease_out(u):
    return 1 - (1 - u) ** 3


def ease_in(u):
    return u ** 3


def ease_out_back(u, s=1.6):
    return 1 + (s + 1) * (u - 1) ** 3 + s * (u - 1) ** 2


def lerp(a, b, u):
    return a + (b - a) * u


def qc(rgb, a=1.0):
    return QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]), int(clamp(a) * 255))


def mix(c1, c2, u):
    return tuple(lerp(a, b, u) for a, b in zip(c1, c2))


def pen(color, width, cosmetic=False):
    p = QPen(color, width)
    p.setCosmetic(cosmetic)
    p.setCapStyle(Qt.RoundCap)
    p.setJoinStyle(Qt.RoundJoin)
    return p


def ring(r_out, r_in, c=QPointF(0, 0)):
    path = QPainterPath()             # règle pair-impair par défaut : anneau
    path.addEllipse(c, r_out, r_out)
    path.addEllipse(c, r_in, r_in)
    return path


def disc(r, c=QPointF(0, 0)):
    path = QPainterPath()
    path.addEllipse(c, r, r)
    return path


_HEAT = [(0.00, (110, 16, 6)), (0.35, (200, 48, 10)), (0.65, (255, 120, 30)), (1.00, (255, 214, 150))]


def heat_rgb(h):
    h = clamp(h)
    for (a, ca), (b, cb) in zip(_HEAT, _HEAT[1:]):
        if h <= b:
            return mix(ca, cb, (h - a) / (b - a))
    return _HEAT[-1][1]


# Palettes acier (froid) / incandescent (chaud) ; mélangées selon la chaleur.
PAL_COLD = dict(
    ring_top=(246, 246, 248), ring_mid=(205, 204, 209), ring_bot=(160, 159, 165), ring_line=(140, 139, 145),
    bevel_top=(120, 118, 125), bevel_bot=(240, 239, 243),
    disc_in=(56, 56, 61), disc_out=(36, 36, 39),
    vane=(176, 174, 181),
    hub_top=(248, 245, 247), hub_bot=(178, 174, 181), hub_line=(112, 106, 114),
    bore_top=(64, 62, 68), bore_bot=(232, 230, 234),
)
PAL_HOT = dict(
    ring_top=(255, 232, 180), ring_mid=(255, 150, 50), ring_bot=(225, 70, 12), ring_line=(160, 40, 6),
    bevel_top=(150, 36, 6), bevel_bot=(255, 196, 120),
    disc_in=(175, 42, 8), disc_out=(80, 10, 2),
    vane=(255, 205, 120),
    hub_top=(255, 238, 196), hub_bot=(255, 128, 36), hub_line=(150, 36, 6),
    bore_top=(110, 18, 4), bore_bot=(255, 176, 90),
)


def palette(h):
    return {k: mix(PAL_COLD[k], PAL_HOT[k], clamp(h)) for k in PAL_COLD}


# --------------------------------------------------------------------------- #
#  La roue forgée (pièce du logo)                                              #
# --------------------------------------------------------------------------- #
class Wheel:
    def __init__(self):
        self.outer = ring(R_OUT, R_HOLE)
        self.bevel = ring(R_BEVEL, R_DISC)
        self.disc = ring(R_DISC, R_HOLE)
        self.hub = ring(R_HUB, R_HOLE)
        self.hole_bevel = ring(R_HOLE + 0.009, R_HOLE)
        self.vanes = []
        for i in range(8):
            th0 = math.radians(-135 + i * 45)
            path = QPainterPath()
            for k in range(25):
                s = k / 24
                r = lerp(0.108, 0.199, s)
                th = th0 + math.radians(62) * s ** 1.6
                pt = QPointF(r * math.cos(th), r * math.sin(th))
                path.moveTo(pt) if k == 0 else path.lineTo(pt)
            self.vanes.append(path)

    def paint(self, p: QPainter, heat=0.0):
        P = palette(heat)
        p.setPen(Qt.NoPen)

        # couronne extérieure
        g = QLinearGradient(0, -R_OUT, 0, R_OUT)
        g.setColorAt(0.0, qc(P["ring_top"]))
        g.setColorAt(0.55, qc(P["ring_mid"]))
        g.setColorAt(1.0, qc(P["ring_bot"]))
        p.setBrush(g)
        p.drawPath(self.outer)
        hl = QLinearGradient(0, -R_OUT, 0, -R_OUT * 0.2)
        hl.setColorAt(0.0, QColor(255, 255, 255, 150))
        hl.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(hl)
        p.drawPath(ring(R_OUT, R_BEVEL))
        p.setBrush(Qt.NoBrush)
        p.setPen(pen(qc(P["ring_line"]), 0.0045))
        p.drawEllipse(QPointF(0, 0), R_OUT - 0.002, R_OUT - 0.002)
        p.setPen(Qt.NoPen)

        # chanfrein intérieur (creux)
        g = QLinearGradient(0, -R_BEVEL, 0, R_BEVEL)
        g.setColorAt(0.0, qc(P["bevel_top"]))
        g.setColorAt(1.0, qc(P["bevel_bot"]))
        p.setBrush(g)
        p.drawPath(self.bevel)

        # disque sombre + ombre interne
        g = QRadialGradient(QPointF(0, -0.04), R_DISC * 1.1)
        g.setColorAt(0.0, qc(P["disc_in"]))
        g.setColorAt(1.0, qc(P["disc_out"]))
        p.setBrush(g)
        p.drawPath(self.disc)
        sh = QRadialGradient(QPointF(0, 0.015), R_DISC)
        sh.setColorAt(0.80, QColor(0, 0, 0, 0))
        sh.setColorAt(1.00, QColor(0, 0, 0, 110))
        p.setBrush(sh)
        p.drawPath(self.disc)

        # aubes
        vp = pen(qc(P["vane"], 0.88), 0.0165)
        p.setBrush(Qt.NoBrush)
        p.setPen(vp)
        for v in self.vanes:
            p.drawPath(v)
        p.setPen(pen(QColor(255, 255, 255, 40), 0.005))
        p.save()
        p.translate(0, -0.003)
        for v in self.vanes:
            p.drawPath(v)
        p.restore()
        p.setPen(Qt.NoPen)

        # ombre portée du moyeu, moyeu
        sh = QRadialGradient(QPointF(0, 0.010), R_HUB * 1.32)
        sh.setColorAt(0.70, QColor(0, 0, 0, 120))
        sh.setColorAt(1.00, QColor(0, 0, 0, 0))
        p.setBrush(sh)
        p.drawPath(ring(R_HUB * 1.32, R_HOLE))
        g = QLinearGradient(0, -R_HUB, 0, R_HUB)
        g.setColorAt(0.0, qc(P["hub_top"]))
        g.setColorAt(1.0, qc(P["hub_bot"]))
        p.setBrush(g)
        p.drawPath(self.hub)
        hl = QLinearGradient(0, -R_HUB, 0, 0)
        hl.setColorAt(0.0, QColor(255, 255, 255, 120))
        hl.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(hl)
        p.drawPath(self.hub)
        p.setBrush(Qt.NoBrush)
        p.setPen(pen(qc(P["hub_line"]), 0.0065))
        p.drawEllipse(QPointF(0, 0), R_HUB - 0.003, R_HUB - 0.003)
        p.setPen(Qt.NoPen)

        # chanfrein de l'alésage
        g = QLinearGradient(0, -R_HOLE, 0, R_HOLE)
        g.setColorAt(0.0, qc(P["bore_top"]))
        g.setColorAt(1.0, qc(P["bore_bot"]))
        p.setBrush(g)
        p.drawPath(self.hole_bevel)


# --------------------------------------------------------------------------- #
#  Moteur de rendu (une image = fonction du temps)                             #
# --------------------------------------------------------------------------- #
class IntroRenderer:
    def __init__(self, seed: int = 7):
        self.wheel = Wheel()
        rnd = random.Random(seed)

        # lopin : disque brut aux bords irréguliers + taches d'oxyde
        self.billet = QPainterPath()
        n = 90
        for i in range(n):
            th = 2 * math.pi * i / n
            r = 0.200 * (1 + 0.028 * math.sin(5 * th + 1.1) + 0.018 * math.sin(11 * th) + rnd.uniform(-0.01, 0.01))
            pt = QPointF(r * math.cos(th), r * math.sin(th))
            self.billet.moveTo(pt) if i == 0 else self.billet.lineTo(pt)
        self.billet.closeSubpath()
        self.oxide = [(rnd.uniform(-0.13, 0.13), rnd.uniform(-0.13, 0.13), rnd.uniform(0.01, 0.035),
                       rnd.uniform(0.15, 0.35)) for _ in range(16)]

        # étincelles (gerbe radiale, vue de dessus) + braises
        self.sparks = [(rnd.uniform(0, 2 * math.pi), rnd.uniform(1.0, 3.4), rnd.uniform(0.3, 0.8),
                        rnd.uniform(0.6, 1.0)) for _ in range(80)]
        self.embers = [(rnd.uniform(0, 2 * math.pi), rnd.uniform(0.25, 0.9), rnd.uniform(0.9, 1.7),
                        rnd.uniform(0, 6.28)) for _ in range(28)]

        # tunnel de lumière
        cols = [(192, 0, 0), (255, 36, 48), (255, 92, 110), (255, 170, 182), (255, 255, 255)]
        w = [0.34, 0.26, 0.18, 0.12, 0.10]
        self.streaks = [(rnd.uniform(0, 2 * math.pi), rnd.random(), rnd.uniform(0.16, 0.42),
                         rnd.uniform(0.08, 0.30), rnd.uniform(0.8, 2.6), rnd.choices(cols, w)[0])
                        for _ in range(150)]

        self.tile = QPainterPath()
        self.tile.addRoundedRect(QRectF(-TILE_HALF, -TILE_HALF, 2 * TILE_HALF, 2 * TILE_HALF),
                                 TILE_RADIUS, TILE_RADIUS)
        self._grain = None

    # -- grain « pellicule » ------------------------------------------------ #
    def _grain_tile(self):
        if self._grain is None:
            rnd = random.Random(3)
            img = QImage(160, 160, QImage.Format_ARGB32_Premultiplied)
            for y in range(160):
                for x in range(160):
                    v = rnd.random()
                    a = int(abs(v - 0.5) * 2 * 7)
                    c = 255 if v > 0.5 else 0
                    pm = c * a // 255
                    img.setPixel(x, y, (a << 24) | (pm << 16) | (pm << 8) | pm)
            self._grain = QPixmap.fromImage(img)
        return self._grain

    # -- caméra ------------------------------------------------------------ #
    @staticmethod
    def unit(W, H):
        return min(W, H) * 0.58

    def camera(self, t, W, H, U):
        d0, d1 = T["dive"]
        z0, z1 = 0.95, 1.10
        v = (math.log(z1) - math.log(z0)) / d0
        z_end = 0.5 * math.hypot(W, H) / (R_HOLE * U) * 1.5
        if t <= d0:
            lz = math.log(z0) + v * t
        else:
            u, D = seg(t, d0, d1), d1 - d0
            lz = math.log(z1) + v * D * u + (math.log(z_end) - math.log(z1) - v * D) * u ** 3
        dt = t - T_HIT
        sx = sy = 0.0
        if dt >= 0:
            lz += 0.035 * math.exp(-9 * dt)                     # « punch » à l'impact
            if dt < 0.4:
                k = 0.012 * U * math.exp(-11 * dt)
                sx, sy = k * math.sin(83 * dt), k * math.cos(61 * dt)
        return math.exp(lz), sx, sy

    # -- rendu principal --------------------------------------------------- #
    def render(self, p: QPainter, t: float, W: int, H: int, reveal=None, dpr: float = 1.0):
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        t = min(t, DURATION)
        U = self.unit(W, H)
        z, sx, sy = self.camera(t, W, H, U)
        c = QPointF(W / 2 + sx, H / 2 + sy)
        tf = QTransform().translate(c.x(), c.y()).scale(U * z, U * z)
        r_hole = R_HOLE * U * z
        half_diag = 0.5 * math.hypot(W, H)

        p.fillRect(QRectF(0, 0, W, H), BLACK)

        # Le trou couvre l'écran : il ne reste que le tunnel et l'interface.
        if r_hole > half_diag * 1.02:
            self._draw_portal(p, QPointF(W / 2, H / 2), half_diag * 1.05, r_hole, half_diag, t, reveal, W, H)
            self._finish(p, t, W, H)
            return

        vg = QRadialGradient(QPointF(W / 2, H * 0.48), max(W, H) * 0.8)
        vg.setColorAt(0.0, QColor(20, 20, 23))
        vg.setColorAt(1.0, QColor(0, 0, 0))
        p.fillRect(QRectF(0, 0, W, H), vg)

        heat = self._heat(t)
        p.save()
        p.setTransform(tf)
        self._draw_backdrop(p, t, heat)
        self._draw_tile(p, t)
        p.restore()

        # alésage : fond sombre, puis tunnel + interface pendant la plongée
        p.save()
        p.setClipPath(QTransform().translate(c.x(), c.y()).map(disc(r_hole * 1.02)))
        bore = QRadialGradient(c, r_hole)
        bore.setColorAt(0.0, QColor(12, 12, 14))
        bore.setColorAt(1.0, QColor(44, 42, 46))
        p.fillRect(QRectF(c.x() - r_hole, c.y() - r_hole, 2 * r_hole, 2 * r_hole), bore)
        if t > T["dive"][0]:
            self._draw_portal(p, c, r_hole * 1.05, r_hole, half_diag, t, reveal, W, H)
        p.restore()

        p.save()
        p.setTransform(tf)
        self._draw_piece(p, t, heat, z)
        self._draw_die(p, t)
        self._draw_impact(p, t)
        self._draw_band(p, t)
        self._draw_corners(p, t)
        self._draw_sheen(p, t)
        p.restore()
        self._draw_title(p, t, tf, U * z)

        dt = t - T_HIT
        if 0 <= dt < 0.3:
            p.fillRect(QRectF(0, 0, W, H), QColor(255, 226, 196, int(34 * math.exp(-dt * 16))))
        self._finish(p, t, W, H)

    def _finish(self, p, t, W, H):
        a = 1 - seg(t, 6.6, 7.2)
        if a > 0:
            p.save()
            p.setOpacity(a)
            p.drawTiledPixmap(QRectF(0, 0, W, H), self._grain_tile())
            p.restore()

    # -- temps → états -------------------------------------------------------- #
    def _heat(self, t):
        if t < T_HIT:
            return 0.92 * ease_in_out(seg(t, T["heat"]))
        return clamp(1.0 - ease_in_out(seg(t, T["cool"])) + 0.08 * math.exp(-(t - T_HIT) * 10))

    # -- éléments ------------------------------------------------------------ #
    def _draw_backdrop(self, p, t, heat):
        """Lueur du métal chaud et halo derrière l'icône."""
        p.setPen(Qt.NoPen)
        if heat > 0.01:
            a = heat * ease_out(seg(t, T["appear"]))
            g = QRadialGradient(QPointF(0, 0), 0.8)
            g.setColorAt(0.0, qc(heat_rgb(heat), 0.38 * a))
            g.setColorAt(0.45, qc(heat_rgb(heat * 0.8), 0.12 * a))
            g.setColorAt(1.0, qc(heat_rgb(heat * 0.6), 0.0))
            p.setBrush(g)
            p.drawEllipse(QPointF(0, 0), 0.8, 0.8)
        ta = ease_out(seg(t, T["tile"]))
        if ta > 0:
            g = QRadialGradient(QPointF(0, 0.05), 0.95)
            g.setColorAt(0.0, QColor(255, 255, 255, int(26 * ta)))
            g.setColorAt(1.0, QColor(255, 255, 255, 0))
            p.setBrush(g)
            p.drawEllipse(QPointF(0, 0.05), 0.95, 0.95)

    def _draw_tile(self, p, t):
        u = seg(t, T["tile"])
        if u <= 0:
            return
        a = ease_out(u)
        s = lerp(0.90, 1.0, ease_out_back(u, 1.2))
        p.save()
        p.setOpacity(a)
        p.scale(s, s)
        p.setPen(Qt.NoPen)
        g = QLinearGradient(0, -TILE_HALF, 0, TILE_HALF)
        g.setColorAt(0.0, QColor(255, 255, 255))
        g.setColorAt(1.0, QColor(232, 231, 237))
        p.setBrush(g)
        p.drawPath(self.tile)
        p.setBrush(Qt.NoBrush)
        p.setPen(pen(QColor(255, 255, 255, 200), 1.0, cosmetic=True))
        p.drawPath(self.tile)
        # ombre portée de la roue sur le fond blanc
        sh = QRadialGradient(QPointF(0, 0.018), R_OUT * 1.22)
        sh.setColorAt(0.84, QColor(0, 0, 0, 45))
        sh.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(sh)
        p.drawEllipse(QPointF(0, 0.018), R_OUT * 1.22, R_OUT * 1.22)
        p.restore()

    def _draw_piece(self, p, t, heat, z):
        if t < T_HIT:
            a = ease_out(seg(t, T["appear"]))
            if a <= 0:
                return
            s = lerp(0.88, 1.0, ease_out(seg(t, T["appear"])))
            p.save()
            p.setOpacity(a)
            p.scale(s, s)
            top = mix((120, 122, 128), (255, 205, 135), heat)
            bot = mix((48, 50, 55), (225, 66, 12), heat)
            g = QRadialGradient(QPointF(-0.04, -0.06), 0.26)
            g.setColorAt(0.0, qc(top))
            g.setColorAt(1.0, qc(bot))
            p.setPen(Qt.NoPen)
            p.setBrush(g)
            p.drawPath(self.billet)
            for x, y, r, oa in self.oxide:
                p.setBrush(qc(mix((20, 20, 22), (150, 30, 6), heat), oa * (1 - 0.6 * heat)))
                p.drawEllipse(QPointF(x, y), r, r * 0.7)
            p.setBrush(Qt.NoBrush)
            p.setPen(pen(qc(mix((200, 200, 205), (255, 230, 190), heat), 0.35), 1.0, cosmetic=True))
            p.drawPath(self.billet)
            p.restore()
            return

        dt = t - T_HIT
        s = 1 - 0.07 * math.exp(-7 * dt) * math.cos(18 * dt)
        # flou de zoom pendant la plongée
        d0 = T["dive"][0]
        speed = ease_in(seg(t, d0 + 0.6, T["dive"][1]))
        if speed > 0.02:
            for k, ga in ((0.06, 0.22), (0.12, 0.12), (0.18, 0.06)):
                p.save()
                p.setOpacity(ga * speed)
                sc = s * (1 - k * speed)
                p.scale(sc, sc)
                self.wheel.paint(p, heat)
                p.restore()
        p.save()
        p.scale(s, s)
        self.wheel.paint(p, heat)
        p.restore()

    def _die_state(self, t):
        a0, a1 = T["die"]
        if a0 <= t <= T_HIT:
            u = seg(t, a0, a1)
            k = lerp(5.5, 1.0, u * u)
            return k, ease_out(seg(t, a0, a0 + 0.3)) * 0.96
        if T_HIT < t <= T["lift"][1]:
            u = seg(t, T["lift"])
            return lerp(1.0, 2.4, ease_out(u)), 0.96 * (1 - ease_in_out(u))
        return None, 0.0

    def _draw_die(self, p, t):
        """Pilon vu de dessus : il vient de la caméra et frappe la pièce."""
        k, a = self._die_state(t)
        if k is None or a <= 0.002:
            return
        R = 0.345 * k
        near = clamp((3.0 - k) / 2.0) ** 1.5            # 1 quand il touche
        heat = self._heat(min(t, T_HIT - 1e-3))
        p.save()
        p.setOpacity(a)
        p.setPen(Qt.NoPen)
        # halo de la pièce chaude qui fuit sous le pilon
        if near > 0:
            g = QRadialGradient(QPointF(0, 0), R + 0.25)
            g.setColorAt(R / (R + 0.25), qc(heat_rgb(heat), 0.55 * near * heat))
            g.setColorAt(1.0, qc(heat_rgb(heat * 0.7), 0.0))
            p.setBrush(g)
            p.drawEllipse(QPointF(0, 0), R + 0.25, R + 0.25)
        g = QRadialGradient(QPointF(-0.15 * R, -0.2 * R), R * 1.2)
        g.setColorAt(0.0, QColor(46, 46, 52))
        g.setColorAt(0.7, QColor(22, 22, 25))
        g.setColorAt(1.0, QColor(12, 12, 14))
        p.setBrush(g)
        p.drawEllipse(QPointF(0, 0), R, R)
        ch = QRadialGradient(QPointF(0, 0), R)       # chanfrein du pilon, éclairé par la pièce
        ch.setColorAt(0.90, QColor(0, 0, 0, 0))
        ch.setColorAt(0.97, qc(mix((70, 70, 78), heat_rgb(0.7), near), 0.9))
        ch.setColorAt(1.0, qc(mix((40, 40, 45), heat_rgb(0.5), near), 0.9))
        p.setBrush(ch)
        p.drawEllipse(QPointF(0, 0), R, R)
        p.setBrush(Qt.NoBrush)
        for i in range(1, 6):                     # usinage concentrique
            p.setPen(pen(QColor(255, 255, 255, 9), 1.0, cosmetic=True))
            p.drawEllipse(QPointF(0, 0), R * i / 6, R * i / 6)
        rim = qc(heat_rgb(0.85), 0.25 + 0.75 * near)
        p.setPen(pen(rim, 1.6 + 1.6 * near, cosmetic=True))
        p.drawEllipse(QPointF(0, 0), R, R)
        if t < T_HIT:                              # flou de mouvement
            for f, ga in ((1.05, 0.25), (1.10, 0.12)):
                p.setPen(pen(qc(heat_rgb(0.8), ga * near), 1.2, cosmetic=True))
                p.drawEllipse(QPointF(0, 0), R * f, R * f)
        p.restore()

    def _draw_impact(self, p, t):
        dt = t - T_HIT
        if dt < 0 or dt > 1.8:
            return
        p.save()
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        # éclair
        b = math.exp(-dt * 8)
        if b > 0.01:
            g = QRadialGradient(QPointF(0, 0), 1.0)
            g.setColorAt(0.0, QColor(255, 220, 180, int(200 * b)))
            g.setColorAt(0.35, QColor(255, 120, 40, int(90 * b)))
            g.setColorAt(1.0, QColor(120, 10, 0, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(g)
            p.drawEllipse(QPointF(0, 0), 1.0, 1.0)
        # onde de choc
        for delay, wmax, amax in ((0.0, 2.2, 170), (0.08, 1.6, 70)):
            k = seg(dt, delay, delay + 0.65)
            if 0 < k < 1:
                r = lerp(0.36, wmax, ease_out(k))
                p.setBrush(Qt.NoBrush)
                p.setPen(pen(QColor(255, 210, 170, int(amax * (1 - k) ** 1.6)), 2.0, cosmetic=True))
                p.drawEllipse(QPointF(0, 0), r, r)
                p.setPen(pen(QColor(255, 90, 40, int(amax * 0.25 * (1 - k) ** 1.6)), 12, cosmetic=True))
                p.drawEllipse(QPointF(0, 0), r, r)
        # étincelles
        for ang, spd, life, br in self.sparks:
            if dt > life:
                continue
            k = dt / life
            drag = 2.6
            d = 0.36 + spd * (1 - math.exp(-drag * dt)) / drag
            v = spd * math.exp(-drag * dt)
            ca, sa = math.cos(ang), math.sin(ang)
            col = mix((255, 248, 225), (255, 90, 20), k)
            p.setPen(pen(qc(col, (1 - k) * br), 1.8, cosmetic=True))
            p.drawLine(QPointF(ca * d, sa * d), QPointF(ca * (d - v * 0.05), sa * (d - v * 0.05)))
        # braises
        for ang, spd, life, ph in self.embers:
            if dt > life:
                continue
            k = dt / life
            d = 0.38 + spd * (1 - math.exp(-1.6 * dt)) / 1.6
            fl = 0.6 + 0.4 * math.sin(ph + dt * 30)
            p.setPen(pen(qc(mix((255, 200, 120), (230, 40, 10), k), (1 - k) * fl), 3.0, cosmetic=True))
            p.drawPoint(QPointF(math.cos(ang) * d, math.sin(ang) * d + 0.05 * dt))
        p.restore()

    def _band_edge(self, t):
        if t < T["scan"][0]:
            return None
        if t < T["settle"][0]:
            return lerp(BAND_TOP, R_OUT - 0.01, ease_in_out(seg(t, T["scan"])))
        return lerp(R_OUT - 0.01, BAND_LOGO, ease_in_out(seg(t, T["settle"])))

    def _draw_band(self, p, t):
        """Bande de scan rouge du logo (dégradé + lignes horizontales)."""
        y = self._band_edge(t)
        if y is None:
            return
        a = ease_out(seg(t, T["scan"][0], T["scan"][0] + 0.15)) * (1 - ease_in_out(seg(t, T["dive"][0], T["dive"][0] + 0.5)))
        if a <= 0:
            return
        h = y - BAND_TOP
        if h <= 0.002:
            return
        rect = QRectF(-BAND_HALF_W, BAND_TOP, 2 * BAND_HALF_W, h)
        full = BAND_LOGO - BAND_TOP
        p.save()
        p.setOpacity(a)
        g = QLinearGradient(0, y - max(h, full), 0, y)
        g.setColorAt(0.0, QColor(205, 40, 55, 0))
        g.setColorAt(1.0, QColor(205, 40, 55, 140))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawRect(rect)
        step = 0.0148
        yy = y - step * 0.5
        while yy > BAND_TOP:
            la = clamp(1 - (y - yy) / max(full, h)) ** 0.7
            p.setPen(pen(QColor(255, 255, 255, int(110 * la)), 0.0022))
            p.drawLine(QPointF(-BAND_HALF_W, yy), QPointF(BAND_HALF_W, yy))
            yy -= step
        # front de scan lumineux pendant le balayage
        e = 1 - ease_in_out(seg(t, T["settle"][1], T["settle"][1] + 0.3))
        if e > 0:
            p.setCompositionMode(QPainter.CompositionMode_Plus)
            p.setPen(pen(QColor(255, 40, 50, int(90 * e)), 14, cosmetic=True))
            p.drawLine(QPointF(-BAND_HALF_W, y), QPointF(BAND_HALF_W, y))
            p.setPen(pen(QColor(255, 180, 185, int(255 * e)), 2.0, cosmetic=True))
            p.drawLine(QPointF(-BAND_HALF_W, y), QPointF(BAND_HALF_W, y))
            p.setPen(pen(QColor(255, 255, 255, int(255 * e)), 7, cosmetic=True))
            p.drawPoint(QPointF(-BAND_HALF_W, y))
            p.drawPoint(QPointF(BAND_HALF_W, y))
        p.restore()

    def _draw_corners(self, p, t):
        c0, c1 = T["corners"]
        if t < c0:
            return
        L, pos = 0.121, 0.381
        p.save()
        for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            u = seg(t, c0 + i * 0.05, c1 + i * 0.05)
            if u <= 0:
                continue
            e = ease_out_back(u, 2.0)
            off = (1 - e) * 0.09
            x, y = sx * (pos + off), sy * (pos + off)
            path = QPainterPath(QPointF(x, y - sy * L))
            path.lineTo(x, y)
            path.lineTo(x - sx * L, y)
            p.setOpacity(ease_out(u))
            p.setPen(pen(RED, 0.032))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        p.restore()

    def _draw_sheen(self, p, t):
        u = seg(t, T["sheen"])
        if u <= 0 or u >= 1:
            return
        x = lerp(-1.0, 1.0, ease_in_out(u))
        g = QLinearGradient(x - 0.25, -0.5, x + 0.25, 0.5)
        g.setColorAt(0.0, QColor(255, 255, 255, 0))
        g.setColorAt(0.5, QColor(255, 255, 255, 85))
        g.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.save()
        p.setClipPath(self.tile)
        p.setCompositionMode(QPainter.CompositionMode_Screen)
        p.fillRect(QRectF(-0.6, -0.6, 1.2, 1.2), g)
        p.restore()

    def _draw_title(self, p, t, tf, scale):
        a = ease_out(seg(t, T["title"])) * (1 - ease_in_out(seg(t, T["dive"][0], T["dive"][0] + 0.35)))
        if a <= 0:
            return
        pt = tf.map(QPointF(0, 0.64))
        rise = (1 - ease_out(seg(t, T["title"]))) * 0.03 * scale
        f = QFont("Inter")
        f.setPixelSize(max(6, int(0.062 * scale)))
        f.setWeight(QFont.Medium)
        f.setLetterSpacing(QFont.PercentageSpacing, 102)
        p.save()
        p.setFont(f)
        p.setPen(QColor(236, 236, 240, int(255 * a)))
        p.drawText(QRectF(pt.x() - 400, pt.y() - 40 + rise, 800, 80), Qt.AlignCenter, APP_NAME)
        p.restore()

    def _draw_portal(self, p, c, R, r_hole, half_diag, t, reveal, W, H):
        """Tunnel de lumière rouge vu à travers l'alésage, l'interface au bout."""
        d0 = T["dive"][0]
        a = ease_out(seg(t, d0, d0 + 0.45))
        if a <= 0:
            return
        p.save()
        bg = QRadialGradient(c, R)
        bg.setColorAt(0.0, QColor(0, 0, 0, int(255 * a)))
        bg.setColorAt(0.55, QColor(22, 0, 4, int(255 * a)))
        bg.setColorAt(1.0, QColor(70, 4, 12, int(255 * a)))
        p.fillRect(QRectF(c.x() - R, c.y() - R, 2 * R, 2 * R), bg)
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        tau = max(0.0, t - d0)
        for ang, ph, sp, L, w, col in self.streaks:
            q = (ph + sp * tau + sp * 0.9 * tau * tau) % 1.0
            q2 = min(1.0, q + L)
            al = math.sin(math.pi * q) * a
            if al <= 0.01:
                continue
            ca, sa = math.cos(ang), math.sin(ang)
            r0, r1 = q ** 2.1 * R * 1.1, q2 ** 2.1 * R * 1.1
            p0 = QPointF(c.x() + ca * r0, c.y() + sa * r0)
            p1 = QPointF(c.x() + ca * r1, c.y() + sa * r1)
            p.setPen(pen(qc(col, 0.16 * al), w * 5))
            p.drawLine(p0, p1)
            p.setPen(pen(qc(col, 0.85 * al), w))
            p.drawLine(p0, p1)
        g = QRadialGradient(c, R * 0.35)
        g.setColorAt(0.0, QColor(255, 225, 230, int(120 * a)))
        g.setColorAt(1.0, QColor(255, 40, 60, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawEllipse(c, R * 0.35, R * 0.35)
        p.restore()

        o = ease_in_out(seg(t, T["ui_in"]))
        if reveal is None or o <= 0:
            return
        s = min(lerp(0.30, 1.0, ease_in_out(seg(t, T["ui_grow"]))), 0.92 * r_hole / half_diag)
        target = QRectF(W / 2 - W * s / 2, H / 2 - H * s / 2, W * s, H * s)
        rad = 22 * (1 - s) * (W / 1280)
        p.save()
        if rad > 0.5:
            glow = QPainterPath()
            glow.addRoundedRect(target.adjusted(-6, -6, 6, 6), rad + 6, rad + 6)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 120, 130, int(50 * o * (1 - s))))
            p.drawPath(glow)
            clip = QPainterPath()
            clip.addRoundedRect(target, rad, rad)
            p.setClipPath(clip, Qt.IntersectClip)
        p.setOpacity(o)
        if isinstance(reveal, QImage):
            p.drawImage(target, reveal, QRectF(reveal.rect()))
        else:
            p.drawPixmap(target, reveal, QRectF(reveal.rect()))
        p.restore()


# --------------------------------------------------------------------------- #
#  Widget superposé à la fenêtre principale                                    #
# --------------------------------------------------------------------------- #
def _activate_layouts(w: QWidget):
    w.ensurePolished()
    for child in [w] + w.findChildren(QWidget):
        if child.layout() is not None:
            child.layout().activate()


class ForgeIntro(QWidget):
    """Calque enfant de la fenêtre principale : l'intro se joue par-dessus,
    puis se retire en laissant la vraie interface (transition sans raccord)."""

    finished = Signal()
    SKIP_FADE = 0.3

    def __init__(self, host: QWidget, reveal=None, duration=DURATION):
        super().__init__(host)
        self._host = host
        self._renderer = IntroRenderer()
        self._auto = reveal is None
        self._reveal = reveal
        self._duration = duration
        self._clock = QElapsedTimer()
        self._started = False
        self._skip_t = None
        self._done = False
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.BlankCursor)
        self.setGeometry(host.rect())
        if self._auto:
            self._capture()
        host.installEventFilter(self)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self.update)
        self.show()
        self.raise_()
        self.setFocus()
        self._timer.start(15)

    def _capture(self):
        visible = not self.isHidden()
        self.hide()
        host = self._host
        if not host.isVisible():
            # Fenêtre pas encore affichée : on la « montre » hors écran le temps
            # que Qt applique styles et mises en page, puis on capture.
            host.setAttribute(Qt.WA_DontShowOnScreen, True)
            host.show()
            _activate_layouts(host)
            QApplication.processEvents()
            self._reveal = host.grab()
            host.hide()
            host.setAttribute(Qt.WA_DontShowOnScreen, False)
        else:
            _activate_layouts(host)
            self._reveal = host.grab()
        if visible:
            self.show()
            self.raise_()

    def eventFilter(self, obj, ev):
        if obj is self._host and ev.type() == QEvent.Resize:
            self.setGeometry(self._host.rect())
            if self._auto:
                self._capture()
        return False

    def paintEvent(self, _):
        if not self._started:
            self._clock.start()
            self._started = True
        t = self._clock.elapsed() / 1000.0
        p = QPainter(self)
        dpr = self.devicePixelRatioF()
        if self._skip_t is None:
            self._renderer.render(p, min(t, self._duration), self.width(), self.height(), self._reveal, dpr)
            end = t >= self._duration
        else:
            t0, frozen = self._skip_t
            self._renderer.render(p, frozen, self.width(), self.height(), self._reveal, dpr)
            a = seg(t, t0, t0 + self.SKIP_FADE)
            p.setOpacity(ease_in_out(a))
            p.drawPixmap(QRectF(self.rect()), self._reveal, QRectF(self._reveal.rect()))
            end = a >= 1
        p.end()
        if end and not self._done:
            self._done = True
            QTimer.singleShot(0, self._finish)

    def _skip(self):
        if self._skip_t is None and self._started:
            t = self._clock.elapsed() / 1000.0
            self._skip_t = (t, min(t, self._duration))

    def mousePressEvent(self, ev):
        self._skip()

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Escape, Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self._skip()

    def _finish(self):
        self._timer.stop()
        self._host.removeEventFilter(self)
        self.hide()
        self.finished.emit()
        self.deleteLater()


def play_intro(host: QWidget, reveal=None, duration=DURATION) -> ForgeIntro:
    """Pose l'intro sur `host` (QMainWindow ou QWidget).
    À appeler après avoir construit et dimensionné la fenêtre, avant `host.show()`.
    `reveal` : QPixmap/QImage à révéler ; par défaut, capture de `host`."""
    return ForgeIntro(host, reveal=reveal, duration=duration)


# --------------------------------------------------------------------------- #
#  Interface factice (aperçu vidéo uniquement)                                 #
# --------------------------------------------------------------------------- #
def make_mock_ui(W, H) -> QImage:
    img = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor(17, 17, 19))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    sx = W / 1280
    top, side, right = 48 * sx, 230 * sx, 270 * sx

    p.fillRect(QRectF(0, 0, W, top), QColor(24, 24, 27))
    p.setPen(Qt.NoPen)
    p.setBrush(RED)
    p.drawRoundedRect(QRectF(16 * sx, 12 * sx, 24 * sx, 24 * sx), 6 * sx, 6 * sx)
    f = QFont("Inter")
    f.setPixelSize(max(8, int(15 * sx)))
    f.setWeight(QFont.DemiBold)
    p.setFont(f)
    p.setPen(QColor(236, 236, 240))
    p.drawText(QRectF(52 * sx, 0, 400 * sx, top), Qt.AlignVCenter, APP_NAME)
    p.setPen(Qt.NoPen)
    p.setBrush(RED)
    p.drawRoundedRect(QRectF(W - 150 * sx, top * 0.2, 130 * sx, top * 0.6), 8 * sx, 8 * sx)
    p.setPen(QColor(255, 255, 255))
    f.setPixelSize(max(7, int(13 * sx)))
    p.setFont(f)
    p.drawText(QRectF(W - 150 * sx, top * 0.2, 130 * sx, top * 0.6), Qt.AlignCenter, "Nouveau scan")

    p.fillRect(QRectF(0, top, side, H - top), QColor(21, 21, 24))
    f.setWeight(QFont.Normal)
    p.setFont(f)
    for i in range(10):
        y = top + 16 * sx + i * 44 * sx
        if i == 2:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(52, 30, 33))
            p.drawRoundedRect(QRectF(10 * sx, y - 6 * sx, side - 20 * sx, 38 * sx), 8 * sx, 8 * sx)
        p.setPen(QColor(236, 236, 240) if i == 2 else QColor(140, 140, 148))
        p.drawText(QRectF(24 * sx, y - 6 * sx, side, 38 * sx), Qt.AlignVCenter, f"Roue R-{2041 + i}")
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(70, 200, 120) if i not in (4, 7) else QColor(240, 170, 60))
        p.drawEllipse(QPointF(side - 30 * sx, y + 13 * sx), 4 * sx, 4 * sx)

    vp = QRectF(side + 16 * sx, top + 16 * sx, W - side - right - 32 * sx, H - top - 32 * sx)
    g = QLinearGradient(0, vp.top(), 0, vp.bottom())
    g.setColorAt(0, QColor(30, 30, 34))
    g.setColorAt(1, QColor(14, 14, 16))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(vp, 12 * sx, 12 * sx)

    # nuage de points de la roue, coloré par écart au modèle CAO
    wheel = Wheel()
    vane_pts = []
    for v in wheel.vanes:
        for i in range(0, v.elementCount()):
            e = v.elementAt(i)
            vane_pts.append((e.x, e.y))
    scale = min(vp.width(), vp.height()) * 1.45
    cx, cy = vp.center().x(), vp.center().y()
    step = 0.0072
    y = -R_OUT
    while y < R_OUT:
        x = -R_OUT
        while x < R_OUT:
            r = math.hypot(x, y)
            keep = R_HOLE < r < R_HUB or R_DISC < r < R_OUT
            if not keep and R_HUB <= r <= R_DISC:
                keep = any((x - a) ** 2 + (y - b) ** 2 < 0.0095 ** 2 for a, b in vane_pts)
            if keep:
                d = 0.5 + 0.5 * math.sin(x * 9 + 1.3) * math.cos(y * 7 - 0.4)
                col = mix((60, 130, 255), (80, 220, 140), clamp(d * 1.6)) if d < 0.62 \
                    else mix((80, 220, 140), (250, 190, 60), (d - 0.62) / 0.38)
                p.setBrush(qc(col))
                p.drawEllipse(QPointF(cx + x * scale, cy + y * scale), 1.25 * sx, 1.25 * sx)
            x += step
        y += step

    rx = W - right
    p.fillRect(QRectF(rx, top, right, H - top), QColor(21, 21, 24))
    for i, (k, v) in enumerate((("Écart max", "0,42 mm"), ("Écart moyen", "0,08 mm"),
                                ("Points", "1,2 M"), ("Statut", "Conforme"))):
        y = top + 18 * sx + i * 86 * sx
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(29, 29, 33))
        p.drawRoundedRect(QRectF(rx + 14 * sx, y, right - 28 * sx, 72 * sx), 10 * sx, 10 * sx)
        p.setPen(QColor(130, 130, 138))
        f.setPixelSize(max(7, int(12 * sx)))
        p.setFont(f)
        p.drawText(QRectF(rx + 28 * sx, y + 10 * sx, right, 20 * sx), Qt.AlignVCenter, k)
        p.setPen(QColor(70, 200, 120) if k == "Statut" else QColor(236, 236, 240))
        f.setPixelSize(max(9, int(21 * sx)))
        p.setFont(f)
        p.drawText(QRectF(rx + 28 * sx, y + 32 * sx, right, 30 * sx), Qt.AlignVCenter, v)
    p.end()
    return img


# --------------------------------------------------------------------------- #
#  Ligne de commande                                                           #
# --------------------------------------------------------------------------- #
def _parse_args(argv):
    import argparse
    ap = argparse.ArgumentParser(description=f"Intro animée — {APP_NAME}")
    ap.add_argument("--render", metavar="SORTIE.mp4")
    ap.add_argument("--ui", metavar="CAPTURE.png", help="intro seule révélant cette image")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--fps", type=int, default=60)
    return ap.parse_args(argv)


def render_video(path, W=1280, H=720, fps=60, reveal=None):
    import shutil
    import subprocess
    ff = shutil.which("ffmpeg")
    if ff is None:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    r = IntroRenderer()
    reveal = reveal if reveal is not None else make_mock_ui(W, H)
    proc = subprocess.Popen(
        [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
        stdin=subprocess.PIPE)
    frame = QImage(W, H, QImage.Format_RGB32)
    n = int(round(DURATION * fps)) + int(fps * 0.6)          # + court maintien final
    for i in range(n):
        p = QPainter(frame)
        r.render(p, min(i / fps, DURATION), W, H, reveal)
        p.end()
        proc.stdin.write(bytes(frame.constBits()))
    proc.stdin.close()
    proc.wait()


def _demo_window():
    from PySide6.QtWidgets import (QFormLayout, QFrame, QHBoxLayout, QLabel, QListWidget,
                                   QMainWindow, QPushButton, QVBoxLayout)
    win = QMainWindow()
    win.setWindowTitle(f"{APP_NAME} — démo")
    win.setStyleSheet("""
        QWidget { background: #111113; color: #ececf0; font-size: 13px; }
        QListWidget { background: #151518; border: none; padding: 8px; }
        QListWidget::item { padding: 10px; border-radius: 8px; }
        QListWidget::item:selected { background: #341e21; }
        QFrame#viewport { background: #1b1b1f; border-radius: 12px; }
        QPushButton { background: #c00000; border: none; border-radius: 8px; padding: 8px 16px; }
    """)
    central = QWidget()
    lay = QHBoxLayout(central)
    lst = QListWidget()
    lst.addItems([f"Roue R-{2041 + i}" for i in range(12)])
    lst.setCurrentRow(2)
    lst.setFixedWidth(220)
    view = QFrame()
    view.setObjectName("viewport")
    vl = QVBoxLayout(view)
    lab = QLabel()
    lab.setAlignment(Qt.AlignCenter)
    lab.setPixmap(QPixmap.fromImage(make_mock_ui(1000, 600).copy(330, 110, 360, 360)))
    vl.addWidget(lab)
    side = QWidget()
    side.setFixedWidth(240)
    fl = QFormLayout(side)
    for k, v in (("Écart max", "0,42 mm"), ("Écart moyen", "0,08 mm"), ("Points", "1,2 M"), ("Statut", "Conforme")):
        fl.addRow(k, QLabel(v))
    fl.addRow(QPushButton("Nouveau scan"))
    lay.addWidget(lst)
    lay.addWidget(view, 1)
    lay.addWidget(side)
    win.setCentralWidget(central)
    return win


def main(argv=None):
    a = _parse_args(sys.argv[1:] if argv is None else argv)
    W, H = (int(v) for v in a.size.lower().split("x"))
    if a.render:
        from PySide6.QtGui import QGuiApplication
        app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841
        reveal = QImage(a.ui) if a.ui else None
        render_video(a.render, W, H, a.fps, reveal)
        return 0

    app = QApplication.instance() or QApplication(sys.argv[:1])
    if a.ui:                                   # intro seule (interface non Qt)
        host = QWidget()
        host.setWindowTitle(APP_NAME)
        host.resize(W, H)
        intro = play_intro(host, reveal=QPixmap(a.ui))
        intro.finished.connect(app.quit)
        host.show()
        return app.exec()

    win = _demo_window()
    win.resize(W, H)
    play_intro(win)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
