
from __future__ import annotations

import math
from typing import Optional

# Posiciones estandar de las marcas (serverparam.cpp / landmarkreader.cpp).
LANDMARKS: dict = {
    "f c": (0.0, 0.0),
    "f c t": (0.0, -34.0),
    "f c b": (0.0, 34.0),
    "f l t": (-52.5, -34.0),
    "f l b": (-52.5, 34.0),
    "f r t": (52.5, -34.0),
    "f r b": (52.5, 34.0),
    "f g l t": (-52.5, -7.01),
    "f g l b": (-52.5, 7.01),
    "f g r t": (52.5, -7.01),
    "f g r b": (52.5, 7.01),
    "g l": (-52.5, 0.0),
    "g r": (52.5, 0.0),
    "f p l t": (-36.0, -20.16),
    "f p l c": (-36.0, 0.0),
    "f p l b": (-36.0, 20.16),
    "f p r t": (36.0, -20.16),
    "f p r c": (36.0, 0.0),
    "f p r b": (36.0, 20.16),
    "f t 0": (0.0, -39.0),
    "f b 0": (0.0, 39.0),
    "f l 0": (-57.5, 0.0),
    "f r 0": (57.5, 0.0),
}
for _d in (10, 20, 30, 40, 50):
    LANDMARKS[f"f t l {_d}"] = (-float(_d), -39.0)
    LANDMARKS[f"f t r {_d}"] = (float(_d), -39.0)
    LANDMARKS[f"f b l {_d}"] = (-float(_d), 39.0)
    LANDMARKS[f"f b r {_d}"] = (float(_d), 39.0)
for _d in (10, 20, 30):
    LANDMARKS[f"f l t {_d}"] = (-57.5, -float(_d))
    LANDMARKS[f"f l b {_d}"] = (-57.5, float(_d))
    LANDMARKS[f"f r t {_d}"] = (57.5, -float(_d))
    LANDMARKS[f"f r b {_d}"] = (57.5, float(_d))


def _wrap(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def _known_marks(see) -> list:
    """[(fx, fy, dist, ang)] de las marcas conocidas del see (sin NaN)."""
    if see is None:
        return []
    objs = list(getattr(see, "flags", []) or [])
    for g in (getattr(see, "goal_left", None), getattr(see, "goal_right", None)):
        if g is not None:
            objs.append(g)
    marks = []
    for o in objs:
        pos = LANDMARKS.get(o.name)
        if pos is None:
            continue
        d, a = o.distance, o.angle
        if d is None or a is None or d != d or a != a:
            continue
        marks.append((pos[0], pos[1], float(d), float(a)))
    return marks


def estimate_pose(see) -> Optional[tuple]:
    """Pose global (x, y, rumbo en grados) a partir del see, o None."""
    marks = _known_marks(see)
    if len(marks) < 2:
        return None
    # par con mayor separacion global: el rumbo es menos sensible al ruido
    best = None
    best_sep = -1.0
    for i in range(len(marks)):
        for j in range(i + 1, len(marks)):
            sep = math.hypot(marks[j][0] - marks[i][0], marks[j][1] - marks[i][1])
            if sep > best_sep:
                best_sep, best = sep, (marks[i], marks[j])
    if best is None or best_sep <= 0.0:
        return None
    (ax, ay, ad, aa), (bx, by, bd, ba) = best
    rax, ray = ad * math.cos(math.radians(aa)), ad * math.sin(math.radians(aa))
    rbx, rby = bd * math.cos(math.radians(ba)), bd * math.sin(math.radians(ba))
    if math.hypot(rbx - rax, rby - ray) < 1e-9:
        return None
    heading = _wrap(
        math.degrees(math.atan2(by - ay, bx - ax))
        - math.degrees(math.atan2(rby - ray, rbx - rax))
    )
    xs, ys = [], []
    for fx, fy, d, a in marks:
        g = math.radians(heading + a)
        xs.append(fx - d * math.cos(g))
        ys.append(fy - d * math.sin(g))
    return sum(xs) / len(xs), sum(ys) / len(ys), heading


def to_team_frame(pose: Optional[tuple], side: Optional[str]) -> Optional[tuple]:
    """Pasa la pose global a coordenadas del equipo (porteria propia en
    x = -52.5). Para el lado derecho se gira 180 grados: (-x, -y, rumbo+180)."""
    if pose is None:
        return None
    x, y, h = pose
    if side == "r":
        return -x, -y, _wrap(h + 180.0)
    return x, y, h
