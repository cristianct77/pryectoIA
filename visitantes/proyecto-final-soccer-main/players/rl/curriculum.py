

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class Level:
    name: str
    max_dist: float
    max_angle: float
    player_x: float = -10.0
    player_y: float = 25.0


# Progresión: de jugador cerca de la portería con el balón pegado y de frente,
# a la posición por defecto con el balón lejos y en cualquier lado.
DEFAULT_LEVELS = [
    Level("muy_facil", max_dist=3.0, max_angle=15.0, player_x=40.0, player_y=0.0),
    Level("facil", max_dist=6.0, max_angle=45.0, player_x=32.0, player_y=6.0),
    Level("medio", max_dist=12.0, max_angle=90.0, player_x=20.0, player_y=12.0),
    Level("dificil", max_dist=25.0, max_angle=180.0, player_x=5.0, player_y=20.0),
    Level("completo", max_dist=40.0, max_angle=180.0, player_x=-10.0, player_y=25.0),
]


class Curriculum:
    """Gestiona el nivel de dificultad según la tasa de goles reciente."""

    def __init__(
        self,
        levels=None,
        window: int = 20,
        promote_rate: float = 0.5,
        min_episodes_before_promote: int = 10,
        verbose: bool = True,
    ):
        self.levels = levels or list(DEFAULT_LEVELS)
        self.window = window
        self.promote_rate = promote_rate
        self.min_episodes_before_promote = min_episodes_before_promote
        self.verbose = verbose

        self.level_idx = 0
        self._results: deque[int] = deque(maxlen=window)  # 1 gol, 0 no gol
        self._episodes_at_level = 0

    @property
    def level(self) -> Level:
        return self.levels[self.level_idx]

    def spawn_params(self) -> tuple[float, float]:
        """(max_dist, max_angle) del nivel actual para colocar el balón."""
        lv = self.level
        return lv.max_dist, lv.max_angle

    def player_spawn(self) -> tuple[float, float]:
        """(x, y) del jugador en el nivel actual, atacando hacia +x."""
        lv = self.level
        return lv.player_x, lv.player_y

    def record_episode(self, scored: bool) -> None:
        """Registra el resultado de un episodio y ajusta el nivel si procede."""
        self._results.append(1 if scored else 0)
        self._episodes_at_level += 1
        self._maybe_promote()

    def _maybe_promote(self) -> None:
        if self.level_idx >= len(self.levels) - 1:
            return
        if self._episodes_at_level < self.min_episodes_before_promote:
            return
        if len(self._results) < self.window:
            return
        rate = sum(self._results) / len(self._results)
        if rate >= self.promote_rate:
            self.level_idx += 1
            self._episodes_at_level = 0
            self._results.clear()
            if self.verbose:
                print(
                    f"[curriculum] ascenso a nivel '{self.level.name}' "
                    f"(jugador en ({self.level.player_x}, {self.level.player_y}), "
                    f"dist<= {self.level.max_dist} m, ang<= {self.level.max_angle}°)"
                )

    def stats(self) -> dict:
        rate = (sum(self._results) / len(self._results)) if self._results else 0.0
        return {
            "level": self.level.name,
            "level_idx": self.level_idx,
            "recent_goal_rate": rate,
            "episodes_at_level": self._episodes_at_level,
        }



GOAL_LINE_X = -52.5
BALL_DECAY = 0.94
SHOT_SPEED_MAX = 3.0


@dataclass
class ShotLevel:
    name: str
    ball_x: tuple            # (lo, hi) del punto de tiro
    ball_y: tuple
    target_y: tuple          # (lo, hi) del punto de la linea de gol al que va
    arrival_speed: tuple     # (lo, hi) velocidad al llegar a la linea (m/ciclo)
    # True: target_y = +-U[lo, hi] con signo al azar (tiros a los palos)
    target_y_mirror: bool = False
    keeper_x: tuple = (-50.0, -50.0)
    keeper_y: tuple = (0.0, 0.0)
    # tasa de paradas para ascender; None en el ultimo nivel
    promote_rate: Optional[float] = None


@dataclass
class ShotSpec:
    """Tiro muestreado, en coordenadas del equipo que defiende la izquierda."""

    ball_x: float
    ball_y: float
    vx: float
    vy: float
    keeper_x: float
    keeper_y: float
    target_y: float
    speed: float



GOALKEEPER_LEVELS = [
    ShotLevel("centro_lento", ball_x=(-36.0, -36.0), ball_y=(0.0, 0.0),
              target_y=(-1.0, 1.0), arrival_speed=(0.3, 0.5), promote_rate=0.80),
    ShotLevel("lateral_lento", ball_x=(-36.0, -36.0), ball_y=(0.0, 0.0),
              target_y=(2.0, 4.0), target_y_mirror=True,
              arrival_speed=(0.3, 0.5), promote_rate=0.75),
    ShotLevel("centro_medio", ball_x=(-36.0, -36.0), ball_y=(0.0, 0.0),
              target_y=(-3.0, 3.0), arrival_speed=(0.6, 0.9), promote_rate=0.70),
    ShotLevel("angulado", ball_x=(-40.0, -30.0), ball_y=(-12.0, 12.0),
              target_y=(-5.0, 5.0), arrival_speed=(1.0, 1.6), promote_rate=0.60),
    ShotLevel("palos", ball_x=(-40.0, -25.0), ball_y=(-18.0, 18.0),
              target_y=(4.5, 6.3), target_y_mirror=True,
              arrival_speed=(1.2, 1.8), promote_rate=0.50),
    ShotLevel("completo", ball_x=(-42.0, -20.0), ball_y=(-20.0, 20.0),
              target_y=(-6.3, 6.3), arrival_speed=(0.8, 2.0),
              keeper_x=(-51.5, -48.0), keeper_y=(-3.0, 3.0), promote_rate=None),
]


def _uniform(rng, rng_range) -> float:
    lo, hi = rng_range
    return float(rng.uniform(lo, hi)) if hi > lo else float(lo)


def sample_shot(level: ShotLevel, rng) -> ShotSpec:
    """Muestrea un tiro del nivel con rng.uniform (vale env.np_random)."""
    bx = _uniform(rng, level.ball_x)
    by = _uniform(rng, level.ball_y)
    ty = _uniform(rng, level.target_y)
    if level.target_y_mirror and float(rng.uniform(0.0, 1.0)) < 0.5:
        ty = -ty
    va = _uniform(rng, level.arrival_speed)
    kx = _uniform(rng, level.keeper_x)
    ky = _uniform(rng, level.keeper_y)
    dx, dy = GOAL_LINE_X - bx, ty - by
    dist = math.hypot(dx, dy)
    v0 = min(SHOT_SPEED_MAX, va + (1.0 - BALL_DECAY) * dist)
    return ShotSpec(
        ball_x=bx, ball_y=by,
        vx=v0 * dx / dist, vy=v0 * dy / dist,
        keeper_x=kx, keeper_y=ky, target_y=ty, speed=v0,
    )


class GoalkeeperCurriculum:
    

    def __init__(
        self,
        levels=None,
        window: int = 40,
        min_episodes_before_promote: int = 40,
        promote_rate: Optional[float] = None,
        verbose: bool = True,
    ):
        self.levels = levels or list(GOALKEEPER_LEVELS)
        self.window = window
        self.min_episodes_before_promote = min_episodes_before_promote
        self.promote_rate = promote_rate
        self.verbose = verbose

        self.level_idx = 0
        self._results: deque[int] = deque(maxlen=window)  # 1 parada, 0 no
        self._episodes_at_level = 0

    @property
    def level(self) -> ShotLevel:
        return self.levels[self.level_idx]

    def current_promote_rate(self) -> Optional[float]:
        if self.promote_rate is not None:
            return self.promote_rate
        return self.level.promote_rate

    def sample_shot(self, rng) -> ShotSpec:
        return sample_shot(self.level, rng)

    def record_episode(self, saved: bool) -> None:
        self._results.append(1 if saved else 0)
        self._episodes_at_level += 1
        self._maybe_promote()

    def _maybe_promote(self) -> None:
        if self.level_idx >= len(self.levels) - 1:
            return
        rate_needed = self.current_promote_rate()
        if rate_needed is None:
            return
        if self._episodes_at_level < self.min_episodes_before_promote:
            return
        if len(self._results) < self.window:
            return
        rate = sum(self._results) / len(self._results)
        if rate >= rate_needed:
            self.level_idx += 1
            self._episodes_at_level = 0
            self._results.clear()
            if self.verbose:
                print(
                    f"[curriculum] ascenso a nivel '{self.level.name}' "
                    f"(tiros desde x={self.level.ball_x}, y={self.level.ball_y}, "
                    f"llegada {self.level.arrival_speed} m/ciclo)"
                )

    def stats(self) -> dict:
        rate = (sum(self._results) / len(self._results)) if self._results else 0.0
        return {
            "level": self.level.name,
            "level_idx": self.level_idx,
            "recent_save_rate": rate,
            "episodes_at_level": self._episodes_at_level,
            "promote_rate": self.current_promote_rate(),
        }



SAFE_CLEAR_X = -25.0
LONG_CLEAR_X = 0.0
# limites de los balones quietos (coordenadas del equipo) y separacion minima
STATIC_BALL_X = (-48.0, -5.0)
STATIC_BALL_Y_MAX = 30.0
STATIC_MIN_DIST = 2.0


@dataclass
class DefLevel:
    name: str
    kind: str                        # "static" | "roll" | "mix"
    def_x: tuple = (-30.0, -30.0)
    def_y: tuple = (0.0, 0.0)
    # "ball": mira al balon +- heading_noise; "random": rumbo al azar;
    # "face_origin": None (el env lo orienta hacia el balon)
    heading_mode: str = "face_origin"
    heading_noise: float = 0.0
    # roll: origen del balon
    ball_x: tuple = (0.0, 0.0)
    ball_y: tuple = (0.0, 0.0)
    ball_y_mirror: bool = False      # ball_y = +-U[lo, hi]
    # static: distancia y angulo (mundo) del balon respecto al defensa
    static_dist: tuple = (2.0, 4.0)
    static_angle: tuple = (-60.0, 60.0)
    # roll: punto de la linea al que va
    target_x: float = GOAL_LINE_X
    target_y: tuple = (0.0, 0.0)
    target_y_mirror: bool = False
    arrival_speed: tuple = (0.5, 0.5)
    # roll: donde se mide arrival_speed: "goal" = en el punto objetivo de la
    # linea de gol; "defender" = al pasar por la posicion inicial del defensa
    arrival_ref: str = "goal"
    # roll: probabilidad de sustituir el tiro por un balon quieto en su origen
    static_prob: float = 0.0
    mix: tuple = ()                  # nombres de subniveles (kind "mix")
    clear_x: float = SAFE_CLEAR_X
    tackle_enabled: bool = False
    promote_rate: Optional[float] = None


@dataclass
class DrillSpec:
    """Drill muestreado, en coordenadas del equipo que defiende la izquierda."""

    defender_x: float
    defender_y: float
    heading: Optional[float]         # None = mirar al balon
    ball_x: float
    ball_y: float
    vx: float
    vy: float
    speed: float
    target_x: float
    target_y: float
    kind: str                        # "static" | "roll"
    source_level: str


DEFENDER_LEVELS = [
    DefLevel("despeje_quieto_cerca", "static", def_x=(-30.0, -30.0),
             def_y=(-4.0, 4.0), heading_mode="ball", heading_noise=30.0,
             static_dist=(2.0, 4.0), static_angle=(-60.0, 60.0),
             clear_x=SAFE_CLEAR_X, promote_rate=0.80),
    DefLevel("despeje_quieto_360", "static", def_x=(-32.0, -32.0),
             def_y=(-8.0, 8.0), heading_mode="random",
             static_dist=(3.0, 8.0), static_angle=(-180.0, 180.0),
             clear_x=SAFE_CLEAR_X, promote_rate=0.75),
    DefLevel("despeje_rodando_lento", "roll", def_x=(-36.0, -32.0),
             def_y=(-8.0, 8.0), ball_x=(-30.0, -24.0), ball_y=(-12.0, 12.0),
             target_y=(-5.0, 5.0), arrival_speed=(0.3, 0.6),
             arrival_ref="defender",
             clear_x=SAFE_CLEAR_X, promote_rate=0.70),
    DefLevel("despeje_rodando_medio", "roll", def_x=(-36.0, -30.0),
             def_y=(-10.0, 10.0), ball_x=(-32.0, -22.0), ball_y=(-15.0, 15.0),
             target_y=(-5.0, 5.0), arrival_speed=(0.8, 1.4),
             arrival_ref="defender",
             clear_x=SAFE_CLEAR_X, promote_rate=0.65),
    DefLevel("despeje_completo", "roll", def_x=(-40.0, -28.0),
             def_y=(-15.0, 15.0), ball_x=(-40.0, -20.0), ball_y=(-20.0, 20.0),
             target_y=(-6.0, 6.0), arrival_speed=(0.3, 1.8), static_prob=0.25,
             arrival_ref="defender",
             clear_x=SAFE_CLEAR_X, promote_rate=0.60),
    DefLevel("tiro_central_lento", "roll", def_x=(-34.0, -34.0),
             def_y=(-3.0, 3.0), ball_x=(-26.0, -16.0), ball_y=(-10.0, 10.0),
             target_y=(-2.0, 2.0), arrival_speed=(0.4, 0.7),
             clear_x=SAFE_CLEAR_X, promote_rate=0.75),
    DefLevel("tiro_lateral", "roll", def_x=(-36.0, -30.0),
             def_y=(-8.0, 8.0), ball_x=(-26.0, -16.0), ball_y=(-15.0, 15.0),
             target_y=(3.0, 6.0), target_y_mirror=True,
             arrival_speed=(0.4, 0.9),
             clear_x=SAFE_CLEAR_X, promote_rate=0.70),
    DefLevel("tiro_rapido", "roll", def_x=(-38.0, -30.0),
             def_y=(-10.0, 10.0), ball_x=(-26.0, -14.0), ball_y=(-20.0, 20.0),
             target_y=(-6.0, 6.0), arrival_speed=(0.8, 1.5),
             clear_x=SAFE_CLEAR_X, promote_rate=0.55),
    DefLevel("centro_al_area", "roll", def_x=(-38.0, -32.0),
             def_y=(-8.0, 8.0), ball_x=(-30.0, -22.0), ball_y=(22.0, 30.0),
             ball_y_mirror=True, target_x=-40.0, target_y=(-4.0, 4.0),
             arrival_speed=(0.6, 1.0),
             clear_x=SAFE_CLEAR_X, promote_rate=0.50),
    DefLevel("mezcla", "mix",
             mix=("tiro_central_lento", "tiro_lateral", "tiro_rapido",
                  "centro_al_area", "despeje_completo"),
             clear_x=SAFE_CLEAR_X, promote_rate=None),
]


def _static_drill(level: DefLevel, rng, dx: float, dy: float,
                  origin=None) -> DrillSpec:
    """Balon quieto: relativo al defensa (static) o en el origen del roll
    (static_prob). Dentro de STATIC_BALL_*, a >= STATIC_MIN_DIST del defensa."""
    if origin is None:
        dist = _uniform(rng, level.static_dist)
        ang = math.radians(_uniform(rng, level.static_angle))
        bx, by = dx + dist * math.cos(ang), dy + dist * math.sin(ang)
    else:
        bx, by = origin
    bx = min(max(bx, STATIC_BALL_X[0]), STATIC_BALL_X[1])
    by = min(max(by, -STATIC_BALL_Y_MAX), STATIC_BALL_Y_MAX)
    d = math.hypot(bx - dx, by - dy)
    if d < STATIC_MIN_DIST:
        ux, uy = ((bx - dx) / d, (by - dy) / d) if d > 1e-9 else (1.0, 0.0)
        bx, by = dx + 2.5 * ux, dy + 2.5 * uy
        bx = min(max(bx, STATIC_BALL_X[0]), STATIC_BALL_X[1])
        by = min(max(by, -STATIC_BALL_Y_MAX), STATIC_BALL_Y_MAX)
    heading = None
    if level.heading_mode == "ball":
        face = math.degrees(math.atan2(by - dy, bx - dx))
        n = level.heading_noise
        heading = face + (float(rng.uniform(-n, n)) if n > 0 else 0.0)
    elif level.heading_mode == "random":
        heading = float(rng.uniform(-180.0, 180.0))
    return DrillSpec(defender_x=dx, defender_y=dy, heading=heading,
                     ball_x=bx, ball_y=by, vx=0.0, vy=0.0, speed=0.0,
                     target_x=bx, target_y=by, kind="static",
                     source_level=level.name)


def sample_drill(level: DefLevel, rng, levels=None) -> DrillSpec:
    """Muestrea un drill del nivel con rng.uniform (vale env.np_random)."""
    if level.kind == "mix":
        pool = {lv.name: lv for lv in (levels or DEFENDER_LEVELS)}
        idx = min(int(float(rng.uniform(0.0, 1.0)) * len(level.mix)),
                  len(level.mix) - 1)
        return sample_drill(pool[level.mix[idx]], rng, levels)
    dx = _uniform(rng, level.def_x)
    dy = _uniform(rng, level.def_y)
    if level.kind == "static":
        return _static_drill(level, rng, dx, dy)
    bx = _uniform(rng, level.ball_x)
    by = _uniform(rng, level.ball_y)
    if level.ball_y_mirror and float(rng.uniform(0.0, 1.0)) < 0.5:
        by = -by
    ty = _uniform(rng, level.target_y)
    if level.target_y_mirror and float(rng.uniform(0.0, 1.0)) < 0.5:
        ty = -ty
    va = _uniform(rng, level.arrival_speed)
    if level.static_prob > 0.0 and float(rng.uniform(0.0, 1.0)) < level.static_prob:
        return _static_drill(level, rng, dx, dy, origin=(bx, by))
    ddx, ddy = level.target_x - bx, ty - by
    dist = math.hypot(ddx, ddy)
    if level.arrival_ref == "defender":
        dref = math.hypot(dx - bx, dy - by)
        v0 = min(SHOT_SPEED_MAX, va + (1.0 - BALL_DECAY) * dref)
    else:
        v0 = min(SHOT_SPEED_MAX, va + (1.0 - BALL_DECAY) * dist)
    return DrillSpec(defender_x=dx, defender_y=dy, heading=None,
                     ball_x=bx, ball_y=by,
                     vx=v0 * ddx / dist, vy=v0 * ddy / dist, speed=v0,
                     target_x=level.target_x, target_y=ty, kind="roll",
                     source_level=level.name)


class DefenderCurriculum:
    

    def __init__(
        self,
        levels=None,
        window: int = 40,
        min_episodes_before_promote: int = 40,
        promote_rate: Optional[float] = None,
        verbose: bool = True,
    ):
        self.levels = levels or list(DEFENDER_LEVELS)
        self.window = window
        self.min_episodes_before_promote = min_episodes_before_promote
        self.promote_rate = promote_rate
        self.verbose = verbose

        self.level_idx = 0
        self._results: deque[int] = deque(maxlen=window)  # 1 despeje, 0 no
        self._episodes_at_level = 0

    @property
    def level(self) -> DefLevel:
        return self.levels[self.level_idx]

    def current_promote_rate(self) -> Optional[float]:
        if self.promote_rate is not None:
            return self.promote_rate
        return self.level.promote_rate

    def sample_drill(self, rng) -> DrillSpec:
        return sample_drill(self.level, rng, self.levels)

    def record_episode(self, success: bool) -> None:
        self._results.append(1 if success else 0)
        self._episodes_at_level += 1
        self._maybe_promote()

    def _maybe_promote(self) -> None:
        if self.level_idx >= len(self.levels) - 1:
            return
        rate_needed = self.current_promote_rate()
        if rate_needed is None:
            return
        if self._episodes_at_level < self.min_episodes_before_promote:
            return
        if len(self._results) < self.window:
            return
        rate = sum(self._results) / len(self._results)
        if rate >= rate_needed:
            self.level_idx += 1
            self._episodes_at_level = 0
            self._results.clear()
            if self.verbose:
                print(
                    f"[curriculum] ascenso a nivel '{self.level.name}' "
                    f"(tipo {self.level.kind}, despeje exigido "
                    f"x >= {self.level.clear_x})"
                )

    def stats(self) -> dict:
        rate = (sum(self._results) / len(self._results)) if self._results else 0.0
        return {
            "level": self.level.name,
            "level_idx": self.level_idx,
            "recent_clear_rate": rate,
            "episodes_at_level": self._episodes_at_level,
            "promote_rate": self.current_promote_rate(),
            "clear_x": self.level.clear_x,
            "tackle_enabled": self.level.tackle_enabled,
        }
