

from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np

try:
    from gymnasium import spaces as gym_spaces
except Exception:  # pragma: no cover - gymnasium siempre presente en runtime
    gym_spaces = None


OBS_DIM = 19
# portero: las 19 comunes + velocidad del balon (19-21) + pose (22-26)
GOALKEEPER_OBS_DIM = 27
# defensa: las 27 del portero + balon en coordenadas del equipo (27-29) +
# velocidad y cuerpo del rival (30-34) + carril propio (35)
DEFENDER_OBS_DIM = 36
# normalizacion de las dims del portero
BALL_VEL_NORM = 3.0
FIELD_HALF_X = 52.5
FIELD_HALF_Y = 34.0

BALL_AGE_MAX = 50.0

# Constantes de normalizacion (campo rcss ~105x68; diagonal ~125).
MAX_DIST = 125.0
MAX_STAMINA = 8000.0
MAX_SPEED = 3.0

# Fisica del servidor (rcssserver 19, player.cpp / server.conf):
# Player::turn: giro efectivo = moment / (1 + inertia_moment * speed).
INERTIA_MOMENT = 5.0
# server::min_dash_angle / max_dash_angle: el dash acepta direccion +-180.
DASH_ANGLE_MIN = -180.0
DASH_ANGLE_MAX = 180.0
# giro de buscar_balon (grados de momento; server::min/maxmoment = +-180)
SEARCH_TURN = 60.0

ROLES = ("attacker", "defender", "goalkeeper")




def _cmd_dash(power: float, angle: float = 0.0) -> str:
    return f"(dash {power} {angle})"


def _cmd_turn(moment: float) -> str:
    return f"(turn {moment})"


def _cmd_kick(power: float, angle: float) -> str:
    return f"(kick {power} {angle})"


def _cmd_catch(angle: float) -> str:
    return f"(catch {angle})"


def _cmd_tackle(angle: float) -> str:
    return f"(tackle {angle})"


# --------------------------------------------------------------------------- #
# Helpers de fisica (puros)
# --------------------------------------------------------------------------- #
_TURN_CMD_RE = re.compile(r"^\(turn\s+([-+]?\d+(?:\.\d+)?)\)$")


def wrap_angle(a: float) -> float:
    """Normaliza un angulo (grados) a [-180, 180)."""
    return ((a + 180.0) % 360.0) - 180.0


def effective_turn(moment: float, speed: Optional[float]) -> float:
    
    m = min(max(float(moment), -180.0), 180.0)
    return m / (1.0 + INERTIA_MOMENT * max(speed or 0.0, 0.0))


def turn_moment(cmd: str) -> Optional[float]:
    """Momento de un comando '(turn M)'; None si el comando no es un turn."""
    m = _TURN_CMD_RE.match(cmd or "")
    return float(m.group(1)) if m else None


def search_turn_moment(mem_angle: Optional[float]) -> float:

    if mem_angle is not None and mem_angle < 0:
        return -SEARCH_TURN
    return SEARCH_TURN



INTERCEPT_MAX_CYCLES = 30.0
# punto de la linea al que vuelve el portero (coordenadas del equipo)
GOALIE_HOME_X = -50.0
GOALIE_HOME_Y_FACTOR = 0.3
GOALIE_HOME_Y_MAX = 3.0
# porteria propia en coordenadas del equipo
OWN_GOAL_X = -52.5

SIDE_DASH_RATE = 0.4
BACK_DASH_RATE = 0.7

MACRO_TURN_ANGLE = 35.0

MACRO_RETURN_TURN_MIN_DIST = 2.0

MACRO_TURN_MAX_SPEED = 0.15

GOALIE_DASH_SPEED = 1.0

INTERCEPT_REACH = 1.0
# ciclo extra de aceleracion desde parado (s ~ n - 0.67 recorriendo n ciclos)
GOALIE_ACCEL_CYCLES = 1.0
# ball_decay (server.conf)
BALL_DECAY = 0.94
# acciones del portero que usan el macro (diagnose cuenta sus giros/dashes)
GOALKEEPER_MOVE_ACTIONS = ("dash_a_balon", "interceptar", "volver_a_porteria")


def _rotate(x: float, y: float, deg: float) -> tuple:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return x * c - y * s, x * s + y * c


def body_velocity(speed_amount: Optional[float], speed_dir: Optional[float]):
    
    if speed_amount is None or speed_dir is None:
        return None
    d = math.radians(float(speed_dir))
    s = float(speed_amount)
    return s * math.cos(d), s * math.sin(d)


def predict_ball(
    dist: Optional[float],
    see_angle: Optional[float],
    dist_chg: Optional[float],
    dir_chg: Optional[float],
    age: int,
    turn_offset: float = 0.0,
    self_vel=None,
):
    
    if dist is None or see_angle is None or dist != dist or see_angle != see_angle:
        return None
    a = math.radians(see_angle)
    ca, sa = math.cos(a), math.sin(a)
    px, py = dist * ca, dist * sa
    if dist_chg is None or dir_chg is None:
        px, py = _rotate(px, py, turn_offset)
        return px, py, None, None
    vr = float(dist_chg)
    vt = float(dir_chg) * math.pi / 180.0 * dist
    vx, vy = vr * ca - vt * sa, vr * sa + vt * ca
    k = max(int(age), 0)
    px, py = px + k * vx, py + k * vy
    if self_vel is not None:
        vx, vy = vx + float(self_vel[0]), vy + float(self_vel[1])
    px, py = _rotate(px, py, turn_offset)
    vx, vy = _rotate(vx, vy, turn_offset)
    return px, py, vx, vy


def intercept_angle(pred_rel, vel_rel) -> Optional[float]:
   
    if pred_rel is None or vel_rel is None:
        return None
    px, py = pred_rel
    vx, vy = vel_rel
    if vx is None or vy is None:
        return None
    pv = px * vx + py * vy
    vv = vx * vx + vy * vy
    if pv >= 0.0 or vv <= 1e-12:
        return None
    t = min(max(-pv / vv, 0.0), INTERCEPT_MAX_CYCLES)
    return math.degrees(math.atan2(py + t * vy, px + t * vx))


def dash_dir_rate(angle: float) -> float:
    """Eficiencia del dash a `angle` grados del cuerpo (leg.cpp:155-162)."""
    a = abs(float(angle))
    if a > 90.0:
        r = BACK_DASH_RATE - (BACK_DASH_RATE - SIDE_DASH_RATE) * (1.0 - (a - 90.0) / 90.0)
    else:
        r = SIDE_DASH_RATE + (1.0 - SIDE_DASH_RATE) * (1.0 - a / 90.0)
    return min(max(r, 0.0), 1.0)


def macro_should_turn(angle: float, speed: Optional[float]) -> bool:
    """True si el macro debe girar este ciclo: objetivo a mas de
    MACRO_TURN_ANGLE del cuerpo y portero lento (el giro rinde)."""
    return abs(float(angle)) > MACRO_TURN_ANGLE and (speed or 0.0) < MACRO_TURN_MAX_SPEED


def macro_turn_moment(angle: float, speed: Optional[float]) -> float:
    """Momento que hace girar `angle` grados a la velocidad dada (corrige la
    inercia: effective_turn(momento, speed) == angle si no hay recorte)."""
    m = float(angle) * (1.0 + INERTIA_MOMENT * max(speed or 0.0, 0.0))
    return round(min(max(m, -180.0), 180.0), 1)


def goalkeeper_move_command(angle: float, speed: Optional[float]) -> str:
   
    a = min(max(float(angle), DASH_ANGLE_MIN), DASH_ANGLE_MAX)
    if macro_should_turn(a, speed):
        return _cmd_turn(macro_turn_moment(a, speed))
    return _cmd_dash(100, round(a, 1))


def goalie_reach_cycles(x: float, y: float, speed: Optional[float]) -> float:
    
    d = max(0.0, math.hypot(x, y) - INTERCEPT_REACH)
    if d <= 0.0:
        return 0.0
    ang = math.degrees(math.atan2(y, x))
    turn = macro_should_turn(ang, speed)
    cycles = 1.0 if turn else 0.0
    if (speed or 0.0) < MACRO_TURN_MAX_SPEED:
        cycles += GOALIE_ACCEL_CYCLES
    rate = 1.0 if turn else dash_dir_rate(ang)
    return cycles + d / (GOALIE_DASH_SPEED * rate)


def intercept_target(pred_rel, vel_abs, speed: Optional[float]):
    
    if pred_rel is None or vel_abs is None:
        return None
    px, py = pred_rel
    vx, vy = vel_abs
    if px is None or py is None or vx is None or vy is None:
        return None
    pv = px * vx + py * vy
    vv = vx * vx + vy * vy
    if pv >= 0.0 or vv <= 1e-12:
        return None
    for t in range(int(INTERCEPT_MAX_CYCLES) + 1):
        k = (1.0 - BALL_DECAY ** t) / (1.0 - BALL_DECAY)
        bx, by = px + k * vx, py + k * vy
        if goalie_reach_cycles(bx, by, speed) <= t:
            return bx, by
    t = min(max(-pv / vv, 0.0), INTERCEPT_MAX_CYCLES)
    return px + t * vx, py + t * vy


def goalkeeper_has_ball_info(ctx: dict) -> bool:
    """True si el ctx del portero trae algun angulo del balon (predicho,
    recordado o visto): dash_a_balon / interceptar no buscan."""
    return any(ctx.get(k) is not None
               for k in ("pred_ball_angle", "mem_ball_angle", "ball_angle"))


def return_to_goal_target(pose, ball_team_y: Optional[float]) -> Optional[tuple]:
    """(angulo, distancia) hacia (-50, clamp(0.3*y_balon, -3, 3)): angulo en
    el marco del cuerpo, con la pose en coordenadas del equipo (x, y, rumbo).
    None sin pose."""
    if pose is None:
        return None
    x, y, heading = pose
    by = ball_team_y if ball_team_y is not None else 0.0
    ty = min(max(GOALIE_HOME_Y_FACTOR * by, -GOALIE_HOME_Y_MAX), GOALIE_HOME_Y_MAX)
    ang = wrap_angle(math.degrees(math.atan2(ty - y, GOALIE_HOME_X - x)) - heading)
    return ang, math.hypot(ty - y, GOALIE_HOME_X - x)


def return_to_goal_angle(pose, ball_team_y: Optional[float]) -> Optional[float]:
    """Angulo de dash (marco del cuerpo) hacia (-50, clamp(0.3*y_balon, -3, 3))
    con la pose en coordenadas del equipo (x, y, rumbo). None sin pose."""
    t = return_to_goal_target(pose, ball_team_y)
    return None if t is None else t[0]


def clear_angle(opp_goal_angle, own_goal_angle, pose) -> float:
    """Direccion del despeje: a la porteria rival si se ve; si no, en contra
    de la propia; si no, alejandose del centro de la propia segun la pose;
    si no, al frente."""
    if opp_goal_angle is not None:
        return float(opp_goal_angle)
    if own_goal_angle is not None:
        return wrap_angle(float(own_goal_angle) + 180.0)
    if pose is not None:
        x, y, heading = pose
        return wrap_angle(math.degrees(math.atan2(y, x - OWN_GOAL_X)) - heading)
    return 0.0


# Listas de acciones por rol. El orden define el indice Discrete.
ATTACKER_ACTIONS = [
    "dash_fuerte",
    "dash_suave",
    "turn_izq",
    "turn_der",
    "kick_porteria",
    "pase",
    "buscar_balon",
    # indice 7 (nuevo): dash omnidireccional hacia el balon visto/recordado.
    # Se anade AL FINAL para que los indices 0-6 conserven su significado.
    "dash_a_balon",
]

DEFENDER_ACTIONS = [
    "turn_izq",
    "turn_der",
    "dash_a_balon",   # macro (turn / dash 100) al angulo predicho del balon
    "interceptar",    # macro al primer punto alcanzable de la trayectoria
    "ir_a_marca",     # macro hacia P* (marking_point) con la pose
    "despejar",       # (kick 100 <defender_clear_angle>)
    "tackle",         # guardado y DESHABILITADO en las fases 1-2: (turn 0)
    "buscar_balon",   # giro de 60 con sentido fijado, como el atacante
    "quieto",         # (turn 0)
]

GOALKEEPER_ACTIONS = [
    "turn_izq",
    "turn_der",
    "dash_a_balon",       # macro (turn / dash 100) al angulo predicho
    "catch",              # == quieto (turn 0); el catch lo manda el reflejo
    "despejar",           # (kick 100 <clear_angle>)
    "buscar_balon",       # giro de 60 con sentido fijado, como el atacante
    "quieto",             # (turn 0)
    "interceptar",        # macro al primer punto alcanzable de la trayectoria
    "volver_a_porteria",  # hacia (-50, clamp(0.3*y_balon, -3, 3)); macro a > 2 m
]


ROLE_ACTIONS = {
    "attacker": ATTACKER_ACTIONS,
    "defender": DEFENDER_ACTIONS,
    "goalkeeper": GOALKEEPER_ACTIONS,
}


def n_actions(role: str) -> int:
    return len(ROLE_ACTIONS[role])


def action_name(role: str, index: int) -> str:
    return ROLE_ACTIONS[role][index]


def action_to_command(role: str, index: int, ctx: Optional[dict] = None) -> str:
    
    ctx = ctx or {}
    name = ROLE_ACTIONS[role][index]
    if role == "goalkeeper":
        return _goalkeeper_command(name, ctx)
    if role == "defender":
        return _defender_command(name, ctx)
    ball_angle = float(ctx.get("ball_angle", 0.0) or 0.0)
    opp_goal_angle = float(ctx.get("opp_goal_angle", 0.0) or 0.0)
    mem = ctx.get("mem_ball_angle")
    raw_ball = ctx.get("ball_angle")
    search_turn = ctx.get("search_turn")

    if name == "dash_fuerte":
        return _cmd_dash(100)
    if name == "dash_suave":
        return _cmd_dash(40)
    if name == "turn_izq":
        return _cmd_turn(-30)
    if name == "turn_der":
        return _cmd_turn(30)
    if name == "buscar_balon":
        
        if role == "attacker":
            if search_turn is not None:
                return _cmd_turn(search_turn)
            return _cmd_turn(search_turn_moment(mem))
        return _cmd_turn(60)
    if name == "dash_a_balon":
        if role == "attacker":
            # dash omnidireccional (dash 100 <ang>) hacia el balon recordado
            # (o el visible); sin informacion, giro de busqueda.
            ang = mem if mem is not None else raw_ball
            if ang is None:
                if search_turn is not None:
                    return _cmd_turn(search_turn)
                return _cmd_turn(search_turn_moment(None))
            ang = min(max(float(ang), DASH_ANGLE_MIN), DASH_ANGLE_MAX)
            return _cmd_dash(100, round(ang, 1))
    if name == "kick_porteria":
        # patea hacia la porteria rival con potencia alta
        return _cmd_kick(100, opp_goal_angle)
    if name == "pase":
        # pase suave hacia adelante
        return _cmd_kick(50, 0)
    if name == "despejar":
        # despeje fuerte hacia adelante (alejar el balon de la propia porteria)
        return _cmd_kick(100, 0)
    if name == "tackle":
        return _cmd_tackle(ball_angle)

    # fallback defensivo
    return _cmd_turn(30)


# server::min/max_catch_angle: el catch solo cubre la mitad delantera
CATCH_ANGLE_MAX = 90.0
# area atrapable (server.conf catchable_area_l = 1.2, catchable_area_w = 1):
# rectangulo x en [0, L], |y| <= W/2 en el marco girado por la direccion del
# catch (player.cpp goalieCatch, RArea centro (L/2, 0) tamano (L, W))
CATCH_AREA_L = 1.2
CATCH_AREA_HALF_W = 0.5
CATCH_REACH = math.hypot(CATCH_AREA_L, CATCH_AREA_HALF_W)   # ~1.30 m


def _in_catch_area(px: float, py: float, direction: float) -> bool:
    c, s = math.cos(math.radians(direction)), math.sin(math.radians(direction))
    x = px * c + py * s
    y = -px * s + py * c
    return 0.0 <= x <= CATCH_AREA_L and abs(y) <= CATCH_AREA_HALF_W


def catch_direction(pred_rel) -> Optional[float]:
    
    if pred_rel is None:
        return None
    px, py = pred_rel
    if px is None or py is None:
        return None
    d = math.hypot(px, py)
    if d > CATCH_REACH:
        return None
    a = math.degrees(math.atan2(py, px))
    delta = 0.0
    if d > 1e-9:
        # con d <= L, lo = 0: a sigue siendo la primera candidata y a +- delta
        # solo cubren el redondeo en el borde del rectangulo
        lo = math.degrees(math.acos(min(1.0, CATCH_AREA_L / d)))
        hi = math.degrees(math.asin(min(1.0, CATCH_AREA_HALF_W / d)))
        if lo <= hi:
            delta = 0.5 * (lo + hi)
    for cand in (a, a - delta, a + delta):
        c = round(min(max(cand, -CATCH_ANGLE_MAX), CATCH_ANGLE_MAX), 1)
        if _in_catch_area(px, py, c):
            return c
    return None



CATCH_BAN_CYCLE = 5

PENALTY_AREA_X = -36.0
PENALTY_AREA_HALF_Y = 20.16

REFLEX_OWN_GOAL_MAX_DIST = 16.5

GK_ZONE_X_MIN = -51.0
GK_ZONE_X_MAX = -37.0
GK_ZONE_Y_MAX = 19.0
GK_FAR_BALL_X = -25.0
GK_ZONE_STILL_DIST = 0.8
GK_FACE_BALL_MIN_ANGLE = 10.0
GK_NO_POSE_OWN_GOAL_DIST = 14.0
GK_GUARDED_ACTIONS = ("dash_a_balon", "interceptar")


def in_goalkeeper_zone(x: float, y: float) -> bool:
    """True si (x, y) (coordenadas del equipo) esta en la zona del portero."""
    return GK_ZONE_X_MIN <= x <= GK_ZONE_X_MAX and abs(y) <= GK_ZONE_Y_MAX


def clamp_to_goalkeeper_zone(x: float, y: float) -> tuple:
    """Punto de la zona del portero mas cercano a (x, y)."""
    return (min(max(x, GK_ZONE_X_MIN), GK_ZONE_X_MAX),
            min(max(y, -GK_ZONE_Y_MAX), GK_ZONE_Y_MAX))


def _return_home_command(ctx: dict, speed: float) -> str:
    target = return_to_goal_target(ctx.get("pose"), ctx.get("ball_team_y"))
    if target is None:
        own = ctx.get("own_goal_angle")
        if own is None:
            return _cmd_dash(100, 180.0)
        return _cmd_dash(100, round(min(max(float(own), DASH_ANGLE_MIN),
                                        DASH_ANGLE_MAX), 1))
    ang, dist = target
    if dist <= MACRO_RETURN_TURN_MIN_DIST:
        return _cmd_dash(100, round(ang, 1))
    return goalkeeper_move_command(ang, speed)


def _guard_target_rel(name: str, ctx: dict, speed: float):
    """Punto al que apunta dash_a_balon / interceptar, en el marco del cuerpo."""
    if name == "interceptar":
        pt = intercept_target(ctx.get("pred_ball_rel"), ctx.get("ball_vel"), speed)
        if pt is not None:
            return pt
    return ctx.get("pred_ball_rel")


def goalkeeper_zone_command(name: str, ctx: dict, speed: float) -> Optional[str]:
    """Comando que impone la zona del portero, o None si la accion sigue igual."""
    pose = ctx.get("pose")
    if pose is None:
        if name not in GK_GUARDED_ACTIONS + ("volver_a_porteria",):
            return None
        dist, own = ctx.get("own_goal_dist"), ctx.get("own_goal_angle")
        if dist is None or own is None or dist <= GK_NO_POSE_OWN_GOAL_DIST:
            return None
        return _cmd_dash(100, round(min(max(float(own), DASH_ANGLE_MIN),
                                        DASH_ANGLE_MAX), 1))
    x, y, heading = pose
    if not in_goalkeeper_zone(x, y):
        return None if name == "despejar" else _return_home_command(ctx, speed)
    if name not in GK_GUARDED_ACTIONS:
        return None
    pred = ctx.get("pred_ball_rel")
    ball = ball_team_xy(pose, pred)
    if ball is None:
        return None
    if ball[0] > GK_FAR_BALL_X:
        return _return_home_command(ctx, speed)
    rel = _guard_target_rel(name, ctx, speed)
    target = ball_team_xy(pose, rel)
    if target is None:
        return None
    cx, cy = clamp_to_goalkeeper_zone(*target)
    if (cx, cy) == (target[0], target[1]):
        return None
    dist = math.hypot(cx - x, cy - y)
    if dist < GK_ZONE_STILL_DIST:
        ang = math.degrees(math.atan2(pred[1], pred[0]))
        if abs(ang) > GK_FACE_BALL_MIN_ANGLE:
            return _cmd_turn(macro_turn_moment(ang, speed))
        return _cmd_turn(0)
    ang = wrap_angle(math.degrees(math.atan2(cy - y, cx - x)) - heading)
    return goalkeeper_move_command(ang, speed)


def in_own_penalty_area(x: float, y: float) -> bool:
    """True si (x, y) (coordenadas del equipo) esta en el area propia."""
    return x <= PENALTY_AREA_X and abs(y) <= PENALTY_AREA_HALF_Y


def goalkeeper_reflex_catch(ctx: dict) -> Optional[float]:
    
    if ctx.get("play_mode") != "play_on":
        return None
    if ctx.get("catch_banned") or ctx.get("back_pass_risk"):
        return None
    pred = ctx.get("pred_ball_rel")
    c = catch_direction(pred)
    if c is None:
        return None
    pose = ctx.get("pose")
    if pose is not None:
        x, y, h = pose
        if not in_own_penalty_area(x, y):
            return None
        px, py = pred
        hr = math.radians(h)
        bx = x + px * math.cos(hr) - py * math.sin(hr)
        by = y + px * math.sin(hr) + py * math.cos(hr)
        if not in_own_penalty_area(bx, by):
            return None
    else:
        own = ctx.get("own_goal_dist")
        if own is not None and own > REFLEX_OWN_GOAL_MAX_DIST:
            return None
    return c


def _search_cmd(search_turn) -> str:
    if search_turn is not None:
        return _cmd_turn(search_turn)
    return _cmd_turn(search_turn_moment(None))


def _goalkeeper_command(name: str, ctx: dict) -> str:
    """Comandos del portero.

    ctx (ademas de las claves comunes) puede traer, solo para el portero:
      pred_ball_angle: angulo predicho del balon (ultimo see + edad *
        velocidad relativa, corregido con los giros); None si no hay.
      pred_ball_rel / ball_vel: (x, y) del balon predicho y su velocidad
        ABSOLUTA expresada en el marco del cuerpo (vel None si no se conoce).
      play_mode, catch_banned, back_pass_risk, own_goal_dist: condiciones
        del reflejo de catch (goalkeeper_reflex_catch).
      own_goal_angle: angulo a la porteria propia si se ve.
      pose: (x, y, rumbo) en coordenadas del equipo, o None.
      ball_team_y: y del balon en coordenadas del equipo (con pose), o None.
      self_speed: velocidad propia del sense_body (m/ciclo); None = 0.0
        (sin sense_body el portero esta parado tras el reset).

    dash_a_balon, interceptar y volver_a_porteria usan el macro
    goalkeeper_move_command: con el objetivo a mas de MACRO_TURN_ANGLE del
    cuerpo y el portero a menos de MACRO_TURN_MAX_SPEED, (turn) con
    correccion de inercia este ciclo; si no, (dash 100 <angulo>). Los giros
    del macro son turns reales: el env los confirma con el contador (turn N)
    y corrige el angulo recordado. volver_a_porteria solo usa el macro con
    pose y casa a mas de MACRO_RETURN_TURN_MIN_DIST; mas cerca, o sin pose,
    (dash 100 <angulo>) sin girar. interceptar apunta al primer punto de la
    trayectoria que el portero alcanza a tiempo (intercept_target). El resto
    de acciones no cambia.

    Reflejo de catch: ANTES de traducir la accion, si
    goalkeeper_reflex_catch(ctx) da una direccion se manda (catch <dir>) sea
    cual sea la accion elegida (tambien despejar). Es el unico camino que
    emite un (catch ...): la accion 'catch' (indice 3) equivale a 'quieto'
    ((turn 0)) cuando el reflejo no se dispara.
    """
    reflex = goalkeeper_reflex_catch(ctx)
    if reflex is not None:
        return _cmd_catch(reflex)
    speed = ctx.get("self_speed")
    speed = float(speed) if speed is not None else 0.0
    pred = ctx.get("pred_ball_angle")
    mem = ctx.get("mem_ball_angle")
    raw_ball = ctx.get("ball_angle")
    search_turn = ctx.get("search_turn")
    best = pred if pred is not None else (mem if mem is not None else raw_ball)
    guard = goalkeeper_zone_command(name, ctx, speed)
    if guard is not None:
        return guard

    if name == "turn_izq":
        return _cmd_turn(-30)
    if name == "turn_der":
        return _cmd_turn(30)
    if name == "quieto":
        return _cmd_turn(0)
    if name == "buscar_balon":
        if search_turn is not None:
            return _cmd_turn(search_turn)
        return _cmd_turn(search_turn_moment(mem))
    if name == "catch":
        # sin reflejo, catch == quieto: el catch real lo manda el reflejo
        # (un catch fuera del area falla y veta 5 ciclos, catch_ban_cycle)
        return _cmd_turn(0)
    if name == "despejar":
        ang = clear_angle(ctx.get("opp_goal_angle"), ctx.get("own_goal_angle"),
                          ctx.get("pose"))
        return _cmd_kick(100, round(ang, 1))
    if name == "interceptar":
        pt = intercept_target(ctx.get("pred_ball_rel"), ctx.get("ball_vel"), speed)
        if pt is not None:
            return goalkeeper_move_command(math.degrees(math.atan2(pt[1], pt[0])), speed)
        name = "dash_a_balon"
    if name == "volver_a_porteria":
        return _return_home_command(ctx, speed)
    if name == "dash_a_balon":
        if best is None:
            return _search_cmd(search_turn)
        return goalkeeper_move_command(best, speed)
    return _cmd_turn(30)


# --------------------------------------------------------------------------- #
# Helpers del defensa (puros)
# --------------------------------------------------------------------------- #
# Despeje: SIEMPRE hacia el campo rival, en diagonal hacia el lado del balon.
# El atacante rival persigue el balon, asi que el defensa no necesita saber
# donde esta: solo mandarlo lejos hacia arriba. Todo en coordenadas del equipo
# (atacamos hacia +x, porteria propia en (-52.5, 0)).
CLEAR_TARGET_X = 10.0       # x del punto objetivo del despeje
CLEAR_Y_PUSH = 8.0          # |y objetivo| = min(|y balon| + 8, 20)
CLEAR_Y_MAX = 20.0          # >= 14 m dentro de la banda (34 m)
CLEAR_LANE_DEADBAND = 3.0   # con |y balon| < 3 el lado sale del carril
CLEAR_MAX_ANGLE = 70.0      # |direccion| <= 70: cos > 0, nunca hacia la propia red
# Punto ideal P* de ir_a_marca: en la recta porteria->balon, a
# r = clip(0.5*|B-G|, 14, 24) de la porteria G, con x en [-44, -25] y |y| <= 30.
# No hay termino de carril (los cuatro defensas comparten P* hasta la Tanda 2).
PSTAR_R_MIN = 14.0
PSTAR_R_MAX = 24.0
PSTAR_R_FACTOR = 0.5
PSTAR_X_MIN = -44.0
PSTAR_X_MAX = -25.0
PSTAR_Y_MAX = 30.0
DEFENDER_HOME_X = -35.0     # carril propio (x de START_POSITIONS 2-5)
# area del tackle en el marco del cuerpo (server: tackle_dist 2.0; con margen)
TACKLE_REACH_X = 1.8
TACKLE_HALF_W = 1.0
# el tackle congela 10 ciclos: solo se habilita por nivel (fase de duelo)
DEFENDER_TACKLE_ENABLED_DEFAULT = False
# acciones del defensa que usan el macro (diagnose cuenta giros/dashes)
DEFENDER_MOVE_ACTIONS = ("dash_a_balon", "interceptar", "ir_a_marca")


def ball_team_xy(pose, pred_rel) -> Optional[tuple]:
    """Balon en coordenadas del equipo desde la pose (x, y, rumbo) y el balon
    en el marco del cuerpo (x al frente, y a la derecha). None sin ambos."""
    if pose is None or pred_rel is None:
        return None
    px, py = pred_rel
    if px is None or py is None:
        return None
    x, y, h = pose
    hr = math.radians(h)
    return (x + px * math.cos(hr) - py * math.sin(hr),
            y + px * math.sin(hr) + py * math.cos(hr))


def defender_clear_target(ball_y: float, home_y_m: float) -> tuple:
    """Punto objetivo (x, y) del despeje: (10, side*min(|y_balon| + 8, 20)).
    side = signo de y_balon si |y_balon| >= 3; si no, el del carril propio
    (home_y_m; 0 -> +1)."""
    if abs(ball_y) >= CLEAR_LANE_DEADBAND:
        side = 1.0 if ball_y > 0 else -1.0
    else:
        side = -1.0 if home_y_m < 0 else 1.0
    return (CLEAR_TARGET_X, side * min(abs(ball_y) + CLEAR_Y_PUSH, CLEAR_Y_MAX))


def defender_clear_direction(ball_xy, home_y_m: float) -> float:
    """Direccion del despeje en coordenadas del equipo (grados rcss), en
    [-70, 70]: hacia el objetivo de defender_clear_target; si el balon ya
    esta pasado el objetivo (x >= 10), +-70 hacia el lado del balon."""
    bx, by = ball_xy
    tx, ty = defender_clear_target(by, home_y_m)
    if tx - bx <= 0.0:
        return (1.0 if ty >= 0 else -1.0) * CLEAR_MAX_ANGLE
    theta = math.degrees(math.atan2(ty - by, tx - bx))
    return min(max(theta, -CLEAR_MAX_ANGLE), CLEAR_MAX_ANGLE)


def defender_clear_angle(pose, ball_xy, home_y_m, opp_goal_angle=None,
                         own_goal_angle=None) -> float:
    """Angulo (marco del cuerpo) del despeje y del empuje del tackle.

    Con pose (x, y, rumbo en coordenadas del equipo): direccion
    defender_clear_direction desde el balon (o desde el propio defensa si no
    se conoce) menos el rumbo. Sin pose: porteria rival si se ve; si no, en
    contra de la propia; si no, 0 (clear_angle sin pose). Nunca apunta hacia
    la propia porteria con pose."""
    if pose is None:
        return clear_angle(opp_goal_angle, own_goal_angle, None)
    x, y, h = pose
    b = ball_xy if ball_xy is not None else (x, y)
    theta = defender_clear_direction(b, home_y_m or 0.0)
    return wrap_angle(theta - h)


def marking_point(ball_xy, home_y_m: float = 0.0) -> tuple:
    """Punto ideal P* (coordenadas del equipo). Con balon: en la recta
    G->B (G = (-52.5, 0)) a r = clip(0.5*|B-G|, 14, 24) de G, x acotado a
    [-44, -25] e y a +-30. Sin balon: el carril propio (-35, home_y)."""
    if ball_xy is None:
        return (DEFENDER_HOME_X, home_y_m)
    vx, vy = ball_xy[0] - OWN_GOAL_X, ball_xy[1]
    length = math.hypot(vx, vy)
    if length < 1e-9:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = vx / length, vy / length
    r = min(max(PSTAR_R_FACTOR * length, PSTAR_R_MIN), PSTAR_R_MAX)
    px = min(max(OWN_GOAL_X + r * ux, PSTAR_X_MIN), PSTAR_X_MAX)
    py = min(max(r * uy, -PSTAR_Y_MAX), PSTAR_Y_MAX)
    return (px, py)


def defender_move_command(angle: float, speed: Optional[float], dist: float) -> str:
    """Macro de ir_a_marca hacia un punto a `angle` grados y `dist` m: parado
    si dist < 1; si no gira (macro) o (dash P angle), P = 100 si dist > 5 y
    60 si no (stamina)."""
    if dist < 1.0:
        return _cmd_turn(0)
    a = min(max(float(angle), DASH_ANGLE_MIN), DASH_ANGLE_MAX)
    if macro_should_turn(a, speed):
        return _cmd_turn(macro_turn_moment(a, speed))
    return _cmd_dash(100 if dist > 5.0 else 60, round(a, 1))


def tackle_guard(pred_rel) -> bool:
    """True si el balon predicho esta en el rectangulo del tackle (marco del
    cuerpo): 0 < x < 1.8 y |y| < 1.0."""
    if pred_rel is None:
        return False
    px, py = pred_rel
    if px is None or py is None:
        return False
    return 0.0 < px < TACKLE_REACH_X and abs(py) < TACKLE_HALF_W


def _defender_command(name: str, ctx: dict) -> str:
    """Comandos del defensa (sin reflejo de catch).

    ctx (ademas de las claves comunes y las del portero que trae el env):
      pose: (x, y, rumbo) en coordenadas del equipo, o None.
      ball_team_xy: (x, y) del balon predicho en coordenadas del equipo.
      home_y: y del carril propio en metros.
      tackle_enabled: el nivel permite el tackle (False en las fases 1-2).
    """
    speed = ctx.get("self_speed")
    speed = float(speed) if speed is not None else 0.0
    pred = ctx.get("pred_ball_angle")
    mem = ctx.get("mem_ball_angle")
    raw_ball = ctx.get("ball_angle")
    search_turn = ctx.get("search_turn")
    best = pred if pred is not None else (mem if mem is not None else raw_ball)
    pose = ctx.get("pose")
    home_y = float(ctx.get("home_y") or 0.0)

    if name == "turn_izq":
        return _cmd_turn(-30)
    if name == "turn_der":
        return _cmd_turn(30)
    if name == "quieto":
        return _cmd_turn(0)
    if name == "buscar_balon":
        if search_turn is not None:
            return _cmd_turn(search_turn)
        return _cmd_turn(search_turn_moment(mem))
    if name == "despejar":
        ang = defender_clear_angle(pose, ctx.get("ball_team_xy"), home_y,
                                   ctx.get("opp_goal_angle"),
                                   ctx.get("own_goal_angle"))
        return _cmd_kick(100, round(ang, 1))
    if name == "tackle":
        if not ctx.get("tackle_enabled", DEFENDER_TACKLE_ENABLED_DEFAULT):
            return _cmd_turn(0)
        if tackle_guard(ctx.get("pred_ball_rel")):
            ang = defender_clear_angle(pose, ctx.get("ball_team_xy"), home_y,
                                       ctx.get("opp_goal_angle"),
                                       ctx.get("own_goal_angle"))
            return _cmd_tackle(round(ang, 1))
        return _cmd_turn(0)
    if name == "ir_a_marca":
        if pose is None:
            return _cmd_turn(0)
        x, y, h = pose
        tx, ty = marking_point(ctx.get("ball_team_xy"), home_y)
        d = math.hypot(tx - x, ty - y)
        if d < 1.0:
            return _cmd_turn(0)
        ang = wrap_angle(math.degrees(math.atan2(ty - y, tx - x)) - h)
        return defender_move_command(ang, speed, d)
    if name == "interceptar":
        pt = intercept_target(ctx.get("pred_ball_rel"), ctx.get("ball_vel"), speed)
        if pt is not None:
            return goalkeeper_move_command(math.degrees(math.atan2(pt[1], pt[0])), speed)
        name = "dash_a_balon"
    if name == "dash_a_balon":
        if best is None:
            return _search_cmd(search_turn)
        return goalkeeper_move_command(best, speed)
    return _cmd_turn(30)


# --------------------------------------------------------------------------- #
# Espacios Gymnasium
# --------------------------------------------------------------------------- #
def obs_dim(role: Optional[str] = None) -> int:
    """Dimension de la observacion del rol (27 portero, 36 defensa, 19 el
    resto)."""
    if role == "defender":
        return DEFENDER_OBS_DIM
    return GOALKEEPER_OBS_DIM if role == "goalkeeper" else OBS_DIM


def make_observation_space(role: Optional[str] = None):
    """Box de dimension obs_dim(role). Limites holgados ([-1,1] salvo flags
    y magnitudes no negativas, [0,1]). Sin rol: 19 dims."""
    n = obs_dim(role)
    low = np.full(n, -1.0, dtype=np.float32)
    high = np.full(n, 1.0, dtype=np.float32)
    # Las distancias/stamina/speed/flags no son negativas; dejar low en 0 para
    # esas posiciones mejora el aprendizaje, pero mantener -1 es seguro para
    # los angulos. Fijamos 0 para los campos no-angulares.
    # no-angulares (incluye mem_ball_dist=15, ball_age=17 y fresh_see=18);
    # mem_ball_angle=16 es angular [-1,1].
    for i in (0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 14, 15, 17, 18):
        low[i] = 0.0
    if n == GOALKEEPER_OBS_DIM:
        # flags del portero: ball_vel_known (19) y pose_known (22)
        low[19] = 0.0
        low[22] = 0.0
    if n == DEFENDER_OBS_DIM:
        # flags del defensa: las del portero (19, 22) y 27, 30, 33
        for i in (19, 22, 27, 30, 33):
            low[i] = 0.0
    return gym_spaces.Box(low=low, high=high, dtype=np.float32)


def make_action_space(role: str):
    return gym_spaces.Discrete(n_actions(role))


# --------------------------------------------------------------------------- #
# Construccion del vector de observacion desde la percepcion parseada
# --------------------------------------------------------------------------- #
def _norm_dist(d: Optional[float]) -> float:
    if d is None or d != d:  # None o NaN
        return 0.0
    return float(min(max(d, 0.0), MAX_DIST) / MAX_DIST)


def _norm_angle(a: Optional[float]) -> float:
    if a is None or a != a:
        return 0.0
    return float(min(max(a, -180.0), 180.0) / 180.0)


def build_observation(
    see,
    sense,
    side: Optional[str],
    play_mode: Optional[str],
    mem_ball_dist: Optional[float] = None,
    mem_ball_angle: Optional[float] = None,
    ball_age: int = 999,
    fresh_see: bool = True,
    role: Optional[str] = None,
    extras: Optional[dict] = None,
) -> np.ndarray:
    """Construye el vector de observacion normalizado.

    Args:
        see:   SeeMessage (o None).
        sense: SenseBody (o None).
        side:  'l' o 'r'; determina cual porteria es la rival.
        play_mode: modo de juego actual (str o None).
        mem_ball_dist/angle: ultima posicion conocida del balon (memoria).
        ball_age: ciclos desde que se vio el balon (0 = en este see).
        fresh_see: True si `see` llego en este paso. Si es False, las dims
            15-17 usan la memoria (corregida con los giros) en vez del see.
        role: 'goalkeeper' anade las dims 19-26; otro rol o None, 19 dims.
        extras: datos extra del portero: {"pose": (x, y, rumbo) en
            coordenadas del equipo, o None}.
    """
    obs = np.zeros(obs_dim(role), dtype=np.float32)

    ball_seen = see is not None and see.ball is not None

    # --- balon VISIBLE (dims 0-2): 0 si no se ve ahora mismo ---
    if ball_seen:
        obs[0] = 1.0
        obs[1] = _norm_dist(see.ball.distance)
        obs[2] = _norm_angle(see.ball.angle)

    # --- porterias: la rival depende del lado propio ---
    opp_goal = None
    own_goal = None
    if see is not None:
        if side == "l":
            opp_goal, own_goal = see.goal_right, see.goal_left
        elif side == "r":
            opp_goal, own_goal = see.goal_left, see.goal_right
        else:
            # lado desconocido: usar derecha como rival por defecto
            opp_goal, own_goal = see.goal_right, see.goal_left

    if opp_goal is not None:
        obs[3] = 1.0
        obs[4] = _norm_dist(opp_goal.distance)
        obs[5] = _norm_angle(opp_goal.angle)
    if own_goal is not None:
        obs[6] = 1.0
        obs[7] = _norm_dist(own_goal.distance)
        obs[8] = _norm_angle(own_goal.angle)

    # --- jugador mas cercano ---
    if role == "defender":
        # defensa: el rival mas cercano (equipo conocido y distinto del
        # propio); companeros y jugadores sin equipo no cuentan
        team_name = (extras or {}).get("team_name")
        opp = _nearest_opponent(see, team_name)
        if opp is not None:
            obs[9] = 1.0
            obs[10] = _norm_dist(opp.distance)
            obs[11] = _norm_angle(opp.angle)
    elif see is not None and see.players:
        nearest = min(
            see.players,
            key=lambda p: p.distance if p.distance == p.distance else MAX_DIST,
        )
        obs[9] = 1.0
        obs[10] = _norm_dist(nearest.distance)
        obs[11] = _norm_angle(nearest.angle)

    # --- cuerpo propio ---
    if sense is not None:
        if sense.stamina is not None:
            obs[12] = float(min(max(sense.stamina, 0.0), MAX_STAMINA) / MAX_STAMINA)
        if sense.speed_amount is not None:
            obs[13] = float(min(max(sense.speed_amount, 0.0), MAX_SPEED) / MAX_SPEED)

    # --- modo de juego ---
    obs[14] = 1.0 if play_mode == "play_on" else 0.0

    # --- MEMORIA del balon (dims 15-17): visible o recordado --------------- #
    # Si se ve en un see FRESCO, usa la lectura actual; si no, la ultima
    # conocida (cuyo angulo el env corrige con los giros propios). Un see
    # viejo con balon no debe tapar el angulo corregido. Asi el agente
    # siempre tiene una referencia de donde esta/estaba el balon.
    if ball_seen and fresh_see:
        mb_dist = see.ball.distance
        mb_angle = see.ball.angle
        age = 0
    else:
        mb_dist = mem_ball_dist
        mb_angle = mem_ball_angle
        age = ball_age

    if mb_dist is not None:
        obs[15] = _norm_dist(mb_dist)
        obs[16] = _norm_angle(mb_angle)
    # ball_age normalizado y recortado a [0,1]
    obs[17] = float(min(max(age, 0), BALL_AGE_MAX) / BALL_AGE_MAX)

    # --- see nuevo en este paso ---
    obs[18] = 1.0 if (fresh_see and see is not None) else 0.0

    if role == "goalkeeper":
        _fill_goalkeeper_dims(obs, see, (extras or {}).get("pose"))
    elif role == "defender":
        ex = extras or {}
        _fill_goalkeeper_dims(obs, see, ex.get("pose"))
        _fill_defender_dims(obs, _nearest_opponent(see, ex.get("team_name")),
                            ex.get("pose"), mb_dist, mb_angle,
                            ex.get("home_y"))

    return obs


def _nearest_opponent(see, team_name):
    """Jugador visto mas cercano de OTRO equipo (SeenObject.team conocido y
    distinto de team_name), o None."""
    if see is None or not team_name:
        return None
    rivals = [p for p in see.players
              if getattr(p, "team", None) is not None and p.team != team_name]
    if not rivals:
        return None
    return min(rivals,
               key=lambda p: p.distance if p.distance == p.distance else MAX_DIST)


def _clip1(v: float) -> float:
    return float(min(max(v, -1.0), 1.0))


def _fill_goalkeeper_dims(obs: np.ndarray, see, pose) -> None:
    """Dims 19-26 del portero: velocidad del balon del ultimo see y pose."""
    ball = see.ball if see is not None else None
    if (
        ball is not None
        and ball.dist_change is not None
        and ball.dir_change is not None
        and ball.distance == ball.distance
    ):
        obs[19] = 1.0
        obs[20] = _clip1(ball.dist_change / BALL_VEL_NORM)
        vt = ball.dir_change * math.pi / 180.0 * ball.distance
        obs[21] = _clip1(vt / BALL_VEL_NORM)
    if pose is not None:
        x, y, heading = pose
        obs[22] = 1.0
        obs[23] = _clip1(x / FIELD_HALF_X)
        obs[24] = _clip1(y / FIELD_HALF_Y)
        obs[25] = math.sin(math.radians(heading))
        obs[26] = math.cos(math.radians(heading))


def _fill_defender_dims(obs: np.ndarray, opp, pose, mb_dist, mb_angle,
                        home_y) -> None:
    """Dims 27-35 del defensa: balon en coordenadas del equipo, velocidad y
    cuerpo del rival mas cercano y carril propio."""
    if pose is not None and mb_dist is not None and mb_dist == mb_dist:
        a = math.radians(mb_angle if mb_angle is not None and mb_angle == mb_angle else 0.0)
        xy = ball_team_xy(pose, (mb_dist * math.cos(a), mb_dist * math.sin(a)))
        obs[27] = 1.0
        obs[28] = _clip1(xy[0] / FIELD_HALF_X)
        obs[29] = _clip1(xy[1] / FIELD_HALF_Y)
    if opp is not None:
        if (opp.dist_change is not None and opp.dir_change is not None
                and opp.distance == opp.distance):
            obs[30] = 1.0
            obs[31] = _clip1(opp.dist_change / BALL_VEL_NORM)
            vt = opp.dir_change * math.pi / 180.0 * opp.distance
            obs[32] = _clip1(vt / BALL_VEL_NORM)
        if getattr(opp, "body_dir", None) is not None:
            obs[33] = 1.0
            obs[34] = _clip1(opp.body_dir / 180.0)
    if home_y is not None:
        obs[35] = _clip1(float(home_y) / FIELD_HALF_Y)
