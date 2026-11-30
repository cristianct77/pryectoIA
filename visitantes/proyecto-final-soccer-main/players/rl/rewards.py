

from __future__ import annotations

import math
from typing import Optional

# Radio pateable real: player_size (0.3) + kickable_margin (0.7) +
# ball_size (0.085). Fuera de esta distancia el servidor marca KICK_FAULT.
KICKABLE_DIST = 0.3 + 0.7 + 0.085


def _get(d: Optional[dict], key, default=None):
    if d is None:
        return default
    v = d.get(key, default)
    return v if v is not None else default


def ball_goal_distance(ball_dist, ball_angle, goal_dist, goal_angle) -> float:
    
    diff = math.radians(ball_angle - goal_angle)
    d2 = ball_dist ** 2 + goal_dist ** 2 - 2.0 * ball_dist * goal_dist * math.cos(diff)
    return math.sqrt(max(0.0, d2))


def _valid_kick(prev, cur) -> Optional[bool]:
    
    pk, ck = _get(prev, "kick_count"), _get(cur, "kick_count")
    if pk is not None and ck is not None:
        return ck > pk
    pbd = _get(prev, "ball_dist")
    if _get(prev, "see_fresh", False) and _get(prev, "ball_visible", False) and pbd is not None:
        return pbd <= KICKABLE_DIST
    return None


# --------------------------------------------------------------------------- #
# Atacante
# --------------------------------------------------------------------------- #
def attacker_reward(prev, cur, action_name, event) -> float:
    
    event = event or {}
    r = 0.0

    # --- Eventos terminales: dominan y son la fuente PRINCIPAL de señal ---- #
    if event.get("goal_for"):
        return 10.0
    if event.get("goal_against"):
        return -10.0          # autogol: tan malo como bueno es marcar
    if event.get("ball_out"):
        return -3.0           # mandar el balon fuera

    cur_ball_vis = _get(cur, "ball_visible", False)


    pbd = _get(prev, "ball_dist")
    cbd = _get(cur, "ball_dist")

    # --- 1) progreso hacia el balón (pequeño, solo guía) ------------------ #
    if pbd is not None and cbd is not None:
        r += 0.1 * (pbd - cbd)            # acercarse +, alejarse -

    # --- 2) progreso del BALÓN hacia la portería rival (pequeño) ---------- #
    # Distancia balón->portería (no jugador->portería): correr hacia la
    # portería sin el balón ya no suma.
    pbog = _get(prev, "ball_opp_goal_dist")
    cbog = _get(cur, "ball_opp_goal_dist")
    if pbog is not None and cbog is not None:
        r += 0.1 * (pbog - cbog)

    
    pba, poa = _get(prev, "ball_angle"), _get(prev, "opp_goal_angle")
    cba, coa = _get(cur, "ball_angle"), _get(cur, "opp_goal_angle")
    if None not in (pba, poa, cba, coa):
        prev_align = abs(pba - poa)
        cur_align = abs(cba - coa)
        r += 0.01 * (prev_align - cur_align)   # mejorar la alineacion suma

    # --- 2b) anti-autogol: castigo por acercar el BALÓN a la propia ------- #
    pbwg = _get(prev, "ball_own_goal_dist")
    cbwg = _get(cur, "ball_own_goal_dist")
    if pbwg is not None and cbwg is not None:
        r -= 0.3 * max(0.0, pbwg - cbwg)

    
    is_kick = action_name in ("kick_porteria", "pase")
    if is_kick:
        valid = _valid_kick(prev, cur)
        if valid:
            if action_name == "kick_porteria" and _get(prev, "opp_goal_angle") is not None:
                r += 1.0                  # remate valido hacia la porteria
        elif valid is False:
            r -= 0.15                     # KICK_FAULT

    
    cur_age = _get(cur, "ball_age", 999)
    if cur_ball_vis:
        # bonus SOLO si en el see anterior no estaba el balon; en el primer
        # paso (prev None) no hay reencuentro que premiar.
        if prev is not None and not _get(prev, "ball_visible", False):
            r += 0.3                      # acaba de reencontrar el balon
    else:
        # no lo ve: castigo que crece con los ciclos sin verlo (hasta -0.3).
        # 0.01/ciclo = la misma rampa en tiempo real que 0.02/see de antes.
        age = cur_age if cur_age is not None else 999
        r -= min(0.3, 0.05 + 0.01 * age)

    stamina = _get(cur, "stamina")
    if stamina is not None and stamina < 500.0:
        r -= 0.3

   
    r -= 0.02

    return r


# --------------------------------------------------------------------------- #
# Portero
# --------------------------------------------------------------------------- #
# Recompensas terminales (decision D3)
GK_CATCH = 5.0
GK_SAVE = 2.0
GK_GOAL_AGAINST = -10.0
GK_ILLEGAL_CATCH = -3.0
GK_NULL = 0.0
# terminos densos (solo castigan)
GK_STEP_COST = 0.01

GK_KICK_FAULT = 0.1

CLEAR_X = -36.0
DEAD_BALL_SPEED = 0.05

GK_OUTCOME_REWARD = {
    "catch": GK_CATCH,
    "deflected": GK_SAVE,
    "cleared": GK_SAVE,
    "dead_ball": GK_SAVE,
    # inalcanzable en la fase 1 (no hay rival); se trata como un despeje
    "goal_for": GK_SAVE,
    "goal_against": GK_GOAL_AGAINST,
    "catch_fault": GK_ILLEGAL_CATCH,
    "null": GK_NULL,
}


def goalkeeper_outcome(event) -> Optional[str]:
    
    event = event or {}
    if event.get("goal_against"):
        return "goal_against"
    if event.get("catch_fault"):
        return "catch_fault"
    if event.get("catch"):
        return "catch"
    if event.get("goal_for"):
        return "goal_for"
    if event.get("ball_out"):
        return "deflected" if event.get("touched") else "null"
    if event.get("cleared"):
        return "cleared"
    if event.get("dead_ball"):
        return "dead_ball"
    return None


def oracle_flags(bx, by, vx, vy, touched) -> tuple:
    
    cleared = bool(touched) and bx > CLEAR_X and vx > 0.0
    dead_ball = (
        math.hypot(vx, vy) < DEAD_BALL_SPEED and abs(bx) < 52.5 and abs(by) < 34.0
    )
    return cleared, dead_ball


def goalkeeper_reward(prev, cur, action_name, event) -> float:
    
    event = event or {}
    if event.get("stalled"):
        return 0.0
    outcome = event["outcome"] if "outcome" in event else goalkeeper_outcome(event)
    if outcome is not None:
        return GK_OUTCOME_REWARD[outcome]

    r = -GK_STEP_COST

    if (action_name == "despejar" and not event.get("catch_reflex")
            and _valid_kick(prev, cur) is False):
        r -= GK_KICK_FAULT

    if not _get(cur, "ball_visible", False):
        age = _get(cur, "ball_age", 999)
        r -= min(0.3, 0.05 + 0.01 * age)

    return r



DF_GOAL_AGAINST = -10.0
DF_FOUL = -3.0
DF_CORNER_AGAINST = -3.0
DF_CLEAR_LONG = 5.0
DF_CLEAR_LONG_IN_PLAY_BONUS = 1.0
DF_CLEAR_SAFE = 3.0
DF_SAFE_OUT = 2.0
DF_HELD = 2.0          # gancho de la fase 4; el env no lo emite en la Tanda 1
DF_NULL = 0.0
DF_NO_TOUCH = -2.0
DF_TOUCHED_NOT_CLEARED = -1.0
# terminos densos: solo costes y diferencias (nada positivo sin progreso)
DF_STEP_COST = 0.01
DF_APPROACH = 0.1
DF_PROGRESS = 0.1
DF_KICK_FAULT = 0.1

SAFE_CLEAR_X = -25.0
LONG_CLEAR_X = 0.0
FIELD_HALF_X = 52.5
FIELD_HALF_Y = 34.0
BALL_DECAY = 0.94

DF_OUTCOME_REWARD = {
    "goal_against": DF_GOAL_AGAINST,
    "foul": DF_FOUL,
    "corner_against": DF_CORNER_AGAINST,
    "cleared_long": DF_CLEAR_LONG,
    "cleared_safe": DF_CLEAR_SAFE,
    "safe_out": DF_SAFE_OUT,
    "null": DF_NULL,
    "held": DF_HELD,
    "no_touch": DF_NO_TOUCH,
    "touched_not_cleared": DF_TOUCHED_NOT_CLEARED,
}


def defender_oracle_flags(bx, by, vx, vy, touched) -> dict:
    
    rest_x = bx + vx / (1.0 - BALL_DECAY)
    rest_y = by + vy / (1.0 - BALL_DECAY)
    touched = bool(touched)
    return {
        "safe_clear": touched and bx >= SAFE_CLEAR_X and vx > 0.0,
        "long_clear": touched and bx >= LONG_CLEAR_X and vx > 0.0,
        "rest_x": rest_x,
        "rest_y": rest_y,
        "clear_in_play": abs(rest_x) < FIELD_HALF_X and abs(rest_y) < FIELD_HALF_Y,
        "dead_ball": (math.hypot(vx, vy) < DEAD_BALL_SPEED
                      and abs(bx) < FIELD_HALF_X and abs(by) < FIELD_HALF_Y),
        "long_reachable": rest_x >= LONG_CLEAR_X,
    }


def defender_outcome(event) -> Optional[str]:
    
    event = event or {}
    if event.get("goal_against"):
        return "goal_against"
    if event.get("foul"):
        return "foul"
    if event.get("corner_against"):
        return "corner_against"
    if event.get("long_clear") or event.get("goal_kick_rival_after_touch"):
        return "cleared_long"
    if event.get("safe_clear") and (event.get("clear_settled") or event.get("last_step")):
        return "cleared_safe"
    if event.get("safe_out"):
        return "safe_out"
    if event.get("null_out"):
        return "null"
    if event.get("held"):
        return "held"
    if event.get("last_step"):
        return "touched_not_cleared" if event.get("touched") else "no_touch"
    return None


def defender_success(outcome, clear_x: float) -> bool:
    
    if clear_x >= LONG_CLEAR_X:
        return outcome == "cleared_long"
    return outcome in ("cleared_safe", "cleared_long", "safe_out")


def defender_reward(prev, cur, action_name, event) -> float:
    
    event = event or {}
    if event.get("stalled"):
        return 0.0
    outcome = event["outcome"] if "outcome" in event else defender_outcome(event)
    if outcome is not None:
        r = DF_OUTCOME_REWARD[outcome]
        if outcome == "cleared_long" and event.get("clear_in_play"):
            r += DF_CLEAR_LONG_IN_PLAY_BONUS
        return r

    r = -DF_STEP_COST

    pbd, cbd = _get(prev, "ball_dist"), _get(cur, "ball_dist")
    if (
        not event.get("touched")
        and pbd is not None and cbd is not None
        and _get(prev, "see_fresh", False) and _get(cur, "see_fresh", False)
        and _get(prev, "ball_visible", False) and _get(cur, "ball_visible", False)
    ):
        r += DF_APPROACH * (pbd - cbd)

    r += DF_PROGRESS * float(event.get("own_goal_progress") or 0.0)

    if action_name == "despejar" and _valid_kick(prev, cur) is False:
        r -= DF_KICK_FAULT

    if not _get(cur, "ball_visible", False):
        age = _get(cur, "ball_age", 999)
        r -= min(0.3, 0.05 + 0.01 * age)

    stamina = _get(cur, "stamina")
    if stamina is not None and stamina < 500.0:
        r -= 0.3

    return r


REWARD_FUNCS = {
    "attacker": attacker_reward,
    "defender": defender_reward,
    "goalkeeper": goalkeeper_reward,
}


def compute_reward(role: str, prev, cur, action_name, event) -> float:
    return REWARD_FUNCS[role](prev, cur, action_name, event)
