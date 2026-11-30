

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# --------------------------------------------------------------------------- #
# Tipos de dato
# --------------------------------------------------------------------------- #
@dataclass
class SeenObject:
    """Objeto visible: distancia y angulo relativos (grados).

    dir_change / dist_change pueden venir o no segun el objeto y la version;
    se guardan si estan disponibles.
    """

    name: str
    distance: float
    angle: float
    dist_change: Optional[float] = None
    dir_change: Optional[float] = None
    # Solo jugadores (campos aditivos, por defecto vacios para otros objetos):
    # body_dir/head_dir relativos al cuerpo del observador, equipo y numero de
    # ``p "EQUIPO" N [goalie]`` y la marca de accion ' k' (patada) / ' t' (tackle)
    body_dir: Optional[float] = None
    head_dir: Optional[float] = None
    team: Optional[str] = None
    number: Optional[int] = None
    goalie: bool = False
    action: Optional[str] = None


@dataclass
class SeeMessage:
    """Resultado de parsear un mensaje (see ...)."""

    time: int = 0
    ball: Optional[SeenObject] = None
    goal_left: Optional[SeenObject] = None
    goal_right: Optional[SeenObject] = None
    players: list[SeenObject] = field(default_factory=list)
    flags: list[SeenObject] = field(default_factory=list)
    raw: str = ""


@dataclass
class SenseBody:
    """Resultado de parsear un mensaje (sense_body ...)."""

    time: int = 0
    stamina: Optional[float] = None
    effort: Optional[float] = None
    speed_amount: Optional[float] = None
    speed_dir: Optional[float] = None
    head_angle: Optional[float] = None
    # contador acumulado de patadas VALIDAS: el servidor solo lo incrementa
    # cuando la patada mueve el balon (player.cpp: ++M_kick_count)
    kick_count: Optional[int] = None
    # contador acumulado de giros EJECUTADOS (player.cpp: ++M_turn_count en
    # Player::turn). Sirve para saber si el ultimo (turn ...) se aplico.
    turn_count: Optional[int] = None
    # contador acumulado de catch del portero (player.cpp: ++M_catch_count).
    # Sube con cada catch que llega al area atrapable (exito o fallo
    # probabilistico); NO sube con CATCH_FAULT (fuera de area, veto de
    # catch_ban_cycle o modo distinto de play_on).
    catch_count: Optional[int] = None
    # (tackle (expires N) (count N)): ciclos de congelacion restantes y
    # contador acumulado de tackles EJECUTADOS (sube aunque el tackle falle)
    tackle_expires: Optional[int] = None
    tackle_count: Optional[int] = None
    # (foul (charged N) (card none))
    foul_charged: Optional[int] = None
    foul_card: Optional[str] = None
    raw: str = ""


@dataclass
class HearMessage:
    """Resultado de parsear un mensaje (hear ...)."""

    time: int = 0
    sender: str = ""
    play_mode: Optional[str] = None   # p.ej. play_on, kick_off_l, goal_r...
    message: Optional[str] = None     # contenido de un say de otro jugador
    raw: str = ""


@dataclass
class GlobalPlayer:
    """Jugador en un (see_global ...) del trainer (coordenadas globales)."""

    team: str
    number: Optional[int]
    goalie: bool
    x: float
    y: float
    vx: float
    vy: float
    body: float
    neck: float


@dataclass
class SeeGlobal:
    """Resultado de parsear un (see_global ...) del trainer con (eye on).

    ball = (x, y, vx, vy) en coordenadas GLOBALES del campo, o None si el
    mensaje no trae el balon. Solo se usa como oraculo de entrenamiento
    (recompensa / terminacion), nunca en la observacion.
    """

    time: int = 0
    ball: Optional[tuple] = None
    # jugadores (gancho para la Tanda 2); vacio si el formato no coincide
    players: list = field(default_factory=list)
    raw: str = ""


# --------------------------------------------------------------------------- #
# Limpieza y deteccion del tipo de mensaje
# --------------------------------------------------------------------------- #
def clean_message(msg: str) -> str:
    """Quita el '\\0' final que pone el servidor y los espacios de los bordes."""
    return msg.strip("\x00 \t\r\n") if msg else ""


def message_type(msg: str) -> str:
    """Devuelve el tipo del mensaje: see / sense_body / hear / init / error /
    server_param / player_param / unknown.
    """
    if not msg:
        return "unknown"
    m = clean_message(msg)
    if m.startswith("(see_global"):
        return "see_global"
    if m.startswith("(see"):
        return "see"
    if m.startswith("(sense_body"):
        return "sense_body"
    if m.startswith("(hear"):
        return "hear"
    if m.startswith("(init"):
        return "init"
    if m.startswith("(error"):
        return "error"
    if m.startswith("(server_param"):
        return "server_param"
    if m.startswith("(player_param"):
        return "player_param"
    if m.startswith("(player_type"):
        return "player_type"
    if m.startswith("(ok"):
        return "ok"
    if m.startswith("(warning"):
        return "warning"
    return "unknown"


_MSG_TIME_RE = re.compile(r"^\((?:see|sense_body|hear)\s+(\d+)")


def message_time(msg: str) -> Optional[int]:
    """Time (ciclo del servidor) de un (see ...), (sense_body ...) o
    (hear ...). None para cualquier otro mensaje (incluido see_global)."""
    if not msg:
        return None
    m = _MSG_TIME_RE.match(clean_message(msg))
    return int(m.group(1)) if m else None


# Modos de juego conocidos del arbitro (prefijos). El (hear ... referee <mode>)
# transporta el play_mode. Se reconoce por coincidencia con estos prefijos.
PLAY_MODES = (
    "before_kick_off",
    "play_on",
    "time_over",
    "kick_off_l",
    "kick_off_r",
    "kick_in_l",
    "kick_in_r",
    "free_kick_l",
    "free_kick_r",
    "corner_kick_l",
    "corner_kick_r",
    "goal_kick_l",
    "goal_kick_r",
    "goal_l",
    "goal_r",
    "drop_ball",
    "offside_l",
    "offside_r",
    "penalty_kick_l",
    "penalty_kick_r",
    "foul_l",
    "foul_r",
    "half_time",
    "time_up",
    "catch_fault_l",
    "catch_fault_r",
    "indirect_free_kick_l",
    "indirect_free_kick_r",
    "back_pass_l",
    "back_pass_r",
    # el portero atrapo el balon (stadium.cpp, audio goalie_catch_ball_<lado>);
    # despues el arbitro pasa a free_kick_<lado>
    "goalie_catch_ball_l",
    "goalie_catch_ball_r",
)


# --------------------------------------------------------------------------- #
# Parseo de (see ...)
# --------------------------------------------------------------------------- #
# Un objeto visto tiene la forma:  ((<nombre con espacios>) v1 v2 ...)
# p.ej.  ((b) 10.2 -3)                        balon
#        ((g r) 44.7 2)                       porteria derecha
#        ((f c) 13 0) ((f r t) ...)           banderas
#        ((p "TeamName" 3) 22 5 0 0)          jugador con nombre de equipo
#        ((p) 22 5)                           jugador sin identificar
#
# Capturamos el contenido del primer parentesis (el identificador) y la lista
# de numeros que le siguen hasta el cierre del objeto.
_OBJ_RE = re.compile(
    r"\(\(\s*([^()]*?)\s*\)((?:\s+[-+]?\d+(?:\.\d+)?)*)((?:\s+[a-z])*)\s*\)"
)
_PLAYER_ID_RE = re.compile(r'^p\s+"([^"]*)"(?:\s+(\d+))?(?:\s+(goalie))?')
_TIME_RE = re.compile(r"\(see(?:_global)?\s+(\d+)")


def _parse_numbers(num_str: str) -> list[float]:
    return [float(x) for x in num_str.split()] if num_str.strip() else []


def _make_object(ident: str, nums: list[float], suffix: str = "") -> SeenObject:
    dist = nums[0] if len(nums) >= 1 else float("nan")
    ang = nums[1] if len(nums) >= 2 else float("nan")
    dist_change = nums[2] if len(nums) >= 3 else None
    dir_change = nums[3] if len(nums) >= 4 else None
    obj = SeenObject(
        name=ident,
        distance=dist,
        angle=ang,
        dist_change=dist_change,
        dir_change=dir_change,
    )
    if ident.lower().startswith("p"):
        if len(nums) >= 5:
            obj.body_dir = nums[4]
        if len(nums) >= 6:
            obj.head_dir = nums[5]
        pm = _PLAYER_ID_RE.match(ident)
        if pm:
            obj.team = pm.group(1)
            obj.number = int(pm.group(2)) if pm.group(2) else None
            obj.goalie = pm.group(3) is not None
        sfx = suffix.split()
        if sfx:
            obj.action = sfx[0]
    return obj


def parse_see(msg: str) -> SeeMessage:
    """Parsea un mensaje (see ...) a SeeMessage.

    Clasifica balon, porterias, banderas y jugadores. Objetos ausentes quedan
    como None (balon/porterias) o listas vacias (jugadores/banderas).
    """
    msg = clean_message(msg)
    result = SeeMessage(raw=msg)

    tm = _TIME_RE.search(msg)
    if tm:
        result.time = int(tm.group(1))

    for m in _OBJ_RE.finditer(msg):
        ident = m.group(1).strip()
        nums = _parse_numbers(m.group(2))
        if not nums:
            # Objeto sin datos de distancia/angulo (fuera de foco); se ignora.
            continue
        obj = _make_object(ident, nums, m.group(3))

        # Balon: (b) o (B) o (ball)
        low = ident.lower()
        if low in ("b", "ball"):
            result.ball = obj
        elif low.startswith("g "):
            # porteria: "g l" o "g r"
            side = low.split()[1] if len(low.split()) > 1 else ""
            if side == "l":
                result.goal_left = obj
            elif side == "r":
                result.goal_right = obj
        elif low == "g":
            # porteria sin lado identificado; se trata como flag generica
            result.flags.append(obj)
        elif low.startswith("p"):
            result.players.append(obj)
        elif low.startswith("f") or low.startswith("l"):
            # banderas (f ...) y lineas (l ...)
            result.flags.append(obj)
        else:
            result.flags.append(obj)

    return result


# --------------------------------------------------------------------------- #
# Parseo de (sense_body ...)
# --------------------------------------------------------------------------- #
_STAMINA_RE = re.compile(r"\(stamina\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)")
_SPEED_RE = re.compile(r"\(speed\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)")
_HEAD_RE = re.compile(r"\(head_angle\s+([-+]?\d+(?:\.\d+)?)")
_SB_TIME_RE = re.compile(r"\(sense_body\s+(\d+)")
_KICK_RE = re.compile(r"\(kick\s+(\d+)\)")
# "(turn N)" y no "(turn_neck N)": el \s+ exige espacio tras "turn"
_TURN_RE = re.compile(r"\(turn\s+(\d+)\)")
_CATCH_RE = re.compile(r"\(catch\s+(\d+)\)")
_TACKLE_RE = re.compile(r"\(tackle\s+\(expires\s+(\d+)\)\s+\(count\s+(\d+)\)\)")
_FOUL_RE = re.compile(r"\(foul\s+\(charged\s+(\d+)\)\s+\(card\s+(\w+)\)\)")


def parse_sense_body(msg: str) -> SenseBody:
    """Parsea un mensaje (sense_body ...) a SenseBody."""
    msg = clean_message(msg)
    result = SenseBody(raw=msg)

    tm = _SB_TIME_RE.search(msg)
    if tm:
        result.time = int(tm.group(1))

    sm = _STAMINA_RE.search(msg)
    if sm:
        result.stamina = float(sm.group(1))
        result.effort = float(sm.group(2))

    sp = _SPEED_RE.search(msg)
    if sp:
        result.speed_amount = float(sp.group(1))
        result.speed_dir = float(sp.group(2))

    hd = _HEAD_RE.search(msg)
    if hd:
        result.head_angle = float(hd.group(1))

    kc = _KICK_RE.search(msg)
    if kc:
        result.kick_count = int(kc.group(1))

    tc = _TURN_RE.search(msg)
    if tc:
        result.turn_count = int(tc.group(1))

    cc = _CATCH_RE.search(msg)
    if cc:
        result.catch_count = int(cc.group(1))

    tk = _TACKLE_RE.search(msg)
    if tk:
        result.tackle_expires = int(tk.group(1))
        result.tackle_count = int(tk.group(2))

    fl = _FOUL_RE.search(msg)
    if fl:
        result.foul_charged = int(fl.group(1))
        result.foul_card = fl.group(2)

    return result


# --------------------------------------------------------------------------- #
# Parseo de (see_global ...) (trainer con (eye on))
# --------------------------------------------------------------------------- #
# El coach serializa los PVector como doubles: pueden venir en notacion
# exponencial (1e-05). Formato del balon: ((b) x y vx vy).
_NUM = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_GLOBAL_BALL_RE = re.compile(
    r"\(\(\s*(?:b|ball)\s*\)\s+(" + _NUM + r")\s+(" + _NUM + r")\s+("
    + _NUM + r")\s+(" + _NUM + r")"
)


# ((p "TEAM" N [goalie]) x y vx vy body neck) o la forma ((p l N) ...)
_GLOBAL_PLAYER_RE = re.compile(
    r'\(\(\s*p\s+"?([^"\s()]+)"?(?:\s+(\d+))?(?:\s+(goalie))?\s*\)\s+('
    + _NUM + r')\s+(' + _NUM + r')\s+(' + _NUM + r')\s+(' + _NUM + r')\s+('
    + _NUM + r')\s+(' + _NUM + r')'
)


def parse_see_global(msg: str) -> SeeGlobal:
    """Parsea un (see_global T ... ((b) x y vx vy) ...) del trainer."""
    msg = clean_message(msg)
    result = SeeGlobal(raw=msg)
    tm = _TIME_RE.search(msg)
    if tm:
        result.time = int(tm.group(1))
    bm = _GLOBAL_BALL_RE.search(msg)
    if bm:
        result.ball = tuple(float(bm.group(i)) for i in range(1, 5))
    for pm in _GLOBAL_PLAYER_RE.finditer(msg):
        try:
            result.players.append(GlobalPlayer(
                team=pm.group(1),
                number=int(pm.group(2)) if pm.group(2) else None,
                goalie=pm.group(3) is not None,
                x=float(pm.group(4)), y=float(pm.group(5)),
                vx=float(pm.group(6)), vy=float(pm.group(7)),
                body=float(pm.group(8)), neck=float(pm.group(9)),
            ))
        except ValueError:
            continue
    return result


# --------------------------------------------------------------------------- #
# Parseo de (hear ...)
# --------------------------------------------------------------------------- #
_HEAR_RE = re.compile(r"\(hear\s+(\d+)\s+([^\s)]+)\s*(.*)\)[\s\x00]*$", re.DOTALL)


def parse_hear(msg: str) -> HearMessage:
    """Parsea un mensaje (hear ...) a HearMessage.

    Si el emisor es 'referee', intenta extraer el modo de juego (play_mode).
    Si es un jugador (online_coach / self / un numero), guarda el contenido en
    `message`.
    """
    msg = clean_message(msg)
    result = HearMessage(raw=msg)

    m = _HEAR_RE.search(msg)
    if not m:
        return result

    result.time = int(m.group(1))
    result.sender = m.group(2).strip()
    rest = m.group(3).strip()

    if result.sender == "referee":
        # El resto es el modo de juego, posiblemente entre parentesis o comillas.
        token = rest.strip().strip('"').strip("()").strip()
        # Algunos modos llegan como "goal_l_1" (con contador); normalizamos por prefijo.
        for mode in PLAY_MODES:
            if token == mode or token.startswith(mode):
                result.play_mode = mode
                break
        if result.play_mode is None and token:
            result.play_mode = token
    else:
        result.message = rest.strip().strip('"') or None

    return result
