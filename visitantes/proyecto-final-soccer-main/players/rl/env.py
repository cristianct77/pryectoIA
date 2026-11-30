

from __future__ import annotations

import argparse
import math
from typing import Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces as gym_spaces
except Exception as exc:  # pragma: no cover
    raise ImportError("gymnasium es requerido para SoccerEnv") from exc

from . import localization as rcss_localization
from . import parser as rcss_parser
from . import rewards as rcss_rewards
from . import spaces as rcss_spaces
from .client import LowLevelClient


START_POSITIONS = {
    1: (-50, 0),
    2: (-35, -20),
    3: (-35, -7),
    4: (-35, 7),
    5: (-35, 20),
    6: (-12, -18),
    7: (-12, 0),
    8: (-12, 18),
    9: (-22, -12),
    10: (-22, 0),
    11: (-22, 12),
}

FORMATION_MODES = ("before_kick_off", "goal_l", "goal_r")


def goalkeeper_catch_flags(entered_modes, play_mode, side, catch_rose,
                           catch_rose_before) -> tuple:
    
    modes = entered_modes or ()
    side = side or "l"
    fk = f"free_kick_{side}"
    gcb = f"goalie_catch_ball_{side}"
    catch = (
        gcb in modes
        or (fk in modes and (catch_rose or catch_rose_before))
        or (catch_rose and play_mode in (fk, gcb))
    )
    back_pass = f"back_pass_{side}" in modes
    catch_fault = f"catch_fault_{side}" in modes or back_pass
    return bool(catch), bool(catch_fault), bool(back_pass)


class SoccerEnv(gym.Env):
    """Entorno de un jugador. Parametrizado por rol."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        role: str = "attacker",
        number: int = 9,
        team_name: str = "MYTEAMUD",
        host: str = "localhost",
        port: int = 6000,
        max_cycles: int = 1000,
        recv_timeout: float = 3.0,
        client_factory=None,
        verbose: bool = False,
        continuous: bool = False,
        use_trainer: bool = False,
        trainer_factory=None,
        ball_spawn_radius: float = 8.0,
        synch: bool = False,
        use_curriculum: bool = False,
    ):
        super().__init__()
        if role not in rcss_spaces.ROLES:
            raise ValueError(f"rol desconocido: {role}")

        self.role = role
        self.number = number
        self.team_name = team_name
        self.host = host
        self.port = port
        self.max_cycles = max_cycles
        self.recv_timeout = recv_timeout
        self.verbose = verbose
        # continuous=True (modo juego): el episodio NO se trunca por conteo de
        # pasos ni termina por goles o balon fuera (saques); el agente juega
        # indefinidamente sin reconectar ni llamar a reset(). Tras un gol
        # vuelve a su posicion inicial con (move). En False (entrenamiento)
        # los episodios se acotan a max_cycles pasos y terminan con gol o
        # balon fuera.
        self.continuous = continuous
        # use_trainer=True (entrenamiento): un cliente trainer (puerto 6001)
        # reinicia cada episodio por software: coloca jugador y balon, pone
        # play_on. Asi el entrenamiento no depende de dar kick-off manual en el
        # monitor ni de que el partido avance a penales / time_over.
        self.use_trainer = use_trainer
        # radio (m) alrededor del jugador donde aparece el balon al reiniciar.
        # Pequeno al principio (el objetivo lejano tarda o no se reconoce);
        # ampliable como curriculo.
        self.ball_spawn_radius = ball_spawn_radius
        # synch=True: modo sincrono (el cliente manda (done) cada ciclo). Solo
        # cambia el timing; no afecta fisica/percepciones/recompensas.
        self.synch = synch
        # use_curriculum=True: la dificultad (distancia y angulo de aparicion
        # del balon) empieza facil y sube segun la tasa de goles reciente.
        self.use_curriculum = use_curriculum
        self.curriculum = None
        if use_curriculum:
            if role == "goalkeeper":
                # portero: tiros lanzados por el trainer, nivel segun la tasa
                # de paradas
                from .curriculum import GoalkeeperCurriculum

                self.curriculum = GoalkeeperCurriculum()
            elif role == "defender":
                # defensa: drills de despeje/interceptacion lanzados por el
                # trainer, nivel segun la tasa de despejes (clear_x del nivel)
                from .curriculum import DefenderCurriculum

                self.curriculum = DefenderCurriculum()
            else:
                from .curriculum import Curriculum

                self.curriculum = Curriculum()
        # resultado del episodio en curso para el currículo: exito (gol del
        # atacante / parada del portero) y si cuenta (el portero descarta los
        # episodios nulos, con pausa o sin conexion)
        self._episode_success = self._initial_episode_success()
        self._episode_recordable = True
        # client_factory permite inyectar un cliente simulado en tests.
        self._client_factory = client_factory or self._default_client_factory
        self._trainer_factory = trainer_factory or self._default_trainer_factory

        self.observation_space = rcss_spaces.make_observation_space(role)
        self.action_space = rcss_spaces.make_action_space(role)

        self.client: Optional[LowLevelClient] = None
        self.trainer = None
        self.side: Optional[str] = None

        # estado interno del episodio
        self._cycle = 0          # time del servidor (del ultimo see)
        self._steps = 0          # pasos ejecutados en el episodio actual
        self._last_see = None
        self._last_sense = None
        # True si en el ultimo _advance_cycle llego un see (vision fresca);
        # False si _last_see es el de un ciclo anterior.
        self._see_fresh = False
        self._play_mode: Optional[str] = None
        # modos de juego en los que se ENTRO durante el paso actual. Los
        # eventos (gol, balon fuera) se detectan en la transicion, no por el
        # modo vigente, para no cobrar el mismo gol en varios pasos.
        self._entered_modes: list[str] = []
        # ultima distancia balon->porteria (rival / propia) medida con balon y
        # porteria en el MISMO see. Solo cambia con un see que traiga ambos.
        self._ball_opp_goal_dist: Optional[float] = None
        self._ball_own_goal_dist: Optional[float] = None
        self._prev_state: Optional[dict] = None

        
        self._mem_ball_dist: Optional[float] = None
        self._mem_ball_angle: Optional[float] = None
        self._ball_age: int = 999
        # time mas reciente de un see/sense_body (incluidos los descartados
        # por _flush_socket); solo crece dentro de una conexion.
        self._server_time: Optional[int] = None
        # time del ultimo see que traia el balon (None = no visto desde reset)
        self._ball_seen_time: Optional[int] = None
        # True si en el _advance_cycle en curso llego un see con balon
        self._ball_seen_this_advance = False
        # giro enviado pendiente de confirmar: (momento, speed al enviarlo,
        # contador (turn N) al enviarlo, ciclo del servidor al enviarlo)
        self._pending_turn: Optional[tuple] = None
        
        self._search_turn: Optional[float] = None
        # see/sense_body con time <= _discard_upto son anteriores al reinicio
        # del trainer (posiciones viejas) y se descartan.
        self._discard_upto: Optional[int] = None

        self._pose: Optional[tuple] = None
     
        self._pose_time: Optional[int] = None
        self._pose_turn_offset = 0.0
        self._pose_seen_this_advance = False
        # lectura cruda del ultimo see con balon: angulo (sin corregir por
        # giros) y velocidad relativa (dist_chg, dir_chg) o None
        self._mem_ball_see_angle: Optional[float] = None
        self._mem_ball_vel: Optional[tuple] = None
        # velocidad propia (marco del cuerpo) del sense_body vigente al
        # llegar el ultimo see con balon: pasa la velocidad relativa del see
        # a absoluta (predict_ball self_vel)
        self._mem_self_vel: Optional[tuple] = None
        # el portero toco el balon en el episodio ((kick N) o (catch N) subio)
        self._touched_this_episode = False
        # el contador (catch N) subio en el episodio con el modo en play_on
        # (o desconocido): un free_kick_<lado> posterior es una atrapada
        self._catch_rose_this_episode = False
        # el oraculo vio el balon moverse tras el lanzamiento del tiro: solo
        # entonces cuenta dead_ball
        self._oracle_ball_moved = False
       
        self._last_catch_time: Optional[int] = None
        self._kicked_in_play = False
        # tiro pendiente de lanzar tras el primer see: (bx, by, vx, vy) global
        self._pending_shot: Optional[tuple] = None
        # time del servidor al lanzar el tiro (None = sin tiro); el oraculo
        # see_global solo vale con time posterior
        self._shot_launch_time: Optional[int] = None
        # tiro del episodio en coordenadas globales (para info)
        self._last_shot: Optional[dict] = None

      
        self._lane: int = number
        # el oraculo vio un despeje seguro (toque + x >= -25 + vx > 0): el
        # episodio sigue hasta el despeje largo o hasta que se asiente
        self._safe_clear_latched = False
        # punto del balon (coordenadas del equipo) de la primera lectura del
        # oraculo tras el toque, y banderas de la ultima lectura
        self._touch_pos: Optional[tuple] = None
        self._last_flags: Optional[dict] = None
        # distancia balon->porteria propia (oraculo) y time de la lectura que
        # la dio: la diferencia entre lecturas es el progreso (telescopico)
        self._oracle_own_dist: Optional[float] = None
        self._oracle_time: Optional[int] = None
        # drill del episodio en coordenadas globales (para info)
        self._last_drill: Optional[dict] = None

    STALL_CYCLES = 3

    def _initial_episode_success(self) -> bool:
        # el portero parte de "parada" y la pierde con gol o catch ilegal; el
        # atacante parte de "sin gol"
        return self.role == "goalkeeper"

    # ------------------------------------------------------------------ #
    # Fabrica de cliente
    # ------------------------------------------------------------------ #
    def _default_client_factory(self) -> LowLevelClient:
        return LowLevelClient(
            team_name=self.team_name,
            goalie=(self.role == "goalkeeper"),
            host=self.host,
            port=self.port,
            verbose=self.verbose,
            synch=self.synch,
        )

    def _default_trainer_factory(self):
        from .trainer import Trainer

        return Trainer(host=self.host, verbose=self.verbose, synch=self.synch)

    # ------------------------------------------------------------------ #
    # Helpers de estado
    # ------------------------------------------------------------------ #
    def _state_dict(self) -> dict:
        st = self._state_dict_base()
        if self.role == "defender":
            sense = self._last_sense
            st["tackle_count"] = sense.tackle_count if sense is not None else None
            st["tackle_expires"] = sense.tackle_expires if sense is not None else None
            st["foul_charged"] = sense.foul_charged if sense is not None else None
        return st

    def _state_dict_base(self) -> dict:
        """Extrae del ultimo see/sense un dict plano para las recompensas."""
        see = self._last_see
        sense = self._last_sense

        ball_visible = see is not None and see.ball is not None
        # Si el balon es visible, usar su lectura; si no, usar la MEMORIA
        # (ultima posicion conocida) para que la recompensa/observacion no
        # queden "ciegas". ball_age indica cuan viejo es el recuerdo.
        if ball_visible:
            ball_dist = see.ball.distance
            ball_angle = see.ball.angle
        else:
            ball_dist = self._mem_ball_dist
            ball_angle = self._mem_ball_angle

        opp_goal, own_goal = self._split_goals(see)

        return {
            "ball_visible": ball_visible,
            "ball_dist": ball_dist,
            "ball_angle": ball_angle,
            "ball_age": self._ball_age,
            "see_fresh": self._see_fresh,
            "opp_goal_dist": opp_goal.distance if opp_goal else None,
            "opp_goal_angle": opp_goal.angle if opp_goal else None,
            "own_goal_dist": own_goal.distance if own_goal else None,
            "ball_opp_goal_dist": self._ball_opp_goal_dist,
            "ball_own_goal_dist": self._ball_own_goal_dist,
            "kick_count": sense.kick_count if sense is not None else None,
            "catch_count": sense.catch_count if sense is not None else None,
            "stamina": sense.stamina if sense is not None else None,
            "play_mode": self._play_mode,
        }

    def _split_goals(self, see):
        """(porteria rival, porteria propia) del see segun el lado propio."""
        if see is None:
            return None, None
        if self.side == "r":
            return see.goal_left, see.goal_right
        # 'l' o lado desconocido: la derecha es la rival
        return see.goal_right, see.goal_left

    def _corrected_pose(self) -> Optional[tuple]:
        """Pose con el rumbo corregido por los giros propios desde esa pose
        (la misma que usa _goalkeeper_ctx)."""
        pose = self._pose
        if pose is None:
            return None
        x, y, h = pose
        return (x, y, rcss_spaces.wrap_angle(h + self._pose_turn_offset))

    def _lane_home_y(self) -> float:
        """y (m) del carril del episodio (START_POSITIONS[lane])."""
        return float(START_POSITIONS.get(self._lane, (0, 0))[1])

    def _observation(self) -> np.ndarray:
        if self.role == "defender":
            # el defensa usa el rumbo corregido, como el balon recordado
            # (dims 27-29), el rival por equipo y su carril
            return rcss_spaces.build_observation(
                self._last_see, self._last_sense, self.side, self._play_mode,
                mem_ball_dist=self._mem_ball_dist,
                mem_ball_angle=self._mem_ball_angle,
                ball_age=self._ball_age,
                fresh_see=self._see_fresh,
                role=self.role,
                extras={"pose": self._corrected_pose(),
                        "team_name": self.team_name,
                        "home_y": self._lane_home_y()},
            )
        return rcss_spaces.build_observation(
            self._last_see, self._last_sense, self.side, self._play_mode,
            mem_ball_dist=self._mem_ball_dist,
            mem_ball_angle=self._mem_ball_angle,
            ball_age=self._ball_age,
            fresh_see=self._see_fresh,
            role=self.role,
            extras={"pose": self._pose},
        )

    def _goalkeeper_ctx(self, st: dict) -> dict:
        """Claves de contexto del portero para action_to_command: balon
        predicho (ultimo see con balon + edad * velocidad relativa, corregido
        con los giros propios), porteria propia, pose y y del balon en
        coordenadas del equipo."""
        pred = None
        if self._mem_ball_dist is not None and self._mem_ball_see_angle is not None:
            offset = 0.0
            if self._mem_ball_angle is not None:
                offset = rcss_spaces.wrap_angle(
                    self._mem_ball_angle - self._mem_ball_see_angle
                )
            dchg, achg = self._mem_ball_vel if self._mem_ball_vel else (None, None)
            # sin margen de un ciclo extra: el catch se ejecuta al recibir el
            # comando, contra el balon del ciclo actual (player.cpp).
            # self_vel pasa la velocidad del see (relativa al portero) a
            # absoluta.
            pred = rcss_spaces.predict_ball(
                self._mem_ball_dist, self._mem_ball_see_angle, dchg, achg,
                self._ball_age, offset, self_vel=self._mem_self_vel,
            )
        _, own_goal = self._split_goals(self._last_see)
        # rumbo de la pose corregido con los giros propios desde esa pose
        pose = self._pose
        if pose is not None:
            x, y, h = pose
            pose = (x, y, rcss_spaces.wrap_angle(h + self._pose_turn_offset))
        sense = self._last_sense
        ctx = {
            "pred_ball_angle": None,
            "pred_ball_rel": None,
            "ball_vel": None,
            "own_goal_angle": own_goal.angle if own_goal is not None else None,
            "pose": pose,
            "ball_team_y": None,
            # velocidad del sense_body (la misma que _pending_turn usa para
            # corregir el angulo recordado); None = parado
            "self_speed": sense.speed_amount if sense is not None else None,
            # condiciones del reflejo de catch (spaces.goalkeeper_reflex_catch)
            "play_mode": self._play_mode,
            "own_goal_dist": own_goal.distance if own_goal is not None else None,
            "catch_banned": self._catch_banned(),
            "back_pass_risk": self._kicked_in_play,
        }
        if pred is not None:
            px, py, vx, vy = pred
            ctx["pred_ball_angle"] = math.degrees(math.atan2(py, px))
            ctx["pred_ball_rel"] = (px, py)
            ctx["ball_vel"] = (vx, vy) if vx is not None else None
            if pose is not None:
                _, y, h = pose
                hr = math.radians(h)
                ctx["ball_team_y"] = y + px * math.sin(hr) + py * math.cos(hr)
        return ctx

    def _defender_ctx(self, st: dict) -> dict:
        """Contexto del defensa: el del portero (balon predicho, pose
        corregida, velocidad propia; sus claves de reflejo se ignoran) mas el
        balon en coordenadas del equipo, el carril y si el nivel habilita el
        tackle."""
        ctx = self._goalkeeper_ctx(st)
        ctx["ball_team_xy"] = rcss_spaces.ball_team_xy(
            ctx.get("pose"), ctx.get("pred_ball_rel")
        )
        ctx["home_y"] = self._lane_home_y()
        ctx["tackle_enabled"] = bool(
            self.curriculum is not None and self.curriculum.level.tackle_enabled
        )
        return ctx

    def _catch_banned(self) -> bool:
        """True si el veto catch_ban_cycle del ultimo catch enviado sigue
        activo: time actual - time del envio < CATCH_BAN_CYCLE."""
        if self._last_catch_time is None or self._server_time is None:
            return False
        elapsed = self._server_time - self._last_catch_time
        return 0 <= elapsed < rcss_spaces.CATCH_BAN_CYCLE

    def _note_server_time(self, t: Optional[int]) -> None:
        if t is not None:
            self._server_time = t if self._server_time is None else max(self._server_time, t)

    def _ingest(self, msg: str) -> bool:
        """Clasifica y absorbe un mensaje del servidor, actualizando estado.

        Devuelve False si el mensaje se descarto (see/sense_body anterior al
        reinicio del trainer); True si se absorbio.
        """
        mtype = rcss_parser.message_type(msg)
        if mtype in ("see", "sense_body"):
            t = rcss_parser.message_time(msg)
            if self._discard_upto is not None and t is not None and t <= self._discard_upto:
                return False
            self._note_server_time(t)
        if mtype == "see":
            see = rcss_parser.parse_see(msg)
            self._last_see = see
            self._see_fresh = True
            self._cycle = see.time
            # actualizar memoria del balon (sin balon en este see, el recuerdo
            # se conserva; ball_age se recalcula al final de _advance_cycle)
            if see.ball is not None:
                self._mem_ball_dist = see.ball.distance
                self._mem_ball_angle = see.ball.angle
                self._ball_seen_time = see.time
                self._ball_seen_this_advance = True
                # balon encontrado: la proxima busqueda vuelve a elegir sentido
                self._search_turn = None
                # lectura cruda para predecir el balon (portero)
                self._mem_ball_see_angle = see.ball.angle
                if see.ball.dist_change is not None and see.ball.dir_change is not None:
                    self._mem_ball_vel = (see.ball.dist_change, see.ball.dir_change)
                else:
                    self._mem_ball_vel = None
                # el sense_body del ciclo llega antes que el see
                sense = self._last_sense
                self._mem_self_vel = (
                    rcss_spaces.body_velocity(sense.speed_amount, sense.speed_dir)
                    if sense is not None else None
                )
            if self.role in ("goalkeeper", "defender"):
                # pose con las banderas; sin marcas suficientes se conserva la
                # ultima estimacion
                pose = rcss_localization.to_team_frame(
                    rcss_localization.estimate_pose(see), self.side
                )
                if pose is not None:
                    self._pose = pose
                    self._pose_time = see.time
                    self._pose_turn_offset = 0.0
                    self._pose_seen_this_advance = True
            # distancia balon->porteria con balon y porteria del MISMO see;
            # si falta alguno se conserva la ultima medida valida.
            opp_goal, own_goal = self._split_goals(see)
            if see.ball is not None:
                b = see.ball
                if opp_goal is not None:
                    self._ball_opp_goal_dist = rcss_rewards.ball_goal_distance(
                        b.distance, b.angle, opp_goal.distance, opp_goal.angle
                    )
                if own_goal is not None:
                    self._ball_own_goal_dist = rcss_rewards.ball_goal_distance(
                        b.distance, b.angle, own_goal.distance, own_goal.angle
                    )
        elif mtype == "sense_body":
            self._last_sense = rcss_parser.parse_sense_body(msg)
        elif mtype == "hear":
            hear = rcss_parser.parse_hear(msg)
            if hear.play_mode is not None:
                if hear.play_mode != self._play_mode:
                    self._entered_modes.append(hear.play_mode)
                self._play_mode = hear.play_mode
                # el arbitro borra el ultimo pasador al salir de play_on
                # (referee.cpp:2682-2688): ya no hay riesgo de cesion
                if hear.play_mode != "play_on":
                    self._kicked_in_play = False
        return True

    def _flush_socket(self) -> None:
       
        while True:
            msg = self.client.recv_message(timeout=0.001)
            if not msg:
                break
            if rcss_parser.message_type(msg) in ("see", "sense_body"):
                self._note_server_time(rcss_parser.message_time(msg))

    
    _MAX_DISCARDS = 30

    def _apply_pending_turn(self) -> None:
        
        if self._pending_turn is None:
            return
        moment, speed, sent_count, sent_time = self._pending_turn
        self._pending_turn = None
        new_count = self._last_sense.turn_count if self._last_sense is not None else None
        if sent_time is not None:
            seen_after_turn = (
                self._ball_seen_time is not None and self._ball_seen_time > sent_time
            )
            pose_after_turn = self._pose_time is not None and self._pose_time > sent_time
        else:
            seen_after_turn = self._ball_seen_this_advance
            pose_after_turn = self._pose_seen_this_advance
        turned = (
            new_count is not None
            and sent_count is not None
            and new_count > sent_count
        )
        if turned and not seen_after_turn and self._mem_ball_angle is not None:
            self._mem_ball_angle = rcss_spaces.wrap_angle(
                self._mem_ball_angle - rcss_spaces.effective_turn(moment, speed)
            )
        # rumbo de la pose (ctx del portero): el giro suma al rumbo si no
        # llego una pose posterior al envio (esa ya trae el cuerpo girado).
        # Independiente de la correccion del balon.
        if turned and not pose_after_turn and self._pose is not None:
            self._pose_turn_offset += rcss_spaces.effective_turn(moment, speed)

    def _advance_cycle(self, timeout: float) -> bool:
        
        advanced = False
        self._see_fresh = False
        self._ball_seen_this_advance = False
        self._pose_seen_this_advance = False

       
        dropped = 0
        while True:
            msg = self.client.recv_message(timeout=timeout)
            if not msg:
                break
            if not self._ingest(msg):
                dropped += 1
                if dropped >= self._MAX_DISCARDS:
                    self._discard_upto = None
                continue
            mtype = rcss_parser.message_type(msg)
            if mtype in ("sense_body", "see"):
                advanced = True
                break

       
        if advanced:
            while True:
                msg = self.client.recv_message(timeout=0.001)
                if not msg:
                    break
                self._ingest(msg)
          
            if self._ball_seen_time is None or self._server_time is None:
                self._ball_age = 999
            else:
                self._ball_age = max(0, self._server_time - self._ball_seen_time)

        return advanced

    def _detect_goal_event(self) -> dict:
       
        modes = self._entered_modes
        goal_for = goal_against = False
        if self.side == "l":
            goal_for = "goal_l" in modes
            goal_against = "goal_r" in modes
        elif self.side == "r":
            goal_for = "goal_r" in modes
            goal_against = "goal_l" in modes

        ball_out = any(
            m.startswith(("kick_in", "corner_kick", "goal_kick")) for m in modes
        )

        return {
            "goal_for": goal_for,
            "goal_against": goal_against,
            "ball_out": ball_out,
        }

    @staticmethod
    def _counter_rose(prev: Optional[dict], cur: Optional[dict], key: str) -> bool:
        p = prev.get(key) if prev else None
        c = cur.get(key) if cur else None
        return p is not None and c is not None and c > p

    def _add_goalkeeper_events(self, event: dict, prev, cur, stalled: bool,
                               cmd: Optional[str] = None,
                               reflex_over: Optional[str] = None) -> dict:
        
        catch_rose = self._counter_rose(prev, cur, "catch_count")
        kick_rose = self._counter_rose(prev, cur, "kick_count")
        if catch_rose or kick_rose:
            self._touched_this_episode = True
        
        if kick_rose and self._play_mode in ("play_on", None):
            self._kicked_in_play = True
        catch, catch_fault, back_pass = goalkeeper_catch_flags(
            self._entered_modes, self._play_mode, self.side, catch_rose,
            self._catch_rose_this_episode,
        )
        if catch_rose and self._play_mode in ("play_on", None):
            self._catch_rose_this_episode = True

        cleared = dead_ball = False
        if (
            not self.continuous
            and self.trainer is not None
            and self._shot_launch_time is not None
        ):
            ball = self.trainer.poll()
            if ball is not None and ball[0] > self._shot_launch_time:
                sign = -1.0 if self.side == "r" else 1.0
                _, bx, by, vx, vy = ball
                cleared, dead_ball = rcss_rewards.oracle_flags(
                    sign * bx, sign * by, sign * vx, sign * vy,
                    self._touched_this_episode,
                )
                
                if math.hypot(vx, vy) > rcss_rewards.DEAD_BALL_SPEED:
                    self._oracle_ball_moved = True
                dead_ball = dead_ball and self._oracle_ball_moved

        event.update({
            "catch": catch,
            "catch_rose": catch_rose,
            "catch_sent": bool(cmd) and cmd.startswith("(catch"),
            "catch_reflex": reflex_over is not None,
            "reflex_over": reflex_over,
            "catch_fault": catch_fault,
            "back_pass": back_pass,
            "touched": self._touched_this_episode,
            "cleared": cleared,
            "dead_ball": dead_ball,
            "stalled": stalled,
        })
        event["outcome"] = rcss_rewards.goalkeeper_outcome(event)
        return event

    def _add_defender_events(self, event: dict, prev, cur, stalled: bool,
                             cmd: Optional[str], last_step: bool) -> dict:
      
        kick_rose = self._counter_rose(prev, cur, "kick_count")
        tackle_rose = self._counter_rose(prev, cur, "tackle_count")
        if kick_rose:
            self._touched_this_episode = True
        touched = self._touched_this_episode
        side = self.side or "l"
        rival = "r" if side == "l" else "l"
        modes = self._entered_modes
        any_out = any(
            m.startswith(("kick_in", "corner_kick", "goal_kick")) for m in modes
        )
        foul = f"foul_charge_{side}" in modes
        corner_against = touched and f"corner_kick_{rival}" in modes
        goal_kick_rival = touched and f"goal_kick_{rival}" in modes
        safe_out = touched and (
            f"kick_in_{rival}" in modes or f"goal_kick_{side}" in modes
        )
        null_out = (not touched) and any_out

        long_clear = False
        dead_ball = False
        progress = 0.0
        fl = None
        if (
            not self.continuous
            and self.trainer is not None
            and self._shot_launch_time is not None
        ):
            ball = self.trainer.poll()
            if ball is not None and ball[0] > self._shot_launch_time:
                sign = -1.0 if self.side == "r" else 1.0
                t, bx, by, vx, vy = ball
                tbx, tby = sign * bx, sign * by
                fl = rcss_rewards.defender_oracle_flags(
                    tbx, tby, sign * vx, sign * vy, touched
                )
                self._last_flags = dict(fl, vx=sign * vx, vy=sign * vy)
                if math.hypot(vx, vy) > rcss_rewards.DEAD_BALL_SPEED:
                    self._oracle_ball_moved = True
                dead_ball = fl["dead_ball"] and self._oracle_ball_moved
                if touched and self._touch_pos is None:
                    self._touch_pos = (tbx, tby)
                if fl["safe_clear"]:
                    self._safe_clear_latched = True
                long_clear = fl["long_clear"]
                # progreso: solo si la lectura es nueva (una repetida paga 0)
                if self._oracle_time is not None and t > self._oracle_time:
                    own = math.hypot(tbx + 52.5, tby)
                    if self._oracle_own_dist is not None:
                        progress = own - self._oracle_own_dist
                    self._oracle_own_dist = own
                    self._oracle_time = t
        latched = self._safe_clear_latched
        clear_settled = latched and (
            dead_ball
            or any_out
            or (fl is not None and not fl["long_reachable"])
        )
        in_play = bool(
            fl is not None and fl["long_clear"] and fl["clear_in_play"]
            and not goal_kick_rival
        )

        event.update({
            "touched": touched,
            "kick_rose": kick_rose,
            "tackle_rose": tackle_rose,
            "tackle_sent": bool(cmd) and cmd.startswith("(tackle"),
            "foul": foul,
            "corner_against": corner_against,
            "safe_out": safe_out,
            "goal_kick_rival_after_touch": goal_kick_rival,
            "null_out": null_out,
            "safe_clear": latched,
            "long_clear": long_clear,
            "clear_settled": clear_settled,
            "clear_in_play": in_play,
            "own_goal_progress": progress,
            "own_goal": bool(event.get("goal_against")) and touched,
            "held": False,
            "last_step": last_step,
            "stalled": stalled,
        })
        outcome = rcss_rewards.defender_outcome(event)
        event["outcome"] = outcome
        if outcome in ("cleared_long", "cleared_safe"):
            lf = self._last_flags or {}
            rest_x, rest_y = lf.get("rest_x"), lf.get("rest_y")
            dist = None
            if self._touch_pos is not None and rest_x is not None:
                dist = math.hypot(rest_x - self._touch_pos[0],
                                  rest_y - self._touch_pos[1])
            event["clear"] = {
                "tier": "long" if outcome == "cleared_long" else "safe",
                "rest_x": rest_x, "rest_y": rest_y,
                "in_play": lf.get("clear_in_play"),
                "dist": dist,
                "vx": lf.get("vx"), "vy": lf.get("vy"),
            }
        return event

    # ------------------------------------------------------------------ #
    # API Gymnasium
    # ------------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # defensa en entrenamiento: carril (numero 2-5) al azar en cada
        # episodio; en juego, el numero propio
        if self.role == "defender" and self.use_curriculum and not self.continuous:
            self._lane = int(self.np_random.integers(2, 6))
        else:
            self._lane = self.number
        # el estado previo de la recompensa se rehace al final con
        # percepciones posteriores al reinicio: el paso 1 nunca compara contra
        # valores del episodio anterior.
        self._prev_state = None

      
        if self.curriculum is not None and self._steps > 0 and self._episode_recordable:
            self.curriculum.record_episode(self._episode_success)
        self._episode_success = self._initial_episode_success()
        self._episode_recordable = True
        self._touched_this_episode = False
        self._catch_rose_this_episode = False
        self._oracle_ball_moved = False
        self._pending_shot = None
        self._shot_launch_time = None
        self._last_shot = None
        self._safe_clear_latched = False
        self._touch_pos = None
        self._last_flags = None
        self._oracle_own_dist = None
        self._oracle_time = None
        self._last_drill = None

     
        fresh_connection = False
        if self.client is None or not getattr(self.client, "connected", False):
            fresh_connection = True
            if self.client is not None:
                self.client.close()
            self.client = self._client_factory()
            # conexion nueva: el time del servidor puede empezar de cero
            self._server_time = None
            self._discard_upto = None
            self._last_catch_time = None
            self._kicked_in_play = False
            connected = self.client.connect(timeout=self.recv_timeout)
            if not connected:
                raise ConnectionError(
                    "No se pudo conectar al rcssserver. "
                    "Verifica que el servidor este corriendo en "
                    f"{self.host}:{self.port}."
                )
        self.side = self.client.side

        # descartar mensajes en cola del episodio anterior (p.ej. acumulados
        # durante el update de PPO), para no arrancar con percepciones viejas
        self._flush_socket()
        reset_time = self._server_time

        # colocar en posicion inicial (valido antes del saque / tras gol)
        x, y = START_POSITIONS.get(self.number, (0, 0))
        self.client.move(x, y)

        # --- reinicio por software con el trainer (entrenamiento) --------- #
        # Coloca jugador y balon y pone play_on, sin kick-off manual.
        trainer_used = self._trainer_reset_episode(player_x=x, player_y=y)
        # portero con currículo: reset_play pasa por before_kick_off, que
        # borra el ultimo pasador del arbitro (sin riesgo de cesion)
        if trainer_used and self.role == "goalkeeper" and self.curriculum is not None:
            self._kicked_in_play = False
        
        self._discard_upto = reset_time if (trainer_used and reset_time is not None) else None

        # leer percepciones iniciales; esperar al menos un (see ...)
        self._last_see = None
        self._last_sense = None
        self._see_fresh = False
        self._steps = 0
        
        self._play_mode = (
            getattr(self.client, "play_mode", None)
            if self.continuous and fresh_connection else None
        )
        self._entered_modes = []
        # reiniciar memoria del balon
        self._mem_ball_dist = None
        self._mem_ball_angle = None
        self._ball_age = 999
        self._ball_seen_time = None
        self._pending_turn = None
        self._search_turn = None
        self._ball_opp_goal_dist = None
        self._ball_own_goal_dist = None
        self._pose = None
        self._pose_time = None
        self._pose_turn_offset = 0.0
        self._mem_ball_see_angle = None
        self._mem_ball_vel = None
        self._mem_self_vel = None
        # En modo sincrono, liberar el ciclo para que el servidor emita el
        # primer see del episodio.
        if self.client is not None:
            self.client.done()
        # Al inicio del episodio conviene tener una vision real (posicion del
        # balon), asi que avanzamos varios ciclos hasta recibir un see.
        for _ in range(10):
            self._advance_cycle(timeout=self.recv_timeout)
            if self._last_see is not None:
                break
        # Portero con currículo: el balon esta quieto y ya se vio; ahora se
        # relanza en el mismo punto con la velocidad del tiro.
        if self._pending_shot is not None and self.trainer is not None:
            bx, by, vx, vy = self._pending_shot
            self.trainer.move_ball(bx, by, vx, vy)
            self.trainer.done()
            self._shot_launch_time = self._server_time
            self._pending_shot = None
            if self.role == "defender":
                # linea base del progreso del balon respecto a la porteria
                # propia (oraculo, coordenadas del equipo)
                sg = -1.0 if self.side == "r" else 1.0
                self._oracle_own_dist = math.hypot(sg * bx + 52.5, sg * by)
                self._oracle_time = self._shot_launch_time
            # descartar los see_global anteriores al lanzamiento
            self.trainer.poll()
        # los cambios de modo durante el reset (p.ej. el play_on del trainer)
        # no son eventos del episodio
        self._entered_modes = []

        self._prev_state = self._state_dict()
        obs = self._observation()
        info = {"side": self.side, "play_mode": self._play_mode}
        if self._last_shot is not None:
            info["shot"] = dict(self._last_shot)
        if self.role == "defender":
            info["lane"] = self._lane
            if self._last_drill is not None:
                info["drill"] = dict(self._last_drill)
        return obs, info

    # ------------------------------------------------------------------ #
    # Reinicio de episodio via trainer
    # ------------------------------------------------------------------ #
    def _ensure_trainer(self) -> bool:
        """Conecta el trainer (puerto 6001) una sola vez. True si disponible."""
        if not self.use_trainer:
            return False
        if self.trainer is not None and getattr(self.trainer, "connected", False):
            return True
        self.trainer = self._trainer_factory()
        ok = self.trainer.connect(timeout=self.recv_timeout)
        if not ok:
            # El servidor no tiene el trainer habilitado (coach=true,
            # coach_w_referee=true) o no esta corriendo. Avisamos una vez y
            # seguimos sin reinicio automatico (caera en play_on manual).
            print(
                "[SoccerEnv] AVISO: no se pudo conectar el trainer en el "
                "puerto 6001. Verifica que el servidor arranque con "
                "server::coach=true y server::coach_w_referee=true. "
                "El entrenamiento seguira pero sin reinicio automatico."
            )
            self.trainer = None
            return False
        return True

    def _trainer_reset_episode(self, player_x: float, player_y: float) -> bool:
        
        if not self._ensure_trainer():
            return False

        team = self.team_name
        number = self.client.unum if self.client and self.client.unum else self.number

        if self.role == "goalkeeper" and self.curriculum is not None:
            self._trainer_reset_shot(team, number)
            return True

        if self.role == "defender" and self.curriculum is not None:
            self._trainer_reset_drill(team, number)
            return True

        if self.curriculum is not None:
            
            rel_x, rel_y = self.curriculum.player_spawn()
            sign = -1.0 if self.side == "r" else 1.0
            player_x, player_y = sign * rel_x, sign * rel_y
            goal_x = sign * 52.5
            facing = math.degrees(math.atan2(-player_y, goal_x - player_x))
        else:
            # colocar al jugador mirando hacia el campo rival
            facing = 0.0 if self.side == "l" else 180.0
        self.trainer.move_player(team, number, player_x, player_y, facing)

        rng = self.np_random
        if self.curriculum is not None:
            max_dist, max_angle = self.curriculum.spawn_params()
        else:
            max_dist, max_angle = max(1.5, self.ball_spawn_radius), 180.0

        # angulo relativo al frente del jugador (facing)
        rel_ang = float(rng.uniform(-max_angle, max_angle))
        dist = float(rng.uniform(1.0, max(1.5, max_dist)))

        world_ang = facing + rel_ang
        bx = player_x + dist * math.cos(math.radians(world_ang))
        by = player_y + dist * math.sin(math.radians(world_ang))
        # mantener el balon dentro del campo (aprox 52x34 de semiejes)
        bx = max(-50.0, min(50.0, bx))
        by = max(-32.0, min(32.0, by))
        self.trainer.move_ball(bx, by)

        # recuperar stamina y arrancar el juego
        self.trainer.recover()
        self.trainer.start_play()
        # en modo sincrono, liberar el ciclo del coach para que el servidor
        # aplique los movimientos y avance.
        self.trainer.done()
        return True

    def _trainer_reset_shot(self, team: str, number: int) -> None:
        
        shot = self.curriculum.sample_shot(self.np_random)
        sign = -1.0 if self.side == "r" else 1.0
        kx, ky = sign * shot.keeper_x, sign * shot.keeper_y
        bx, by = sign * shot.ball_x, sign * shot.ball_y
        vx, vy = sign * shot.vx, sign * shot.vy
        facing = math.degrees(math.atan2(by - ky, bx - kx))
        self.trainer.move_player(team, number, kx, ky, facing)
        self.trainer.move_ball(bx, by)
        self.trainer.recover()
        # before_kick_off -> play_on: borra el ultimo pasador del arbitro
        # (cesion espuria entre episodios; ver Trainer.reset_play)
        self.trainer.reset_play()
        self.trainer.done()
        self._pending_shot = (bx, by, vx, vy)
        self._last_shot = {
            "ball_x": bx, "ball_y": by, "vx": vx, "vy": vy,
            "keeper_x": kx, "keeper_y": ky,
            "target_y": sign * shot.target_y, "speed": shot.speed,
            "level": self.curriculum.level.name,
        }

    def _trainer_reset_drill(self, team: str, number: int) -> None:
     
        spec = self.curriculum.sample_drill(self.np_random)
        sign = -1.0 if self.side == "r" else 1.0
        dx, dy = sign * spec.defender_x, sign * spec.defender_y
        bx, by = sign * spec.ball_x, sign * spec.ball_y
        vx, vy = sign * spec.vx, sign * spec.vy
        if spec.heading is None:
            facing = math.degrees(math.atan2(by - dy, bx - dx))
        else:
            facing = rcss_spaces.wrap_angle(
                spec.heading + (180.0 if sign < 0 else 0.0)
            )
        self.trainer.move_player(team, number, dx, dy, facing)
        self.trainer.move_ball(bx, by)
        self.trainer.recover()
        self.trainer.reset_play()
        self.trainer.done()
        self._pending_shot = (bx, by, vx, vy)
        self._last_drill = {
            "ball_x": bx, "ball_y": by, "vx": vx, "vy": vy,
            "defender_x": dx, "defender_y": dy, "heading": facing,
            "target_x": sign * spec.target_x, "target_y": sign * spec.target_y,
            "speed": spec.speed, "kind": spec.kind,
            "source_level": spec.source_level,
            "level": self.curriculum.level.name,
        }

    def _reset_formation_bookkeeping(self) -> None:
        """Descarta giro pendiente, latch de busqueda y memoria del balon."""
        self._pending_turn = None
        self._search_turn = None
        self._mem_ball_dist = None
        self._mem_ball_angle = None
        self._mem_ball_see_angle = None
        self._mem_ball_vel = None
        self._mem_self_vel = None
        self._ball_seen_time = None
        self._ball_age = 999

    def step(self, action):
        action = int(action)

        # contexto para orientar kick/catch/tackle y los dash/giros al balon
        st = self._state_dict()
        ctx = {
            "ball_angle": st.get("ball_angle"),
            "opp_goal_angle": st.get("opp_goal_angle"),
            "mem_ball_angle": self._mem_ball_angle,
            "search_turn": self._search_turn,
        }
        if self.role == "goalkeeper":
            ctx.update(self._goalkeeper_ctx(st))
        elif self.role == "defender":
            ctx.update(self._defender_ctx(st))
        cmd = rcss_spaces.action_to_command(self.role, action, ctx)
        act_name = rcss_spaces.action_name(self.role, action)
        # portero: el reflejo de catch es lo unico que emite (catch ...)
        catch_reflex = self.role == "goalkeeper" and cmd.startswith("(catch")
        # portero: giro de busqueda (buscar_balon, o dash_a_balon /
        # interceptar sin informacion del balon)
        gk_search = self.role == "goalkeeper" and not catch_reflex and (
            act_name == "buscar_balon"
            or (act_name in ("dash_a_balon", "interceptar")
                and not rcss_spaces.goalkeeper_has_ball_info(ctx))
        )

        # defensa: giro de busqueda (buscar_balon, o dash_a_balon /
        # interceptar sin informacion del balon)
        df_search = self.role == "defender" and (
            act_name == "buscar_balon"
            or (act_name in ("dash_a_balon", "interceptar")
                and not rcss_spaces.goalkeeper_has_ball_info(ctx))
        )


        move_to_start = self.continuous and self._play_mode in FORMATION_MODES
        if move_to_start:
            self._reset_formation_bookkeeping()

        if self.client is not None:
            if move_to_start:
                x, y = START_POSITIONS.get(self.number, (0, 0))
                self.client.move(x, y)
                cmd = f"(move {x} {y})"
                act_name = "mover_a_posicion"
                catch_reflex = False
            else:
                self.client.send(cmd)
                if catch_reflex:
                    # veto catch_ban_cycle desde este ciclo
                    self._last_catch_time = self._server_time
                # giro enviado: se confirma con el contador (turn N) del
                # proximo sense_body para corregir el angulo recordado
                moment = rcss_spaces.turn_moment(cmd)
                if moment is not None:
                    sense = self._last_sense
                    self._pending_turn = (
                        moment,
                        (sense.speed_amount or 0.0) if sense is not None else 0.0,
                        sense.turn_count if sense is not None else None,
                        self._server_time,
                    )
                   
                    if self.role == "attacker" and act_name in (
                        "buscar_balon", "dash_a_balon", "interceptar",
                    ):
                        self._search_turn = moment
                    elif self.role == "goalkeeper" and gk_search:
                        self._search_turn = moment
                    elif self.role == "defender" and df_search:
                        self._search_turn = moment
            # En modo sincrono, (done) libera el ciclo para que el servidor
            # avance sin esperar los 100 ms reales. No-op si synch=False.
            self.client.done()

     
        self._entered_modes = []
        t_before = self._server_time
        got = self._advance_cycle(timeout=self.recv_timeout)
        if not got and self.client is not None:
            
            self.client.connected = False
        self._apply_pending_turn()

        is_gk = self.role == "goalkeeper"
        is_df = self.role == "defender"
        # ultimo paso del episodio (truncado por max_cycles): solo el defensa
        # paga no_touch / touched_not_cleared aqui
        last_step = (not self.continuous) and (self._steps + 1 >= self.max_cycles)
        
        stalled = (
            (is_gk or is_df)
            and not self.continuous
            and t_before is not None
            and self._server_time is not None
            and self._server_time - t_before > self.STALL_CYCLES
        )

        cur_state = self._state_dict()
        event = self._detect_goal_event()
        if is_gk:
            self._add_goalkeeper_events(event, self._prev_state, cur_state, stalled, cmd,
                                        reflex_over=act_name if catch_reflex else None)
        elif is_df:
            self._add_defender_events(event, self._prev_state, cur_state, stalled,
                                      cmd, last_step)
        reward = rcss_rewards.compute_reward(
            self.role, self._prev_state, cur_state, act_name, event
        )
        self._prev_state = cur_state

        if is_gk:
            if event["outcome"] in ("goal_against", "catch_fault"):
                self._episode_success = False
            if stalled or event["outcome"] == "null" or not got:
                self._episode_recordable = False
        elif is_df:
            if event["outcome"] is not None:
                clear_x = (self.curriculum.level.clear_x if self.curriculum is not None
                           else rcss_rewards.SAFE_CLEAR_X)
                self._episode_success = rcss_rewards.defender_success(
                    event["outcome"], clear_x
                )
            if stalled or event["outcome"] == "null" or not got:
                self._episode_recordable = False
        elif event["goal_for"]:
            self._episode_success = True

        self._steps += 1  # _cycle se actualiza en _ingest con el time del see

        if is_gk:
            terminated = (not self.continuous) and event["outcome"] is not None
        elif is_df:
            
            terminated = (
                (not self.continuous)
                and event["outcome"] is not None
                and event["outcome"] not in ("no_touch", "touched_not_cleared")
            )
        else:
            terminated = (not self.continuous) and bool(
                event["goal_for"] or event["goal_against"] or event.get("ball_out")
            )

        # Perdida de conexion / fin de partido siempre trunca.
        lost_connection = not got
        match_over = self._play_mode == "time_over"
        # El limite por pasos solo aplica en modo entrenamiento (no continuo).
        step_limit = (not self.continuous) and (self._steps >= self.max_cycles)
        # una pausa sin resultado trunca el episodio (no se registra)
        truncated = bool(
            lost_connection or match_over or step_limit or (stalled and not terminated)
        )

        obs = self._observation()
        info = {
            "play_mode": self._play_mode,
            "cycle": self._cycle,
            "steps": self._steps,
            "action": act_name,
            "command": cmd,
            "event": event,
        }
        if is_gk:
            info["stalled"] = stalled
            
            info["self_speed"] = (
                self._last_sense.speed_amount if self._last_sense is not None else None
            )
            info["ball_body_angle"] = self._mem_ball_angle
            info["catch_reflex"] = catch_reflex
            info["pose"] = self._corrected_pose()
            move_kind = None
            if act_name in rcss_spaces.GOALKEEPER_MOVE_ACTIONS and not catch_reflex:
                if gk_search:
                    move_kind = "search"
                elif rcss_spaces.turn_moment(cmd) is not None:
                    move_kind = "turn"
                else:
                    move_kind = "dash"
            info["move_kind"] = move_kind
        if is_df:
            info["stalled"] = stalled
            info["self_speed"] = (
                self._last_sense.speed_amount if self._last_sense is not None else None
            )
            info["ball_body_angle"] = self._mem_ball_angle
            info["lane"] = self._lane
            info["tackle_expires"] = cur_state.get("tackle_expires")
            move_kind = None
            if act_name in rcss_spaces.DEFENDER_MOVE_ACTIONS:
                if df_search:
                    move_kind = "search"
                elif rcss_spaces.turn_moment(cmd) is not None:
                    move_kind = "turn"
                elif cmd.startswith("(dash"):
                    move_kind = "dash"
            info["move_kind"] = move_kind
        if self.curriculum is not None:
            info["curriculum"] = self.curriculum.stats()
        return obs, float(reward), terminated, truncated, info

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.trainer is not None:
            self.trainer.close()
            self.trainer = None


# --------------------------------------------------------------------------- #
# Demo: agente aleatorio contra el servidor real
# --------------------------------------------------------------------------- #
def _demo():
    ap = argparse.ArgumentParser(description="Agente aleatorio contra rcssserver")
    ap.add_argument("--role", default="attacker", choices=rcss_spaces.ROLES)
    ap.add_argument("--number", type=int, default=9)
    ap.add_argument("--team", default="MYTEAMUD")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    env = SoccerEnv(
        role=args.role,
        number=args.number,
        team_name=args.team,
        host=args.host,
        port=args.port,
        verbose=args.verbose,
    )
    for ep in range(args.episodes):
        obs, info = env.reset()
        print(f"[ep {ep}] conectado side={info['side']} mode={info['play_mode']}")
        total = 0.0
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
            print(
                f"  ciclo={info['cycle']} accion={info['action']} "
                f"r={reward:+.2f} modo={info['play_mode']}"
            )
        print(f"[ep {ep}] recompensa total={total:.2f}")
    env.close()


if __name__ == "__main__":
    _demo()
