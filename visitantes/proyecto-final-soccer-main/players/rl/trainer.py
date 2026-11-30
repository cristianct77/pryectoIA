

from __future__ import annotations

import math
import socket
from typing import Optional

from . import parser as rcss_parser

DEFAULT_HOST = "localhost"
TRAINER_PORT = 6001
BUFFER_SIZE = 8192
PROTOCOL_VERSION = 18
# server::ball_speed_max. El servidor NO recorta la velocidad de un
# (move (ball) x y 0 vx vy) (object.cpp MPObject::moveTo): se recorta aqui.
BALL_SPEED_MAX = 3.0


class Trainer:
    """Cliente trainer para controlar el entorno durante el entrenamiento."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = TRAINER_PORT,
        version: int = PROTOCOL_VERSION,
        verbose: bool = False,
        synch: bool = False,
    ):
        self.host = host
        self.init_port = port
        self.version = version
        self.verbose = verbose
        self.synch = synch

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", 0))
        self._server_port: Optional[int] = None
        self.connected = False
        # ultimo balon del see_global: (time, x, y, vx, vy) globales, o None
        self.last_ball: Optional[tuple] = None

    # ------------------------------------------------------------------ #
    def _dest_port(self) -> int:
        return self._server_port if self._server_port is not None else self.init_port

    def send(self, msg: str) -> None:
        self.sock.sendto(msg.encode(), (self.host, self._dest_port()))
        if self.verbose:
            print(f"[trainer] -> {msg}")

    def recv(self, timeout: Optional[float] = 2.0) -> str:
        self.sock.settimeout(timeout)
        try:
            data, addr = self.sock.recvfrom(BUFFER_SIZE)
        except socket.timeout:
            return ""
        except OSError:
            return ""
        if self._server_port is None:
            self._server_port = addr[1]
        # el servidor termina cada mensaje con '\0' (igual que con el jugador)
        msg = data.decode(errors="replace").rstrip("\x00")
        if self.verbose:
            print(f"[trainer] <- {msg}")
        return msg

    # ------------------------------------------------------------------ #
    def connect(self, timeout: float = 5.0) -> bool:
        """Conecta como trainer. True si el servidor confirma."""
        self.send(f"(init (version {self.version}))")
        msg = self.recv(timeout=timeout)
        if not msg:
            return False
        if "(error" in msg:
            if self.verbose:
                print(f"[trainer] init error: {msg}")
            return False
        self.connected = True
       
        self.send("(eye on)")
        return True

    def poll(self, max_msgs: int = 500) -> Optional[tuple]:
       
        for _ in range(max_msgs):
            # timeout 0: socket no bloqueante; vacio -> BlockingIOError,
            # que recv() captura (OSError) y devuelve ""
            msg = self.recv(timeout=0.0)
            if not msg:
                break
            if rcss_parser.message_type(msg) != "see_global":
                continue
            sg = rcss_parser.parse_see_global(msg)
            if sg.ball is not None:
                self.last_ball = (sg.time,) + tuple(sg.ball)
        return self.last_ball

    # --- comandos de control del entorno ----------------------------- #
    def move_ball(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> None:
       
        speed = math.hypot(vx, vy)
        if speed > BALL_SPEED_MAX:
            scale = BALL_SPEED_MAX / speed
            vx, vy = vx * scale, vy * scale
        self.send(f"(move (ball) {x} {y} 0 {vx} {vy})")

    def move_player(
        self,
        team: str,
        number: int,
        x: float,
        y: float,
        direction: float = 0.0,
    ) -> None:
        """Coloca un jugador del equipo en (x, y) mirando a 'direction' grados."""
        self.send(f"(move (player {team} {number}) {x} {y} {direction} 0 0)")

    def change_mode(self, mode: str) -> None:
        """Cambia el modo de juego (p.ej. 'play_on', 'kick_off_l')."""
        self.send(f"(change_mode {mode})")

    def start_play(self) -> None:
        """Pone el partido en juego (play_on)."""
        self.change_mode("play_on")

    def reset_play(self) -> None:
        
        self.change_mode("before_kick_off")
        self.change_mode("play_on")

    def recover(self) -> None:
        """Recupera stamina de todos los jugadores (util entre episodios)."""
        self.send("(recover)")

    def done(self) -> None:
        
        if self.synch:
            self.send("(done)")

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass
        self.connected = False
