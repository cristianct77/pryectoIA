

from __future__ import annotations

import socket
from typing import Optional

from . import parser as rcss_parser

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 6000
BUFFER_SIZE = 8192
PROTOCOL_VERSION = 18


class LowLevelClient:
    """Cliente UDP minimal para un jugador del rcssserver."""

    def __init__(
        self,
        team_name: str,
        goalie: bool = False,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        version: int = PROTOCOL_VERSION,
        verbose: bool = False,
        synch: bool = False,
    ):
        self.team_name = team_name
        self.goalie = goalie
        self.host = host
        self.init_port = port
        self.version = version
        self.verbose = verbose
        # synch=True: modo sincrono. Tras actuar en cada ciclo el cliente debe
        # mandar (done) para que el servidor avance. Solo cambia el timing.
        self.synch = synch

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", 0))

        # Puerto al que el servidor nos asigna tras el init (se fija al recibir
        # el primer mensaje). Hasta entonces enviamos al puerto inicial.
        self._server_port: Optional[int] = None
        self.side: Optional[str] = None       # 'l' o 'r'
        self.unum: Optional[int] = None        # numero asignado por el servidor
        self.play_mode: Optional[str] = None
        self.connected = False

    # ------------------------------------------------------------------ #
    # Envio / recepcion
    # ------------------------------------------------------------------ #
    def _dest_port(self) -> int:
        return self._server_port if self._server_port is not None else self.init_port

    def send(self, msg: str) -> None:
        """Envia un comando crudo al servidor (p.ej. '(dash 60 0)')."""
        self.sock.sendto(msg.encode(), (self.host, self._dest_port()))
        if self.verbose:
            print(f"-> {msg}")

    def recv_raw(self, timeout: Optional[float] = None) -> str:
        """Recibe un datagrama. Bloquea hasta timeout (None = indefinido).

        Fija el puerto efimero del servidor en la primera recepcion.
        Devuelve '' si hay timeout.
        """
        if timeout is None:
            self.sock.settimeout(None)
        else:
            self.sock.settimeout(timeout)
        try:
            data, addr = self.sock.recvfrom(BUFFER_SIZE)
        except socket.timeout:
            return ""
        except OSError as exc:  # socket cerrado u otro error de red
            if self.verbose:
                print(f"recv error: {exc}")
            return ""

        if self._server_port is None:
            # El servidor contesta desde un puerto efimero; fijarlo para
            # dirigir los envios siguientes.
            self._server_port = addr[1]

        # El servidor termina cada mensaje con '\0' (audio.cpp: std::ends).
        # Si no se quita, parse_hear no reconoce el modo de juego del arbitro.
        msg = data.decode(errors="replace").rstrip("\x00")
        if self.verbose:
            print(f"<- {msg}")
        return msg

    def recv_message(self, timeout: Optional[float] = None) -> str:
        """Alias semantico de recv_raw (un datagrama = un mensaje en rcss)."""
        return self.recv_raw(timeout=timeout)

    # ------------------------------------------------------------------ #
    # Conexion
    # ------------------------------------------------------------------ #
    def connect(self, timeout: float = 5.0) -> bool:
        """Envia (init ...) y espera la respuesta (init side unum play_mode).

        Devuelve True si el servidor confirma, fijando self.side y self.unum.
        """
        if self.goalie:
            init_msg = f"(init {self.team_name} (version {self.version}) (goalie))"
        else:
            init_msg = f"(init {self.team_name} (version {self.version}))"

        self.send(init_msg)

        msg = self.recv_message(timeout=timeout)
        if not msg:
            return False

        if rcss_parser.message_type(msg) == "error":
            if self.verbose:
                print(f"init error: {msg}")
            return False

        # (init <side> <unum> <play_mode>)
        self._parse_init_reply(msg)
        self.connected = self.side is not None

        if self.connected:
            # Vision NORMAL. Con (version 18) el servidor pone al jugador en
            # modo synch_see (player.cpp: initObservationMode -> synch_see):
            #   narrow: see cada 1 ciclo, cono de 60 grados
            #   normal: see cada 2 ciclos, cono de 120 grados (por defecto)
            #   wide:   see cada 3 ciclos, cono de 180 grados
            # La calidad queda siempre en high. server::send_step NO cambia
            # esta frecuencia. El agente actua cada ciclo (sync con
            # sense_body) y la memoria de balon cubre los ciclos sin see.
            self.change_view("normal")

        return self.connected

    def change_view(self, width: str = "normal", quality: str = "high") -> None:
        """Ajusta el ancho del campo de vision (narrow/normal/wide).

        En synch_see el servidor ignora cualquier calidad distinta de 'high'
        (player.cpp: change_view), y la gramatica solo acepta 'high' o 'low'
        como segundo argumento.
        """
        self.send(f"(change_view {width} {quality})")

    def _parse_init_reply(self, msg: str) -> None:
        import re

        m = re.search(r"\(init\s+([lr])\s+(\d+)(?:\s+([a-z_0-9]+))?", msg)
        if m:
            self.side = m.group(1)
            self.unum = int(m.group(2))
            self.play_mode = m.group(3)

    def move(self, x: float, y: float) -> None:
        """Coloca el jugador (solo valido antes del saque / tras gol)."""
        self.send(f"(move {x} {y})")

    def done(self) -> None:
        """En modo sincrono, indica al servidor que puede avanzar el ciclo."""
        if self.synch:
            self.send("(done)")

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass
        self.connected = False
