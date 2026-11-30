import argparse
import os
import subprocess
import sys
import threading
import time

DEFAULT_TEAM = "ChatosFC"
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 6000
MAX_DEFENDERS = 4
MAX_ATTACKERS = 6

# Rangos de dorsales por rol. START_POSITIONS (players/rl/env.py) se indexa por
# dorsal: portero 1, defensas 2-5, atacantes 6-11. En equipos reducidos cada
# rol conserva SU rango (nunca se renumera de forma secuencial).
GOALKEEPER_NUMBER = 1
FIRST_DEFENDER = 2
FIRST_ATTACKER = 6

# Raiz del proyecto (donde vive este manager.py).
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _venv_python():
    """Devuelve el interprete del venv del proyecto si existe.

    Los jugadores necesitan las dependencias instaladas en env/ (gymnasium,
    stable-baselines3, torch...). Usar sys.executable es fragil: si manager.py
    se lanza con el python del sistema, los hijos heredan un interprete sin esas
    dependencias y fallan con ModuleNotFoundError. Preferimos env/bin/python.
    """
    candidates = [
        os.path.join(PROJECT_ROOT, "env", "bin", "python"),      # Linux/macOS
        os.path.join(PROJECT_ROOT, "env", "Scripts", "python.exe"),  # Windows
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # Fallback: el interprete actual (funciona si ya estas dentro del venv).
    return sys.executable


PYTHON = _venv_python()


def build_squad(defenders=MAX_DEFENDERS, attackers=MAX_ATTACKERS, goalkeeper=True):
    """Lista [(rol, dorsal)] del equipo, en orden de lanzamiento.

    Portero 1; defensas 2..(1+defenders); atacantes 6..(5+attackers).
    Con los valores por defecto da los 11 jugadores de siempre.
    """
    if not 0 <= defenders <= MAX_DEFENDERS:
        raise ValueError(f"defensas debe estar entre 0 y {MAX_DEFENDERS}")
    if not 0 <= attackers <= MAX_ATTACKERS:
        raise ValueError(f"atacantes debe estar entre 0 y {MAX_ATTACKERS}")
    squad = []
    if goalkeeper:
        squad.append(("goalkeeper", GOALKEEPER_NUMBER))
    squad += [("defender", FIRST_DEFENDER + i) for i in range(defenders)]
    squad += [("attacker", FIRST_ATTACKER + i) for i in range(attackers)]
    return squad


def _bounded_int(name, low, high):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"'{text}' no es un numero entero (use {low}-{high})"
            )
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(
                f"{name} debe estar entre {low} y {high} (recibido {value})"
            )
        return value
    return parse


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Lanza un equipo de jugadores PPO (un proceso por jugador). Sin "
            "argumentos: 11 jugadores del equipo MYTEAMUD en localhost:6000."
        )
    )
    ap.add_argument("--team", default=DEFAULT_TEAM,
                    help=f"nombre del equipo (por defecto {DEFAULT_TEAM})")
    ap.add_argument("--host", default=DEFAULT_HOST,
                    help=f"host del rcssserver (por defecto {DEFAULT_HOST})")
    ap.add_argument("--port", type=_bounded_int("el puerto", 1, 65535),
                    default=DEFAULT_PORT,
                    help=f"puerto del rcssserver (por defecto {DEFAULT_PORT})")
    ap.add_argument("--defenders", type=_bounded_int("--defenders", 0, MAX_DEFENDERS),
                    default=MAX_DEFENDERS, metavar="N",
                    help=f"numero de defensas, 0-{MAX_DEFENDERS} "
                         f"(dorsales 2..; por defecto {MAX_DEFENDERS})")
    ap.add_argument("--attackers", type=_bounded_int("--attackers", 0, MAX_ATTACKERS),
                    default=MAX_ATTACKERS, metavar="N",
                    help=f"numero de atacantes, 0-{MAX_ATTACKERS} "
                         f"(dorsales 6..; por defecto {MAX_ATTACKERS})")
    ap.add_argument("--no-goalkeeper", action="store_true",
                    help="no lanzar el portero (dorsal 1)")
    args = ap.parse_args(argv)
    if not args.team.strip() or any(c in args.team for c in " ()\"'"):
        ap.error("--team: el nombre del equipo no puede estar vacio ni "
                 "contener espacios, parentesis o comillas")
    if args.no_goalkeeper and args.defenders == 0 and args.attackers == 0:
        ap.error("el equipo quedaria sin jugadores: use al menos un defensa, "
                 "un atacante o el portero")
    return args


def launch_player(role, number, team=DEFAULT_TEAM, host=DEFAULT_HOST,
                  port=DEFAULT_PORT):
    path = os.path.join("players", f"{role}.py")
    proc = subprocess.Popen(
        [PYTHON, path, str(number), role, team, host, str(port)],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )
    print(f"  -> {role.capitalize()} #{number} pid={proc.pid}")
    return {"proc": proc, "number": number, "role": role}


def monitor_process(player):
    proc = player["proc"]
    while True:
        line = proc.stdout.readline()
        if line:
            print(f"[{player['role']}-{player['number']}] {line.strip()}")
        err = proc.stderr.readline()
        if err:
            print(f"[{player['role']}-{player['number']}] ERR: {err.strip()}")
        if proc.poll() is not None:
            break


def format_banner(team, host, port, squad):
    """Texto del banner inicial (en espanol)."""
    names = {"goalkeeper": "portero", "defender": "defensas",
             "attacker": "atacantes"}
    lines = [
        "=" * 60,
        f"Equipo: {team}  (servidor {host}:{port})",
        f"Jugadores a lanzar: {len(squad)}",
    ]
    for role in ("goalkeeper", "defender", "attacker"):
        nums = [n for r, n in squad if r == role]
        if nums:
            lines.append(f"  {names[role]}: dorsales {', '.join(map(str, nums))}")
    lines += [
        "Recuerda: el PRIMER equipo que se conecta juega a la IZQUIERDA y el",
        "segundo a la DERECHA. El saque inicial lo das tu desde el monitor.",
        "=" * 60,
    ]
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    squad = build_squad(args.defenders, args.attackers, not args.no_goalkeeper)
    print(format_banner(args.team, args.host, args.port, squad))

    def launch(role, number):
        return launch_player(role, number, args.team, args.host, args.port)

    processes = [launch(role, number) for role, number in squad]
    print("\nTodos los jugadores lanzados. Monitoreando...\n")
    for player in processes:
        threading.Thread(
            target=monitor_process,
            args=(player,),
            daemon=True
        ).start()
    try:
        while True:
            time.sleep(1)
            for i, player in enumerate(processes[:]):
                proc = player["proc"]
                if proc.poll() is not None:
                    print(
                        f"❌ [{player['role']}-{player['number']}] murió...."
                    )
                    print("Reiniciando..")
                    new_player = launch(player["role"], player["number"])
                    processes[i] = new_player
                    threading.Thread(
                        target=monitor_process,
                        args=(new_player,),
                        daemon=True
                    ).start()
    except KeyboardInterrupt:
        print("\nCerrando todos los jugadores...")
        for player in processes:
            player["proc"].terminate()
        print("Hecho.")


if __name__ == "__main__":
    main()
