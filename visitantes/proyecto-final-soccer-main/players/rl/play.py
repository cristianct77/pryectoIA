

from __future__ import annotations

import argparse
import os

from . import spaces as rcss_spaces
from .env import SoccerEnv
from .model_compat import load_compatible_model


def _model_path(role: str) -> str:
    base = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    return os.path.join(base, "models", f"ppo_{role}.zip")


def _load_policy(role: str, number: int, path: str):
   
    model, msg = load_compatible_model(path, role)
    if model is not None:
        print(f"[{role}-{number}] modelo cargado: {path}")
        return model
    if msg is not None:
        print(f"[{role}-{number}] AVISO: {msg} Jugando con acciones aleatorias (baseline).")
    else:
        print(
            f"[{role}-{number}] AVISO: no existe {path}; "
            "jugando con acciones aleatorias (baseline)."
        )
    return None


def run(
    role: str,
    number: int,
    team_name: str = "MYTEAMUD",
    host: str = "localhost",
    port: int = 6000,
    deterministic: bool = True,
    verbose: bool = False,
):
    """Bucle de juego. Solo vuelve a llamar a reset() si el episodio se
    trunca (conexion perdida); con time_over termina."""
    env = SoccerEnv(
        role=role,
        number=number,
        team_name=team_name,
        host=host,
        port=port,
        verbose=verbose,
        continuous=True,  # modo juego: sin truncar por pasos ni terminar por goles/saques
    )

    model = _load_policy(role, number, _model_path(role))

    try:
        while True:
            
            obs, info = env.reset()
            print(
                f"[{role}-{number}] jugando (side={info.get('side')}, "
                f"modo={info.get('play_mode')})"
            )
            done = False
            while not done:
                if model is not None:
                    action, _ = model.predict(obs, deterministic=deterministic)
                else:
                    action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            if info.get("play_mode") == "time_over":
                print(f"[{role}-{number}] partido terminado (time_over).")
                break
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


def shim_kwargs(argv, default_number: int) -> dict:
   
    kw = {"number": int(argv[1]) if len(argv) > 1 else default_number}
    if len(argv) > 3:
        kw["team_name"] = argv[3]
    if len(argv) > 4:
        kw["host"] = argv[4]
    if len(argv) > 5:
        kw["port"] = int(argv[5])
    return kw
def main():
    ap = argparse.ArgumentParser(description="Jugar con PPO entrenado")
    ap.add_argument("--role", required=True, choices=rcss_spaces.ROLES)
    ap.add_argument("--number", type=int, required=True)
    ap.add_argument("--team", default="MYTEAMUD")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    run(
        role=args.role,
        number=args.number,
        team_name=args.team,
        host=args.host,
        port=args.port,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
