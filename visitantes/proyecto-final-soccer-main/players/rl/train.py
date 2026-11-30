

from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from . import spaces as rcss_spaces
from .env import SoccerEnv
from .model_compat import load_compatible_model

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models")

# numero de jugador por defecto para entrenar cada rol
DEFAULT_NUMBER = {"attacker": 9, "defender": 2, "goalkeeper": 1}
# pasos por episodio por defecto para cada rol
DEFAULT_MAX_CYCLES = {"attacker": 150, "defender": 60, "goalkeeper": 60}
# roles que entrenan con currículo
CURRICULUM_ROLES = ("attacker", "goalkeeper", "defender")


def model_path(role: str) -> str:
    return os.path.join(MODELS_DIR, f"ppo_{role}.zip")


class AutoSaveCallback(BaseCallback):
   

    def __init__(self, save_path: str, save_freq: int, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq
        self._last_saved = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_saved >= self.save_freq:
            self._last_saved = self.num_timesteps
            self.model.save(self.save_path)
            if self.verbose:
                print(
                    f"[autosave] checkpoint @ {self.num_timesteps} pasos "
                    f"-> {self.save_path}"
                )
        return True


def _ensure_continue_compatible(path: str, role: str) -> None:
    
    if not os.path.exists(path):
        return
    _, msg = load_compatible_model(path, role)
    if msg is not None:
        raise SystemExit(
            f"ERROR: no se puede usar --continue con {path}: {msg} "
            "Entrena de cero sin --continue."
        )


def make_env(
    role: str,
    number: int,
    host: str,
    port: int,
    max_cycles: int,
    ball_spawn_radius: float,
    synch: bool = False,
):
    env = SoccerEnv(
        role=role,
        number=number,
        host=host,
        port=port,
        max_cycles=max_cycles,
        continuous=False,          # episodios acotados para entrenar
        use_trainer=True,          # reinicio automatico via trainer (6001)
        ball_spawn_radius=ball_spawn_radius,
        synch=synch,               # modo sincrono (ver nota en train())
        # currículo del atacante (goles) y del portero (tiros)
        use_curriculum=(role in CURRICULUM_ROLES),
    )
    return Monitor(env)


def train(
    role: str,
    timesteps: int,
    number: int,
    host: str,
    port: int,
    max_cycles: int,
    ball_spawn_radius: float,
    synch: bool,
    save_freq: int,
    ent_coef: float,
    continue_from: bool,
):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = model_path(role)
    # antes de crear el env: un .zip incompatible no debe abrir conexiones
    # ni acabar sobrescrito por el guardado final
    if continue_from and os.path.exists(path):
        _ensure_continue_compatible(path, role)
    env = make_env(role, number, host, port, max_cycles, ball_spawn_radius, synch)

    if continue_from and os.path.exists(path):
        print(f"Continuando entrenamiento desde {path}")
        model = PPO.load(path, env=env)
        # permitir ajustar la exploracion al retomar
        model.ent_coef = ent_coef
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            n_steps=512,
            batch_size=64,
            gamma=0.99,
            learning_rate=3e-4,
            ent_coef=ent_coef,   # exploracion: >0 evita converger a politicas rigidas
        )

    # Autoguardado periodico: deja el ultimo checkpoint en 'path' cada save_freq
    # pasos, para no perder progreso si cortas con Ctrl-C.
    callback = AutoSaveCallback(save_path=path, save_freq=save_freq, verbose=1)

    try:
        model.learn(total_timesteps=timesteps, progress_bar=False,
                    callback=callback)
    except KeyboardInterrupt:
        # Ctrl-C: guardar lo entrenado hasta ahora antes de salir.
        print("\n[interrumpido] guardando checkpoint antes de salir...")
    finally:
        model.save(path)
        print(f"Modelo guardado en {path}")
        env.close()


def main():
    ap = argparse.ArgumentParser(description="Entrenar PPO por rol")
    ap.add_argument("--role", required=True, choices=rcss_spaces.ROLES)
    ap.add_argument("--timesteps", type=int, default=50000)
    ap.add_argument("--number", type=int, default=None)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--max-cycles", type=int, default=None,
                    help="pasos por episodio. Debe dar tiempo a completar una "
                         "jugada sin cortarla a medias. Por defecto segun el "
                         "rol: 150 atacante (orientarse -> ir al balon -> "
                         "rematar), 60 defensa (drills de despeje) y 60 "
                         "portero (un tiro dura como mucho ~30 ciclos).")
    ap.add_argument("--ball-radius", type=float, default=8.0,
                    help="radio (m) donde aparece el balon cerca del agente")
    ap.add_argument("--synch", action="store_true",
                    help="modo sincrono (EXPERIMENTAL; requiere "
                         "server::synch_mode=true). Por defecto desactivado.")
    ap.add_argument("--save-freq", type=int, default=2000,
                    help="guardar un checkpoint cada N pasos (no pierdes "
                         "progreso al cortar con Ctrl-C). Por defecto 2000.")
    ap.add_argument("--ent-coef", type=float, default=0.01,
                    help="coeficiente de entropia (exploracion). >0 evita que "
                         "la politica converja a un comportamiento rigido y "
                         "ayuda a descubrir nuevas conductas. Por defecto 0.01.")
    ap.add_argument("--continue", dest="cont", action="store_true",
                    help="continuar desde el modelo guardado si existe (falla "
                         "con un mensaje claro si no es compatible con los "
                         "espacios actuales)")
    args = ap.parse_args()

    number = args.number if args.number is not None else DEFAULT_NUMBER[args.role]
    max_cycles = (
        args.max_cycles if args.max_cycles is not None else DEFAULT_MAX_CYCLES[args.role]
    )
    train(
        role=args.role,
        timesteps=args.timesteps,
        number=number,
        host=args.host,
        port=args.port,
        max_cycles=max_cycles,
        ball_spawn_radius=args.ball_radius,
        synch=args.synch,
        save_freq=args.save_freq,
        ent_coef=args.ent_coef,
        continue_from=args.cont,
    )


if __name__ == "__main__":
    main()
