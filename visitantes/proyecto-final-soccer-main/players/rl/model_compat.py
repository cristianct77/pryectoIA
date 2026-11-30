

from __future__ import annotations

import os

from . import spaces as rcss_spaces


def expected_spaces(role: str):
    """(forma de la observacion, numero de acciones) actuales del rol."""
    return rcss_spaces.make_observation_space(role).shape, rcss_spaces.n_actions(role)


def incompatibility_message(path, role, model_obs_shape, model_n_actions) -> str:
    obs_shape, n_act = expected_spaces(role)
    return (
        f"el modelo {path} no es compatible con los espacios actuales del rol "
        f"'{role}': el modelo usa observacion {tuple(model_obs_shape)} y "
        f"{model_n_actions} acciones, y ahora son {tuple(obs_shape)} y {n_act}. "
        "Hay que reentrenarlo de cero, por ejemplo: "
        f"mv models/ppo_{role}.zip models/ppo_{role}_v5_sin_gol.zip ; "
        f"python -m players.rl.train --role {role} --timesteps 80000 --ent-coef 0.01."
    )


def load_compatible_model(path: str, role: str):
    """Carga el modelo si existe y es compatible.

    Devuelve (modelo, None) si es compatible; (None, None) si el archivo no
    existe; (None, mensaje) si no se pudo cargar o no es compatible.
    """
    if not os.path.exists(path):
        return None, None
    from stable_baselines3 import PPO

    try:
        model = PPO.load(path, device="cpu")
    except Exception as exc:  # zip corrupto, version de SB3 incompatible...
        return None, f"no se pudo cargar {path}: {exc}"

    obs_shape, n_act = expected_spaces(role)
    model_obs = tuple(model.observation_space.shape or ())
    model_n = getattr(model.action_space, "n", None)
    if model_obs != tuple(obs_shape) or model_n != n_act:
        return None, incompatibility_message(path, role, model_obs, model_n)
    return model, None
