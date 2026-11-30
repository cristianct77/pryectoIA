

from __future__ import annotations

import argparse
import os
from collections import Counter

from . import spaces as rcss_spaces
from .curriculum import DEFAULT_LEVELS, DEFENDER_LEVELS, GOALKEEPER_LEVELS
from .env import SoccerEnv
from .model_compat import load_compatible_model
from .rewards import SAFE_CLEAR_X, defender_success
from .train import CURRICULUM_ROLES, DEFAULT_MAX_CYCLES, DEFAULT_NUMBER


def _model_path(role: str) -> str:
    base = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    return os.path.join(base, "models", f"ppo_{role}.zip")


def tally_step(counts: dict, info: dict) -> None:
    """Suma los eventos del paso (info["event"] del env) a los contadores.

    El gol a favor y el gol en contra se cuentan por separado: sin rival
    (null), un gol en contra es un autogol del agente.
    """
    event = info.get("event") or {}
    if event.get("goal_for"):
        counts["goals_for"] = counts.get("goals_for", 0) + 1
    if event.get("goal_against"):
        counts["goals_against"] = counts.get("goals_against", 0) + 1
    if event.get("ball_out"):
        counts["ball_outs"] = counts.get("ball_outs", 0) + 1


# contador del portero por resultado del episodio (event["outcome"])
GK_OUTCOME_KEYS = {
    "catch": "catches",
    "catch_fault": "illegal_catches",
    "deflected": "deflections",
    "cleared": "clears",
    "dead_ball": "dead_balls",
    "goal_against": "goals_against",
    "goal_for": "goals_for",
    "null": "nulls",
}
# resultados que NO son parada
GK_FAILURES = ("goal_against", "catch_fault")


def new_goalkeeper_stats() -> dict:
    stats = {k: 0 for k in GK_OUTCOME_KEYS.values()}
    stats.update({"back_passes": 0, "stalled": 0, "no_outcome": 0, "levels": {},
                  "catch_chosen": 0, "catch_sent": 0,
                  "catch_counter_increments": 0,
                  "catch_reflex": 0, "reflex_over": Counter(),
                  "macro_turns": 0, "macro_dashes": 0, "search_turns": 0,
                  "steps": 0, "pose_known": 0, "zone_out": 0, "max_dx": None,
                  "outcome_speeds": [], "outcome_angles": []})
    return stats


# info["move_kind"] del env (acciones de movimiento) -> contador
GK_MOVE_KIND_KEYS = {"turn": "macro_turns", "dash": "macro_dashes",
                     "search": "search_turns"}


def tally_goalkeeper_step(stats: dict, info: dict) -> None:
    """Cuenta por paso: catch elegidos por la politica, catch enviados,
    reflejos de catch (event["catch_reflex"]) y la accion que sustituyeron
    (event["reflex_over"]), subidas del contador (catch N) y los
    giros del macro, dashes y giros de busqueda de las acciones de
    movimiento (info["move_kind"])."""
    event = info.get("event") or {}
    stats["steps"] += 1
    pose = info.get("pose")
    if pose is not None:
        stats["pose_known"] += 1
        if not rcss_spaces.in_goalkeeper_zone(pose[0], pose[1]):
            stats["zone_out"] += 1
        dx = pose[0] - rcss_spaces.OWN_GOAL_X
        if stats["max_dx"] is None or dx > stats["max_dx"]:
            stats["max_dx"] = dx
    key = GK_MOVE_KIND_KEYS.get(info.get("move_kind"))
    if key is not None:
        stats[key] += 1
    if info.get("action") == "catch":
        stats["catch_chosen"] += 1
    if str(info.get("command") or "").startswith("(catch"):
        stats["catch_sent"] += 1
    if event.get("catch_rose"):
        stats["catch_counter_increments"] += 1
    if event.get("catch_reflex"):
        stats["catch_reflex"] += 1
        stats["reflex_over"][event.get("reflex_over") or "?"] += 1


# contador del defensa por resultado del episodio (event["outcome"])
DF_OUTCOME_KEYS = {
    "cleared_safe": "safe_clears",
    "cleared_long": "long_clears",
    "safe_out": "safe_outs",
    "no_touch": "no_touch",
    "touched_not_cleared": "touched_not_cleared",
    "goal_against": "goals_against",
    "corner_against": "corners_against",
    "foul": "fouls",
    "null": "nulls",
    "held": "held",
}
DF_MOVE_KIND_KEYS = GK_MOVE_KIND_KEYS


def new_defender_stats() -> dict:
    stats = {k: 0 for k in DF_OUTCOME_KEYS.values()}
    stats.update({"own_goals": 0, "stalled": 0, "no_outcome": 0, "levels": {},
                  "tackles_sent": 0, "tackle_counter_increments": 0,
                  "frozen_steps": 0, "invalid_kicks": 0,
                  "macro_turns": 0, "macro_dashes": 0, "search_turns": 0,
                  "pose_known": 0, "steps": 0,
                  "clear_dists": [], "clear_rest_x": [], "clear_in_play": [],
                  "clear_rest_y": [], "clear_vx": [],
                  "first_touch": [], "_ep_first_touch": None})
    return stats


def tally_defender_step(stats: dict, info: dict) -> None:
    """Cuenta por paso: tackles enviados, subidas del contador de tackle,
    pasos congelados por el tackle (tackle_expires > 0), patadas inválidas
    (despejar sin que suba (kick N)), movimiento y el primer toque."""
    event = info.get("event") or {}
    stats["steps"] += 1
    key = DF_MOVE_KIND_KEYS.get(info.get("move_kind"))
    if key is not None:
        stats[key] += 1
    if event.get("tackle_sent"):
        stats["tackles_sent"] += 1
    if event.get("tackle_rose"):
        stats["tackle_counter_increments"] += 1
    if (info.get("tackle_expires") or 0) > 0:
        stats["frozen_steps"] += 1
    if info.get("action") == "despejar" and not event.get("kick_rose"):
        stats["invalid_kicks"] += 1
    if event.get("kick_rose") and stats["_ep_first_touch"] is None:
        stats["_ep_first_touch"] = info.get("steps")


def tally_defender_episode(stats: dict, info: dict) -> None:
    
    event = info.get("event") or {}
    cur = info.get("curriculum") or {}
    level = cur.get("level", "?")
    clear_x = cur.get("clear_x", SAFE_CLEAR_X)
    lv = stats["levels"].setdefault(level, {"clears": 0, "counted": 0})
    first = stats["_ep_first_touch"]
    stats["_ep_first_touch"] = None
    if info.get("stalled") or event.get("stalled"):
        stats["stalled"] += 1
        return
    if first is not None:
        stats["first_touch"].append(first)
    outcome = event.get("outcome")
    if outcome is None:
        stats["no_outcome"] += 1
    else:
        stats[DF_OUTCOME_KEYS[outcome]] += 1
        if outcome == "goal_against" and event.get("own_goal"):
            stats["own_goals"] += 1
        clear = event.get("clear")
        if clear:
            if clear.get("dist") is not None:
                stats["clear_dists"].append(float(clear["dist"]))
            if clear.get("rest_x") is not None:
                stats["clear_rest_x"].append(float(clear["rest_x"]))
            if clear.get("rest_y") is not None:
                stats["clear_rest_y"].append(float(clear["rest_y"]))
            if clear.get("in_play") is not None:
                stats["clear_in_play"].append(bool(clear["in_play"]))
            if clear.get("vx") is not None:
                stats["clear_vx"].append(float(clear["vx"]))
    if outcome == "null":
        return
    lv["counted"] += 1
    if outcome is not None and defender_success(outcome, clear_x):
        lv["clears"] += 1


def _pct(n: int, total: int) -> str:
    return f"{100 * n / total:.0f}%" if total else "-"


def select_policy(role: str, random_policy: bool, loader=load_compatible_model):
    
    if random_policy:
        return None, "[diagnose] --random: acciones aleatorias (tasa base)"
    path = _model_path(role)
    model, msg = loader(path, role)
    if model is not None:
        return model, f"[diagnose] usando modelo {path}"
    if msg is not None:
        return None, f"[diagnose] AVISO: {msg} Usando acciones aleatorias."
    return None, "[diagnose] sin modelo: acciones aleatorias"


def tally_goalkeeper_episode(stats: dict, info: dict) -> None:
    
    event = info.get("event") or {}
    level = (info.get("curriculum") or {}).get("level", "?")
    lv = stats["levels"].setdefault(level, {"saves": 0, "counted": 0})
    if info.get("stalled") or event.get("stalled"):
        stats["stalled"] += 1
        return
    if info.get("self_speed") is not None:
        stats["outcome_speeds"].append(float(info["self_speed"]))
    if info.get("ball_body_angle") is not None:
        stats["outcome_angles"].append(abs(float(info["ball_body_angle"])))
    outcome = event.get("outcome")
    if outcome is None:
        stats["no_outcome"] += 1
    else:
        stats[GK_OUTCOME_KEYS[outcome]] += 1
        if outcome == "catch_fault" and event.get("back_pass"):
            stats["back_passes"] += 1
    if outcome == "null":
        return
    lv["counted"] += 1
    if outcome not in GK_FAILURES:
        lv["saves"] += 1


def save_rate(saves: int, counted: int):
    """Tasa de paradas (0-1), o None si no hay episodios que cuenten."""
    return saves / counted if counted else None


# ball_age del env cuando el balon no se ha visto desde el reset
NEVER_SEEN_AGE = 999


def ball_age_stats(ages: list) -> tuple:
    
    seen = [a for a in ages if a < NEVER_SEEN_AGE]
    never = len(ages) - len(seen)
    if not seen:
        return None, None, never
    return sum(seen) / len(seen), max(seen), never


def fix_level(curriculum, level_name: str) -> None:
    
    names = [lv.name for lv in curriculum.levels]
    if level_name not in names:
        raise SystemExit(
            f"[diagnose] nivel '{level_name}' desconocido. Opciones: {', '.join(names)}"
        )
    curriculum.level_idx = names.index(level_name)
    curriculum.promote_rate = 2.0  # tasa imposible (>1): nunca asciende


def _print_goalkeeper_report(gk: dict) -> None:
    print(f"catch elegidos         : {gk['catch_chosen']}")
    print(f"catch enviados (guarda ok): {gk['catch_sent']}")
    print(f"catch reflejo disparados: {gk['catch_reflex']}")
    over = ", ".join(f"{name} {n}" for name, n in gk["reflex_over"].most_common())
    print(f"    sobre la acción elegida: {over or '-'}")
    print(f"subidas del contador (catch N): {gk['catch_counter_increments']}")
    print(f"atrapadas con éxito    : {gk['catches']}")
    print(f"catch ilegales         : {gk['illegal_catches']} "
          f"(cesiones back_pass: {gk['back_passes']})")
    print(f"desviadas fuera        : {gk['deflections']}")
    print(f"despejadas (oráculo)   : {gk['clears']}")
    print(f"balón muerto (oráculo) : {gk['dead_balls']}")
    print(f"goles en contra        : {gk['goals_against']}")
    print(f"nulos (fuera sin tocar): {gk['nulls']}")
    print(f"con pausa (stalled)    : {gk['stalled']}")
    print(f"truncados sin resultado: {gk['no_outcome']}")
    sp, an = gk["outcome_speeds"], gk["outcome_angles"]
    sp_txt = f"{sum(sp) / len(sp):.2f} m/ciclo" if sp else "-"
    an_txt = f"{sum(an) / len(an):.1f}°" if an else "-"
    print(f"velocidad media al resultado : {sp_txt} (n={len(sp)})")
    print(f"|ángulo cuerpo-balón| medio al resultado: {an_txt} (n={len(an)})")
    print("movimiento (dash_a_balon/interceptar/volver): "
          f"giros macro {gk['macro_turns']}, dashes {gk['macro_dashes']}, "
          f"giros de búsqueda {gk['search_turns']}")
    print(f"pose conocida          : {_pct(gk['pose_known'], gk['steps'])} de los pasos")
    print(f"pasos fuera de la zona : {gk['zone_out']} "
          f"({_pct(gk['zone_out'], gk['pose_known'])} de los pasos con pose)")
    max_txt = f"{gk['max_dx']:.1f}" if gk["max_dx"] is not None else "-"
    print(f"x máxima alcanzada (m desde la línea de gol): {max_txt}")
    print("tasa de paradas por nivel (sin nulos ni pausas):")
    for name, lv in gk["levels"].items():
        rate = save_rate(lv["saves"], lv["counted"])
        txt = f"{100 * rate:.0f}%" if rate is not None else "-"
        print(f"    {name:14s} {txt:>5s}  ({lv['saves']}/{lv['counted']})")


def _print_defender_report(df: dict) -> None:
    clears = df["safe_clears"] + df["long_clears"]
    print(f"despejes seguros (x >= -25)    : {df['safe_clears']}")
    print(f"despejes largos (x >= 0)       : {df['long_clears']}")
    d = df["clear_dists"]
    print("distancia media de despeje (oráculo): "
          f"{sum(d) / len(d):.1f} m (n={len(d)})" if d else
          "distancia media de despeje (oráculo): - (n=0)")
    rx = df["clear_rest_x"]
    n_rx = len(rx)
    print("% de despejes hacia campo rival (rest_x >= 0): "
          f"{_pct(sum(1 for x in rx if x >= 0.0), n_rx)} (n={n_rx})")
    ip = df["clear_in_play"]
    print("% de despejes fuera de juego (no cae en juego): "
          f"{_pct(sum(1 for v in ip if not v), len(ip))} (n={len(ip)})")
    ry = df["clear_rest_y"]
    print("% despejes con |y| >= 10 en el punto de reposo: "
          f"{_pct(sum(1 for y in ry if abs(y) >= 10.0), len(ry))} (n={len(ry)})")
    vx = df["clear_vx"]
    print("% despejes hacia la propia portería (vx < 0): "
          f"{_pct(sum(1 for v in vx if v < 0.0), len(vx))} (n={len(vx)})")
    print(f"salidas seguras (saque de banda): {df['safe_outs']}")
    print(f"sin toque (no_touch)   : {df['no_touch']}")
    print(f"tocado sin despejar    : {df['touched_not_cleared']}")
    print(f"goles en contra (autogoles): {df['goals_against']} ({df['own_goals']})")
    print(f"córners propios        : {df['corners_against']}")
    print(f"faltas propias         : {df['fouls']}")
    print(f"nulos (fuera sin tocar): {df['nulls']}")
    print(f"con pausa (stalled)    : {df['stalled']}")
    print(f"truncados sin resultado: {df['no_outcome']}")
    print("tackles enviados / subidas del contador / pasos congelados: "
          f"{df['tackles_sent']} / {df['tackle_counter_increments']} / "
          f"{df['frozen_steps']}")
    print(f"patadas inválidas      : {df['invalid_kicks']}")
    ft = df["first_touch"]
    print("pasos hasta el primer toque: "
          f"{sum(ft) / len(ft):.1f} (n={len(ft)})" if ft else
          "pasos hasta el primer toque: - (n=0)")
    print(f"pose conocida          : {_pct(df['pose_known'], df['steps'])} de los pasos")
    print("movimiento (dash_a_balon/interceptar/ir_a_marca): "
          f"giros macro {df['macro_turns']}, dashes {df['macro_dashes']}, "
          f"giros de búsqueda {df['search_turns']}")
    print(f"despejes totales       : {clears}")
    print("tasa de despeje por nivel (tier exigido por el nivel; "
          "sin nulos ni pausas):")
    for name, lv in df["levels"].items():
        rate = save_rate(lv["clears"], lv["counted"])
        txt = f"{100 * rate:.0f}%" if rate is not None else "-"
        print(f"    {name:22s} {txt:>5s}  ({lv['clears']}/{lv['counted']})")


def diagnose(role, number, host, port, episodes, max_cycles, level=None,
             random_policy=False, idle=False):
    env = SoccerEnv(
        role=role, number=number, host=host, port=port,
        max_cycles=max_cycles, use_trainer=True,
        use_curriculum=(role in CURRICULUM_ROLES),
    )
    if level is not None:
        if env.curriculum is None:
            raise SystemExit(
                "[diagnose] --level solo aplica a los roles con currículo "
                f"({', '.join(CURRICULUM_ROLES)})."
            )
        fix_level(env.curriculum, level)
        print(f"[diagnose] nivel fijo: '{level}'")

    idle_action = None
    if idle:
        names = rcss_spaces.ROLE_ACTIONS[role]
        if "quieto" not in names:
            raise SystemExit(f"[diagnose] --idle: el rol {role} no tiene la acción 'quieto'.")
        idle_action = names.index("quieto")
        random_policy = True
        print("[diagnose] --idle: siempre 'quieto' (línea base sin hacer nada)")

    # el loader se lee del modulo en cada llamada (los tests lo sustituyen)
    model, msg = select_policy(role, random_policy, loader=load_compatible_model)
    if idle_action is None:
        print(msg)

    total_steps = 0
    ball_seen = 0
    ages = []
    counts = {"goals_for": 0, "goals_against": 0, "ball_outs": 0}
    gk = new_goalkeeper_stats()
    df = new_defender_stats()
    ep_lengths = []
    actions = Counter()

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        ep_steps = 0
        while not done:
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
                action = int(action)
            elif idle_action is not None:
                action = idle_action
            else:
                action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            total_steps += 1
            ep_steps += 1
            # obs[0] == 1 si el balon es visible. ball_age se lee crudo del
            # env (ciclos): obs[17] satura en BALL_AGE_MAX y sesgaria la media.
            if obs[0] > 0.5:
                ball_seen += 1
            ages.append(env._ball_age)
            actions[info["action"]] += 1
            tally_step(counts, info)
            if role == "goalkeeper":
                tally_goalkeeper_step(gk, info)
            elif role == "defender":
                tally_defender_step(df, info)
                if obs[22] > 0.5:
                    df["pose_known"] += 1

            done = terminated or truncated
        ep_lengths.append(ep_steps)
        if role == "goalkeeper":
            tally_goalkeeper_episode(gk, info)
            outcome = (info.get("event") or {}).get("outcome")
            print(f"  episodio {ep}: {ep_steps} pasos, resultado {outcome}")
        elif role == "defender":
            tally_defender_episode(df, info)
            outcome = (info.get("event") or {}).get("outcome")
            print(f"  episodio {ep}: {ep_steps} pasos, resultado {outcome}")
        else:
            print(f"  episodio {ep}: {ep_steps} pasos")

    env.close()

    print("\n===== DIAGNÓSTICO =====")
    if total_steps:
        print(f"pasos totales          : {total_steps}")
        print(f"balón visible          : {100*ball_seen/total_steps:.1f}% de los pasos")
        age_mean, age_max, never = ball_age_stats(ages)
        if age_mean is not None:
            print(f"ball_age medio / máx   : {age_mean:.1f} / {age_max:.0f} ciclos")
        print(f"sin ver nunca el balón : {never} pasos")
    if role == "goalkeeper":
        _print_goalkeeper_report(gk)
    elif role == "defender":
        _print_defender_report(df)
    else:
        print(f"goles a favor          : {counts['goals_for']}")
        print(f"goles en contra        : {counts['goals_against']} (autogoles vs rival null)")
        print(f"balones fuera          : {counts['ball_outs']}")
    if ep_lengths:
        print(f"long. media episodio   : {sum(ep_lengths)/len(ep_lengths):.0f}")
    print("acciones más usadas    :")
    for name, cnt in actions.most_common():
        print(f"    {name:16s} {cnt}")
    print("=======================")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Diagnóstico de visibilidad/comportamiento")
    ap.add_argument("--role", default="attacker", choices=rcss_spaces.ROLES)
    ap.add_argument("--number", type=int, default=None,
                    help="número de jugador; por defecto el del rol "
                         "(atacante 9, defensa 2, portero 1)")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-cycles", type=int, default=None,
                    help="pasos por episodio; por defecto el del rol "
                         "(150 atacante, 60 defensa y portero)")
    attacker_levels = ", ".join(lv.name for lv in DEFAULT_LEVELS)
    gk_levels = ", ".join(lv.name for lv in GOALKEEPER_LEVELS)
    df_levels = ", ".join(lv.name for lv in DEFENDER_LEVELS)
    ap.add_argument("--level", default=None,
                    help="fija el nivel del currículo y desactiva los ascensos. "
                         f"Atacante: {attacker_levels}. Portero: {gk_levels}. "
                         f"Defensa: {df_levels}")
    ap.add_argument("--random", action="store_true",
                    help="acciones aleatorias aunque exista el modelo (mide la "
                         "tasa base de una política aleatoria)")
    ap.add_argument("--idle", action="store_true",
                    help="siempre la acción 'quieto' (línea base de no hacer "
                         "nada; defensa y portero)")
    return ap


def resolve_defaults(args):
    """Completa --number y --max-cycles con los valores por defecto del rol."""
    if args.number is None:
        args.number = DEFAULT_NUMBER[args.role]
    if args.max_cycles is None:
        args.max_cycles = DEFAULT_MAX_CYCLES[args.role]
    return args


def main():
    args = resolve_defaults(build_parser().parse_args())
    diagnose(args.role, args.number, args.host, args.port,
             args.episodes, args.max_cycles, args.level,
             random_policy=args.random, idle=args.idle)


if __name__ == "__main__":
    main()
