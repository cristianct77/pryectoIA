"""Paquete de agentes RL (PPO / Stable-Baselines3) para RoboCup 2D (rcssserver 19).

Componentes:
- client:  cliente UDP de bajo nivel sincronizado con el ciclo del servidor.
- parser:  parseo de mensajes (see / sense_body / hear) a estructuras tipadas.
- spaces:  espacios de observacion y acciones discretas por rol.
- localization: pose propia con las banderas del see (portero).
- rewards: funciones de recompensa por rol.
- env:     entorno Gymnasium que envuelve la comunicacion con el servidor.
- train:   entrenamiento PPO por rol.
- play:    ejecucion (inferencia) de un modelo PPO entrenado.
- model_compat: comprueba que un .zip encaje con los espacios actuales.
- diagnose: metricas de vision/comportamiento contra el servidor real.
"""
