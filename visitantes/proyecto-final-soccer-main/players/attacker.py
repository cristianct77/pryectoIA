

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from players.rl.play import run, shim_kwargs  # noqa: E402


def main():
    
    run(role="attacker", **shim_kwargs(sys.argv, 9))


if __name__ == "__main__":
    main()
