"""A broken UCI engine for match tests: answers every "go" with an illegal move ("illegal"),
by exiting ("crash"), or with an illegal move after half a second ("slow")."""

import sys
import time

mode = sys.argv[1] if len(sys.argv) > 1 else "illegal"
for line in sys.stdin:
    command = line.split()
    if not command:
        continue
    if command[0] == "uci":
        print("id name Broken\nuciok", flush=True)
    elif command[0] == "isready":
        print("readyok", flush=True)
    elif command[0] == "go":
        if mode == "crash":
            sys.exit(3)
        if mode == "slow":
            time.sleep(0.5)
        print("bestmove e1e8", flush=True)
    elif command[0] == "quit":
        break
