import os
import sys
from pathlib import Path

# Tests never touch the network.
os.environ["PRIDICT_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
