"""python -m engine: engine v2 on everything up to the snapshot date (make engine)."""

import logging
from datetime import timedelta

from core.io import read_snapshot
from core.split import Split
from engine import run

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(Split(cutoff=read_snapshot()["T"] + timedelta(days=1)))
