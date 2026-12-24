"""python -m engine [cutoff]: engine v2 on everything up to the snapshot date (make engine) or before a cutoff."""

import logging
import sys
from datetime import date, timedelta

from core.io import read_snapshot
from core.split import Split
from engine import run

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    given = [date.fromisoformat(a) for a in sys.argv[1:]]
    run(Split(cutoff=given[0] if given else read_snapshot()["T"] + timedelta(days=1)))
