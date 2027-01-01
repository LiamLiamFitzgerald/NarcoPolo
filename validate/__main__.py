import json
import sys

from validate import run
from validate.detect_prob import _report as detect_prob_report

report = json.loads(run(quick="--quick" in sys.argv[1:]).read_text())  # make validate-quick (#343)
detect_prob_report()  # reports/detect_prob.json (#349)
if not report[
    "passed"
]:  # #427: a failed pass rule fails make validate (the report is written first)
    failed = [k for k, c in report["checks"].items() if c["result"] == "fail"]
    sys.exit(f"validation failed: {', '.join(failed)} (see reports/validation.json `checks`)")
