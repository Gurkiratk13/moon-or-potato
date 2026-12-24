"""Turn verdicts.py into JSON for the web page. Runs by itself before every web build."""

import json
import sys
from pathlib import Path

# The main project folder: one level above scripts/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import verdicts

# The names on the left are the ones the web page uses
messages = {"moon": verdicts.MOON, "potato": verdicts.POTATO,
            "notSure": verdicts.NOT_SURE, "veryBlurry": verdicts.VERY_BLURRY}
out = ROOT / "web/src/verdicts.json"
out.write_text(json.dumps(messages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
