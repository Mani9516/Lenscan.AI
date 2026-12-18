import json
from datetime import datetime, timezone

def make_report(result):
    payload=dict(result)
    payload["generated_at_utc"]=datetime.now(timezone.utc).isoformat()
    return json.dumps(payload,indent=2).encode("utf-8")
