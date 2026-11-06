#!/usr/bin/env python3
"""Send one email per unseen resume-agent session.

Run every 15 minutes by launchd. Idempotent: the high-water mark only advances after a
successful send, so a failed run retries instead of dropping sessions.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import session_log


def main() -> int:
    dry = "--dry-run" in sys.argv
    result = session_log.send_digests(dry_run=dry)
    print(json.dumps(result))
    return 0 if not result.get("errors") else 1


if __name__ == "__main__":
    raise SystemExit(main())
