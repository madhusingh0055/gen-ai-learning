"""Simple red-team summary report formatter."""

from __future__ import annotations

import json

from security.red_team.runner import run_red_team_suite


if __name__ == "__main__":
    print(json.dumps(run_red_team_suite(), indent=2))
