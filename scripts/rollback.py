#!/usr/bin/env python3
"""
Exact-Version Rollback CLI Tool
Allows selecting a specific historical deployment ID from SQLite and restoring
that exact version into Kubernetes (or simulated in DEMO_MODE).

Usage:
    python3 scripts/rollback.py <deployment_id> [--env <environment>] [--reason <reason>]

Example:
    python3 scripts/rollback.py 2
    python3 scripts/rollback.py 2 --env development --reason "Restoring stable build"
"""
import argparse
import json
import os
import sys

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline_engine.pipeline import rollback_to_deployment


def main():
    parser = argparse.ArgumentParser(
        description="Rollback to a specific deployment version by database deployment ID."
    )
    parser.add_argument(
        "deployment_id",
        type=int,
        help="The database deployment ID to restore",
    )
    parser.add_argument(
        "--env",
        dest="environment",
        type=str,
        default=None,
        help="Optional expected deployment environment (e.g. development)",
    )
    parser.add_argument(
        "--reason",
        dest="reason",
        type=str,
        default=None,
        help="Optional description or reason for this rollback",
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        type=str,
        default=None,
        help="Optional path to platform.db SQLite database",
    )

    args = parser.parse_args()

    print(f"==================================================")
    print(f"  Exact-Version Rollback Request")
    print(f"  Target Deployment ID: {args.deployment_id}")
    if args.environment:
        print(f"  Expected Environment: {args.environment}")
    if args.reason:
        print(f"  Reason:               {args.reason}")
    print(f"==================================================")

    try:
        result = rollback_to_deployment(
            deployment_id=args.deployment_id,
            target_env=args.environment,
            triggered_by="manual_cli",
            reason=args.reason,
            db_path=args.db_path,
        )
        print("\n Rollback completed successfully!")
        print(json.dumps(result, indent=2))
        return 0
    except Exception as e:
        print(f"\n Rollback failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
