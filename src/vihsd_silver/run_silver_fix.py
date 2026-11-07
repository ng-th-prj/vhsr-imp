"""Run the 2-pass + judge silver relabeling pipeline.

The three modules (`llm_silver_fix_m1_p1`, `llm_silver_fix_m1_p2`,
`llm_silver_compare`) expose the same interfaces as the originals. This runner
injects them under the names the existing batch drivers import, so the proven
resume/ordered-write logic is reused without duplicating it.

Examples:
    uv run python src/vihsd_silver/run_silver_fix.py annotate --pass p1 --split dev \
        --output runs/silver_fix/dev_p1.csv
    uv run python src/vihsd_silver/run_silver_fix.py annotate --pass p2 --split dev \
        --output runs/silver_fix/dev_p2.csv
    uv run python src/vihsd_silver/run_silver_fix.py adjudicate --split dev \
        --pass1 runs/silver_fix/dev_p1.csv \
        --pass2 runs/silver_fix/dev_p2.csv \
        --output runs/silver_fix/dev_final.csv
"""

import argparse
import json
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path

# Import all pipeline modules now, so a broken prompt fails before any batch starts.
import llm_silver_compare
import llm_silver_fix_common
import llm_silver_fix_m1_p1
import llm_silver_fix_m1_p2

# Drivers are runpy'd from this directory, independent of the caller's CWD.
SCRIPT_DIR = Path(__file__).resolve().parent


# Module-alias mechanism: drivers import legacy llm_target_fix_* names; alias ours there, then runpy.
def _run(script, alias, module, argv):
    sys.modules[alias] = module
    sys.argv = [script, *argv]
    runpy.run_path(script, run_name="__main__")


# Manifest: written once per output dir before workers start; never overwritten so reruns keep provenance.
def _write_manifest(output):
    manifest_path = output.parent / "manifest.json"
    if manifest_path.exists():
        return
    manifest = {
        "model": llm_silver_fix_common.MODEL,
        "pipeline": "2-pass-plus-judge",
        "prompt_modules": [
            "llm_silver_fix_m1_p1.py",
            "llm_silver_fix_m1_p2.py",
            "llm_silver_compare.py",
        ],
        "common_module": "llm_silver_fix_common.py",
        "started_at": datetime.now(UTC).isoformat(),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


# CLI
def _parse_args():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    # One model annotates each pass separately; --pass selects which driver runs.
    annotate = sub.add_parser("annotate")
    annotate.add_argument("--pass", dest="pass_name", choices=["p1", "p2"], required=True)
    annotate.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    annotate.add_argument("--workers", type=int, default=8)
    annotate.add_argument("--limit", type=int, default=None)
    annotate.add_argument("--output", type=Path, required=True)

    # The judge consumes the two pass outputs written above.
    adjudicate = sub.add_parser("adjudicate")
    adjudicate.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    adjudicate.add_argument("--pass1", type=Path, required=True)
    adjudicate.add_argument("--pass2", type=Path, required=True)
    adjudicate.add_argument("--output", type=Path, required=True)
    adjudicate.add_argument("--workers", type=int, default=8)
    adjudicate.add_argument("--limit", type=int, default=None)

    return parser.parse_args()


def main():
    args = _parse_args()
    print("silver model:", llm_silver_fix_common.MODEL)

    # Prepare the output directory and provenance before delegating.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_manifest(args.output)

    if args.command == "annotate":
        # Both passes share the driver CLI; only the script and alias differ.
        argv = [
            "--split", args.split,
            "--workers", str(args.workers),
            "--output", str(args.output),
        ]
        if args.limit is not None:
            argv += ["--limit", str(args.limit)]

        if args.pass_name == "p1":
            # `llm_target_fix_m1_p1` is the name imported by the p1 driver.
            _run(
                str(SCRIPT_DIR / "vihsd_annotate_m1_p1.py"),
                "llm_target_fix_m1_p1",
                llm_silver_fix_m1_p1,
                argv,
            )
        else:
            # The p2 driver historically imports the m2_p2 module name.
            _run(
                str(SCRIPT_DIR / "vihsd_annotate_m2_p2.py"),
                "llm_target_fix_m2_p2",
                llm_silver_fix_m1_p2,
                argv,
            )

        return

    # Adjudication: swap in the pipeline judge under the legacy name.
    argv = [
        "--split", args.split,
        "--pass1", str(args.pass1),
        "--pass2", str(args.pass2),
        "--output", str(args.output),
        "--workers", str(args.workers),
    ]
    if args.limit is not None:
        argv += ["--limit", str(args.limit)]

    _run(
        str(SCRIPT_DIR / "vihsd_adjudicate.py"),
        "llm_target_compare",
        llm_silver_compare,
        argv,
    )


if __name__ == "__main__":
    main()
