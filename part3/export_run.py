"""Copy the saved project notebook to results/reports and export it as PDF.

Usage, from the repository root, after saving the notebook in VS Code/Jupyter:
    python part3/export_run.py              # name is built from the setup cell
    python part3/export_run.py --tag rank16 # optional extra word in the name
    python part3/export_run.py --no-pdf     # only copy the .ipynb

Names look like:
    project-lora-fit1024-20261203-1700          (lora stage, max_fit=1024)
    project-locked-lora-fit1024-20261203-1720   (locked stage scoring that adapter)
    project-locked-20261203-1312                (locked stage without an adapter)
"""
import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PART3 = Path(__file__).resolve().parent
NOTEBOOK = PART3 / "project.ipynb"


def setup_source(nb):
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "stage = os.getenv(" in source:
            return source
    raise SystemExit("Could not find the setup cell with `stage = os.getenv(...)`.")


def lora_settings(source):
    match = re.search(r"lora\s*=\s*dict\((.*?)\)\s*\n", source, re.S)
    if not match:
        return {}
    settings = {}
    for key, value in re.findall(r"(\w+)\s*=\s*([^,]+?)(?=,\s*\w+\s*=|\s*$)", match.group(1), re.S):
        try:
            settings[key] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            settings[key] = value.strip()
    return settings


def fit_label(max_fit):
    return "fitall" if max_fit is None else f"fit{max_fit}"


def adapter_label(adapter):
    """Name an adapter by its training size and rank, read from its own lora run."""
    run = Path(adapter).parent
    try:
        n = json.loads((run / "training_audit.json").read_text())["data"]["fit"]["n"]
        rank = json.loads((run / "settings.json").read_text())["lora"]["rank"]
    except (OSError, KeyError, json.JSONDecodeError):
        return "lora"
    return f"lora-fit{n}" + ("" if rank == 8 else f"-r{rank}")


def setting(source, key):
    """Value for an env key set either as os.environ["KEY"] = ... or in the local_inputs dict."""
    for pattern in (rf'^os.environ\["{key}"\]\s*=\s*"([^"]+)"', rf'^\s*"{key}":\s*"?([^",#\n]+?)"?\s*,'):
        match = re.search(pattern, source, re.M)
        if match and match.group(1).strip() != "None":
            return match.group(1).strip()
    return None


def stage_of(source):
    for pattern in (r'^local_stage = "(\w+)"', r'stage = os.getenv\("P3_STAGE", "(\w+)"\)', r'^run_mode = "(\w+)"'):
        match = re.search(pattern, source, re.M)
        if match:
            return match.group(1)
    raise SystemExit("Could not determine the stage from the setup cell.")


def build_name(source, tag):
    stage = stage_of(source)
    adapter = setting(source, "P3_ADAPTER")
    scale = setting(source, "P3_ADAPTER_SCALE")
    parts = [stage]
    if stage == "lora":
        max_fit = lora_settings(source).get("max_fit")
        if isinstance(max_fit, str):  # e.g. "None if stage == 'final' else 256"
            match = re.search(r"else\s+(\d+|None)", max_fit)
            max_fit = None if not match or match.group(1) == "None" else int(match.group(1))
        parts.append(fit_label(max_fit))
        rank = lora_settings(source).get("rank", 8)
        if rank != 8:
            parts.append(f"r{rank}")
    elif adapter:
        parts.append(adapter_label(adapter))
        if scale is not None and float(scale) != 1:
            parts.append(f"x{float(scale):g}")
    if tag:
        parts.append(tag)
    return "project-" + "-".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", help="extra word for the file name")
    parser.add_argument("--no-pdf", action="store_true")
    parser.add_argument("--out", type=Path, default=PART3 / "results" / "reports")
    args = parser.parse_args()

    nb = json.loads(NOTEBOOK.read_text())
    errors = [o for c in nb["cells"] for o in c.get("outputs", []) if o.get("output_type") == "error"]
    if not any(c.get("outputs") for c in nb["cells"]):
        raise SystemExit("The saved notebook has no outputs. Save it (Ctrl+S) after the run first.")
    name = f"{build_name(setup_source(nb), args.tag)}-{datetime.now():%Y%m%d-%H%M}"

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{name}.ipynb"
    shutil.copyfile(NOTEBOOK, target)
    print(f"Copied  {target}")
    if errors:
        print(f"Warning: the notebook contains {len(errors)} error output(s): "
              + "; ".join(f"{e['ename']}: {e['evalue'][:80]}" for e in errors))
    if not args.no_pdf:
        subprocess.run([sys.executable, "-m", "nbconvert", "--to", "webpdf", str(target),
                        "--output-dir", str(args.out), "--log-level", "WARN"], check=True)
        print(f"PDF     {target.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
