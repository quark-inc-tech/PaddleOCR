"""
Pre-flight verifier for an EC2 (or any host) training environment.

Run this FIRST, before kicking off training. It catches the failure modes we've
hit in this project so the training agent doesn't waste a 10-minute pretrained-
load + dataset-init cycle just to crash on a missing file or a sm_120-class
CUB issue.

Usage (host):
    python training/scripts/verify_environment.py

Usage (inside training container — adds Paddle runtime checks):
    docker compose -f docker/docker-compose.train.yml run --rm shell -c \\
        "python training/scripts/verify_environment.py --in-container"

Exit code 0 = all required checks passed. Exit code 1 = something is wrong;
the script prints exactly what.

Three layers of checks, in increasing depth:
  1. Files       — committed source data + downloaded binaries + generated data
  2. Charset     — every label char appears in ppocr_keys_new.txt
  3. Runtime     — Paddle imports, GPU visible, run_check passes,
                   AND (critical) a 1-iteration tools/train.py smoke test.
                   The smoke training is the only reliable signal that THRUST/
                   CUB has kernels for the host GPU's compute capability.
                   Skipped without --in-container since it needs Paddle.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# ANSI color (works on most modern Windows terminals + Linux)
GREEN = "\033[92m"; YELLOW = "\033[93m"; RED = "\033[91m"; CYAN = "\033[96m"; END = "\033[0m"

# Track per-check status (for summary).
CHECKS = []  # list of (name, status, message); status in {"pass", "warn", "fail", "skip"}


def check(name: str, status: str, msg: str = "") -> None:
    CHECKS.append((name, status, msg))
    icon = {"pass": f"{GREEN}✓{END}", "warn": f"{YELLOW}!{END}", "fail": f"{RED}✗{END}", "skip": "·"}[status]
    print(f"  {icon} {name}" + (f" — {msg}" if msg else ""))


def section(title: str) -> None:
    print(f"\n{CYAN}== {title} =={END}")


# ----- Layer 1: Files -----------------------------------------------------------------------

REQUIRED_SOURCE_FILES = [
    ("training/source/det.onnx", 50_000_000),  # ~85 MB; min 50 MB sanity floor
    ("training/source/japan_PP-OCRv3_mobile_rec_pretrained.pdparams", 50_000_000),
    ("training/source/ppocr_keys_new.txt", 1_000),
    ("training/source/roomname_corpus.txt", 100_000),
    ("configs/rec/multi_language/rec_new_finetune.yml", 1_000),
]

REQUIRED_GENERATED_FILES = [
    ("training/generated/synthetic_proposals.json", 100_000),
    ("training/generated/proposals.json", 10_000),
]


def check_source_files() -> None:
    section("Source files (committed + downloaded binaries)")
    for rel, min_bytes in REQUIRED_SOURCE_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            check(rel, "fail", "missing — extract from train_data tarball or follow training/source/README.md")
            continue
        size = p.stat().st_size
        if size < min_bytes:
            check(rel, "fail", f"only {size/1024/1024:.1f} MB (expected ≥ {min_bytes/1024/1024:.0f} MB) — corrupt download?")
        else:
            check(rel, "pass", f"{size/1024/1024:.1f} MB")
    asm_dir = REPO_ROOT / "training/source/asm_files"
    if not asm_dir.exists():
        check("training/source/asm_files/", "fail", "directory missing")
    else:
        n_asm = len(list(asm_dir.glob("*.asm")))
        if n_asm == 0:
            check("training/source/asm_files/", "fail", "no .asm files found")
        else:
            check("training/source/asm_files/", "pass", f"{n_asm} .asm files")


def check_generated_files() -> None:
    section("Generated data files")
    for rel, min_bytes in REQUIRED_GENERATED_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            check(rel, "warn", "missing — run training/scripts/match_boxes_to_labels.py + generate_synthetic.py to create")
            continue
        size = p.stat().st_size
        if size < min_bytes:
            check(rel, "warn", f"only {size} bytes (expected ≥ {min_bytes})")
        else:
            check(rel, "pass", f"{size/1024:.0f} KB")
    syn_dir = REPO_ROOT / "training/generated/synthetic"
    prop_dir = REPO_ROOT / "training/generated/proposals"
    if syn_dir.exists():
        n = len(list(syn_dir.glob("*.png")))
        check("training/generated/synthetic/*.png", "pass" if n > 100 else "warn",
              f"{n} crops" + ("" if n > 100 else " — expected 1000+; regenerate via generate_synthetic.py"))
    else:
        check("training/generated/synthetic/", "warn", "missing — run generate_synthetic.py")
    if prop_dir.exists():
        n = len(list(prop_dir.glob("*.png")))
        check("training/generated/proposals/*.png", "pass" if n > 50 else "warn",
              f"{n} crops" + ("" if n > 50 else " — expected 100s; regenerate via match_boxes_to_labels.py"))
    else:
        check("training/generated/proposals/", "warn", "missing — run match_boxes_to_labels.py")


def check_decisions() -> None:
    section("User reviewed labels (decisions.json)")
    p = REPO_ROOT / "training/generated/decisions.json"
    if not p.exists():
        check("decisions.json", "warn",
              "no user-reviewed real labels — training will use synthetic only. "
              "If you intended to include real reviewed crops, copy decisions.json into training/generated/")
        return
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        check("decisions.json", "fail", f"invalid JSON: {e}")
        return
    if not isinstance(d, dict):
        check("decisions.json", "fail", f"expected dict, got {type(d).__name__}")
        return
    from collections import Counter
    by_state = Counter(v.get("state", "?") for v in d.values())
    n_useful = by_state.get("confirmed", 0) + by_state.get("edited", 0) + by_state.get("noise", 0)
    check("decisions.json", "pass", f"{len(d)} decisions ({dict(by_state)}); {n_useful} useful for training")


def check_train_lists() -> None:
    section("Compiled train/val lists")
    train = REPO_ROOT / "training/generated/train_list.txt"
    val = REPO_ROOT / "training/generated/val_list.txt"
    if not train.exists() or not val.exists():
        check("train_list.txt + val_list.txt", "warn",
              "missing — run `python training/scripts/compile_train_data.py` to compile")
        return
    n_train = sum(1 for _ in train.read_text(encoding="utf-8").splitlines() if _)
    n_val = sum(1 for _ in val.read_text(encoding="utf-8").splitlines() if _)
    check("train_list.txt", "pass", f"{n_train} samples")
    check("val_list.txt", "pass", f"{n_val} samples")
    if n_train < 500:
        check("dataset size", "warn", f"only {n_train} train samples — model may underfit")


# ----- Layer 2: Charset consistency ---------------------------------------------------------

def check_charset_consistency() -> None:
    section("Charset coverage (labels vs ppocr_keys_new.txt)")
    keys_path = REPO_ROOT / "training/source/ppocr_keys_new.txt"
    if not keys_path.exists():
        check("charset", "skip", "ppocr_keys_new.txt missing — see source files check")
        return
    charset = set(c for c in keys_path.read_text(encoding="utf-8").split("\n") if c)

    # Prefer the compiled train/val lists — those are what training actually
    # consumes. compile_train_data.py drops out-of-charset rows, so source
    # manifests can legitimately contain OOV chars while the compiled lists
    # are clean. Fall back to manifests + decisions if lists aren't compiled yet.
    train_list = REPO_ROOT / "training/generated/train_list.txt"
    val_list = REPO_ROOT / "training/generated/val_list.txt"

    out_of_charset: set[str] = set()
    n_labels = 0
    source_label = ""

    if train_list.exists() and val_list.exists():
        source_label = "compiled train/val lists"
        for lst in (train_list, val_list):
            for line in lst.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                _, _, label = line.partition("\t")
                n_labels += 1
                for c in label:
                    if c and c not in charset:
                        out_of_charset.add(c)
    else:
        source_label = "source manifests"
        for manifest_rel in ("training/generated/synthetic_proposals.json",
                             "training/generated/proposals.json"):
            m = REPO_ROOT / manifest_rel
            if not m.exists():
                continue
            try:
                data = json.loads(m.read_text(encoding="utf-8"))
            except Exception:
                continue
            for entry in data:
                label = entry.get("proposed_label", "") or ""
                n_labels += 1
                for c in label:
                    if c and c not in charset:
                        out_of_charset.add(c)

        dec_path = REPO_ROOT / "training/generated/decisions.json"
        if dec_path.exists():
            try:
                for v in json.loads(dec_path.read_text(encoding="utf-8")).values():
                    if v.get("state") not in ("confirmed", "edited"):
                        continue
                    for c in v.get("label", "") or "":
                        if c and c not in charset:
                            out_of_charset.add(c)
            except Exception:
                pass

    if not n_labels:
        check("charset", "warn", "no labels found to validate against")
    elif not out_of_charset:
        check("charset", "pass",
              f"all chars in {n_labels} labels ({source_label}) appear in ppocr_keys_new.txt")
    else:
        sample = ", ".join(repr(c) for c in sorted(out_of_charset)[:10])
        check("charset", "fail",
              f"{len(out_of_charset)} chars are NOT in ppocr_keys_new.txt (in {source_label}; e.g. {sample}). "
              f"Training would crash at CTCLabelEncode. Either remove those samples or add the chars to the charset (which requires retraining the output layer).")


# ----- Layer 3: Runtime ---------------------------------------------------------------------

def check_gpu() -> None:
    section("GPU environment (host)")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.STDOUT,
        ).decode("utf-8", errors="replace").strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        check("nvidia-smi", "fail",
              f"not available — install NVIDIA driver. ({e})")
        return
    if not out:
        check("nvidia-smi", "fail", "no GPUs detected")
        return
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name, cap, mem, drv = parts[:4]
        try:
            cap_f = float(cap)
        except ValueError:
            cap_f = 0
        # sm_120 = 12.0 = Blackwell consumer (RTX 5060/5070/5080/5090). Currently broken.
        if cap_f >= 12.0:
            check(f"GPU: {name}", "fail",
                  f"compute capability {cap} (Blackwell) — Paddle CTC training crashes due to "
                  f"missing sm_120 in bundled THRUST/CUB. Use a non-Blackwell GPU (T4/A10G/L4/V100/A100).")
        elif cap_f < 7.0:
            check(f"GPU: {name}", "warn",
                  f"compute capability {cap} is older than sm_70 — may not be supported by Paddle wheels")
        else:
            check(f"GPU: {name}", "pass", f"sm_{cap.replace('.','')} | {mem} MB VRAM | driver {drv}")


def check_docker() -> None:
    section("Docker / GPU passthrough")
    try:
        v = subprocess.check_output(["docker", "--version"]).decode().strip()
        check("docker CLI", "pass", v)
    except Exception as e:
        check("docker CLI", "fail", f"not on PATH ({e})")
        return
    try:
        info = subprocess.check_output(["docker", "info", "--format", "{{json .Runtimes}}"]).decode().strip()
        if "nvidia" in info:
            check("nvidia container runtime", "pass", "registered")
        else:
            check("nvidia container runtime", "fail",
                  "docker info doesn't list 'nvidia' runtime — install nvidia-container-toolkit")
    except Exception as e:
        check("nvidia container runtime", "fail", f"({e})")


def check_paddle_runtime() -> None:
    section("Paddle runtime (in-container only)")
    try:
        import paddle  # noqa
    except ImportError as e:
        check("import paddle", "fail", f"({e}) — run inside the training container")
        return
    check(f"paddle {paddle.__version__}", "pass", "imported")
    if not paddle.is_compiled_with_cuda():
        check("paddle compiled with CUDA", "fail", "this is a CPU-only build")
        return
    n = paddle.device.cuda.device_count()
    if n == 0:
        check("GPU device count", "fail", "0 — Paddle can't see any GPU")
        return
    check("GPU device count", "pass", f"{n}")
    name = paddle.device.cuda.get_device_name(0)
    check("GPU name (paddle)", "pass", name)


def smoke_test_training() -> None:
    """The CRITICAL test: run 1 training iteration to catch THRUST/CUB sm_xxx issues
    that paddle.utils.run_check() does NOT detect."""
    section("Training smoke test (1 iteration — catches THRUST/CUB issues)")
    yml = REPO_ROOT / "configs/rec/multi_language/rec_new_finetune.yml"
    train_list = REPO_ROOT / "training/generated/train_list.txt"
    if not yml.exists() or not train_list.exists():
        check("smoke training", "skip", "config or train_list missing — earlier checks should have flagged this")
        return
    # Override epoch_num=1 so the training loop completes after one batch.
    cmd = [
        sys.executable, "tools/train.py",
        "-c", str(yml),
        "-o", "Global.epoch_num=1", "Global.print_batch_step=1",
              "Global.eval_batch_step=[0,9999999]",
    ]
    print(f"  running: {' '.join(cmd)}")
    try:
        proc = subprocess.run(
            cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        check("smoke training", "fail", "timed out after 10 min — check log for hangs")
        return

    combined = (proc.stdout or "") + (proc.stderr or "")
    # Specific failure modes we've seen:
    if "not compiled for SM" in combined or "thrust::system_error" in combined:
        check("smoke training", "fail",
              "THRUST/CUB error: this Paddle build doesn't have kernels for the host GPU. "
              "Switch to a different GPU (or rebuild Paddle from source with the right CUDA arch).")
        return
    if "CUDA error 209" in combined:
        check("smoke training", "fail", "CUDA error 209 (no kernel image for device) — same root cause")
        return
    if "CUDA out of memory" in combined or "OOM" in combined:
        check("smoke training", "fail",
              "OOM at first iteration — reduce Train.loader.batch_size_per_card in the YAML")
        return
    if proc.returncode != 0:
        tail = "\n".join(combined.splitlines()[-25:])
        check("smoke training", "fail", f"exit {proc.returncode}. Tail:\n{tail}")
        return
    check("smoke training", "pass", "1 iteration completed without error")


# ----- Main ---------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Verify rec_new training environment.")
    ap.add_argument("--in-container", action="store_true",
                    help="Also run Paddle runtime + 1-iter training smoke test (requires paddle import).")
    ap.add_argument("--skip-smoke", action="store_true",
                    help="Skip the slowest check (1-iter training, ~3-5 min). Only meaningful with --in-container.")
    args = ap.parse_args()

    print(f"{CYAN}rec_new training environment verifier{END}")
    print(f"  repo root: {REPO_ROOT}")

    check_source_files()
    check_generated_files()
    check_decisions()
    check_train_lists()
    check_charset_consistency()
    check_gpu()
    if not args.in_container:
        # docker CLI/runtime check is a host concern; the training image deliberately
        # doesn't ship the docker client. Running this check inside the container always
        # fails and the failure is meaningless — skip it there.
        check_docker()

    if args.in_container:
        check_paddle_runtime()
        if not args.skip_smoke:
            smoke_test_training()

    # Summary
    print(f"\n{CYAN}== Summary =={END}")
    fails = [c for c in CHECKS if c[1] == "fail"]
    warns = [c for c in CHECKS if c[1] == "warn"]
    passes = [c for c in CHECKS if c[1] == "pass"]
    skips = [c for c in CHECKS if c[1] == "skip"]
    print(f"  {GREEN}{len(passes)} pass{END}, {YELLOW}{len(warns)} warn{END}, "
          f"{RED}{len(fails)} fail{END}, {len(skips)} skip")
    if fails:
        print(f"\n{RED}FAILURES (must fix before training):{END}")
        for n, _, m in fails:
            print(f"  {RED}✗{END} {n} — {m}")
    if warns:
        print(f"\n{YELLOW}WARNINGS (training may still work):{END}")
        for n, _, m in warns:
            print(f"  {YELLOW}!{END} {n} — {m}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
