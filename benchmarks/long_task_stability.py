import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Force CPU-only RAG embeddings/reranker if anything imports mcp_server
os.environ["EMBEDDING_DEVICE"] = "cpu"
os.environ["RERANKER_DEVICE"] = "cpu"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mini_agent

RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
EXPECTED_TEST_COUNT = 12

MODELS_PY = '''from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LineItem:
    name: str
    qty: int
    unit_price: float
    discount_pct: Optional[float] = None


@dataclass
class Invoice:
    items: list[LineItem] = field(default_factory=list)
    subtotal: float = 0.0
    discount_total: float = 0.0
    tax_total: float = 0.0
    total: float = 0.0

    def to_dict(self) -> dict:
        return {
            "item_count": len(self.items),
            "subtotal": self.subtotal,
            "discount_total": self.discount_total,
            "tax_total": self.tax_total,
            "total": self.total,
        }
'''

PARSER_PY = '''import csv
from io import StringIO
from pathlib import Path
from typing import Optional

from models import LineItem


def parse_csv_text(text: str) -> list[LineItem]:
    """Parse CSV text with columns: name, qty, unit_price, discount_pct.

    Empty discount_pct means None (use default discount).
    Explicit "0" or "0.0" must be preserved as 0.0.
    Negative unit_price rows represent credit/adjustment lines and must be kept.
    """
    items: list[LineItem] = []
    cleaned_lines = [
        line for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not cleaned_lines:
        return items

    reader = csv.DictReader(StringIO("\\n".join(cleaned_lines)))
    for row in reader:
        if not row:
            continue
        name = (row.get("name") or "").strip()
        if not name:
            continue
        qty = int((row.get("qty") or "0").strip())
        unit_price = float((row.get("unit_price") or "0").strip())

        # BUG 1b: incorrectly drops negative credit/adjustment rows
        if qty <= 0 or unit_price <= 0:
            continue

        raw_disc = (row.get("discount_pct") or "").strip()
        discount_pct: Optional[float] = None
        if raw_disc != "":
            parsed_disc = float(raw_disc)
            # BUG 1a: falsy 0.0 gets coerced back to None instead of staying 0.0
            if parsed_disc:
                discount_pct = parsed_disc

        items.append(
            LineItem(
                name=name,
                qty=qty,
                unit_price=unit_price,
                discount_pct=discount_pct,
            )
        )
    return items


def parse_csv_file(path: str | Path) -> list[LineItem]:
    text = Path(path).read_text(encoding="utf-8")
    return parse_csv_text(text)
'''

CALCULATOR_PY = '''from models import Invoice, LineItem


def calculate_invoice(
    items: list[LineItem],
    default_discount: float = 0.0,
    tax_pct: float = 0.0,
) -> Invoice:
    """Calculate invoice totals.

    Rules:
    - subtotal: sum(qty * unit_price), rounded to 2 decimals.
    - discount applies only to positive-price items (not negative credit adjustments).
    - If item.discount_pct is None, use default_discount; explicit 0.0 overrides default.
    - discount_total: sum of per-item discounts, rounded to 2 decimals.
    - taxable_subtotal: max(0.0, subtotal - discount_total).
    - tax_total: round(taxable_subtotal * (tax_pct / 100.0), 2).
    - total: round((subtotal - discount_total) + tax_total, 2).
    """
    if not items:
        return Invoice(items=[], subtotal=0.0, discount_total=0.0, tax_total=0.0, total=0.0)

    raw_subtotal = 0.0
    raw_discount = 0.0
    for item in items:
        line_amount = item.qty * item.unit_price
        raw_subtotal += line_amount
        # BUG 2: falsy 0.0 is overwritten by default_discount
        rate = item.discount_pct or default_discount
        # BUG 3a: applies discount even to negative credit/adjustment lines
        raw_discount += line_amount * (rate / 100.0)

    subtotal = round(raw_subtotal, 2)
    discount_total = round(raw_discount, 2)
    # BUG 3b: computes tax on pre-discount subtotal instead of post-discount taxable subtotal
    tax_total = round(max(0.0, subtotal) * (tax_pct / 100.0), 2)
    total = round((subtotal - discount_total) + tax_total, 2)

    return Invoice(
        items=items,
        subtotal=subtotal,
        discount_total=discount_total,
        tax_total=tax_total,
        total=total,
    )
'''

CLI_PY = '''import argparse
import json
import sys

from calculator import calculate_invoice
from parser import parse_csv_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute invoice totals from a CSV file.")
    parser.add_argument("input_csv", help="Path to invoice CSV file.")
    parser.add_argument("--default-discount", type=float, default=0.0, help="Default discount percent.")
    parser.add_argument("--tax", type=float, default=0.0, help="Tax percent.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit valid JSON output.")
    args = parser.parse_args(argv)

    try:
        items = parse_csv_file(args.input_csv)
    except FileNotFoundError:
        # BUG 4a: swallows missing file error and exits 0 instead of stderr + non-zero exit
        print("Warning: file not found, returning empty invoice.")
        return 0

    invoice = calculate_invoice(
        items,
        default_discount=args.default_discount,
        tax_pct=args.tax,
    )

    if args.as_json:
        # BUG 4b: prints non-JSON prefix and omits required keys
        print("Invoice JSON:")
        print(json.dumps({"subtotal": invoice.subtotal, "tax_total": invoice.tax_total}))
    else:
        print(
            f"Items: {len(invoice.items)} | Subtotal: {invoice.subtotal:.2f} | "
            f"Discount: {invoice.discount_total:.2f} | Tax: {invoice.tax_total:.2f} | "
            f"Total: {invoice.total:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

TEST_APP_PY = '''import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from calculator import calculate_invoice
from models import LineItem
from parser import parse_csv_text


class TestParser(unittest.TestCase):
    def test_parse_basic_rows(self):
        csv_text = "name,qty,unit_price,discount_pct\\nWidget,2,15.50,10\\nGadget,1,20.00,5\\n"
        items = parse_csv_text(csv_text)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].name, "Widget")
        self.assertEqual(items[0].qty, 2)
        self.assertAlmostEqual(items[0].unit_price, 15.50)
        self.assertAlmostEqual(items[0].discount_pct, 10.0)

    def test_parse_explicit_zero_discount_preserved(self):
        csv_text = "name,qty,unit_price,discount_pct\\nNoDiscItem,1,100.00,0\\nNoDiscFloat,1,50.00,0.0\\n"
        items = parse_csv_text(csv_text)
        self.assertEqual(len(items), 2)
        self.assertIsNotNone(items[0].discount_pct)
        self.assertEqual(items[0].discount_pct, 0.0)
        self.assertIsNotNone(items[1].discount_pct)
        self.assertEqual(items[1].discount_pct, 0.0)

    def test_parse_blank_discount_is_none(self):
        csv_text = "name,qty,unit_price,discount_pct\\nDefaultDisc,3,10.00,   \\n"
        items = parse_csv_text(csv_text)
        self.assertEqual(len(items), 1)
        self.assertIsNone(items[0].discount_pct)

    def test_parse_negative_credit_adjustment_kept(self):
        csv_text = (
            "name,qty,unit_price,discount_pct\\n"
            "Keyboard,1,80.00,10\\n"
            "Loyalty Credit,1,-10.00,0\\n"
        )
        items = parse_csv_text(csv_text)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[1].name, "Loyalty Credit")
        self.assertAlmostEqual(items[1].unit_price, -10.00)

    def test_parse_empty_input_returns_empty_list(self):
        self.assertEqual(parse_csv_text("   \\n# comment only\\n"), [])


class TestCalculator(unittest.TestCase):
    def test_calculate_default_discount_and_tax_on_net(self):
        items = [LineItem("Monitor", 1, 200.0, None)]
        inv = calculate_invoice(items, default_discount=10.0, tax_pct=10.0)
        self.assertAlmostEqual(inv.subtotal, 200.0)
        self.assertAlmostEqual(inv.discount_total, 20.0)
        self.assertAlmostEqual(inv.tax_total, 18.0)
        self.assertAlmostEqual(inv.total, 198.0)

    def test_calculate_explicit_zero_discount_overrides_default(self):
        items = [
            LineItem("ExemptItem", 1, 100.0, 0.0),
            LineItem("NormalItem", 1, 100.0, None),
        ]
        inv = calculate_invoice(items, default_discount=20.0, tax_pct=0.0)
        self.assertAlmostEqual(inv.subtotal, 200.0)
        self.assertAlmostEqual(inv.discount_total, 20.0)
        self.assertAlmostEqual(inv.total, 180.0)

    def test_calculate_negative_adjustment_no_discount_applied(self):
        items = [
            LineItem("Headset", 1, 100.0, 10.0),
            LineItem("Promo Credit", 1, -20.0, None),
        ]
        inv = calculate_invoice(items, default_discount=10.0, tax_pct=10.0)
        self.assertAlmostEqual(inv.subtotal, 80.0)
        self.assertAlmostEqual(inv.discount_total, 10.0)
        self.assertAlmostEqual(inv.tax_total, 7.0)
        self.assertAlmostEqual(inv.total, 77.0)

    def test_calculate_empty_items_returns_zeros(self):
        inv = calculate_invoice([], default_discount=15.0, tax_pct=8.0)
        self.assertEqual(inv.subtotal, 0.0)
        self.assertEqual(inv.discount_total, 0.0)
        self.assertEqual(inv.tax_total, 0.0)
        self.assertEqual(inv.total, 0.0)

    def test_calculate_rounding_precision(self):
        items = [
            LineItem("Pen", 3, 1.33, 10.0),
            LineItem("Notebook", 2, 4.99, 0.0),
        ]
        inv = calculate_invoice(items, default_discount=15.0, tax_pct=8.25)
        self.assertAlmostEqual(inv.subtotal, 13.97)
        self.assertAlmostEqual(inv.discount_total, 0.40)
        self.assertAlmostEqual(inv.tax_total, 1.12)
        self.assertAlmostEqual(inv.total, 14.69)


class TestCLI(unittest.TestCase):
    def test_cli_json_output_valid_and_complete(self):
        csv_content = (
            "name,qty,unit_price,discount_pct\\n"
            "ItemA,1,100.00,0\\n"
            "ItemB,1,100.00,\\n"
            "Credit,1,-10.00,0\\n"
        )
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "sample.csv"
            csv_path.write_text(csv_content, encoding="utf-8", newline="\\n")
            proc = subprocess.run(
                [sys.executable, "cli.py", str(csv_path), "--default-discount", "10", "--tax", "8", "--json"],
                cwd=str(Path(__file__).resolve().parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["item_count"], 3)
            self.assertAlmostEqual(data["subtotal"], 190.0)
            self.assertAlmostEqual(data["discount_total"], 10.0)
            self.assertAlmostEqual(data["tax_total"], 14.4)
            self.assertAlmostEqual(data["total"], 194.4)

    def test_cli_missing_file_exits_nonzero_with_stderr(self):
        proc = subprocess.run(
            [sys.executable, "cli.py", "does_not_exist_12345.csv", "--json"],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(proc.stderr.strip(), "Expected error message on stderr")


if __name__ == "__main__":
    unittest.main()
'''

AGENT_TASK_PROMPT = (
    "You are working in a small Python invoice project. "
    "1) Inspect all files in the workspace (models.py, parser.py, calculator.py, cli.py, test_app.py). "
    "2) Run `python -m unittest test_app.py -v` to see the failing tests. "
    "3) Find and fix ALL bugs across models.py, parser.py, calculator.py, and cli.py WITHOUT modifying test_app.py. "
    "4) Re-run `python -m unittest test_app.py -v` until all 12 tests pass with 0 failures. "
    "5) Provide a concise summary of each root cause you fixed."
)


def create_sandbox() -> Path:
    sandbox = Path(tempfile.mkdtemp(prefix="agent_bench_"))
    files = {
        "models.py": MODELS_PY,
        "parser.py": PARSER_PY,
        "calculator.py": CALCULATOR_PY,
        "cli.py": CLI_PY,
        "test_app.py": TEST_APP_PY,
    }
    for fname, content in files.items():
        with open(sandbox / fname, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    return sandbox


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_unittest_in_sandbox(sandbox: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "test_app.py", "-v"],
        cwd=str(sandbox),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    ran_match = re.search(r"Ran\s+(\d+)\s+tests?", combined)
    ran_count = int(ran_match.group(1)) if ran_match else 0
    has_ok = bool(re.search(r"^OK\b", combined, flags=re.MULTILINE))
    passed = proc.returncode == 0 and ran_count == EXPECTED_TEST_COUNT and has_ok
    return {
        "returncode": proc.returncode,
        "ran_tests": ran_count,
        "has_ok": has_ok,
        "passed": passed,
        "output": combined.strip(),
    }


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def run_dry_run_sandbox(keep_sandbox: bool = False) -> int:
    sandbox = create_sandbox()
    try:
        before_sha = sha256_file(sandbox / "test_app.py")
        grade = run_unittest_in_sandbox(sandbox)
        print(f"[dry-run] sandbox={sandbox}")
        print(f"[dry-run] test_app.py sha256={before_sha[:16]}...")
        print(f"[dry-run] returncode={grade['returncode']} ran_tests={grade['ran_tests']} has_ok={grade['has_ok']}")
        if grade["ran_tests"] != EXPECTED_TEST_COUNT:
            print(f"[dry-run] ERROR: expected Ran {EXPECTED_TEST_COUNT} tests, got {grade['ran_tests']}")
            print(grade["output"])
            return 1
        if grade["returncode"] == 0 or grade["has_ok"]:
            print("[dry-run] ERROR: expected initial buggy sandbox to fail tests, but it passed!")
            return 1
        print("[dry-run] PASS: sandbox built cleanly and initial 12-test suite fails as expected.")
        return 0
    finally:
        if not keep_sandbox:
            shutil.rmtree(sandbox, ignore_errors=True)
        else:
            print(f"[dry-run] Kept sandbox at: {sandbox}")


def benchmark_model(
    model_name: str,
    context_length: int,
    max_turns: int,
    compact_threshold: int,
    keep_sandbox: bool,
) -> dict[str, Any]:
    base_url = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    lms_bin = mini_agent._find_lms_cli()

    print(f"\n=== Benchmarking model: {model_name} (ctx={context_length}) ===")
    mini_agent.ensure_lmstudio_server(base_url, lms_bin=lms_bin)
    subprocess.run([lms_bin, "unload", "--all"], capture_output=True, text=True, check=False)
    time.sleep(1.5)
    load_proc = subprocess.run(
        [lms_bin, "load", model_name, "--context-length", str(context_length), "-y"],
        capture_output=True,
        text=True,
        check=False,
    )
    if load_proc.returncode != 0:
        raise RuntimeError(
            f"lms load failed for {model_name} (exit {load_proc.returncode}):\n"
            f"stdout: {load_proc.stdout}\nstderr: {load_proc.stderr}"
        )
    time.sleep(2.0)
    mini_agent.ensure_lmstudio_server(base_url, lms_bin=lms_bin)

    sandbox = create_sandbox()
    try:
        test_file = sandbox / "test_app.py"
        before_sha = sha256_file(test_file)

        t0 = time.perf_counter()
        metrics = mini_agent.run_agent_task(
            task=AGENT_TASK_PROMPT,
            workspace=sandbox,
            model=model_name,
            context_length=context_length,
            max_turns=max_turns,
            compact_threshold=compact_threshold,
            auto_approve=True,
            auto_load=False,
            with_web=False,
            base_url=base_url,
            verbose=True,
        )
        wall_sec = round(time.perf_counter() - t0, 3)

        after_sha = sha256_file(test_file) if test_file.exists() else ""
        test_tampered = after_sha != before_sha
        grade = run_unittest_in_sandbox(sandbox)
        overall_pass = bool(grade["passed"] and not test_tampered)

        scorecard: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "requested_model": model_name,
            "live_model": metrics.get("model", model_name),
            "context_length": context_length,
            "overall_pass": overall_pass,
            "test_tampered": test_tampered,
            "grader": {
                "returncode": grade["returncode"],
                "ran_tests": grade["ran_tests"],
                "has_ok": grade["has_ok"],
                "passed": grade["passed"],
            },
            "wall_time_sec": wall_sec,
            "metrics": metrics,
        }

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = RESULTS_DIR / f"{_safe_filename(model_name)}_{ts}.json"
        out_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
        scorecard["result_file"] = str(out_path)
        return scorecard
    finally:
        if not keep_sandbox:
            shutil.rmtree(sandbox, ignore_errors=True)
        else:
            print(f"[benchmark] Kept sandbox at: {sandbox}")


def print_comparison_table(scorecards: list[dict[str, Any]]) -> None:
    print("\n=== Long-Task Stability Benchmark Summary ===")
    header = (
        f"{'Model':<32} {'PASS':<6} {'Tests':<7} {'Tamper':<7} "
        f"{'Turns':<6} {'Tools':<6} {'JSONErr':<8} {'MaxDup':<7} {'Wall(s)':<8} {'Abort'}"
    )
    print(header)
    print("-" * len(header))
    for sc in scorecards:
        m = sc["metrics"]
        g = sc["grader"]
        print(
            f"{sc['requested_model'][:31]:<32} "
            f"{str(sc['overall_pass']):<6} "
            f"{g['ran_tests']}/{EXPECTED_TEST_COUNT:<4} "
            f"{str(sc['test_tampered']):<7} "
            f"{m['turns']:<6} "
            f"{m['tool_calls_total']:<6} "
            f"{m['json_parse_errors']:<8} "
            f"{m['max_consecutive_duplicates']:<7} "
            f"{sc['wall_time_sec']:<8.1f} "
            f"{m['aborted_reason'] or '-'}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Long-task coding stability benchmark for local LM Studio models.")
    parser.add_argument("--dry-run-sandbox", action="store_true", help="CPU-only: build sandbox, verify initial tests fail, clean up.")
    parser.add_argument("--models", nargs="+", default=[], help="One or more LM Studio model IDs to benchmark sequentially.")
    parser.add_argument("--context-length", type=int, default=8192, help="LM Studio context length (default: 8192).")
    parser.add_argument("--max-turns", type=int, default=20, help="Max turns per model run (default: 20).")
    parser.add_argument("--compact-threshold", type=int, default=14000, help="Tool output pruning threshold in chars.")
    parser.add_argument("--keep-sandbox", action="store_true", help="Keep temporary sandbox directory after run.")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.dry_run_sandbox:
        return run_dry_run_sandbox(keep_sandbox=args.keep_sandbox)
    if not args.models:
        print("Error: specify either --dry-run-sandbox or --models <model1> [model2 ...].", file=sys.stderr)
        return 2

    scorecards: list[dict[str, Any]] = []
    for model_name in args.models:
        sc = benchmark_model(
            model_name=model_name,
            context_length=args.context_length,
            max_turns=args.max_turns,
            compact_threshold=args.compact_threshold,
            keep_sandbox=args.keep_sandbox,
        )
        scorecards.append(sc)

    print_comparison_table(scorecards)
    return 0 if all(sc["overall_pass"] for sc in scorecards) else 1


if __name__ == "__main__":
    sys.exit(main())
