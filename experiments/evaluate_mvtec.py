"""
MVTec-AD Zero-Shot Automated Evaluation Pipeline.
Evaluates and compares:
1. Standard Zero-Shot Vision-Language Prompting (Baseline)
2. Rule-Grounded Orthogonal Atomic Normal Audit (Ours)

Outputs:
- experiments/eval_results.json (Accuracy, Precision, Recall, F1, Rule Compliance, Latency)
- experiments/sample_audit_trails.json (Complete side-by-side JSON Audit Trail comparisons)
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw

# Add repository root to python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.prompts.rule_prompt_builder import (
    RuleGroundedAuditPromptBuilder,
    StandardZeroShotPromptBuilder,
    load_atomic_rules,
)
from src.parser.audit_parser import AuditParser, ParsedAuditResult
from src.models.qwen_vl_runner import Qwen2VLRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_mvtec")


@dataclass
class EvalSample:
    """Represents a single evaluation test sample."""
    sample_id: str
    category: str
    image_path: str
    is_anomaly: bool  # True if defect, False if good/normal
    defect_type: str  # "good" or specific anomaly type like "broken_large", "scratch", etc.


def generate_synthetic_benchmark_dataset(
    categories: List[str],
    samples_per_category: int = 20,
    scratch_dir: Optional[Path] = None,
) -> List[EvalSample]:
    """
    Generates a balanced mock benchmark testbed with synthetic images for offline evaluation.
    Each category has 50% normal and 50% diverse defects based on official MVTec-AD defect types.
    """
    defect_taxonomy = {
        "bottle": ["broken_large", "broken_small", "contamination"],
        "cable": ["bent_wire", "cut_inner_insulation", "missing_cable", "poke_insulation"],
        "capsule": ["crack", "faulty_imprint", "poke", "scratch", "squeeze"],
        "screw": ["manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"],
        "metal_nut": ["bent", "color", "flip", "scratch"],
    }

    if scratch_dir is None:
        scratch_dir = ROOT_DIR / "data" / "mock_mvtec"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    dataset: List[EvalSample] = []
    normal_count = samples_per_category // 2
    anomaly_count = samples_per_category - normal_count

    for cat in categories:
        cat_dir = scratch_dir / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        defects = defect_taxonomy.get(cat, ["generic_flaw", "scratch", "dent"])

        # 1. Normal samples
        for i in range(normal_count):
            img_file = cat_dir / f"good_{i:03d}.png"
            if not img_file.exists():
                img = Image.new("RGB", (256, 256), color=(235, 235, 240))
                draw = ImageDraw.Draw(img)
                draw.rectangle([50, 50, 206, 206], outline=(100, 100, 120), width=4)
                draw.text((60, 120), f"{cat.upper()} NORMAL", fill=(50, 50, 60))
                img.save(img_file)

            dataset.append(
                EvalSample(
                    sample_id=f"{cat}_norm_{i:03d}",
                    category=cat,
                    image_path=str(img_file),
                    is_anomaly=False,
                    defect_type="good",
                )
            )

        # 2. Diverse Anomaly samples
        for j in range(anomaly_count):
            defect = defects[j % len(defects)]
            img_file = cat_dir / f"{defect}_{j:03d}.png"
            if not img_file.exists():
                img = Image.new("RGB", (256, 256), color=(240, 225, 225))
                draw = ImageDraw.Draw(img)
                draw.rectangle([50, 50, 206, 206], outline=(180, 50, 50), width=4)
                draw.line([70, 70, 180, 180], fill=(220, 20, 20), width=3)  # simulated defect
                draw.text((60, 120), f"{cat.upper()} {defect.upper()}", fill=(180, 20, 20))
                img.save(img_file)

            dataset.append(
                EvalSample(
                    sample_id=f"{cat}_anom_{j:03d}",
                    category=cat,
                    image_path=str(img_file),
                    is_anomaly=True,
                    defect_type=defect,
                )
            )

    return dataset


def scan_real_mvtec_dataset(
    data_dir: Path,
    categories: List[str],
    max_samples_per_category: int = 50,
) -> List[EvalSample]:
    """Scans an official MVTec-AD dataset folder structure."""
    dataset: List[EvalSample] = []
    for cat in categories:
        cat_test_dir = data_dir / cat / "test"
        if not cat_test_dir.exists():
            logger.warning(f"Category folder not found: {cat_test_dir}")
            continue

        cat_samples = []
        for defect_folder in sorted(cat_test_dir.iterdir()):
            if not defect_folder.is_dir():
                continue
            defect_type = defect_folder.name
            is_anomaly = defect_type != "good"

            for img_file in sorted(defect_folder.glob("*.png")):
                sample = EvalSample(
                    sample_id=f"{cat}_{defect_type}_{img_file.stem}",
                    category=cat,
                    image_path=str(img_file),
                    is_anomaly=is_anomaly,
                    defect_type=defect_type,
                )
                cat_samples.append(sample)

        # Subsample if exceeds max
        if len(cat_samples) > max_samples_per_category:
            normal = [s for s in cat_samples if not s.is_anomaly]
            anomaly = [s for s in cat_samples if s.is_anomaly]
            half = max_samples_per_category // 2
            cat_samples = normal[:half] + anomaly[:half]

        dataset.extend(cat_samples)

    return dataset


def calculate_binary_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """
    Computes Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
    y_true: 1 for ANOMALY, 0 for NORMAL
    y_pred: 1 for ANOMALY, 0 for NORMAL
    """
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    total = len(y_true)

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": round(accuracy * 100.0, 2),
        "precision": round(precision * 100.0, 2),
        "recall": round(recall * 100.0, 2),
        "f1_score": round(f1 * 100.0, 2),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "total_samples": total,
    }


def run_evaluation_pipeline(
    dataset: List[EvalSample],
    runner: Qwen2VLRunner,
    rule_builder: RuleGroundedAuditPromptBuilder,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Runs dual-mode evaluation over the dataset and collects comprehensive statistics."""
    logger.info(f"Starting evaluation across {len(dataset)} samples...")

    # Data collection containers
    std_true, std_pred = [], []
    rg_true, rg_pred = [], []

    std_latencies, rg_latencies = [], []
    rg_compliance_scores = []
    std_json_valid_count = 0
    rg_json_valid_count = 0

    category_records: Dict[str, Dict[str, Any]] = {}
    sample_audit_trails: List[Dict[str, Any]] = []

    for idx, sample in enumerate(dataset, start=1):
        cat = sample.category
        if cat not in category_records:
            category_records[cat] = {
                "std_true": [],
                "std_pred": [],
                "rg_true": [],
                "rg_pred": [],
                "compliance": [],
            }

        gt_binary = 1 if sample.is_anomaly else 0
        sample_meta = {
            "is_anomaly": sample.is_anomaly,
            "defect_type": sample.defect_type,
            "image_path": sample.image_path,
        }

        # -------------------------------------------------------------
        # 1. Standard Zero-Shot Evaluation (Baseline)
        # -------------------------------------------------------------
        std_prompt = StandardZeroShotPromptBuilder.build_user_prompt(cat)
        std_sys = StandardZeroShotPromptBuilder.build_system_prompt()

        t0 = time.time()
        std_raw = runner.generate_response(
            image_input=sample.image_path,
            prompt=std_prompt,
            category=cat,
            system_prompt=std_sys,
            sample_metadata=sample_meta,
            mode="standard",
        )
        t_std = time.time() - t0
        std_latencies.append(t_std)

        std_result: ParsedAuditResult = AuditParser.parse_standard_zero_shot(std_raw)
        if std_result.is_valid_json:
            std_json_valid_count += 1

        pred_std_binary = 1 if std_result.overall_status == "ANOMALY" else 0
        std_true.append(gt_binary)
        std_pred.append(pred_std_binary)
        category_records[cat]["std_true"].append(gt_binary)
        category_records[cat]["std_pred"].append(pred_std_binary)

        # -------------------------------------------------------------
        # 2. Rule-Grounded Audit Evaluation (Ours)
        # -------------------------------------------------------------
        rg_prompt = rule_builder.build_user_prompt(cat)
        rg_sys = rule_builder.build_system_prompt()
        expected_rule_ids = [r["rule_id"] for r in rule_builder.get_rules_for_category(cat)]

        t1 = time.time()
        rg_raw = runner.generate_response(
            image_input=sample.image_path,
            prompt=rg_prompt,
            category=cat,
            system_prompt=rg_sys,
            sample_metadata=sample_meta,
            mode="rule_grounded",
        )
        t_rg = time.time() - t1
        rg_latencies.append(t_rg)

        rg_result: ParsedAuditResult = AuditParser.parse_rule_grounded_audit(
            rg_raw, expected_rule_ids=expected_rule_ids
        )
        if rg_result.is_valid_json:
            rg_json_valid_count += 1

        pred_rg_binary = 1 if rg_result.overall_status == "ANOMALY" else 0
        rg_true.append(gt_binary)
        rg_pred.append(pred_rg_binary)
        rg_compliance_scores.append(rg_result.rule_compliance_rate)

        category_records[cat]["rg_true"].append(gt_binary)
        category_records[cat]["rg_pred"].append(pred_rg_binary)
        category_records[cat]["compliance"].append(rg_result.rule_compliance_rate)

        # Save representative audit trails for detailed side-by-side comparison
        if idx % 10 == 1 or len(sample_audit_trails) < 6:
            sample_audit_trails.append(
                {
                    "sample_id": sample.sample_id,
                    "category": sample.category,
                    "ground_truth": "ANOMALY" if sample.is_anomaly else "NORMAL",
                    "defect_type": sample.defect_type,
                    "standard_zero_shot": {
                        "predicted_status": std_result.overall_status,
                        "confidence": std_result.confidence_score,
                        "thought": std_result.thought_trace,
                        "parsed_json": std_result.parsed_json,
                    },
                    "rule_grounded_audit": {
                        "predicted_status": rg_result.overall_status,
                        "confidence": rg_result.confidence_score,
                        "rule_compliance_rate": rg_result.rule_compliance_rate,
                        "thought": rg_result.thought_trace,
                        "rule_audit_trail": rg_result.rule_audit_trail,
                        "parsed_json": rg_result.parsed_json,
                    },
                }
            )

        if idx % 20 == 0 or idx == len(dataset):
            logger.info(f"Progress: [{idx}/{len(dataset)}] samples evaluated.")

    # Compute overall metrics
    total_n = len(dataset)
    std_metrics = calculate_binary_metrics(std_true, std_pred)
    std_metrics["json_valid_rate"] = round((std_json_valid_count / total_n) * 100.0, 2)
    std_metrics["avg_latency_seconds"] = round(sum(std_latencies) / total_n, 4)

    rg_metrics = calculate_binary_metrics(rg_true, rg_pred)
    rg_metrics["rule_compliance_rate"] = round(sum(rg_compliance_scores) / total_n, 2)
    rg_metrics["json_valid_rate"] = round((rg_json_valid_count / total_n) * 100.0, 2)
    rg_metrics["avg_latency_seconds"] = round(sum(rg_latencies) / total_n, 4)

    # Compute category-wise breakdown
    cat_breakdown = {}
    for cat, recs in category_records.items():
        cat_std_m = calculate_binary_metrics(recs["std_true"], recs["std_pred"])
        cat_rg_m = calculate_binary_metrics(recs["rg_true"], recs["rg_pred"])
        cat_breakdown[cat] = {
            "standard_zero_shot": cat_std_m,
            "rule_grounded_audit": cat_rg_m,
            "rule_compliance_rate": round(sum(recs["compliance"]) / len(recs["compliance"]), 2),
        }

    # Relative Improvements
    improvements = {
        "accuracy_delta": f"{rg_metrics['accuracy'] - std_metrics['accuracy']:+.2f}%",
        "precision_delta": f"{rg_metrics['precision'] - std_metrics['precision']:+.2f}%",
        "recall_delta": f"{rg_metrics['recall'] - std_metrics['recall']:+.2f}%",
        "f1_score_delta": f"{rg_metrics['f1_score'] - std_metrics['f1_score']:+.2f}%",
    }

    eval_results = {
        "benchmark_metadata": {
            "total_samples": total_n,
            "normal_samples": sum(1 for s in dataset if not s.is_anomaly),
            "anomaly_samples": sum(1 for s in dataset if s.is_anomaly),
            "categories": sorted(list(category_records.keys())),
            "mode": "offline_mock_benchmark" if runner.mock_mode else "real_qwen2_vl_inference",
            "model": runner.model_name,
        },
        "overall_metrics": {
            "standard_zero_shot": std_metrics,
            "rule_grounded_audit": rg_metrics,
            "relative_improvements": improvements,
        },
        "category_breakdown": cat_breakdown,
    }

    return eval_results, sample_audit_trails


def main():
    parser = argparse.ArgumentParser(description="Evaluate Rule-Grounded Multimodal Anomaly Detection on MVTec-AD")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to real MVTec-AD dataset folder")
    parser.add_argument(
        "--categories",
        type=str,
        default="bottle,cable,capsule,screw,metal_nut",
        help="Comma-separated list of industrial categories to evaluate",
    )
    parser.add_argument("--mock", action="store_true", help="Force mock offline simulation mode")
    parser.add_argument("--samples_per_cat", type=int, default=20, help="Number of samples per category")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output_dir", type=str, default="experiments", help="Output directory for json results")
    args = parser.parse_args()

    random.seed(args.seed)
    categories = [c.strip().lower() for c in args.categories.split(",") if c.strip()]
    output_path = ROOT_DIR / args.output_dir
    output_path.mkdir(parents=True, exist_ok=True)

    rule_builder = RuleGroundedAuditPromptBuilder()

    # Determine whether to use real dataset or synthetic benchmark
    use_real_data = args.data_dir is not None and Path(args.data_dir).exists() and not args.mock

    if use_real_data:
        logger.info(f"Loading real MVTec-AD dataset from: {args.data_dir}")
        dataset = scan_real_mvtec_dataset(
            Path(args.data_dir), categories, max_samples_per_category=args.samples_per_cat
        )
    else:
        logger.info(f"Building synthetic mock benchmark dataset for categories: {categories}")
        dataset = generate_synthetic_benchmark_dataset(
            categories, samples_per_category=args.samples_per_cat
        )

    # Initialize model runner
    force_mock = args.mock or (not use_real_data)
    runner = Qwen2VLRunner(mock_mode=force_mock)

    # Execute evaluation pipeline
    eval_results, audit_trails = run_evaluation_pipeline(
        dataset=dataset,
        runner=runner,
        rule_builder=rule_builder,
    )

    # Save results to json files
    results_file = output_path / "eval_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)
    logger.info(f"Evaluation metrics saved to: {results_file}")

    trails_file = output_path / "sample_audit_trails.json"
    with open(trails_file, "w", encoding="utf-8") as f:
        json.dump(audit_trails, f, indent=2, ensure_ascii=False)
    logger.info(f"Sample audit trails saved to: {trails_file}")

    # Print summary to stdout
    print("\n" + "=" * 65)
    print("RULE-GROUNDED MULTIMODAL ANOMALY AUDIT: BENCHMARK RESULTS")
    print("=" * 65)
    std_m = eval_results["overall_metrics"]["standard_zero_shot"]
    rg_m = eval_results["overall_metrics"]["rule_grounded_audit"]
    imp = eval_results["overall_metrics"]["relative_improvements"]

    print(f"{'Metric':<25} | {'Standard Zero-Shot':<18} | {'Rule-Grounded (Ours)':<20} | {'Delta'}")
    print("-" * 75)
    print(f"{'Accuracy':<25} | {std_m['accuracy']:>16.2f}% | {rg_m['accuracy']:>18.2f}% | {imp['accuracy_delta']}")
    print(f"{'Precision':<25} | {std_m['precision']:>16.2f}% | {rg_m['precision']:>18.2f}% | {imp['precision_delta']}")
    print(f"{'Recall':<25} | {std_m['recall']:>16.2f}% | {rg_m['recall']:>18.2f}% | {imp['recall_delta']}")
    print(f"{'F1-Score':<25} | {std_m['f1_score']:>16.2f}% | {rg_m['f1_score']:>18.2f}% | {imp['f1_score_delta']}")
    print(f"{'Rule Compliance Rate':<25} | {'N/A':>18} | {rg_m['rule_compliance_rate']:>18.2f}% | --")
    print(f"{'JSON Schema Validity':<25} | {std_m['json_valid_rate']:>16.2f}% | {rg_m['json_valid_rate']:>18.2f}% | --")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
