"""
Unit and Integration Tests for Rule-Grounded-MLLM-Anomaly.
Covers:
1. Rule configuration loading & schema verification
2. Prompt builders (Standard Zero-Shot & Rule-Grounded)
3. Audit Parser resilience, thought extraction & JSON repair
4. Rule Compliance Rate & logical consistency checks
5. Qwen2-VL Mock Runner end-to-end integration
"""

import json
import pytest
from pathlib import Path

from src.prompts.rule_prompt_builder import (
    RuleGroundedAuditPromptBuilder,
    StandardZeroShotPromptBuilder,
    load_atomic_rules,
)
from src.parser.audit_parser import (
    AuditParser,
    compute_rule_compliance,
)
from src.models.qwen_vl_runner import Qwen2VLRunner


# ---------------------------------------------------------------------------
# 1. Configuration & Rules Tests
# ---------------------------------------------------------------------------

def test_load_atomic_rules():
    categories = load_atomic_rules()
    expected_cats = {"bottle", "cable", "capsule", "screw", "metal_nut"}
    assert expected_cats.issubset(set(categories.keys())), "Missing standard MVTec-AD categories in config."

    for cat_name, cat_data in categories.items():
        assert "rules" in cat_data, f"Category '{cat_name}' missing 'rules' section."
        rules = cat_data["rules"]
        assert len(rules) >= 3, f"Category '{cat_name}' must have at least 3 orthogonal rules."

        rule_ids = set()
        for r in rules:
            assert "rule_id" in r and r["rule_id"], "Missing rule_id."
            assert "check_dimension" in r and r["check_dimension"], "Missing check_dimension."
            assert "normal_criterion" in r and r["normal_criterion"], "Missing normal_criterion."
            assert r["rule_id"] not in rule_ids, f"Duplicate rule_id {r['rule_id']} in category {cat_name}."
            rule_ids.add(r["rule_id"])


# ---------------------------------------------------------------------------
# 2. Prompt Builder Tests
# ---------------------------------------------------------------------------

def test_standard_zero_shot_prompt():
    prompt = StandardZeroShotPromptBuilder.build_user_prompt("bottle")
    assert "bottle" in prompt
    assert "<thought>" in prompt
    assert "overall_status" in prompt
    assert "```json" in prompt


def test_rule_grounded_audit_prompt():
    builder = RuleGroundedAuditPromptBuilder()
    prompt = builder.build_user_prompt("bottle")

    assert "BOT-GEO-01" in prompt
    assert "BOT-SUR-02" in prompt
    assert "BOT-CON-03" in prompt
    assert "ATOMIC NORMAL RULES CHECKLIST" in prompt
    assert "rule_audit_trail" in prompt
    assert "<thought>" in prompt


def test_invalid_category_prompt():
    builder = RuleGroundedAuditPromptBuilder()
    with pytest.raises(KeyError):
        builder.build_user_prompt("non_existent_category_xyz")


# ---------------------------------------------------------------------------
# 3. Audit Parser & Fault Tolerance Tests
# ---------------------------------------------------------------------------

def test_parser_well_formed_rule_grounded():
    sample_output = """
    <thought>
    Checking bottle integrity.
    -> Rule BOT-GEO-01: Geometry is intact. PASS.
    -> Rule BOT-SUR-02: Surface has a scratch on the side. FAIL.
    -> Rule BOT-CON-03: No contamination. PASS.
    Overall conclusion: Anomaly detected due to surface scratch.
    </thought>

    ```json
    {
      "category": "bottle",
      "overall_status": "ANOMALY",
      "confidence_score": 0.94,
      "rule_audit_trail": [
        {
          "rule_id": "BOT-GEO-01",
          "check_dimension": "幾何與結構完整性",
          "status": "PASS",
          "finding": "Geometry is uniform and symmetrical.",
          "anomaly_region": "None",
          "severity": "None"
        },
        {
          "rule_id": "BOT-SUR-02",
          "check_dimension": "表面紋理與光潔度",
          "status": "FAIL",
          "finding": "Localized scratch detected.",
          "anomaly_region": "Mid-body lateral surface",
          "severity": "Medium"
        },
        {
          "rule_id": "BOT-CON-03",
          "check_dimension": "異物污染與純淨度",
          "status": "PASS",
          "finding": "Clear without dust or foreign liquids.",
          "anomaly_region": "None",
          "severity": "None"
        }
      ],
      "conclusion_summary": "Sample failed on BOT-SUR-02 with scratch."
    }
    ```
    """
    expected_rules = ["BOT-GEO-01", "BOT-SUR-02", "BOT-CON-03"]
    result = AuditParser.parse_rule_grounded_audit(sample_output, expected_rule_ids=expected_rules)

    assert result.is_valid_json is True
    assert result.overall_status == "ANOMALY"
    assert result.confidence_score == 0.94
    assert len(result.rule_audit_trail) == 3
    assert result.rule_compliance_rate == 100.0
    assert result.is_logically_consistent is True
    assert "scratch on the side" in result.thought_trace


def test_parser_trailing_comma_and_missing_tags_tolerance():
    # LLMs frequently output trailing commas and forget closing </thought>
    dirty_output = """
    <thought>
    Analyzing cable insulation. No cut detected. All wires intact.
    ```json
    {
      "category": "cable",
      "overall_status": "NORMAL",
      "confidence_score": 0.96,
      "rule_audit_trail": [
        {
          "rule_id": "CAB-INS-01",
          "check_dimension": "絕緣層完整性",
          "status": "PASS",
          "finding": "Insulation intact.",
          "anomaly_region": "None",
          "severity": "None",
        },
      ],
      "conclusion_summary": "All normal.",
    }
    ```
    """
    result = AuditParser.parse_rule_grounded_audit(dirty_output, expected_rule_ids=["CAB-INS-01"])

    assert result.is_valid_json is True
    assert result.overall_status == "NORMAL"
    assert result.confidence_score == 0.96
    assert len(result.rule_audit_trail) == 1
    assert "Analyzing cable" in result.thought_trace


def test_rule_compliance_calculation():
    evaluated = ["BOT-GEO-01", "BOT-SUR-02"]
    expected = ["BOT-GEO-01", "BOT-SUR-02", "BOT-CON-03"]

    rate, missing, unexpected = compute_rule_compliance(evaluated, expected)
    assert round(rate, 1) == 66.7
    assert missing == ["BOT-CON-03"]
    assert unexpected == []


def test_logical_consistency_violation():
    # A case where rule failed, but model wrote overall_status: NORMAL
    inconsistent_output = """
    <thought>Found a big hole.</thought>
    ```json
    {
      "category": "bottle",
      "overall_status": "NORMAL",
      "confidence_score": 0.90,
      "rule_audit_trail": [
        {
          "rule_id": "BOT-GEO-01",
          "check_dimension": "幾何",
          "status": "FAIL",
          "finding": "Big hole broken on top.",
          "anomaly_region": "Top",
          "severity": "High"
        }
      ],
      "conclusion_summary": "Passed inspection."
    }
    ```
    """
    result = AuditParser.parse_rule_grounded_audit(inconsistent_output)
    assert result.is_logically_consistent is False
    assert any("Logical Conflict" in err for err in result.parse_errors)


# ---------------------------------------------------------------------------
# 4. Qwen2-VL Mock Runner Integration Tests
# ---------------------------------------------------------------------------

def test_qwen_runner_mock_rule_grounded_normal():
    runner = Qwen2VLRunner(mock_mode=True)
    raw = runner.generate_response(
        image_input="dummy_path.png",
        prompt="Audit this bottle.",
        category="bottle",
        sample_metadata={"is_anomaly": False, "defect_type": "good"},
        mode="rule_grounded",
    )

    expected = ["BOT-GEO-01", "BOT-SUR-02", "BOT-CON-03"]
    result = AuditParser.parse_rule_grounded_audit(raw, expected_rule_ids=expected)

    assert result.is_valid_json is True
    assert result.overall_status == "NORMAL"
    assert result.rule_compliance_rate == 100.0
    assert all(item["status"] == "PASS" for item in result.rule_audit_trail)


def test_qwen_runner_mock_rule_grounded_anomaly():
    runner = Qwen2VLRunner(mock_mode=True)
    raw = runner.generate_response(
        image_input="dummy_path.png",
        prompt="Audit this screw.",
        category="screw",
        sample_metadata={"is_anomaly": True, "defect_type": "thread_damage"},
        mode="rule_grounded",
    )

    expected = ["SCR-THD-01", "SCR-HED-02", "SCR-SUR-03"]
    result = AuditParser.parse_rule_grounded_audit(raw, expected_rule_ids=expected)

    assert result.is_valid_json is True
    assert result.overall_status == "ANOMALY"
    assert result.rule_compliance_rate == 100.0
    assert any(item["status"] == "FAIL" for item in result.rule_audit_trail)


def test_qwen_runner_mock_standard_mode():
    runner = Qwen2VLRunner(mock_mode=True)
    raw = runner.generate_response(
        image_input="dummy_path.png",
        prompt="Inspect bottle.",
        category="bottle",
        sample_metadata={"is_anomaly": False, "defect_type": "good"},
        mode="standard",
    )

    result = AuditParser.parse_standard_zero_shot(raw)
    assert result.overall_status in ["NORMAL", "ANOMALY"]
    assert result.is_valid_json is True
