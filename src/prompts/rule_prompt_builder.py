"""
Rule Prompt Builder for Rule-Grounded Multimodal Anomaly Reasoning.
Provides:
1. StandardZeroShotPromptBuilder (Baseline standard prompt)
2. RuleGroundedAuditPromptBuilder (Incorporate orthogonal atomic normal rules)
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


def find_default_config_path() -> Path:
    """Locate the default atomic_rules.yaml file."""
    current_file = Path(__file__).resolve()
    # Check project_root/configs/atomic_rules.yaml
    project_root = current_file.parent.parent.parent
    candidate = project_root / "configs" / "atomic_rules.yaml"
    if candidate.exists():
        return candidate
    # Fallback to local relative path
    alt = Path("configs/atomic_rules.yaml")
    if alt.exists():
        return alt.resolve()
    return candidate


def load_atomic_rules(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load atomic normal rules from the specified YAML file."""
    path = Path(config_path) if config_path else find_default_config_path()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data or "categories" not in data:
        raise ValueError(f"Invalid format in rules config file: {path}")

    return data["categories"]


class StandardZeroShotPromptBuilder:
    """Builds standard zero-shot anomaly detection prompts without explicit rule guidance."""

    @staticmethod
    def build_system_prompt() -> str:
        return (
            "You are an expert visual quality inspection AI for industrial manufacturing. "
            "Analyze the given image carefully and determine whether the object is normal or contains any defect."
        )

    @staticmethod
    def build_user_prompt(category: str) -> str:
        return (
            f"You are inspecting an industrial object belonging to the category: '{category}'.\n\n"
            "Examine this image carefully. Your task is to detect whether this object is completely NORMAL or has an ANOMALY (defect/flaw).\n\n"
            "First, output your step-by-step reasoning analysis inside <thought>...</thought> tags.\n"
            "Then, provide your final verdict in strict JSON format with the following schema:\n"
            "```json\n"
            "{\n"
            f'  "category": "{category}",\n'
            '  "overall_status": "NORMAL" or "ANOMALY",\n'
            '  "confidence_score": <float between 0.0 and 1.0>,\n'
            '  "anomaly_description": "<description of defect if ANOMALY, or \\"None\\" if NORMAL>",\n'
            '  "conclusion_summary": "<brief summary of final judgment>"\n'
            "}\n"
            "```\n"
            "Do not include any conversational filler outside the <thought> tags and ```json block."
        )


class RuleGroundedAuditPromptBuilder:
    """
    Builds Rule-Grounded Audit prompts that enforce:
    1. Orthogonal Atomic Normal Rules verification.
    2. Step-by-step CoT audit in <thought> tags.
    3. Strict structured JSON audit trail.
    """

    def __init__(self, config_path: Optional[str] = None):
        self.categories_rules = load_atomic_rules(config_path)

    def get_available_categories(self) -> List[str]:
        return list(self.categories_rules.keys())

    def get_rules_for_category(self, category: str) -> List[Dict[str, Any]]:
        norm_cat = category.lower().strip()
        if norm_cat not in self.categories_rules:
            raise KeyError(
                f"Category '{category}' not found in atomic rules. "
                f"Available categories: {list(self.categories_rules.keys())}"
            )
        return self.categories_rules[norm_cat].get("rules", [])

    def get_category_display_name(self, category: str) -> str:
        norm_cat = category.lower().strip()
        if norm_cat in self.categories_rules:
            return self.categories_rules[norm_cat].get("display_name", category)
        return category

    def build_system_prompt(self) -> str:
        return (
            "You are a Senior Precision Metrology & Industrial Quality Auditor. "
            "Your decisions must strictly adhere to the provided Orthogonal Atomic Normal Rules. "
            "You must perform a systematic rule-by-rule audit, avoid subjective bias, "
            "and output full verifiable audit trails."
        )

    def build_user_prompt(self, category: str) -> str:
        norm_cat = category.lower().strip()
        rules = self.get_rules_for_category(norm_cat)
        display_name = self.get_category_display_name(norm_cat)

        # Format rules into clear numbered checklist
        rules_text_list = []
        for idx, r in enumerate(rules, start=1):
            rule_entry = (
                f"{idx}. [{r['rule_id']}] {r['check_dimension']}\n"
                f"   - Normal Standard: {r['normal_criterion']}\n"
                f"   - Violation Severity: {r.get('severity_if_failed', 'Medium')}"
            )
            rules_text_list.append(rule_entry)
        rules_formatted = "\n\n".join(rules_text_list)

        prompt = (
            f"=== INDUSTRIAL QUALITY INSPECTION AUDIT: {display_name.upper()} ===\n\n"
            f"You are conducting a strict zero-shot quality audit for category: '{norm_cat}'.\n"
            "Below are the verified ORTHOGONAL ATOMIC NORMAL RULES. An object is considered 'NORMAL' "
            "IF AND ONLY IF it simultaneously satisfies ALL of the following rules without exception.\n"
            "If ANY rule fails, the overall status MUST be classified as 'ANOMALY'.\n\n"
            "--- [ATOMIC NORMAL RULES CHECKLIST] ---\n"
            f"{rules_formatted}\n"
            "---------------------------------------\n\n"
            "=== MANDATORY TWO-PHASE REASONING PROTOCOL ===\n\n"
            "Phase 1: <thought> Chain-of-Thought Audit Trail </thought>\n"
            "Inside <thought>...</thought> tags, perform a rigorous point-by-point inspection:\n"
            "- Explicitly review Rule 1 by rule_id: describe what visual cues are observed, compare against the Normal Standard, and state PASS or FAIL.\n"
            "- Repeat for Rule 2, Rule 3, etc. until every rule has been individually evaluated.\n"
            "- Synthesize whether any failure was detected.\n\n"
            "Phase 2: Strict Structured JSON Output\n"
            "Immediately following the </thought> closing tag, output ONLY a single valid JSON block enclosed in ```json ``` with this exact schema:\n"
            "```json\n"
            "{\n"
            f'  "category": "{norm_cat}",\n'
            '  "overall_status": "NORMAL" or "ANOMALY",\n'
            '  "confidence_score": <float between 0.0 and 1.0>,\n'
            '  "rule_audit_trail": [\n'
            '    {\n'
            '      "rule_id": "<exact rule_id, e.g. ' + rules[0]["rule_id"] + '>",\n'
            '      "check_dimension": "<check_dimension name>",\n'
            '      "status": "PASS" or "FAIL",\n'
            '      "finding": "<detailed visual inspection observations for this dimension>",\n'
            '      "anomaly_region": "<specific location/coordinates/part of defect, or \\"None\\" if PASS>",\n'
            '      "severity": "<None / High / Medium / Low>"\n'
            '    }\n'
            '  ],\n'
            '  "conclusion_summary": "<concise final engineering summary of the audit verdict>"\n'
            "}\n"
            "```\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "1. You MUST evaluate every listed rule. Every rule_id MUST appear in `rule_audit_trail`.\n"
            "2. If ANY rule's status is 'FAIL', `overall_status` MUST be 'ANOMALY'.\n"
            "3. If ALL rules' status are 'PASS', `overall_status` MUST be 'NORMAL'.\n"
            "4. Do NOT output markdown or explanation outside the <thought> tags and ```json block."
        )
        return prompt
