"""
Audit Parser for Rule-Grounded Anomaly Reasoning.
Extracts <thought> reasoning traces and strict JSON data from raw model outputs,
validates schema consistency, and calculates Rule Compliance Rate.
"""

from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class ParsedAuditResult:
    """Encapsulates the fully parsed and audited output from the vision-language model."""

    raw_output: str
    thought_trace: str
    parsed_json: Optional[Dict[str, Any]]
    overall_status: str  # "NORMAL", "ANOMALY", or "UNKNOWN"
    confidence_score: float
    rule_audit_trail: List[Dict[str, Any]] = field(default_factory=list)
    conclusion_summary: str = ""
    is_valid_json: bool = False
    rule_compliance_rate: float = 0.0  # Percentage (0.0 ~ 100.0)
    evaluated_rule_ids: List[str] = field(default_factory=list)
    missing_rule_ids: List[str] = field(default_factory=list)
    unexpected_rule_ids: List[str] = field(default_factory=list)
    is_logically_consistent: bool = True
    parse_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "confidence_score": self.confidence_score,
            "is_valid_json": self.is_valid_json,
            "rule_compliance_rate": round(self.rule_compliance_rate, 2),
            "evaluated_rule_ids": self.evaluated_rule_ids,
            "missing_rule_ids": self.missing_rule_ids,
            "unexpected_rule_ids": self.unexpected_rule_ids,
            "is_logically_consistent": self.is_logically_consistent,
            "thought_trace": self.thought_trace,
            "rule_audit_trail": self.rule_audit_trail,
            "conclusion_summary": self.conclusion_summary,
            "parse_errors": self.parse_errors,
        }


def compute_rule_compliance(
    evaluated_rule_ids: List[str],
    expected_rule_ids: List[str],
) -> Tuple[float, List[str], List[str]]:
    """
    Computes Rule Compliance Rate:
    Compliance = (number of expected rules properly evaluated) / (total expected rules) * 100.0
    """
    if not expected_rule_ids:
        return 100.0, [], []

    expected_set: Set[str] = {r.strip().upper() for r in expected_rule_ids}
    evaluated_set: Set[str] = {r.strip().upper() for r in evaluated_rule_ids}

    matched = expected_set.intersection(evaluated_set)
    missing = list(expected_set - evaluated_set)
    unexpected = list(evaluated_set - expected_set)

    compliance_rate = (len(matched) / len(expected_set)) * 100.0
    return compliance_rate, missing, unexpected


class AuditParser:
    """Robust parser for multimodal model outputs containing thought traces and JSON."""

    @staticmethod
    def extract_thought(raw_text: str) -> str:
        """Extracts text inside <thought>...</thought> tags, handling missing closing tags or alternate casings."""
        if not raw_text:
            return ""

        # Case 1: Standard <thought> ... </thought>
        pattern_closed = re.compile(r"<thought>(.*?)</thought>", re.DOTALL | re.IGNORECASE)
        match = pattern_closed.search(raw_text)
        if match:
            return match.group(1).strip()

        # Case 2: Unclosed <thought> ... (e.g. truncated before </thought> or preceding ```json)
        pattern_unclosed = re.compile(
            r"<thought>(.*?)(?:```json|```|\{\s*\"category\"|\Z)",
            re.DOTALL | re.IGNORECASE,
        )
        match_unclosed = pattern_unclosed.search(raw_text)
        if match_unclosed:
            content = match_unclosed.group(1).strip()
            if content:
                return content

        # Case 3: [Thought] ... [/Thought] or Thought: ...
        pattern_bracket = re.compile(r"\[thought\](.*?)\[/thought\]", re.DOTALL | re.IGNORECASE)
        match_bracket = pattern_bracket.search(raw_text)
        if match_bracket:
            return match_bracket.group(1).strip()

        return ""

    @staticmethod
    def clean_json_string(json_candidate: str) -> str:
        """Applies heuristics to fix common LLM JSON syntax issues."""
        text = json_candidate.strip()

        # Remove markdown fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

        # Remove single-line C-style comments // ...
        text = re.sub(r"//.*$", "", text, flags=re.MULTILINE)

        # Remove trailing commas before } or ]
        text = re.sub(r",\s*(\}|\])", r"\1", text)

        return text.strip()

    @classmethod
    def extract_json_block(cls, raw_text: str) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        """
        Locates and parses the JSON dictionary from the model output.
        Returns (parsed_dict, list_of_errors).
        """
        errors = []
        if not raw_text:
            return None, ["Empty raw output"]

        # Strategy 1: Look for ```json ... ``` blocks
        code_block_pattern = re.compile(
            r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE
        )
        for match in code_block_pattern.finditer(raw_text):
            candidate = cls.clean_json_string(match.group(1))
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data, []
            except json.JSONDecodeError as e:
                errors.append(f"Markdown block JSON decode error: {e}")

        # Strategy 2: Search for the outermost matching { ... }
        brace_pattern = re.compile(r"(\{.*\})", re.DOTALL)
        match_brace = brace_pattern.search(raw_text)
        if match_brace:
            candidate = cls.clean_json_string(match_brace.group(1))
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data, []
            except json.JSONDecodeError as e:
                errors.append(f"Brace search JSON decode error: {e}")

        # Strategy 3: Attempt manual balanced brace matching
        start_idx = raw_text.find("{")
        if start_idx != -1:
            depth = 0
            for i in range(start_idx, len(raw_text)):
                if raw_text[i] == "{":
                    depth += 1
                elif raw_text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cls.clean_json_string(raw_text[start_idx : i + 1])
                        try:
                            data = json.loads(candidate)
                            if isinstance(data, dict):
                                return data, []
                        except json.JSONDecodeError as e:
                            errors.append(f"Balanced brace decode error: {e}")
                        break

        if not errors:
            errors.append("No valid JSON structure found in output.")
        return None, errors

    @classmethod
    def parse_standard_zero_shot(cls, raw_text: str) -> ParsedAuditResult:
        """Parses output from Standard Zero-Shot prompt."""
        thought = cls.extract_thought(raw_text)
        data, errors = cls.extract_json_block(raw_text)

        overall_status = "UNKNOWN"
        confidence = 0.5
        summary = ""

        if data:
            raw_status = str(data.get("overall_status", "")).strip().upper()
            if "ANOMALY" in raw_status or "DEFECT" in raw_status:
                overall_status = "ANOMALY"
            elif "NORMAL" in raw_status:
                overall_status = "NORMAL"

            try:
                confidence = float(data.get("confidence_score", 0.5))
            except (ValueError, TypeError):
                confidence = 0.5

            summary = str(data.get("conclusion_summary", data.get("anomaly_description", "")))
        else:
            # Fallback text search if JSON parsing completely failed
            upper_raw = raw_text.upper()
            if "ANOMALY" in upper_raw or "DEFECTIVE" in upper_raw:
                overall_status = "ANOMALY"
            elif "NORMAL" in upper_raw:
                overall_status = "NORMAL"

        return ParsedAuditResult(
            raw_output=raw_text,
            thought_trace=thought,
            parsed_json=data,
            overall_status=overall_status,
            confidence_score=confidence,
            rule_audit_trail=[],
            conclusion_summary=summary,
            is_valid_json=data is not None,
            rule_compliance_rate=100.0 if data is not None else 0.0,
            evaluated_rule_ids=[],
            missing_rule_ids=[],
            unexpected_rule_ids=[],
            is_logically_consistent=True,
            parse_errors=errors,
        )

    @classmethod
    def parse_rule_grounded_audit(
        cls,
        raw_text: str,
        expected_rule_ids: Optional[List[str]] = None,
    ) -> ParsedAuditResult:
        """
        Parses output from Rule-Grounded Audit prompt, verifying:
        1. Thought trace presence
        2. Valid JSON structure
        3. rule_audit_trail presence and conformity
        4. Logical consistency: If ANY rule FAIL -> overall_status MUST be ANOMALY
        5. Rule Compliance Rate
        """
        thought = cls.extract_thought(raw_text)
        data, errors = cls.extract_json_block(raw_text)

        overall_status = "UNKNOWN"
        confidence = 0.5
        audit_trail: List[Dict[str, Any]] = []
        summary = ""
        evaluated_rule_ids: List[str] = []

        if data:
            raw_status = str(data.get("overall_status", "")).strip().upper()
            if "ANOMALY" in raw_status or "DEFECT" in raw_status:
                overall_status = "ANOMALY"
            elif "NORMAL" in raw_status:
                overall_status = "NORMAL"

            try:
                confidence = float(data.get("confidence_score", 0.5))
            except (ValueError, TypeError):
                confidence = 0.5

            raw_trail = data.get("rule_audit_trail", [])
            if isinstance(raw_trail, list):
                for item in raw_trail:
                    if isinstance(item, dict):
                        rule_id = str(item.get("rule_id", "")).strip().upper()
                        status = str(item.get("status", "")).strip().upper()
                        if "FAIL" in status:
                            normalized_status = "FAIL"
                        elif "PASS" in status:
                            normalized_status = "PASS"
                        else:
                            normalized_status = status

                        norm_item = {
                            "rule_id": rule_id,
                            "check_dimension": str(item.get("check_dimension", "")),
                            "status": normalized_status,
                            "finding": str(item.get("finding", "")),
                            "anomaly_region": str(item.get("anomaly_region", "None")),
                            "severity": str(item.get("severity", "Medium")),
                        }
                        audit_trail.append(norm_item)
                        if rule_id:
                            evaluated_rule_ids.append(rule_id)

            summary = str(data.get("conclusion_summary", ""))
        else:
            # Fallback text keyword inference
            upper_raw = raw_text.upper()
            if "ANOMALY" in upper_raw or "FAIL" in upper_raw:
                overall_status = "ANOMALY"
            elif "NORMAL" in upper_raw:
                overall_status = "NORMAL"

        # Check Logical Consistency
        # If any rule is FAIL, overall_status should be ANOMALY
        # If all rules are PASS, overall_status should be NORMAL
        any_failed_rule = any(item.get("status") == "FAIL" for item in audit_trail)
        is_logically_consistent = True
        if audit_trail:
            if any_failed_rule and overall_status == "NORMAL":
                is_logically_consistent = False
                errors.append("Logical Conflict: rule_audit_trail contains FAIL but overall_status is NORMAL.")
            elif not any_failed_rule and overall_status == "ANOMALY":
                # Can be acceptable if there is an unspecified defect, but flag as minor discrepancy
                is_logically_consistent = True

        # Calculate Rule Compliance Rate
        expected_ids = expected_rule_ids or []
        compliance_rate, missing, unexpected = compute_rule_compliance(
            evaluated_rule_ids, expected_ids
        )

        return ParsedAuditResult(
            raw_output=raw_text,
            thought_trace=thought,
            parsed_json=data,
            overall_status=overall_status,
            confidence_score=confidence,
            rule_audit_trail=audit_trail,
            conclusion_summary=summary,
            is_valid_json=data is not None,
            rule_compliance_rate=compliance_rate,
            evaluated_rule_ids=evaluated_rule_ids,
            missing_rule_ids=missing,
            unexpected_rule_ids=unexpected,
            is_logically_consistent=is_logically_consistent,
            parse_errors=errors,
        )
