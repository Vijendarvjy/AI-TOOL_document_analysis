import json
from typing import Any, Dict


def get_risk_color(score: float) -> str:
    if score < 30:
        return "#10B981"
    if score < 60:
        return "#F59E0B"
    if score < 80:
        return "#EF4444"
    return "#991B1B"


def parse_agent_response(text: str) -> Dict[str, Any]:
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()

    try:
        result = json.loads(cleaned)
        if not isinstance(result, dict):
            raise ValueError("Agent response must be a JSON object")

        score = result.get("risk_score", 50)
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("risk_score must be numeric")

        result["risk_score"] = max(0, min(100, int(score)))
        result.setdefault("risk_level", "Unknown")

        findings = result.get("findings", [])
        recommendations = result.get("recommendations", [])
        result["findings"] = findings if isinstance(findings, list) else [str(findings)]
        result["recommendations"] = (
            recommendations
            if isinstance(recommendations, list)
            else [str(recommendations)]
        )
        return result
    except (json.JSONDecodeError, ValueError, TypeError):
        return {
            "risk_score": 50,
            "risk_level": "Medium",
            "findings": [text],
            "recommendations": ["Manual review required"],
        }


def calculate_overall_risk(results: Dict[str, Dict[str, Any]]) -> float:
    scores = []
    for data in results.values():
        score = data.get("risk_score", 0)
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            scores.append(max(0, min(100, float(score))))

    return sum(scores) / len(scores) if scores else 0.0
