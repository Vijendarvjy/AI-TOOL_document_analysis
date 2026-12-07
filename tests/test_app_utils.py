from app_utils import calculate_overall_risk, get_risk_color, parse_agent_response


def test_get_risk_color_boundaries():
    assert get_risk_color(29) == "#10B981"
    assert get_risk_color(30) == "#F59E0B"
    assert get_risk_color(59) == "#F59E0B"
    assert get_risk_color(60) == "#EF4444"
    assert get_risk_color(79) == "#EF4444"
    assert get_risk_color(80) == "#991B1B"


def test_parse_agent_response_accepts_json_code_fence():
    response = """
    ```json
    {
      "risk_score": 72,
      "risk_level": "High",
      "findings": ["Missing policy"],
      "recommendations": ["Add policy"]
    }
    ```
    """

    result = parse_agent_response(response)

    assert result["risk_score"] == 72
    assert result["risk_level"] == "High"
    assert result["findings"] == ["Missing policy"]
    assert result["recommendations"] == ["Add policy"]


def test_parse_agent_response_clamps_score():
    result = parse_agent_response(
        '{"risk_score": 125, "findings": "Review required"}'
    )

    assert result["risk_score"] == 100
    assert result["findings"] == ["Review required"]
    assert result["recommendations"] == []


def test_parse_agent_response_falls_back_for_invalid_json():
    result = parse_agent_response("The model returned plain text")

    assert result["risk_score"] == 50
    assert result["risk_level"] == "Medium"
    assert result["findings"] == ["The model returned plain text"]
    assert result["recommendations"] == ["Manual review required"]


def test_calculate_overall_risk():
    results = {
        "Legal Agent": {"risk_score": 20},
        "Finance Agent": {"risk_score": 40},
        "Compliance Agent": {"risk_score": 80},
    }

    assert calculate_overall_risk(results) == 46.666666666666664


def test_calculate_overall_risk_ignores_missing_and_invalid_scores():
    results = {
        "Legal Agent": {},
        "Finance Agent": {"risk_score": "unknown"},
        "Compliance Agent": {"risk_score": True},
    }

    assert calculate_overall_risk(results) == 0
