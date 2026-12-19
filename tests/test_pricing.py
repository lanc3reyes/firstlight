import pytest
from config.pricing import estimate_cost_usd


def test_estimate_cost_usd_default_model():
    cost = estimate_cost_usd(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == 1.75


def test_estimate_cost_usd_unknown_model():
    with pytest.raises(ValueError):
        estimate_cost_usd(input_tokens=100, output_tokens=100, model="unknown-model")
