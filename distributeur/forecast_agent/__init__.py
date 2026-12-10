"""Forecasting agent: answers "how much will we sell?" by calling the forecast tool.

The numbers come from `forecast.production_forecasts`, built and evaluated by code
(evals/forecast/build_production.py). The LLM picks the arguments and explains the answer;
it never computes or adjusts a forecast.
"""
