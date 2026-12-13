"""Evaluation system shared by S2 (out-of-fold validation) and S3 (the test set).

``predictions.PredictionSet`` holds every estimator's predictions on one shared set of rows;
``metrics`` turns errors into per-cycle sufficient statistics and metrics in % SOC; ``bootstrap``
resamples whole cycles in blocks for confidence intervals; ``residuals`` measures how residuals
of nearby cycles correlate (the D20 check); ``report.evaluate`` puts them together.
"""
