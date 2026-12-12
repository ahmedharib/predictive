"""Phase 2 ML Demand Forecasting & Inventory Optimization package."""

__all__ = ["predict_shop"]


def predict_shop(*args, **kwargs):
    """Lazy wrapper around `ml.predictor.predict_shop`."""
    from ml.predictor import predict_shop as _predict_shop

    return _predict_shop(*args, **kwargs)
