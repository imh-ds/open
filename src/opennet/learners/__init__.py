"""Engine factory: the validated engines (OLS, Elastic-Net, LightGBM) the experimental SVR, and PLS kept as a backend engine."""
from opennet.learners.elastic_net import ElasticNetPredictor

ENGINES = ("ols", "elastic_net", "lightgbm")
# Not yet through the validation study; explore() warns when one is used.
EXPERIMENTAL_ENGINES = ()
# Available by name but not offered; see docs/dropped-engines.md.
BACKEND_ENGINES = ("pls", "svr")


def make_predictor(engine: str, random_seed: int = 0, preprocessing=None):
    """Return an unfitted predictor. LightGBM is imported only when requested.

    Args:
        engine: ``"ols"``, ``"elastic_net"`` or ``"lightgbm"``. ``"pls"`` and ``"svr"``
            exist but were dropped from the validated set (see docs/engines.md).
        random_seed: Seed for learners with randomness (LightGBM).
        preprocessing: Optional ``PreprocessingConfig``; the validated default is used when omitted.

    Returns:
        An unfitted ``Predictor``.
    """
    if engine == "elastic_net":
        return ElasticNetPredictor(preprocessing)
    if engine == "ols":
        from opennet.learners.ols import OLSPredictor
        return OLSPredictor(preprocessing)
    if engine == "lightgbm":
        from opennet.learners.lightgbm import LightGBMPredictor
        return LightGBMPredictor(preprocessing, random_seed)
    if engine == "pls":
        from opennet.learners.pls import PLSPredictor
        return PLSPredictor(preprocessing)
    if engine == "svr":
        from opennet.learners.svr import SVRPredictor
        return SVRPredictor(preprocessing)
    raise ValueError(f"unknown engine {engine!r}; use one of {ENGINES + EXPERIMENTAL_ENGINES}")
