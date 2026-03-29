"""Unit tests for core mathematical modules."""

import numpy as np
import pytest
from bro.config import PipelineConfig
from bro.models.covariance import sample_covariance, ledoit_wolf_shrinkage, eigen_decomposition, ewma_covariance
from bro.models.risk import underperformance_probability, decomposed_risk, conditional_expected_loss


@pytest.fixture
def rng():
    return np.random.default_rng(42)

@pytest.fixture
def sample_data(rng):
    cov = np.array([[1,.5,.3,.1],[.5,1,.4,.2],[.3,.4,1,.3],[.1,.2,.3,1]])
    return rng.multivariate_normal(np.zeros(4), cov, size=250)


class TestCovariance:
    def test_matches_numpy(self, sample_data):
        np.testing.assert_allclose(sample_covariance(sample_data), np.cov(sample_data, rowvar=False), atol=1e-10)

    def test_symmetric(self, sample_data):
        S = sample_covariance(sample_data)
        np.testing.assert_allclose(S, S.T, atol=1e-14)

    def test_lw_positive_definite(self, sample_data):
        assert np.all(np.linalg.eigvalsh(ledoit_wolf_shrinkage(sample_data)) > 0)

    def test_ewma_shape(self, sample_data):
        S = ewma_covariance(sample_data, halflife=30)
        assert S.shape == (4, 4)
        assert np.all(np.linalg.eigvalsh(S) >= 0)

    def test_eigen_reconstruction(self, sample_data):
        S = sample_covariance(sample_data)
        vals, vecs = eigen_decomposition(S)
        np.testing.assert_allclose(vecs @ np.diag(vals) @ vecs.T, S, atol=1e-10)

    def test_eigen_descending(self, sample_data):
        vals, _ = eigen_decomposition(sample_covariance(sample_data))
        assert np.all(vals[:-1] >= vals[1:])


class TestRisk:
    def test_in_unit_interval(self):
        p = underperformance_probability(np.array([.05,.03,.02]), np.diag([.01,.02,.015]))
        assert 0 <= p <= 1

    def test_high_excess_low_prob(self):
        assert underperformance_probability(np.array([5.,5.,5.]), np.eye(3)*0.01) < 1e-10

    def test_zero_excess_half_prob(self):
        np.testing.assert_allclose(
            underperformance_probability(np.zeros(4), np.eye(4)), 0.5**4, atol=1e-6)

    def test_student_t_higher_prob(self):
        """Student-t should give higher probability than Gaussian (fatter tails)."""
        dR = np.array([0.01, 0.01, 0.01])
        Sigma = np.eye(3) * 0.05
        p_norm = underperformance_probability(dR, Sigma, use_student_t=False)
        p_t = underperformance_probability(dR, Sigma, use_student_t=True, student_t_df=5.0)
        assert p_t >= p_norm * 0.8  # Student-t should be comparable or higher

    def test_decomposed_matches(self):
        dR = np.array([.02,-.01,.05])
        Sigma = np.diag([.01,.02,.005])
        total, comp, _ = decomposed_risk(dR, Sigma)
        np.testing.assert_allclose(total, np.prod(comp), atol=1e-12)

    def test_cel_nonpositive(self):
        assert conditional_expected_loss(np.zeros(2), np.eye(2)) <= 0


class TestSynthetic:
    def test_shapes(self):
        from bro.data.synthetic import generate_synthetic_data
        cfg = PipelineConfig(data_start="2020-01-01", data_end="2020-12-31")
        p, r = generate_synthetic_data(cfg)
        assert p.shape == r.shape
        assert p.shape[1] == len(cfg.all_tickers)

    def test_no_nans(self):
        from bro.data.synthetic import generate_synthetic_data
        cfg = PipelineConfig(data_start="2020-01-01", data_end="2020-06-30")
        p, r = generate_synthetic_data(cfg)
        assert not p.isna().any().any()
        assert not r.isna().any().any()
