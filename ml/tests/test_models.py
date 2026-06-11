"""
ML Model Unit Tests
"""
import pytest
import torch


class TestTemporalTransformer:
    @pytest.fixture
    def model(self):
        from ml.models.temporal_transformer import TemporalTransformerConfig, TemporalTransformer
        cfg = TemporalTransformerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128)
        return TemporalTransformer(cfg)

    def test_forward_pass_shape(self, model):
        B, T, D = 2, 30, 6
        x = torch.randn(B, T, D)
        years = torch.arange(1990, 1990 + T).unsqueeze(0).expand(B, -1)
        out = model(x, years)
        assert out["forecast"].shape == (B, model.config.output_horizon, D)
        assert out["confidence"].shape == (B, model.config.output_horizon)

    def test_with_intervention_type(self, model):
        B, T, D = 2, 30, 6
        x = torch.randn(B, T, D)
        years = torch.arange(1990, 1990 + T).unsqueeze(0).expand(B, -1)
        int_type = torch.tensor([2, 5])
        out = model(x, years, int_type)
        assert out["forecast"].shape == (B, model.config.output_horizon, D)

    def test_attention_maps(self, model):
        B, T, D = 2, 20, 6
        x = torch.randn(B, T, D)
        years = torch.arange(2000, 2000 + T).unsqueeze(0).expand(B, -1)
        out = model(x, years, return_attentions=True)
        assert len(out["attentions"]) == model.config.n_layers

    def test_parameter_count(self, model):
        n = model.count_parameters()
        assert n > 1000  # Should have meaningful number of params

    def test_no_nan_in_output(self, model):
        B, T, D = 4, 50, 6
        x = torch.randn(B, T, D)
        years = torch.arange(1960, 1960 + T).unsqueeze(0).expand(B, -1)
        out = model(x, years)
        assert not torch.isnan(out["forecast"]).any()
        assert not torch.isnan(out["confidence"]).any()


class TestCausalGNN:
    @pytest.fixture
    def model(self):
        from ml.models.causal_gnn import CausalGNNConfig, CausalGNN
        cfg = CausalGNNConfig(node_feature_dim=32, hidden_dim=64, output_dim=32, n_layers=2)
        return CausalGNN(cfg)

    def test_forward_basic(self, model):
        N, E = 10, 20
        node_feat = torch.randn(N, 32)
        src = torch.randint(0, N, (E,))
        dst = torch.randint(0, N, (E,))
        edge_index = torch.stack([src, dst])
        edge_attr = torch.randn(E, 32)

        out = model(node_feat, edge_index, edge_attr)
        assert out["counterfactual_states"].shape == (N, 32)
        assert out["causal_influence"].shape == (N,)

    def test_intervention_changes_output(self, model):
        N, E = 8, 12
        node_feat = torch.randn(N, 32)
        edge_index = torch.stack([torch.randint(0, N, (E,)), torch.randint(0, N, (E,))])
        edge_attr = torch.randn(E, 32)

        out_no_int = model(node_feat, edge_index, edge_attr)
        mask = torch.zeros(N, dtype=torch.bool)
        mask[0] = True
        out_with_int = model(node_feat, edge_index, edge_attr, mask, 0.8)

        # Outputs should differ when intervention is applied
        assert not torch.allclose(
            out_no_int["counterfactual_states"],
            out_with_int["counterfactual_states"],
            atol=1e-4,
        )

    def test_influence_bounded(self, model):
        N, E = 6, 10
        node_feat = torch.randn(N, 32)
        edge_index = torch.stack([torch.randint(0, N, (E,)), torch.randint(0, N, (E,))])
        edge_attr = torch.randn(E, 32)
        out = model(node_feat, edge_index, edge_attr)
        # Influence scores come from sigmoid — should be in [0, 1]
        assert out["causal_influence"].min() >= 0.0
        assert out["causal_influence"].max() <= 1.0


class TestWorldModel:
    @pytest.fixture
    def model(self):
        from ml.models.world_model import RSSMConfig, WorldModel
        cfg = RSSMConfig(obs_dim=16, action_dim=8, det_dim=64, stoch_dim=8, stoch_classes=8, hidden_dim=64, embed_dim=32)
        return WorldModel(cfg)

    def test_initial_state(self, model):
        device = torch.device("cpu")
        state = model.initial_state(batch_size=4, device=device)
        assert "h1" in state and "h2" in state and "z" in state

    def test_observe_step(self, model):
        B = 4
        state = model.initial_state(B, torch.device("cpu"))
        obs = torch.randn(B, 16)
        action = torch.randn(B, 8)
        new_state, outputs = model.observe_step(obs, action, state)
        assert "reconstruction" in outputs
        assert outputs["reconstruction"].shape == (B, 16)
        assert "z_post" in outputs and "z_prior" in outputs

    def test_imagine_trajectory(self, model):
        B, T = 2, 20
        state = model.initial_state(B, torch.device("cpu"))
        actions = torch.randn(B, T, 8)
        result = model.imagine_trajectory(state, actions)
        assert result["predictions"].shape == (B, T, 16)
        assert result["rewards"].shape == (B, T, 1)

    def test_rssm_loss_structure(self, model):
        B = 4
        post_logits = torch.randn(B, 8, 8)
        prior_logits = torch.randn(B, 8, 8)
        obs = torch.randn(B, 16)
        recon = torch.randn(B, 16)
        losses = model.rssm_loss(post_logits, prior_logits, obs, recon)
        assert "total" in losses
        assert "reconstruction" in losses
        assert "kl" in losses
        assert losses["total"].requires_grad
