
import torch
import pytest
from ticl.models.linear_attention import MagnitudeAwareLinearAttention, elu_feature_map, get_linear_attention_layers

def test_magnitude_aware_linear_attention_forward():
    d_model = 32
    query_dimensions = d_model
    eps = 1e-6
    feature_map = elu_feature_map

    mala = MagnitudeAwareLinearAttention(query_dimensions=query_dimensions, feature_map=feature_map, eps=eps)

    # N (batch size) = 2, L (query len) = 5, S (key len) = 10, H (heads) = 1, D = 32
    N, L, S, H, D = 2, 5, 10, 1, 32

    queries = torch.randn(N, L, H, D)
    keys = torch.randn(N, S, H, D)
    values = torch.randn(N, S, H, D)

    # MALA computes V output with shape (N, L, H, D)
    output = mala(queries, keys, values, attn_mask=None, query_lengths=None, key_lengths=None)

    assert output.shape == (N, L, H, D)
    assert not torch.isnan(output).any()

    # Test with multiple heads
    H = 4
    d_model = 32
    d_head = d_model // H
    mala = MagnitudeAwareLinearAttention(query_dimensions=d_head, feature_map=feature_map, eps=eps)

    queries = torch.randn(N, L, H, d_head)
    keys = torch.randn(N, S, H, d_head)
    values = torch.randn(N, S, H, d_head)

    output = mala(queries, keys, values, attn_mask=None, query_lengths=None, key_lengths=None)
    assert output.shape == (N, L, H, d_head)
    assert not torch.isnan(output).any()

def test_get_linear_attention_layers_mala():
    d_model = 32
    n_layer = 2
    d_intermediate = 64
    nheads = 4

    model = get_linear_attention_layers(
        d_model=d_model,
        n_layer=n_layer,
        d_intermediate=d_intermediate,
        model='mala',
        nheads=nheads
    )

    # Check if the model is created correctly
    assert model is not None
    # Check layers
    assert len(model.layers) == n_layer

    # Check if attention is MagnitudeAwareLinearAttention
    # model.layers[0] is LinearAttentionTransformerEncoderLayer
    # model.layers[0].attention is AttentionLayer
    # model.layers[0].attention.inner_attention is MagnitudeAwareLinearAttention

    encoder_layer = model.layers[0]
    attention_layer = encoder_layer.attention
    inner_attention = attention_layer.inner_attention

    assert isinstance(inner_attention, MagnitudeAwareLinearAttention)

    # Test forward pass of the model
    # TransformerEncoderSimple expects input (N, L, E)
    # But LinearAttentionTransformerEncoderLayer expects x and src_mask (single_eval_pos)
    # and splits x into train and test

    N, L, E = 2, 20, d_model
    x = torch.randn(N, L, E)
    single_eval_pos = 10

    output = model(x, mask=single_eval_pos)
    assert output.shape == (N, L, E)
