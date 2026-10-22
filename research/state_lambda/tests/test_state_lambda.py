import torch
from state_lambda import StateLambdaConfig, effective_lambda, mixed_advantage


def test_positive_bounded_and_detached():
    v = torch.tensor([1., 3., 7.], requires_grad=True)
    t = torch.tensor([1.2, 6., 12.])
    lam = effective_lambda(2., v, t, StateLambdaConfig(lambda_max=4.))
    assert lam.shape == (3,)
    assert ((lam >= 0) & (lam <= 4)).all()
    assert not lam.requires_grad


def test_zero_gives_unconstrained_advantage():
    a = torch.tensor([1., -1.]); c = torch.tensor([2., 3.])
    lam = effective_lambda(0., a, c)
    assert torch.allclose(mixed_advantage(a,c,lam),a)


def test_sample_specific_differences():
    cfg = StateLambdaConfig(alpha=.4, beta=.3, lambda_max=100.)
    v = torch.tensor([0.1, 10.]); t = torch.tensor([0.1, 15.])
    lam = effective_lambda(1., v, t,cfg)
    assert lam[1] > lam[0]
