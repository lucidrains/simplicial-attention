import torch
from torch import sin, cos, stack, tensor
from einops import rearrange, einsum

def test_signed_determinant():
    from simplicial_attention.simplicial_attention import apply_rotation, signed_determinant

    # random rotations

    def rot_z(gamma):
        c, s = cos(gamma), sin(gamma)
        z, o = torch.zeros_like(gamma), torch.ones_like(gamma)
        return rearrange(stack((c, -s, z, s, c, z, z, z, o), dim = -1), '... (r1 r2) -> ... r1 r2', r1 = 3)

    def rot_y(beta):
        c, s = cos(beta), sin(beta)
        z, o = torch.zeros_like(beta), torch.ones_like(beta)
        return rearrange(stack((c, z, s, z, o, z, -s, z, c), dim = -1), '... (r1 r2) -> ... r1 r2', r1 = 3)

    R = rot_z(torch.randn(())) @ rot_y(torch.randn(())) @ rot_z(torch.randn(()))

    q  = torch.randn(1, 8, 4, 7)
    k1 = torch.randn(1, 8, 4, 7)
    k2 = torch.randn(1, 8, 4, 7)

    rq, rk1, rk2 = (apply_rotation(t, R) for t in (q, k1, k2))

    sim  = einsum(q, k1, k2, '... i d, ... j d, ... k d -> ... i j k')
    rsim = einsum(rq, rk1, rk2, '... i d, ... j d, ... k d -> ... i j k')
    assert not torch.allclose(sim, rsim, atol = 1e-5)

    assert torch.allclose(signed_determinant(q, k1, k2), signed_determinant(rq, rk1, rk2), atol = 1e-5)

def test_determinant_rotary_embedding():
    from simplicial_attention.simplicial_attention import DeterminantRotaryEmbedding, apply_rotation, signed_determinant

    torch.manual_seed(0)
    q, k1, k2 = (torch.randn(1, 4, 8, 10) for _ in range(3))

    # planar (cos, sin) matches z-axis rodrigues
    rot_planar = DeterminantRotaryEmbedding(10)(8)
    rot_z = DeterminantRotaryEmbedding(10, axes = tensor([0., 0., 1.]))(8)
    assert torch.allclose(apply_rotation(q, rot_planar), apply_rotation(q, rot_z), atol = 1e-5)

    # relative-position shift invariance & exact inverse for planar and random SO(3) axes
    for random_axes in (False, True):
        rope = DeterminantRotaryEmbedding(10, random_axes = random_axes)
        pos = torch.arange(8, dtype = torch.float32)
        rot_0, rot_s = rope(pos), rope(pos + 42.25)

        sim_0 = signed_determinant(*(apply_rotation(t, rot_0) for t in (q, k1, k2)))
        sim_s = signed_determinant(*(apply_rotation(t, rot_s) for t in (q, k1, k2)))
        assert torch.allclose(sim_0, sim_s, atol = 1e-5)
        assert torch.allclose(q, apply_rotation(apply_rotation(q, rot_0), rot_0, inverse = True), atol = 1e-5)
