import torch
from pfl.eval.template_search import score_scan_fixed_gain, score_scan_fixed_gain_matmul
from pfl.semisup import physics_loss


def test_matmul_matches_direct_and_class_minima():
    torch.manual_seed(12)
    mask=torch.ones(32,32); mask[0]=0; mask[:,-2:]=0
    lib=torch.randn(31,32,32); means=(lib*mask).sum((-2,-1),keepdim=True)/mask.sum()
    l0=(lib-means)*mask; norms=l0.flatten(1).square().sum(1)
    scan=torch.randn(32,32)
    direct=score_scan_fixed_gain(scan,l0,1.15,mask,chunk=9)
    fast=score_scan_fixed_gain_matmul(scan,l0,norms,1.15,mask)
    torch.testing.assert_close(fast,direct,rtol=1e-5,atol=1e-6)
    assert direct.argmin().item()==fast.argmin().item()
    for subset in torch.tensor_split(torch.arange(len(lib)),5):
        assert direct[subset].argmin().item()==fast[subset].argmin().item()


def test_matmul_zero_energy_rejected():
    mask=torch.ones(32,32); lib=torch.randn(2,32,32)
    try:
        score_scan_fixed_gain_matmul(torch.ones(32,32),lib,lib.flatten(1).square().sum(1),1.,mask)
    except ValueError as exc:
        assert 'zero centered energy' in str(exc)
    else:
        raise AssertionError('Expected zero energy to be rejected')


def test_detached_physics_loss_blocks_logits_but_updates_geometry():
    from types import SimpleNamespace
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.logits=torch.nn.Parameter(torch.tensor([[0.5,-0.5]])); self.geo=torch.nn.Parameter(torch.rand(1,2,3))
        def forward(self,x): return self.logits.expand(len(x),-1),self.geo.expand(len(x),-1,-1)
    class Scaler:
        def inverse(self,x): return x
    def surrogate(cls,wld):
        grid=torch.linspace(-1,1,1024).reshape(32,32)
        return wld[:,0,None,None]*grid + wld[:,1,None,None]*grid.square() + wld[:,2,None,None]*grid.pow(3)
    d=SimpleNamespace(ts=Scaler(),surrogate=surrogate)
    model=Model(); x=torch.zeros(1,1); target=torch.randn(1,32,32)
    loss,_=physics_loss(model,x,target,d,prior_kl=0.,detach_weights=True); loss.backward()
    assert model.logits.grad is None or torch.count_nonzero(model.logits.grad)==0
    assert torch.all(model.geo.grad.abs().sum(dim=-1)>0)
