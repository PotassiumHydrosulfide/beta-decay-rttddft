"""Finite-difference check of PySCF's DF exchange gradient for symmetric vs antisymmetric densities.

Finding (PySCF 2.15.1): d Tr[K[D] D]/dR = 4 sum vk*D + c * vk.aux with c = +2 for symmetric D but
c = -2 for antisymmetric D, i.e. df.grad.rhf.get_jk returns vk.aux with the opposite sign for an
antisymmetric density (the 3-centre part is correct). betadecay_rt.forces corrects for this.
"""
import numpy as np
from pyscf import gto, scf
from pyscf.df.grad import rhf as dfg
mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.469; He 0 -0.757 -0.469", basis="6-31g", charge=1, verbose=0)
n = mol.nao; rng = np.random.default_rng(1)
B = rng.normal(size=(n,n))*0.2; A = B - B.T; Sy = B + B.T
def EK(m, D):
    mf = scf.RHF(m).density_fit(auxbasis="def2-universal-jkfit"); 
    K = mf.get_k(m, D, hermi=0)
    return np.einsum("ij,ij->", K, D)          # sum_ij K[D]_ij D_ij
def grad(m, D, aux=True):
    mf = scf.RHF(m).density_fit(auxbasis="def2-universal-jkfit"); g = mf.nuc_grad_method(); g.auxbasis_response = aux
    vk = g.get_k(m, D, hermi=0)
    de = np.zeros((m.natm,3))
    for ia,(_,_,p0,p1) in enumerate(m.aoslice_by_atom()):
        de[ia] += 4*np.einsum("xij,ij->x", np.asarray(vk)[:,p0:p1], D[p0:p1])
    a = np.asarray(vk.aux).reshape(-1,m.natm,3).sum(0) if hasattr(vk,'aux') else 0
    return de, a
X0 = mol.atom_coords(); h=1e-4
for name, D in [("symmetric", Sy), ("antisymmetric", A)]:
    fd = np.zeros((mol.natm,3))
    for a in range(mol.natm):
        for x in range(3):
            Xp=X0.copy(); Xp[a,x]+=h; Xm=X0.copy(); Xm[a,x]-=h
            fd[a,x]=(EK(mol.set_geom_(Xp,unit='Bohr',inplace=False),D)-EK(mol.set_geom_(Xm,unit='Bohr',inplace=False),D))/(2*h)
    de, aux = grad(mol, D)
    for sc in [2, -2]:
        print(f"{name:13s} aux scale {sc:+d}: max|de+sc*aux - fd| = {np.abs(de+sc*aux-fd).max():.2e}")
    print(f"{name:13s} no aux: {np.abs(de-fd).max():.2e}   |aux|={np.abs(aux).max():.2e}")
