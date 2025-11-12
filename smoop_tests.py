import numpy as np
import ot
import math
import scipy.stats
from typing import Tuple

def factor_ns(
        n: int, 
        d: int
) -> Tuple[int, int]:
    """
    Factor `n` into nR * nS ≡ n such that
        nR ≈ n**(1/d)    (prefer rounding *up* on ties)
        nS = n // nR
    Parameters
    ----------
    n : int  (total number of grid points)
    d : int ≥ 2

    Returns
    -------
    nR, nS : int, int   with nR * nS == n
    """
    if d < 2 or n <= 0:
        raise ValueError("Require d >= 2 and n >= 1")

    target = n ** (1.0 / d)
    best_r, best_err = None, float("inf")

    # enumerate divisors up to sqrt(n)
    for k in range(1, int(math.isqrt(n)) + 1):
        if n % k: # not a divisor
            continue

        for r in (k, n // k): # (k, n/k) is a divisor pair
            err = abs(r - target)
            if (err < best_err) or (math.isclose(err, best_err) and r > best_r):
                best_r, best_err = r, err

    nR = best_r
    nS = n // nR
    return nR, nS

def get_center_out_vectors(
        n: int, 
        nR: int, 
        nS: int, 
        d: int, 
        np_rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a grid of *center-outward* vectors on concentric shells.

    The routine constructs a deterministic set of directions (``uv``) on the
    unit *d*-sphere and then scales them by *nR* equally-spaced radii in the
    open interval *(0, 1)*.  The result is a total of ``n == nR * nS`` points
    whose Euclidean norms encode their **rank** (shell index) while their
    directions encode the **sign** (unit vector).

    Parameters
    ----------
    n : int
        Total number of vectors to return (must equal ``nR * nS``).
    nR : int
        Number of radial shells (ranks) between 0 and 1 (excluded).
    nS : int
        Number of directions (grid points on the unit sphere) per shell.
    d : int
        Dimensionality of the ambient space.
    np_rng : numpy.random.Generator
        Pseudo-random generator used to seed the Halton sequence when 
        ``d > 2``.

    Returns
    -------
    u : ndarray of shape (n, d)
        Cartesian coordinates of the *center-outward* vectors.
    ranks : ndarray of shape (n,)
        Numerical rank for each vector, proportional to its radial index.
    signs : ndarray of shape (n, d)
        Unit-length direction (sign) corresponding to each vector.

    Notes
    -----
    * **d = 2** - directions are placed on an equi-spaced polar grid.
    * **d > 2** - directions are generated from a scrambled Halton sequence,
      mapped via the normal CDF to Gaussian space and projected onto the
      *d*-sphere.  This gives a low-discrepancy, approximately uniform cover
      of the sphere.
    """

    if d == 2:
        phi = np.linspace(0, 2*np.pi, nS + 1)[:-1]
        uv = np.stack((np.cos(phi), np.sin(phi))).T
    elif d > 2:
        z = scipy.stats.qmc.Halton(d, seed=np_rng, scramble=True).random(nS)
        uv = scipy.stats.norm.ppf(z)
        uv /= np.linalg.norm(uv, axis=1, keepdims=True)
    
    radii = np.arange(1, nR + 1 ) / (nR + 1)
    u = np.reshape(uv[None,:]*radii[:,None,None], (n, d))

    ranks = (nR + 1) * np.linalg.norm(u, axis=1)
    signs = u*np.any(u!=0, axis=1)[:,None] / np.linalg.norm(u, axis=1)[:,None]

    return u, ranks, signs


def center_out(
        samples: np.ndarray, 
        u: np.ndarray
) -> np.ndarray:
    """Project raw samples onto the *center-outward* template grid.

    Each input distribution supplies ``n`` points in ``d`` dimensions.  For
    every distribution *i* we solve an **optimal transport problem** that
    matches its empirical samples to the fixed grid ``u``.  The result is a
    rearranged version of the original samples whose radial ranks and
    angular signs correspond to those of ``u``.

    Parameters
    ----------
    samples : ndarray, shape (m, n, d)
        Empirical samples drawn from *m* distributions.
    u : ndarray, shape (n, d)
        Target *center-outward* grid produced by :pyfunc:`get_center_out_vectors`.

    Returns
    -------
    center_out_samples : ndarray, shape (m, n, d)
        Samples permuted so that the *j*-th point now occupies the position
        of ``u[j]`` while preserving the distribution's mass.

    Notes
    -----
    The transport plan uses **uniform** source and target weights (1/n each).
    We rely on the classic Earth-Mover's distance solver from *POT* (Python
    Optimal Transport) with a large iteration cap to ensure convergence.
    """

    center_out_samples = np.zeros_like(samples)

    for i, X in enumerate(samples):
        Mx = ot.dist(u,X, 'sqeuclidean')
        G0x = ot.emd([], [], Mx, numItermax=1e6)
        center_out_samples[i] = samples[i,np.where(G0x!=0)[1]]

    return center_out_samples

def quant_dom(
        samples: np.ndarray, 
        nR: int, 
        nS: int
):
    """Compute the empirical *q-dominance* matrices for multiple distributions.

    Given *m* distributions whose samples have been **pre-sorted** according
    to center-outward ranks and signs, this function evaluates *component-wise
    dominance* between every pair of distributions on a shell-by-shell basis.

    For a fixed shell ``r`` (0 ≤ r < nR) and spoke ``s`` (0 ≤ s < nS) we say
    distribution *i* dominates distribution *j* at that location if
    :math:`x_{i,r,s,k} \ge x_{j,r,s,k}` for all coordinates ``k = 1..d``.
    Averaging these Boolean indicators over the ``nS`` spokes yields the
    **q-dominance proportion** for shell ``r``.

    Parameters
    ----------
    samples : ndarray, shape (m, n, d)
        Center-outward-sorted samples for each distribution, where
        ``n = nR * nS``.  The ordering must match the template returned by
        :pyfunc:`get_center_out_vectors` / :pyfunc:`center_out`.
    nR : int
        Number of radial shells (rank levels).
    nS : int
        Number of angular spokes (signs) per shell.
    d : int
        Dimensionality of the sample space (included for API symmetry; not
        used internally).

    Returns
    -------
    qdom : ndarray, shape (nR, m, m)
        Shell-wise dominance matrices.  For each shell ``r``, the entry
        ``qdom[r, i, j]`` is the proportion of spokes on which distribution
        *i* dominates distribution *j*.  Diagonal elements are set to 0 by
        convention.

    """
    
    _m = samples.shape[0]

    qdom = (samples[:,None,...] >= samples[None,...]).all(axis=-1).reshape(_m,_m,nR,nS).sum(axis=-1)/nS

    diag = np.arange(_m)
    qdom[diag,diag,:] = 0
    qdom = np.transpose(qdom, (2, 0, 1))

    return qdom

def sort_newcomers(
        qdom: np.ndarray, 
        k: int, 
        newcomers: np.ndarray, 
        compare_set: np.ndarray
) -> np.ndarray:
    """Stable order newcomers by *future* shell dominance scores.

    When multiple distributions are non-dominated at shell ``k`` we look at
    *deeper* shells (``k+1 … nR-1``) to form a secondary ranking:

    1. Extract the q-dominance block ``qdom[k:, compare_set, newcomers]``.
    2. Average dominance proportions over all remaining shells and compare-set.
    3. Sort newcomers ascending by that mean score (stable ``argsort``).

    Parameters
    ----------
    qdom : ndarray, shape (nR, m, m)
        Output of :pyfunc:`quant_dom`.
    k : int
        Current shell index where tie occurred.
    newcomers : ndarray, 1-D
        Indices of candidate distributions to be ordered.
    compare_set : ndarray, 1-D
        Subset of distributions against which dominance is evaluated.

    Returns
    -------
    ndarray, 1-D
        *newcomers* reordered by ascending mean dominance score.
    """

    q_future = qdom[k:, :, :]

    dom_block = q_future[:, :, newcomers]
    dom_block = dom_block[:, compare_set, :]

    scores = dom_block.mean(axis=(0,1))
    order = np.argsort(scores, kind='stable')

    return newcomers[order]

def sort_pop(
        qdom: np.ndarray
) -> np.ndarray:
    """Sort *m* distributions into q-dominance fronts.

    The algorithm generalises classical Pareto non-dominated sorting to the
    *q-dominance* setting.  A distribution *i* dominates *j* for a shell index
    ``k`` if it dominates on **every** shell up to and including ``k``.  We:

    1. Pre-compute ``region_dom[k, i, j]`` - dominance up to shell ``k``.
    2. Iteratively peel off the non-dominated set (front) and continue until
       all distributions are assigned.
    3. Within each front, break ties using :pyfunc:`sort_newcomers`.

    Parameters
    ----------
    qdom : ndarray, shape (nR, m, m)
        q-dominance matrices from :pyfunc:`quant_dom`.

    Returns
    -------
    ndarray, shape (m,)
        Concatenated array of distribution indices ordered by dominance tier
        and tie-break score.
    """
    
    nR, m, _ = qdom.shape
    diag = np.arange(m)
    
    # region_dom[k, i, j] == True  ⇔  i dominates j in **region** 0..k
    region_dom = np.logical_and.accumulate( (qdom == 1) , axis=0)
    region_dom[:, diag, diag] = False

    fronts = []
    unassigned = np.ones(m, bool)

    while unassigned.any():
        tier_mask = np.zeros(m, bool)
        cand_idx = np.where(unassigned)[0]
        if cand_idx.size == 1:
            fronts.append(cand_idx)
            break
        for k in range(nR):
            if cand_idx.size == 0:
                break
            dominated = region_dom[k][np.ix_(cand_idx, cand_idx)].any(axis=0)
            newcomers = cand_idx[~dominated & ~tier_mask[cand_idx]]
            if newcomers.size:
                fronts.append(
                    sort_newcomers(qdom, k, newcomers, compare_set=cand_idx)
                )
                tier_mask[newcomers] = True
        if np.all(tier_mask == False):
            # no non-dominated exists
            fronts.append(
                sort_newcomers(qdom, k, cand_idx, compare_set=cand_idx)
            )
            tier_mask[:] = True
        unassigned[np.where(tier_mask)[0]] = False
    return np.concatenate(fronts)

def SBX(X: np.ndarray, _xl: float | np.ndarray, _xu: float | np.ndarray, np_rng: np.random.Generator, p_var: float = 0.5, p_bin: float = 0.5, eta: float = 15, eps: float = 1e-14) -> np.ndarray:
    # Re-implementation of pymoo's SBX

    # X.shape = (n_parents, n_matings, n_variables)
    n_parents, n_matings, n_var = X.shape
    assert n_parents == 2

    # crossover for each variable in each mating pair
    cross = np_rng.random((n_matings, n_var)) < p_var
    too_close = np.abs(X[0]-X[1]) <= eps
    cross[too_close] = False

    y1 = np.min(X, axis=0)[cross]
    y2 = np.max(X, axis=0)[cross]
    y1_l = (np.min(X, axis=0) - _xl)[cross]
    y2_u = (_xu - np.max(X, axis=0))[cross]
    rand = np_rng.random(len(y1))

    def calc_betaq(beta):
        alpha = 2.0 - np.power(beta, -(eta + 1.0))
        mask = rand <= 1.0 / alpha
        betaq = np.zeros(mask.shape)
        betaq[mask] = np.power(rand * alpha, 1.0 / (eta + 1.0))[mask]
        betaq[~mask] = np.power(1.0 / (2.0 - rand * alpha), 1.0 / (eta + 1.0))[~mask]
        return betaq

    delta = y2 - y1

    beta = 1.0 + (2.0 * y1_l / delta)
    betaq = calc_betaq(beta)
    c1 = 0.5 * (y1 + y2 - betaq * delta)

    beta = 1.0 + (2.0 * y2_u / delta)
    betaq = calc_betaq(beta)
    c2 = 0.5 * (y1 + y2 + betaq * delta)

    b = np_rng.random(len(y1)) < p_bin
    tmp = np.copy(c1[b])
    c1[b] = c2[b]
    c2[b] = tmp

    X[0, cross] = c1
    X[1, cross] = c2

    X = X.clip(min=_xl, max=_xu)
    
    return X.reshape(-1, X.shape[-1])

def PolyMut(X: np.ndarray, _xl: float | np.ndarray, _xu: float | np.ndarray, np_rng: np.random.Generator, prob: float = 0.5, eta: float = 20) -> np.ndarray:
    # Re-implementation of pymoo's PolyMut

    n, n_var = X.shape

    mut = np_rng.random((n, n_var)) < prob

    delta1 = ((X - _xl) / (_xu - _xl)) # [mut]
    delta2 = ((_xu - X) / (_xu - _xl)) # [mut]
    mut_pow = 1.0 / (eta + 1.0)

    rand = np_rng.random(X.shape) # np_rng.random(X[mut].shape)
    mask = rand <= 0.5

    val = 2.0 * rand + (1.0 - 2.0 * rand) * np.power(1.0 - delta1, eta + 1.0)
    deltaq = np.power(val, mut_pow) - 1.0

    val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * np.power(1.0 - delta2, eta + 1.0)
    deltaq[~mask] = 1.0 - np.power(val, mut_pow)[~mask]

    X[mut] = (X + deltaq *(_xu - _xl))[mut]
    X = X.clip(min=_xl, max=_xu)
    
    return X

def get_offspring(pop: np.ndarray, np_rng: np.random.Generator, _xl: float | np.ndarray, _xu: float | np.ndarray, d: int, n_offspring: int, n_parents: int = 2)-> np.ndarray:
    # pop : array containing variables of population ; (m, T)
    # Binary tournament to select parents
    n_random = n_offspring * 2 # <- * 2 since binary tournament
    n_perms = math.ceil(n_random / len(pop))
    I = np.concatenate([np_rng.permutation(len(pop)) for _ in range(n_perms)])[:n_random]
    I = I.reshape((n_offspring, 2))
    
    # pop is sorted => lowest index is better
    S = I.min(axis=-1)
    S = S.reshape((n_offspring//n_parents, n_parents))

    parents = pop[S.flatten()].copy().reshape(S.shape + (pop.shape[-1],)).swapaxes(0,1)

    # SBX
    offspring = SBX(parents, _xl, _xu, np_rng)

    # Poly Mutation
    p_var = min(0.5, 1.0 / d)
    offspring = PolyMut(offspring, _xl, _xu, np_rng, prob=p_var)

    return offspring

def obj_func(X: np.ndarray, problem) -> np.ndarray:
    return problem.evaluate(X)

def get_reward(X: np.ndarray, noise_params: dict, np_rng: np.random.Generator, problem, _xl=0, _xu=1) -> np.ndarray:
    std = noise_params.get('std')
    if std is not None:
        noisyX = noise_params.get('dist').rvs((_xl-X)/std, (_xu-X)/std, 
                                              loc=X, scale=std, size=X.shape,
                                              random_state=np_rng)
        return -obj_func(noisyX, problem)
    else:
        print('std is None')
        return -obj_func(X, problem)