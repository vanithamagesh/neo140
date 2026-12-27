import pathlib
import numpy as np, pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm, rankdata

HERE = pathlib.Path(__file__).resolve().parent
T = pd.read_csv(HERE / 'predictions/test_predictions.csv')
y = np.log10(T.D_IR_m.to_numpy()); s = T.sigma_log10D_IR.to_numpy(); H = T.H.to_numpy()
keep = ~T.exclude.fillna(False).astype(bool).to_numpy()
hwin = keep & (H >= 20.5) & (H <= 23.5)


def ensemble(pattern):
    v = [np.load(HERE / 'models' / pattern.format(k), allow_pickle=True).item()['neo_test'] for k in range(3)]
    assert all(len(p['p140']) == len(T) for p in v)
    return dict(p140=np.mean([p['p140'] for p in v], 0), mean=np.mean([p['logD_mean'] for p in v], 0),
                lw=np.concatenate([p['lw'] - np.log(3) for p in v], 1).astype(float),
                mu=np.concatenate([p['muD'] for p in v], 1).astype(float),
                sd=np.concatenate([p['sD'] for p in v], 1).astype(float))


def nll(p):
    sd = np.sqrt(p['sd'] ** 2 + s[:, None] ** 2)
    return -logsumexp(p['lw'] + norm.logpdf(y[:, None], p['mu'], sd), axis=1)


def auc(score, big):
    r = rankdata(score); n1, n0 = big.sum(), (~big).sum()
    return (r[big].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


runs = {'Orbit prior only': 'runs_orbit/orbit_only_s{}.npy', 'Catalogue colours': 'runs2_catalogue_only/catonly_full_s{}.npy',
        '+ ZTF pair colours': 'runs4_pair/pair_full_s{}.npy', '+ ZTF phase curve': 'runs5_phys/phys_full_s{}.npy',
        'Cross-fitted + flag': 'runs8_crossfit/cf_mix_flag_s{}.npy'}
print(f'{keep.sum()} test NEOs, {hwin.sum()} in the H window')
print(f"{'Model':22s}{'NLL':>8s}{'RMSE':>8s}{'Bias':>8s}{'AUC, H window':>15s}")
for name, f in runs.items():
    p = ensemble(f); e = (p['mean'] - y)[keep]
    print(f"{name:22s}{nll(p)[keep].mean():8.3f}{np.sqrt((e ** 2).mean()):8.3f}{np.median(e):+8.3f}"
          f"{auc(p['p140'][hwin], y[hwin] > np.log10(140)):15.3f}")
print(f"{'Fixed albedo 0.14':22s}{'':8s}{'':8s}{'':8s}{auc(-H[hwin], y[hwin] > np.log10(140)):15.3f}")
