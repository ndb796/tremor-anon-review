"""Part I: plug pilot quantities into Proposition 1. sigma_rho = sqrt(2 (1-rho) kappa^2) ||w|| ||phi - mu||
at low-margin test images, for the calibrated TREMOR radius and for the victim-similarity radius."""
import sys, os, json
sys.path.insert(0, ".")
from common import *
x_u8, y = load_cifar_test()
net = load_model("resnet20")
X = to_t(x_u8)
L, H = run_model(net, X)
mu = H[:2000].mean(0)                        # benign calibration mean (first 2000 images)
m = margins_of(L); idx = np.argsort(m)[:200]  # lowest-margin images
W = None
for mod in net.modules():
    if isinstance(mod, nn.Linear):
        W = mod.weight.detach().numpy()
top2 = np.argsort(L[idx], 1)[:, -2:]
wn = np.linalg.norm(W[top2[:, 1]] - W[top2[:, 0]], axis=1)
un = np.linalg.norm(H[idx] - mu, axis=1)
R = json.load(open(os.path.join(OUT, "toy_passive_results.json")))["lookalike@0.005"]
kap = json.load(open(os.path.join(OUT, "toy_kappa.json")))
k2 = float(np.median([r["kappa2"] for r in kap]))
res = {"kappa2_median": k2, "w_norm_med": float(np.median(wn)), "u_norm_med": float(np.median(un)),
       "prod_med": float(np.median(wn * un))}
for name in ["TREMOR k=5", "Victim sim. only"]:
    rho = R[name]["thr"]
    s = np.sqrt(2 * (1 - rho) * k2) * wn * un
    res[name] = {"rho": rho, "sigma_med": float(np.median(s)), "sigma_q10": float(np.quantile(s, 0.1)), "sigma_q90": float(np.quantile(s, 0.9))}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT, "pilot_sigma.json"), "w"), indent=1)
