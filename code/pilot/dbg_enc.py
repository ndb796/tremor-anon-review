import sys, pickle
sys.path.insert(0, ".")
from common import *
D = pickle.load(open(os.path.join(CACHE, "benign_sigs.pkl"), "rb")); S = D["S"]
for key in ["B1_calib", "B3_test", "B2_test"]:
    for sp in ["se", "sv"]:
        V = S[key][sp][:800]; C = V @ V.T; np.fill_diagonal(C, -9)
        mx = C.max(1)
        print(key, sp, "max-cos quantiles", np.quantile(mx, [0.01, 0.1, 0.5, 0.9, 0.99]).round(4), "pairs>0.99:", round(float((C>0.99).mean()),5))
he = S["B1_calib"]["he"]; print("raw VGG feat stats: mean", he.mean().round(3), "frac zero", (he==0).mean().round(3), "norms", np.quantile(np.linalg.norm(he,axis=1),[0.1,0.5,0.9]).round(2))
