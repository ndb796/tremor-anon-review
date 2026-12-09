import sys
sys.path.insert(0, ".")
from common import *
x_u8, y = load_cifar_test()
print("channel means", (x_u8.reshape(-1,3).mean(0)/255).round(4))
rng = np.random.default_rng(0); idx = rng.permutation(10000)[:3000]
X = to_t(x_u8[idx]); yy = y[idx]
net = load_model("resnet20")
L,_ = run_model(net, X); print("rgb", (L.argmax(1)==yy).mean())
L,_ = run_model(net, X[:, [2,1,0]]); print("bgr", (L.argmax(1)==yy).mean())
L,_ = run_model(net, X.transpose(2,3)); print("transposed", (L.argmax(1)==yy).mean())
import glob; fs = glob.glob("./data/cifar_test/cat/*")[:3]; print(fs)
