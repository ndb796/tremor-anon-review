import sys, time
sys.path.insert(0, ".")
import common
from common import *
x_u8, y = load_cifar_test()
rng = np.random.default_rng(0); idx = rng.permutation(10000)[:3000]
X = to_t(x_u8[idx]); yy = y[idx]
for std in [(0.2023, 0.1994, 0.2010), (0.2470, 0.2435, 0.2616)]:
    for name in ["resnet20", "resnet56", "vgg13_bn"]:
        net = load_model(name); net.std.copy_(torch.tensor(std).view(1,3,1,1))
        L, H = run_model(net, X)
        print(std, name, "acc", round((L.argmax(1) == yy).mean(), 4))
