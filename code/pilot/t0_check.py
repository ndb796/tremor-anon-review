import sys, time
sys.path.insert(0, ".")
from common import *
x_u8, y = load_cifar_test()
print("data", x_u8.shape, y.shape, np.bincount(y))
X = to_t(x_u8)
for name in ["resnet20", "resnet56", "vgg13_bn"]:
    net = load_model(name)
    t = time.time()
    L, H = run_model(net, X[:2000])
    dt = time.time() - t
    acc = (L.argmax(1) == y[:2000]).mean()
    print(name, "acc@2000", round(acc, 4), "feat", H.shape, "img/s", round(2000 / dt))
