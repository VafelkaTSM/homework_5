import numpy as np
import matplotlib.pyplot as plt

def F(x):
    if x >= 1 and x <= 3:
        return 1 + (1 - (x - 2)**2)**(1/2)
    else:
        return 0

A = 2
T = 5/8

class u_func:
    def __init__(self, f, a, t):
        self.f = f
        self.at = a * t
    def __call__(self, x):
        return (self.f(x - self.at) + self.f(x + self.at))/2

x = np.linspace(-5, 10, 1000)
u = u_func(F, A, T)
y = np.vectorize(u.__call__)(x)
plt.figure(figsize=(8, 5))
plt.plot(
    x,
    y,
    color="crimson",
    linewidth=2,
)

plt.title("График с линейной аппроксимацией")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()