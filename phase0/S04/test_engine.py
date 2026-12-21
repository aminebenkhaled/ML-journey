import math
import pytest
from engine import Value


def num_grad(f, xs, h=1e-6):
    """Gradient de f (fonction de floats) en xs, par différences centrées."""
    grads = []
    for i in range(len(xs)):
        plus = list(xs); plus[i] += h
        minus = list(xs); minus[i] -= h
        grads.append((f(*plus) - f(*minus)) / (2 * h))
    return grads


def check(f, xs, tol=1e-5):
    """Compare le gradient de micrograd au gradient numérique."""
    vs = [Value(x) for x in xs]
    out = f(*vs)
    out.backward()
    expected = num_grad(lambda *a: f(*[Value(x) for x in a]).data, xs)
    for v, g in zip(vs, expected):
        assert v.grad == pytest.approx(g, abs=tol)


def test_exercice_1():
    a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
    L = (a * b + c) * f
    L.backward()
    assert L.data == -8.0
    assert (a.grad, b.grad, c.grad, f.grad) == (6.0, -4.0, -2.0, 4.0)


def test_add_mul():
    check(lambda a, b: a * b + a, [1.5, -2.0])


def test_noeud_reutilise():
    # a sert deux fois : les contributions doivent s'additionner
    a = Value(3.0)
    y = a * a
    y.backward()
    assert a.grad == 6.0


def test_noeud_intermediaire_reutilise():
    # le cas qui donnait 44 au lieu de 24 sans visited
    check(lambda a, b, c: (a * b) * c + (a * b) + c, [3.0, 4.0, 5.0])
    a, b, c = Value(3.0), Value(4.0), Value(5.0)
    x = a * b
    L = x * c + x + c
    L.backward()
    assert a.grad == 24.0


def test_constantes():
    check(lambda a: 2 * a + 1 - a / 4, [0.7])
    check(lambda a: 3 - a, [0.7])
    check(lambda a: 2 / a, [0.7])


@pytest.mark.parametrize("k", [2, 3, -1, 0.5])
def test_pow(k):
    check(lambda a: a ** k, [1.3])


def test_div():
    check(lambda a, b: a / b, [2.0, -0.5])


def test_exp_tanh():
    check(lambda a: a.exp(), [0.3])
    check(lambda a: a.tanh(), [0.3])


def test_relu():
    check(lambda a: a.relu(), [2.0])
    # ici tu écris le test pour une entrée négative


def test_expression_complexe():
    f = lambda x, y: (2 * x - y / 3 + 1).tanh() * x.exp() + (y ** 2).relu() - 1 / x
    check(f, [0.5, -1.5])


def test_accumulation_entre_deux_backward():
    a, b = Value(3.0), Value(4.0)
    L = a * b
    L.backward()
    L.backward()
    assert a.grad == 8.0      # 4 + 4 : sans remise à zéro, ça s'additionne


def test_relu_negatif():
    a = Value(-2.0)
    out = a.relu()
    out.backward()
    assert out.data == 0.0
    assert a.grad == 0.0


def test_sigmoide():
    sig = lambda x: 1 / (1 + (-x).exp())
    check(sig, [0.8])
    x = Value(0.8)
    s = sig(x)
    s.backward()
    assert x.grad == pytest.approx(s.data * (1 - s.data))
