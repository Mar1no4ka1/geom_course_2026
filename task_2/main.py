
from typing import Callable


def bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    eps: float
) -> float:
    """
    Поиск корня уравнения f(x) = 0 методом бисекции.

    f   - функция
    a   - левая граница отрезка
    b   - правая граница отрезка
    eps - заданная точность
    """

    if eps <= 0:
        raise ValueError("Точность eps должна быть положительной")

    if a >= b:
        raise ValueError("Левая граница должна быть меньше правой")

    fa = f(a)
    fb = f(b)

    if fa == 0:
        return a

    if fb == 0:
        return b

    if fa * fb > 0:
        raise ValueError(
            "На концах отрезка функция должна иметь разные знаки"
        )

    while True:
        c = (a + b) / 2
        fc = f(c)

        if fc == 0 or abs(fc) < eps:
            return c

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

        if b - a < eps:
            return (a + b) / 2


def main():
    # Решаем уравнение x^2 - 2 = 0
    def f(x):
        return x**2 - 2

    a = 1
    b = 2
    eps = 1e-8

    root = bisection(f, a, b, eps)

    print("Метод бисекции")
    print("Уравнение: x^2 - 2 = 0")
    print(f"Отрезок: [{a}, {b}]")
    print(f"Точность: {eps}")
    print(f"Найденный корень: {root:.10f}")
    print(f"Проверка f(x): {f(root):.3e}")


if __name__ == "__main__":
    main()
