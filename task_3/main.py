import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp

# 1. ПАРАМЕТРЫ ДВОЙНОГО МАЯТНИКА

m1 = 1.0
m2 = 1.0

L1 = 1.0
L2 = 1.0

g = 9.81


# 2. СИСТЕМА ЧЕТЫРЁХ ДИФФЕРЕНЦИАЛЬНЫХ УРАВНЕНИЙ

def double_pendulum_rhs(t, y):

    theta1, omega1, theta2, omega2 = y

    delta = theta1 - theta2

    denominator = (
        2 * m1 + m2 - m2 * np.cos(2 * delta)
    )

    omega1_dot = (
        -g * (2 * m1 + m2) * np.sin(theta1)
        - m2 * g * np.sin(theta1 - 2 * theta2)
        - 2 * np.sin(delta) * m2 * (
            omega2**2 * L2
            + omega1**2 * L1 * np.cos(delta)
        )
    ) / (L1 * denominator)

    omega2_dot = (
        2 * np.sin(delta) * (
            omega1**2 * L1 * (m1 + m2)
            + g * (m1 + m2) * np.cos(theta1)
            + omega2**2 * L2 * m2 * np.cos(delta)
        )
    ) / (L2 * denominator)

    return np.array([
        omega1,
        omega1_dot,
        omega2,
        omega2_dot
    ])

# 3. ПОЛНАЯ МЕХАНИЧЕСКАЯ ЭНЕРГИЯ

def mechanical_energy(states):

    theta1 = states[0]
    omega1 = states[1]

    theta2 = states[2]
    omega2 = states[3]

    # Кинетическая энергия
    T = (
        0.5 * (m1 + m2) * L1**2 * omega1**2
        + 0.5 * m2 * L2**2 * omega2**2
        + m2 * L1 * L2 * omega1 * omega2
        * np.cos(theta1 - theta2)
    )

    # Потенциальная энергия
    V = (
        -(m1 + m2) * g * L1 * np.cos(theta1)
        - m2 * g * L2 * np.cos(theta2)
    )

    return T + V

# 4. ПЕРЕВОД УГЛОВ В ДЕКАРТОВЫ КООРДИНАТЫ

def get_coordinates(states):

    theta1 = states[0]
    theta2 = states[2]

    x1 = L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)

    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)

    return x1, y1, x2, y2

# 5. ЧИСЛЕННОЕ РЕШЕНИЕ

def solve_motion(y0, t_eval, rtol, atol):

    solution = solve_ivp(
        double_pendulum_rhs,
        (t_eval[0], t_eval[-1]),
        y0,
        method="RK45",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    if len(solution.t) != len(t_eval):
        raise RuntimeError(
            "Не все точки интегрирования были рассчитаны"
        )

    return solution

# 6. ОСНОВНАЯ ПРОГРАММА

def main():

    # Параметры из методички
    t0 = 0.0
    t1 = 20.0

    N = 1000

    t_eval = np.linspace(t0, t1, N)

    delta0 = 1e-6

    # Начальные условия A
    y0_A = np.array([
        np.pi / 2,
        0,
        np.pi / 2 + 0.01,
        0
    ])

    # Начальные условия B
    y0_B = np.array([
        np.pi / 2,
        0,
        np.pi / 2 + 0.01 + delta0,
        0
    ])

    # РАСЧЁТ A: rtol = atol = 1e-8

    solution_A = solve_motion(
        y0_A,
        t_eval,
        rtol=1e-8,
        atol=1e-8
    )

    print("Случай A: решение успешно получено")
    print("Количество точек:", len(solution_A.t))

    x1_A, y1_A, x2_A, y2_A = get_coordinates(
        solution_A.y
    )

    # РАСЧЁТ B: rtol = atol = 1e-8

    solution_B = solve_motion(
        y0_B,
        t_eval,
        rtol=1e-8,
        atol=1e-8
    )

    print("Случай B: решение успешно получено")

    x1_B, y1_B, x2_B, y2_B = get_coordinates(
        solution_B.y
    )

    # 7. ПРОВЕРКА РАСХОЖДЕНИЯ ДВУХ ТРАЕКТОРИЙ

    trajectory_distance = np.sqrt(
        (x2_A - x2_B)**2
        + (y2_A - y2_B)**2
    )

    max_index = np.argmax(trajectory_distance)

    print()
    print("РАСХОЖДЕНИЕ ТРАЕКТОРИЙ")
    print("-----------------------------------")
    print(
        f"Начальное расстояние: "
        f"{trajectory_distance[0]:.10e} м"
    )
    print(
        f"Максимальное расстояние: "
        f"{trajectory_distance[max_index]:.10f} м"
    )
    print(
        f"Время максимального расхождения: "
        f"{solution_A.t[max_index]:.4f} с"
    )
    print(
        f"Расстояние в конце: "
        f"{trajectory_distance[-1]:.10f} м"
    )
    print("-----------------------------------")

    # 8. ГРАФИК ТРАЕКТОРИИ НИЖНЕГО ГРУЗА


    fig_trajectory, ax_trajectory = plt.subplots(
        figsize=(7, 7)
    )

    ax_trajectory.plot(x2_A, y2_A)

    ax_trajectory.set_xlabel("x, м")
    ax_trajectory.set_ylabel("y, м")

    ax_trajectory.set_title(
        "Траектория нижнего груза двойного маятника"
    )

    ax_trajectory.axis("equal")
    ax_trajectory.grid()

    # 9. АНИМАЦИЯ ДВОЙНОГО МАЯТНИКА

    fig_anim, ax_anim = plt.subplots(figsize=(7, 7))

    ax_anim.set_xlim(-2.2, 2.2)
    ax_anim.set_ylim(-2.2, 2.2)

    ax_anim.set_aspect("equal")

    ax_anim.set_xlabel("x, м")
    ax_anim.set_ylabel("y, м")

    ax_anim.set_title("Движение двойного маятника")
    ax_anim.grid()

    rod, = ax_anim.plot(
        [],
        [],
        "o-",
        linewidth=2,
        markersize=8
    )

    trail, = ax_anim.plot([], [], linewidth=1)

    time_text = ax_anim.text(
        0.02,
        0.95,
        "",
        transform=ax_anim.transAxes
    )

    def init_animation():

        rod.set_data([], [])
        trail.set_data([], [])

        time_text.set_text("")

        return rod, trail, time_text

    def update_animation(frame):

        x = [
            0,
            x1_A[frame],
            x2_A[frame]
        ]

        y = [
            0,
            y1_A[frame],
            y2_A[frame]
        ]

        rod.set_data(x, y)

        trail.set_data(
            x2_A[:frame + 1],
            y2_A[:frame + 1]
        )

        time_text.set_text(
            f"t = {solution_A.t[frame]:.2f} с"
        )

        return rod, trail, time_text

    # Объект анимации сохраняем до plt.show()
    animation = FuncAnimation(
        fig_anim,
        update_animation,
        frames=len(solution_A.t),
        init_func=init_animation,
        interval=20,
        blit=True,
        repeat=True
    )

    # 10. СРАВНЕНИЕ ДВУХ ТРАЕКТОРИЙ A И B

    fig_compare, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        sharex=True,
        sharey=True
    )

    # Случай A
    axes[0].plot(
        x2_A,
        y2_A,
        linewidth=1.2
    )

    axes[0].set_title(
        f"Случай A: θ2(0) = {y0_A[2]:.9f}"
    )

    axes[0].set_xlabel("x, м")
    axes[0].set_ylabel("y, м")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].grid()

    # Случай B
    axes[1].plot(
        x2_B,
        y2_B,
        linewidth=1.2
    )

    axes[1].set_title(
        f"Случай B: θ2(0) = {y0_B[2]:.9f}"
    )

    axes[1].set_xlabel("x, м")
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].grid()

    fig_compare.suptitle(
        "Чувствительность к начальным условиям"
    )

    fig_compare.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    # 11. ГРАФИК ЧИСЛЕННОГО РАСХОЖДЕНИЯ

    fig_distance, ax_distance = plt.subplots(
    figsize=(9, 5)
    )

    ax_distance.plot(
        solution_A.t,
        trajectory_distance,
        label="Расстояние между A и B"
    )

    ax_distance.set_xlabel("Время, с")
    ax_distance.set_ylabel("Расстояние, м")

    ax_distance.set_title(
        "Расхождение траекторий во времени"
    )

    ax_distance.legend()
    ax_distance.grid()

    # 12. ПОВТОРНЫЙ РАСЧЁТ A С ТОЧНОСТЬЮ 1e-5

    solution_A_5 = solve_motion(
        y0_A,
        t_eval,
        rtol=1e-5,
        atol=1e-5
    )

    print()
    print("Повторный расчёт A при rtol = atol = 1e-5 завершён")

    # 13. ПРОВЕРКА СОХРАНЕНИЯ ЭНЕРГИИ

    energy_8 = mechanical_energy(solution_A.y)
    energy_5 = mechanical_energy(solution_A_5.y)

    E0_8 = abs(energy_8[0])
    E0_5 = abs(energy_5[0])

    if E0_8 == 0 or E0_5 == 0:
        raise ValueError("Начальная энергия равна нулю")

    relative_8 = (
        np.abs(energy_8 - energy_8[0]) / E0_8
    )

    relative_5 = (
        np.abs(energy_5 - energy_5[0]) / E0_5
    )

    max_error_8 = np.max(relative_8)
    max_error_5 = np.max(relative_5)

    print()
    print("ПРОВЕРКА СОХРАНЕНИЯ ЭНЕРГИИ")
    print("-----------------------------------")
    print(f"Начальная энергия: {energy_8[0]:.10f}")
    print(
        f"Максимальная ошибка при 1e-8: "
        f"{max_error_8:.6e}"
    )
    print(
        f"Максимальная ошибка при 1e-5: "
        f"{max_error_5:.6e}"
    )
    print("-----------------------------------")

    # 14. ГРАФИК ОТНОСИТЕЛЬНОГО ИЗМЕНЕНИЯ ЭНЕРГИИ

    fig_energy, ax_energy = plt.subplots(
        figsize=(9, 5)
    )

    # На логарифмической шкале нельзя отображать ноль.
    plot_8 = np.maximum(
        relative_8[1:],
        np.finfo(float).tiny
    )

    plot_5 = np.maximum(
        relative_5[1:],
        np.finfo(float).tiny
    )

    ax_energy.semilogy(
        t_eval[1:],
        plot_8,
        label="rtol = atol = 1e-8"
    )

    ax_energy.semilogy(
        t_eval[1:],
        plot_5,
        label="rtol = atol = 1e-5"
    )

    ax_energy.set_xlabel("Время, с")

    ax_energy.set_ylabel(
        "Относительное изменение энергии"
    )

    ax_energy.set_title(
        "Проверка сохранения механической энергии"
    )

    ax_energy.legend()
    ax_energy.grid()

    # 15. ЗАВЕРШЕНИЕ ПРОГРАММЫ


    print()
    print("Все расчёты успешно завершены.")
    print("Созданы графики траектории, сравнения и энергии.")
    print("Создана анимация двойного маятника.")

    # Все окна отображаются одновременно.
    plt.show()


if __name__ == "__main__":
    main()
