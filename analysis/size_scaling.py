import numpy as np
import matplotlib.pyplot as plt


def main():

    # ---------------------------------------------------------
    # Numerical finite-size results
    # ---------------------------------------------------------

    system_sizes = np.array(
        [4, 6, 8, 10, 12, 14, 16],
        dtype=float
    )

    peak_fields = np.array(
        [0.44, 0.61, 0.71, 0.77, 0.81, 0.84, 0.87]
    )

    # Inverse system size
    inverse_N = 1.0 / system_sizes

    # ---------------------------------------------------------
    # Linear finite-size scaling fit
    #
    # h_peak(N) = h_c + a/N
    # ---------------------------------------------------------

    slope, intercept = np.polyfit(
        inverse_N,
        peak_fields,
        1
    )

    extrapolated_critical_field = intercept

    # Fitted values
    fitted_peak_fields = (
        intercept
        + slope * inverse_N
    )

    # Difference from expected thermodynamic value
    expected_critical_field = 1.0

    difference = abs(
        extrapolated_critical_field
        - expected_critical_field
    )

    percentage_difference = (
        difference
        / expected_critical_field
        * 100
    )

    # ---------------------------------------------------------
    # Print results
    # ---------------------------------------------------------

    print()
    print("=" * 75)
    print("FINITE-SIZE SCALING ANALYSIS")
    print("=" * 75)
    print()

    print(
        "N        1/N          h_peak       fitted h_peak"
    )

    print("-" * 75)

    for N, invN, h, fit in zip(
        system_sizes,
        inverse_N,
        peak_fields,
        fitted_peak_fields
    ):

        print(
            f"{int(N):<9}"
            f"{invN:<13.6f}"
            f"{h:<13.6f}"
            f"{fit:<15.6f}"
        )

    print()
    print("-" * 75)

    print(
        f"Linear-fit slope = {slope:.6f}"
    )

    print(
        f"Extrapolated h_c/J = "
        f"{extrapolated_critical_field:.6f}"
    )

    print(
        f"Expected thermodynamic h_c/J = "
        f"{expected_critical_field:.6f}"
    )

    print(
        f"Absolute difference = "
        f"{difference:.6f}"
    )

    print(
        f"Percentage difference = "
        f"{percentage_difference:.3f}%"
    )

    print()
    print("=" * 75)

    # ---------------------------------------------------------
    # Create smooth fitted line
    # ---------------------------------------------------------

    inverse_N_fit = np.linspace(
        0.0,
        inverse_N.max(),
        300
    )

    h_fit = (
        intercept
        + slope * inverse_N_fit
    )

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------

    plt.figure(figsize=(9, 6))

    # Numerical data
    plt.scatter(
        inverse_N,
        peak_fields,
        s=70,
        label="Numerical $h_{\\mathrm{peak}}$",
        zorder=3
    )

    # Linear fit
    plt.plot(
        inverse_N_fit,
        h_fit,
        linewidth=2,
        label="Linear finite-size fit"
    )

    # Thermodynamic critical field
    plt.axhline(
        expected_critical_field,
        linestyle="--",
        linewidth=1.5,
        label=r"Expected $h_c/J = 1$"
    )

    # Extrapolated N -> infinity point
    plt.scatter(
        [0],
        [extrapolated_critical_field],
        marker="x",
        s=120,
        linewidth=2,
        label=r"Extrapolated $N\rightarrow\infty$",
        zorder=4
    )

    # ---------------------------------------------------------
    # Annotation
    # ---------------------------------------------------------

    annotation_text = (
        r"$h_c/J = "
        f"{extrapolated_critical_field:.4f}$"
        "\n"
        r"$|h_c-1| = "
        f"{difference:.4f}$"
    )

    plt.annotate(
        annotation_text,
        xy=(
            0,
            extrapolated_critical_field
        ),
        xytext=(
            0.08,
            0.97
        ),
        textcoords="axes fraction",
        arrowprops=dict(
            arrowstyle="->"
        ),
        fontsize=11,
        bbox=dict(
            boxstyle="round,pad=0.4",
            alpha=0.9
        )
    )

    # ---------------------------------------------------------
    # Labels
    # ---------------------------------------------------------

    plt.xlabel(
        r"Inverse system size $1/N$",
        fontsize=12
    )

    plt.ylabel(
        r"Pseudo-critical field $h_{\mathrm{peak}}/J$",
        fontsize=12
    )

    plt.title(
        "Finite-Size Scaling of the Susceptibility Peak",
        fontsize=14
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    # ---------------------------------------------------------
    # Save figure
    # ---------------------------------------------------------

    plt.savefig(
        "results/finite_size_scaling.png",
        dpi=300,
        bbox_inches="tight"
    )

    print()
    print(
        "Figure saved to:"
    )
    print(
        "results/finite_size_scaling.png"
    )

    # Display
    plt.show()


if __name__ == "__main__":
    main()