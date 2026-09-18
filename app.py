import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from src.hamiltonian import (
    transverse_field_ising_hamiltonian_sparse
)

from src.solver import (
    ground_state,
    lowest_eigenvalues,
    energy_gap
)

from src.observables import (
    local_magnetization_x,
    local_magnetization_z,
    nearest_neighbor_correlation_z
)

from src.correlations import (
    zz_correlation_matrix,
    correlation_function,
    structure_factor
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Quantum Spin Chain Simulator",
    page_icon="⚛️",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("⚛️ 1D Quantum Spin Chain Simulator")

st.markdown(
    """
    Numerical simulation of the **1D transverse-field Ising model**
    using exact diagonalization.

    The Hamiltonian is

    $$H=-J\\sum_i Z_iZ_{i+1}-h\\sum_i X_i$$

    with open boundary conditions.
    """
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Model Parameters")

number_of_spins = st.sidebar.slider(
    "Number of spins (N)",
    min_value=2,
    max_value=16,
    value=4,
    step=1
)

J = st.sidebar.number_input(
    "Exchange coupling J",
    min_value=0.01,
    max_value=10.0,
    value=1.0,
    step=0.1
)

h = st.sidebar.number_input(
    "Transverse field h",
    min_value=0.0,
    max_value=10.0,
    value=0.5,
    step=0.1
)

run_simulation = st.sidebar.button(
    "Run Simulation",
    type="primary"
)

dimension = 2 ** number_of_spins

st.sidebar.markdown("---")

st.sidebar.write(
    f"**Hilbert-space dimension:** "
    f"$2^{{{number_of_spins}}} = {dimension}$"
)

st.sidebar.write(
    f"**Field ratio:** $h/J = {h / J:.4f}$"
)


# ============================================================
# CALCULATION
# ============================================================

@st.cache_data(show_spinner=False)
def run_calculation(number_of_spins, J, h):

    # --------------------------------------------------------
    # Hamiltonian
    # --------------------------------------------------------

    H = transverse_field_ising_hamiltonian_sparse(
        number_of_spins=number_of_spins,
        J=J,
        h=h
    )

    # --------------------------------------------------------
    # Ground state
    # --------------------------------------------------------

    E0, psi0 = ground_state(H)

    # --------------------------------------------------------
    # Lowest two eigenvalues
    # --------------------------------------------------------

    eigenvalues, eigenvectors = lowest_eigenvalues(
        H,
        number_of_states=2
    )

    # --------------------------------------------------------
    # Energy gap
    # --------------------------------------------------------

    gap = energy_gap(H)

    # --------------------------------------------------------
    # Magnetization
    # --------------------------------------------------------

    mx = local_magnetization_x(
        psi0,
        number_of_spins
    )

    mz = local_magnetization_z(
        psi0,
        number_of_spins
    )

    # --------------------------------------------------------
    # Nearest-neighbor correlations
    # --------------------------------------------------------

    zz_nearest = nearest_neighbor_correlation_z(
        psi0,
        number_of_spins
    )

    # --------------------------------------------------------
    # Full correlation matrix
    # --------------------------------------------------------

    correlation_matrix = zz_correlation_matrix(
        psi0,
        number_of_spins
    )

    # --------------------------------------------------------
    # Correlation function
    # --------------------------------------------------------

    distances, correlations = correlation_function(
        psi0,
        number_of_spins
    )

    # --------------------------------------------------------
    # Structure factor
    # --------------------------------------------------------

    q_values = np.linspace(
        0,
        np.pi,
        101
    )

    structure_values = np.array(
        [
            structure_factor(
                psi0,
                number_of_spins,
                q
            )
            for q in q_values
        ]
    )

    peak_index = np.argmax(
        structure_values
    )

    q_peak = q_values[peak_index]
    s_peak = structure_values[peak_index]

    return {
        "H": H,
        "E0": E0,
        "psi0": psi0,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "gap": gap,
        "mx": mx,
        "mz": mz,
        "zz_nearest": zz_nearest,
        "correlation_matrix": correlation_matrix,
        "distances": distances,
        "correlations": correlations,
        "q_values": q_values,
        "structure_values": structure_values,
        "q_peak": q_peak,
        "s_peak": s_peak
    }


# ============================================================
# RUN SIMULATION
# ============================================================

# Recalculate whenever ANY model parameter changes.
# This prevents old results (for example N=4) from being plotted
# against the new number of sites (for example N=7).
current_parameters = (
    int(number_of_spins),
    float(J),
    float(h)
)

previous_parameters = st.session_state.get("simulation_parameters")

parameters_changed = previous_parameters != current_parameters

if (
    run_simulation
    or "simulation_has_run" not in st.session_state
    or parameters_changed
):

    with st.spinner("Solving Hamiltonian..."):

        results = run_calculation(
            number_of_spins,
            J,
            h
        )

    st.session_state.results = results
    st.session_state.simulation_has_run = True
    st.session_state.simulation_parameters = current_parameters


# ============================================================
# LOAD RESULTS
# ============================================================

results = st.session_state.results

H = results["H"]
E0 = results["E0"]
psi0 = results["psi0"]
eigenvalues = results["eigenvalues"]
gap = results["gap"]

mx = results["mx"]
mz = results["mz"]

zz_nearest = results["zz_nearest"]

correlation_matrix = results["correlation_matrix"]

distances = results["distances"]
correlations = results["correlations"]

q_values = results["q_values"]
structure_values = results["structure_values"]

q_peak = results["q_peak"]
s_peak = results["s_peak"]


# ============================================================
# SIMULATION RESULTS
# ============================================================

st.header("Simulation Results")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Ground-state energy",
        f"{E0:.6f}"
    )

with col2:

    st.metric(
        "Energy gap",
        f"{gap:.6f}"
    )

with col3:

    st.metric(
        "Average ⟨X⟩",
        f"{np.mean(mx):.6f}"
    )

with col4:

    st.metric(
        "Average ⟨Z⟩",
        f"{np.mean(mz):.6f}"
    )


# ============================================================
# MODEL SUMMARY
# ============================================================

st.subheader("Model Summary")

summary_col1, summary_col2 = st.columns(2)

with summary_col1:

    st.write(
        "**Model:** 1D Transverse-Field Ising Model"
    )

    st.write(
        f"**Number of spins:** {number_of_spins}"
    )

    st.write(
        f"**Hilbert-space dimension:** {dimension}"
    )

    st.write(
        f"**Exchange coupling:** J = {J:.4f}"
    )

    st.write(
        f"**Transverse field:** h = {h:.4f}"
    )

    st.write(
        f"**Field ratio:** h/J = {h / J:.4f}"
    )


with summary_col2:

    st.info(
        """
        For the standard 1D transverse-field Ising model,
        the thermodynamic critical field is h/J = 1.

        For a finite chain, this appears as a crossover rather
        than a sharp thermodynamic phase transition.
        """
    )


# ============================================================
# ENERGY SPECTRUM
# ============================================================

st.header("Energy Spectrum")

energy_col1, energy_col2 = st.columns(2)


with energy_col1:

    st.subheader("Lowest Energy Levels")

    energy_table = {
        "State": [
            f"E{i}"
            for i in range(len(eigenvalues))
        ],
        "Energy": [
            float(value)
            for value in eigenvalues
        ]
    }

    st.dataframe(
        energy_table,
        width="stretch",
        hide_index=True
    )


with energy_col2:

    fig, ax = plt.subplots()

    ax.scatter(
        range(len(eigenvalues)),
        eigenvalues,
        s=60
    )

    ax.set_xlabel("State index")
    ax.set_ylabel("Energy")
    ax.set_title("Lowest Energy Levels")
    ax.grid(True, alpha=0.3)

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


# ============================================================
# GROUND-STATE WAVEFUNCTION
# ============================================================

st.header("Ground-State Wavefunction")

st.write(
    "The ground state is a normalized superposition of "
    "the computational basis states."
)

wavefunction_rows = []

for state_index, amplitude in enumerate(psi0):

    binary_state = format(
        state_index,
        f"0{number_of_spins}b"
    )

    spin_state = binary_state.replace(
        "0",
        "↑"
    ).replace(
        "1",
        "↓"
    )

    probability = abs(amplitude) ** 2

    wavefunction_rows.append(
        {
            "Basis state": f"|{spin_state}⟩",
            "Amplitude": float(amplitude.real),
            "Probability": float(probability)
        }
    )

st.dataframe(
    wavefunction_rows,
    width="stretch",
    hide_index=True
)


# ============================================================
# NORMALIZATION
# ============================================================

normalization = np.vdot(
    psi0,
    psi0
).real

if np.isclose(normalization, 1.0):

    st.success(
        f"Ground state is normalized: "
        f"⟨ψ|ψ⟩ = {normalization:.12f}"
    )

else:

    st.error(
        f"Normalization error: "
        f"⟨ψ|ψ⟩ = {normalization:.12f}"
    )


# ============================================================
# LOCAL MAGNETIZATION
# ============================================================

st.header("Local Magnetization")

mag_col1, mag_col2 = st.columns(2)

# The observable arrays must correspond to the same simulation.
# Use their actual length for the x-axis and verify the dimensions.
mx = np.asarray(mx).reshape(-1)
mz = np.asarray(mz).reshape(-1)

if len(mx) != number_of_spins or len(mz) != number_of_spins:
    st.error(
        f"Magnetization data has the wrong size. "
        f"Expected {number_of_spins} values, but received "
        f"{len(mx)} X-magnetization values and {len(mz)} "
        f"Z-magnetization values. Please click 'Run Simulation'."
    )
    st.stop()

sites = np.arange(1, number_of_spins + 1)


with mag_col1:

    st.subheader("Transverse Magnetization ⟨Xᵢ⟩")

    fig, ax = plt.subplots()

    ax.plot(
        sites,
        mx,
        marker="o"
    )

    ax.set_xlabel("Spin site")
    ax.set_ylabel("⟨Xᵢ⟩")
    ax.set_title("Local Transverse Magnetization")
    ax.grid(True, alpha=0.3)

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


with mag_col2:

    st.subheader("Longitudinal Magnetization ⟨Zᵢ⟩")

    fig, ax = plt.subplots()

    ax.plot(
        sites,
        mz,
        marker="o"
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_xlabel("Spin site")
    ax.set_ylabel("⟨Zᵢ⟩")
    ax.set_title("Local Longitudinal Magnetization")
    ax.grid(True, alpha=0.3)

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


# ============================================================
# SPIN CORRELATIONS
# ============================================================

st.header("Spin Correlations")

corr_col1, corr_col2 = st.columns(2)


with corr_col1:

    st.subheader("Nearest-Neighbor ⟨ZᵢZᵢ₊₁⟩")

    fig, ax = plt.subplots()

    bonds = np.arange(
        1,
        number_of_spins
    )

    ax.plot(
        bonds,
        zz_nearest,
        marker="o"
    )

    ax.set_xlabel("Bond")
    ax.set_ylabel("⟨ZᵢZᵢ₊₁⟩")
    ax.set_title("Nearest-Neighbor Correlations")
    ax.grid(True, alpha=0.3)

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


with corr_col2:

    st.subheader("Correlation Matrix")

    fig, ax = plt.subplots()

    image = ax.imshow(
        correlation_matrix,
        origin="lower",
        aspect="auto"
    )

    ax.set_xlabel("Spin j")
    ax.set_ylabel("Spin i")
    ax.set_title("⟨ZᵢZⱼ⟩ Correlation Matrix")

    fig.colorbar(
        image,
        ax=ax,
        label="⟨ZᵢZⱼ⟩"
    )

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


# ============================================================
# REAL-SPACE CORRELATION FUNCTION
# ============================================================

st.header("Real-Space Correlation Function")

fig, ax = plt.subplots()

ax.plot(
    distances,
    correlations,
    marker="o"
)

ax.set_xlabel("Distance r")
ax.set_ylabel("C(r)")
ax.set_title("Spatial Z-Z Correlation Function")
ax.grid(True, alpha=0.3)

st.pyplot(
    fig,
    width="stretch"
)

plt.close(fig)


# ============================================================
# STATIC STRUCTURE FACTOR
# ============================================================

st.header("Static Structure Factor")

fig, ax = plt.subplots()

ax.plot(
    q_values / np.pi,
    structure_values
)

ax.scatter(
    q_peak / np.pi,
    s_peak,
    s=70
)

ax.set_xlabel(r"$q/\pi$")
ax.set_ylabel("S(q)")
ax.set_title("Static Z-Spin Structure Factor")
ax.grid(True, alpha=0.3)

st.pyplot(
    fig,
    width="stretch"
)

plt.close(fig)

st.write(
    f"**Structure-factor peak:** "
    f"q/π = {q_peak / np.pi:.4f}, "
    f"S(q) = {s_peak:.6f}"
)


# ============================================================
# PHYSICAL INTERPRETATION
# ============================================================

st.header("Physical Interpretation")

interpretation_col1, interpretation_col2 = st.columns(2)


with interpretation_col1:

    st.subheader("Magnetization")

    if h / J < 1:

        st.write(
            """
            The system is in the low-field regime.

            The Z-spin correlations remain relatively strong,
            while the transverse magnetization is smaller.
            """
        )

    elif np.isclose(
        h / J,
        1.0,
        atol=0.05
    ):

        st.write(
            """
            The field is close to the thermodynamic critical
            value h/J = 1.

            Finite chains show strong changes in their
            observables in this region.
            """
        )

    else:

        st.write(
            """
            The system is in the high-field regime.

            The transverse field increasingly aligns the spins
            along the X direction and suppresses Z correlations.
            """
        )


with interpretation_col2:

    st.subheader("Correlations")

    average_zz = np.mean(
        zz_nearest
    )

    st.write(
        f"""
        Average nearest-neighbor Z-Z correlation:

        **⟨ZᵢZᵢ₊₁⟩ = {average_zz:.6f}**

        A positive value indicates that neighboring spins
        have a tendency toward parallel Z-spin correlations.
        """
    )


# ============================================================
# TECHNICAL DETAILS
# ============================================================

with st.expander("Technical Details"):

    st.markdown(
        """
        ### Numerical method

        The Hamiltonian is constructed in the computational basis
        and solved using sparse exact diagonalization.

        ### Ground state

        The lowest eigenvalue gives the ground-state energy:

        $$H|\\psi_0\\rangle=E_0|\\psi_0\\rangle$$

        ### Energy gap

        $$\\Delta=E_1-E_0$$

        ### Magnetization

        The local magnetization tells us the average spin direction
        at a particular site.

        For site i, the X-magnetization is:

        $$\\langle X_i\\rangle = \\langle\\psi_0|X_i|\\psi_0\\rangle$$

        This measures the average spin along the X direction at site i.

        The Z-magnetization is:

        $$\\langle Z_i\\rangle = \\langle\\psi_0|Z_i|\\psi_0\\rangle$$

        This measures the average spin along the Z direction at site i.

        ### Correlation function

        The correlation function measures how strongly two spins are
        related when they are separated by a distance r.

        $$C(r) = \\langle Z_i Z_{i+r}\\rangle$$

        Here, i is the first spin and i+r is the second spin. The
        result is averaged over all pairs of spins having the same
        separation r.

        A positive value means the spins tend to point in the same
        Z direction, while a negative value means they tend to point
        in opposite Z directions.

        ### Structure factor

        The structure factor describes the same spin correlations in
        momentum (wave-vector) space instead of real space.

        $$S(q) = \\frac{1}{N} \\sum_{i,j} e^{iq(i-j)}
        \\langle Z_i Z_j\\rangle$$

        Here, q is the wave vector. The factor e^{iq(i-j)} converts
        the real-space correlations into information about spatial
        spin patterns. A peak in S(q) indicates a strongly present
        spatial spin pattern at that wave vector.

        ### Simple picture

        Magnetization: how an individual spin points.

        Correlation function: how two spins are related as their
        separation changes.

        Structure factor: which spatial spin pattern is strongest.

        """
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "1D Quantum Spin Chain Simulator | "
    "Exact diagonalization with Python, NumPy, SciPy and Streamlit"
)