import numpy as np
import matplotlib.pyplot as plt

num_qubits = 25
noise_strength = 0.35

state_size = 2 ** num_qubits

# Equal superposition
state = np.ones(state_size, dtype=complex) / np.sqrt(state_size)

# Add noise
noise = noise_strength * (
    np.random.randn(state_size) + 1j * np.random.randn(state_size)
)

state = state + noise
state = state / np.linalg.norm(state)

probs = np.abs(state) ** 2

# Only show first 64 states so the chart is readable
display_limit = min(64, state_size)

labels = [format(i, f"0{num_qubits}b") for i in range(display_limit)]

plt.figure(figsize=(14, 6))
plt.bar(labels, probs[:display_limit])
plt.xticks(rotation=90)
plt.xlabel("Quantum State")
plt.ylabel("Probability")
plt.title(f"{num_qubits}-Qubit Probability Distribution")
plt.tight_layout()
plt.show()