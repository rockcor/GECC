import matplotlib.pyplot as plt

# Logged incremental results:
increments = [0, 1, 2, 3, 4]

val_acc = [64.80, 70.42, 73.96, 77.14, 77.78]  # Validation accuracies
test_acc = [62.92, 69.96, 72.01, 75.77, 76.90]  # Test accuracies

plt.figure(figsize=(6, 4))
plt.plot(increments, val_acc, marker="o", label="Val Accuracy")
plt.plot(increments, test_acc, marker="s", label="Test Accuracy")
plt.title("Incremental K-means Performance")
plt.xlabel("Increment")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
