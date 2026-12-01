
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

public = np.load(
    BASE_DIR / "public.npz",
    allow_pickle=False
)

print("PUBLIC DATA")
for key in public.files:
    print(key, public[key].shape, public[key].dtype)

assert public["images"].shape == (800, 64)
assert public["calibration_images"].shape == (200, 64)

assert public["w"].shape == (10, 64)
assert public["b"].shape == (10,)

for key in ["images", "calibration_images"]:
    assert np.isfinite(public[key]).all()
    assert public[key].min() >= 0
    assert public[key].max() <= 1

print("\nPublic class distribution:")
print(np.bincount(public["labels"], minlength=10))

print("\nCalibration class distribution:")
print(np.bincount(
    public["calibration_labels"], minlength=10
))

initial_parameters = np.concatenate([
    public["w"].ravel(),
    public["b"]
])

validation_files = sorted(
    (BASE_DIR / "validation").glob("*.npz")
)

test_files = sorted(
    (BASE_DIR / "observations").rglob("*.npz")
)

assert len(validation_files) == 15
assert len(test_files) == 9

print("\nVALIDATION FILES")

for path in validation_files:

    with np.load(path, allow_pickle=False) as data:

        states = data["states"]
        labels = data["labels"]
        originals = data["originals"]

        trials, batch_size = labels.shape

        assert states.shape == (trials, 11, 650)
        assert originals.shape == (
            trials, batch_size, 64
        )

        assert np.isfinite(states).all()
        assert np.isfinite(originals).all()
        assert originals.min() >= 0
        assert originals.max() <= 1

        assert np.allclose(
            states[:, 0, :],
            initial_parameters[None, :]
        )

        print(
            path.name,
            "| trials:", trials,
            "| batch:", batch_size,
            "| epsilon:", data["epsilon_total"].item(),
            "| clip:", data["clip"].item(),
            "| sigma:", data["sigma_per_step"].item()
        )

print("\nTEST FILE INVENTORY")

for path in test_files:
    print(path.relative_to(BASE_DIR))

print("\nDATA INSPECTION COMPLETE")
print("Validation files:", len(validation_files))
print("Test files:", len(test_files))
print("Public data checks: PASS")
print("Validation shape checks: PASS")
print("Public initialization checks: PASS")
print("Test observations not loaded")
