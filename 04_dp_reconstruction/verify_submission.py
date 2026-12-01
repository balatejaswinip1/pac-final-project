from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SUBMISSION = BASE_DIR / "submission"

verified = 0
total_images = 0

for seed in [42, 43, 44]:

    for batch_size in [1, 2, 4]:

        path = (
            SUBMISSION
            / f"seed{seed}"
            / f"batch{batch_size}_eps_4.npz"
        )

        assert path.exists(), f"Missing: {path}"

        with np.load(path, allow_pickle=False) as data:

            assert data.files == ["images"]

            images = data["images"]

            expected_shape = (
                100 // batch_size,
                batch_size,
                64
            )

            assert images.shape == expected_shape
            assert np.isfinite(images).all()
            assert images.min() >= 0
            assert images.max() <= 1

            verified += 1
            total_images += images.shape[0] * images.shape[1]

            print(f"PASS: {seed} | B={batch_size} | {images.shape}")

assert verified == 9
assert total_images == 900

print("\nSUBMISSION VERIFICATION COMPLETE")
print("Verified files:", verified)
print("Total predictions:", total_images)