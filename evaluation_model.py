from pathlib import Path
import tensorflow as tf

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "leaflens_model.keras"
TEST_DIR = BASE_DIR / "dataset" / "processed" / "test"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 4

print("=" * 50)
print("LEAFLENS - MODEL EVALUATION")
print("=" * 50)

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load test images
test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

# Normalize test images
test_data = test_data.map(
    lambda x, y: (x / 255.0, y)
)

# Evaluate model
loss, accuracy = model.evaluate(test_data)

print("\nEVALUATION RESULTS")
print("-" * 50)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("=" * 50)
print("Model evaluation completed!")