from ultralytics import YOLO
import os

# Load trained model
model = YOLO("x_ray_model_test/best.pt")

# Input & Output folders
input_folder = "x_ray_model_test/images"
output_folder = "output_images"

# Create output folder if not exists
os.makedirs(output_folder, exist_ok=True)

# Loop through all images
for img_name in os.listdir(input_folder):
    if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(input_folder, img_name)

        # Run prediction
        results = model(img_path)

        # Save result image
        save_path = os.path.join(output_folder, img_name)
        results[0].save(filename=save_path)

        print(f"Processed: {img_name}")

print("✅ All images processed!")