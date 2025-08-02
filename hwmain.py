import requests
from PIL import Image
from io import BytesIO
from config import HF_API_KEY  

def restore_image(prompt, image_path, mask_path):
    API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2-inpainting"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}

    with open(image_path, "rb") as img_file:
        image_data = img_file.read()
    with open(mask_path, "rb") as mask_file:
        mask_data = mask_file.read()

    payload = {"inputs": prompt}

    files = {
        "image": ("image.png", image_data, "image/png"),
        "mask_image": ("mask.png", mask_data, "image/png"),
    }

    response = requests.post(API_URL, headers=headers, json=payload, files=files)

    if response.status_code == 200:
        return Image.open(BytesIO(response.content))
    else:
        raise Exception(f"Failed with status {response.status_code}: {response.text}")

def main():
    print("🧼 AI Image Restoration Tool")
    print("Fix tears, scratches, and blemishes in images using a mask.")
    print("Type 'exit' anytime to quit.\n")

    while True:
        prompt = input("Enter your restoration prompt (or 'exit' to quit):\n")
        if prompt.lower() == "exit":
            break

        image_path = input("Enter path to damaged image (e.g., damaged.png):\n")
        if image_path.lower() == "exit":
            break

        mask_path = input("Enter path to damage mask (e.g., mask.png):\n")
        if mask_path.lower() == "exit":
            break

        try:
            print("\nProcessing restoration...")
            result = restore_image(prompt, image_path, mask_path)
            result.show()

            save = input("Save the restored image? (yes/no): ").strip().lower()
            if save == "yes":
                filename = input("Enter filename (without extension): ").strip()
                result.save(f"{filename}.png")
                print(f"✅ Saved as {filename}.png\n")
            print("-" * 60)
        except Exception as e:
            print(f"⚠️ Error: {e}\n")

if __name__ == "__main__":
    main()
