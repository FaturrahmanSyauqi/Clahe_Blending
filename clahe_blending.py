import cv2
import numpy as np
import os

def apply_gamma_correction(image, gamma=1.2):
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def apply_clahe_lab(image, clip_limit=1.5, grid_size=(8, 8)):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

def apply_denoising(image, h=5):
    return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)

def apply_unsharp_mask(image, strength=1.5):
    blurred = cv2.GaussianBlur(image, (0, 0), 2)
    return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)

def preprocess_image(image_path, output_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Gagal memuat gambar: {image_path}")
        return
    
    img_bright = apply_gamma_correction(image, gamma=1.2)
    img_clahe = apply_clahe_lab(img_bright, clip_limit=1.5)
    img_denoise = apply_denoising(img_clahe, h=5)
    img_sharp = apply_unsharp_mask(img_denoise, strength=0.5)
    
    cv2.imwrite(output_path, img_sharp)
    print(f"Hasil di simpan di: {output_path}")

def process_images_in_folder(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            preprocess_image(input_path, output_path)
    
    print("Proses selesai.")

# path input dan output
input_folder = "D:/Kuliah/TA/Dataset/Biji Lada Lengkap CLAHE Blending 224x224/valid/images"  
output_folder = "D:/Kuliah/TA/Dataset/Biji Lada Lengkap CLAHE Blending 224x224/valid/images val"  
process_images_in_folder(input_folder, output_folder)


