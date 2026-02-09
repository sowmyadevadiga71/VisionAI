import cv2
import matplotlib.pyplot as plt
import random
import os

# -------- CHANGE THESE PATHS IF NEEDED --------
aptos_path = "data/raw/aptos/train_images/train_images"
eyepacs_path = "data/raw/eyepacs/train"

def show_random_image(folder, title):
    img_name = random.choice(os.listdir(folder))
    img_path = os.path.join(folder, img_name)

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(img)
    plt.title(title)
    plt.axis("off")
    plt.show()

show_random_image(aptos_path, "APTOS Retinal Image")
show_random_image(eyepacs_path, "EyePACS Retinal Image")
