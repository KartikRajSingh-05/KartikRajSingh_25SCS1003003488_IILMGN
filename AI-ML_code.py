import cv2
import numpy as np
import random


def flip_image(image, flip_code=1):
    """
    Flip the image horizontally or vertically.
    flip_code=1: horizontal flip
    flip_code=0: vertical flip
    flip_code=-1: both axes
    """
    return cv2.flip(image, flip_code)


def crop_image(image, crop_size=(200, 200)):
    """
    Randomly crop the image to the specified size.
    """
    h, w = image.shape[:2]
    crop_h, crop_w = crop_size

    if crop_h > h or crop_w > w:
        raise ValueError("Crop size should be smaller than the image dimensions.")

    # Random top-left corner
    x = random.randint(0, w - crop_w)
    y = random.randint(0, h - crop_h)

    return image[y:y + crop_h, x:x + crop_w]


def rotate_image(image, angle_range=(-30, 30)):
    """
    Rotate the image by a random angle within the specified range.
    """
    angle = random.uniform(*angle_range)
    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)
    rotated = cv2.warpAffine(image, rotation_matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    return rotated


def adjust_brightness(image, brightness_factor=0.5):
    """
    Randomly adjust brightness within the specified factor.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Scale V channel
    hsv[:, :, 2] = cv2.multiply(hsv[:, :, 2], brightness_factor)

    bright_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bright_img


def add_noise(image, mean=0, sigma=10):
    """
    Add Gaussian noise to the image.
    """
    gauss = np.random.normal(mean, sigma, image.shape).astype('uint8')
    noisy_image = cv2.add(image, gauss)

    return noisy_image


def augment_image(image):
    augmented_images = []

    # Original image
    augmented_images.append(image)

    # Flip horizontally
    flipped_h = flip_image(image, flip_code=1)
    augmented_images.append(flipped_h)

    # Flip vertically
    flipped_v = flip_image(image, flip_code=0)
    augmented_images.append(flipped_v)

    # Flip both axes
    flipped_both = flip_image(image, flip_code=-1)
    augmented_images.append(flipped_both)

    # Random crop
    for _ in range(3):  # Multiple random crops
        cropped_img = crop_image(image, crop_size=(200, 200))
        augmented_images.append(cropped_img)

    # Rotate
    for _ in range(3):
        rotated_img = rotate_image(image, angle_range=(-45, 45))
        augmented_images.append(rotated_img)

    # Brightness adjustment
    bright_img = adjust_brightness(image, brightness_factor=random.uniform(0.3, 1.5))
    augmented_images.append(bright_img)

    # Add Gaussian noise
    noisy_img = add_noise(image, sigma=15)
    augmented_images.append(noisy_img)

    return augmented_images


# Example usage
if __name__ == "__main__":
    # Load an example wildlife corridor image
    image_path = "wildlife_corridor.jpg"  # Replace with your image path
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found.")
    else:
        augmented_images = augment_image(image)

        # Display a subset of augmented images
        for idx, img in enumerate(augmented_images):
            cv2.imshow(f"Augmented Image {idx+1}", img)

        cv2.waitKey(0)
        cv2.destroyAllWindows()