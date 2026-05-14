import cv2
import numpy as np
import os



def cv2_imshow(img):

    cv2.imshow("Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


class PlatePreprocessing:
    def debug_save_plate_image(self, plate_image, filename):
        """Saves plate images  """
        debug_dir = "debug_plates"
        if not os.path.exists(debug_dir):
            os.makedirs(debug_dir)
        cv2.imwrite(f"{debug_dir}/{filename}", plate_image)


    def enhanced_preprocess(self, plate_image):
        """
        preprocessing plates so ocr accuracy can be improved
        """
        # Convert to gray
        if len(plate_image.shape) == 3:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_image

        # Resize small plates
        height, width = gray.shape

        if height < 50 or width < 150:
            scale_factor = max(100 / height, 300 / width)
            new_height = int(height * scale_factor)
            new_width = int(width * scale_factor)
            gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

        # doing different pre processing
        processed_images = []

        # Method 1: Simple threshold (OTSU)
        _, thresh_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_images.append(thresh_binary)

        # Method 0: Original Gray (normal gray)    This works best
        processed_images.append(gray)

        # Method 3: Morphological operations to clean noise
        kernel = np.ones((2, 2), np.uint8)
        morph_open = cv2.morphologyEx(thresh_binary, cv2.MORPH_OPEN, kernel)
        processed_images.append(morph_open)

        # # Method 5: Gaussian blur + threshold  not clear to read
        # blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        # _, thresh_blurred = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # processed_images.append(thresh_blurred)

        return processed_images
