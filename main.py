from plate_detector import PlateDetector
# from plate_preprocessing import cv2_imshow

def process_plate(image, debug=False):
    """
    Accepts an image
    returns dict with plate detection results and image.
    """
    # Initialize your OCR detector
    plate_ocr = PlateDetector('models/best.pt')

    # Detect plates normally
    result = plate_ocr.detect(image, debug=debug)

    # If detection fails try manual debug
    if not result['detections'] or not result['detections'][0]['plate_text']:
        result = plate_ocr.detect(image, debug=True)

    # Return result dict
    return result

# def main():
#     plate_ocr = IndianPlateOCR('models/best.pt')
#     capture_img = 'Test Photos/WIN_20251005_05_51_37_Pro.jpg'
#
#     print("Processing image with debug...")
#
#     # Try with normal processing
#     # NOTE: I'm passing debug=True directly to save a step, you can change this
#     result = plate_ocr.detect_plates(capture_img, debug=False) # Start with normal mode
#
#     # If still output try with manual
#     if not result['detections'] or not result['detections'][0]['plate_text']:
#         print("\nTRYING MANUAL DEBUGGING ")
#         result = plate_ocr.detect_plates(capture_img, debug=True)
#
#     # Display final result image
#     print("\nFinal annotated image")
#     cv2_imshow(result['image'])
#
#
#
#     # Print details
#     for i, detection in enumerate(result['detections']):
#         print(f"\nDetection {i+1}:")
#         print(f"  Plate Text: '{detection['plate_text']}'")
#         print(f"  Raw Text: '{detection['raw_text']}'")
#         print(f"  Detection Confidence: {detection['confidence']:.2f}")
#         print(f"  OCR Confidence: {detection['ocr_confidence']:.2f}")
#         print(f"  Bounding Box: {detection['bbox']}")
#
#
# if __name__ == "__main__":
#     main()

