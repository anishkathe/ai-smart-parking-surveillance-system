import cv2
from ultralytics import YOLO
from plate_ocr import PlateOCR,smart_select_best

class PlateDetector(PlateOCR):
    def __init__(self, model_path='best.pt'):

        super().__init__()
        self.model = YOLO(model_path)

        self.plate_patterns = [
            r'[A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,2}\s?\d{1,4}',
            r'[A-Z]{2}\s?\d{2}\s?[A-Z]{2}\s?\d{4}',
            r'[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{1,4}',
        ]

    def detect(self, image_path, confidence_threshold=0.5, debug=False):
        """
           detects plates and runs ocr on them

        """
        # Reading image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
        else:
            image = image_path
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Main detection
        results = self.model(image_rgb, conf=confidence_threshold)
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    # giving bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])

                    # print(f"\nProcessing Detection {i + 1}.....")
                    print(f"Borderbox: [{x1}, {y1}, {x2}, {y2}]")
                    print(f"Confidence: {confidence:.2f}")

                    # license plate region
                    plate_roi = image[y1:y2, x1:x2]

                    if plate_roi.size == 0:
                        print("Empty plate ROI")
                        continue

                    print(f"Plate ROI shape: {plate_roi.shape}")

                    # doing ocr
                    if debug:
                        raw_text, ocr_confidence = self.manual_ocr(plate_roi)
                        formatted_text = raw_text  # Use raw output if auto dect fail
                    else:
                        # try advanced OCR first
                        raw_text, ocr_confidence = self.extract_best_text(plate_roi)

                        # If advanced OCR returned nothing, use manual processing
                        if not raw_text or raw_text.strip() == "":
                            print("Advanced OCR failed so using manual processings raw output...")
                            raw_text, ocr_confidence = self.manual_ocr(plate_roi)
                            formatted_text = raw_text  # Use raw manual output without validation
                        else:
                            # Here it means advanced Ocr worked now validating it
                            formatted_text = self.fix_plate_text(raw_text)
                            # If validation fails it still use the raw text
                            if not formatted_text:
                                formatted_text = raw_text



                    detection_info = {
                        'bbox': [x1, y1, x2, y2],
                        'confidence': confidence,
                        'plate_text': formatted_text,
                        'raw_text': raw_text,
                        'ocr_confidence': ocr_confidence
                    }

                    detections.append(detection_info)

                    # Draws bounding box
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Draws text on image
                    display_text = formatted_text if formatted_text else "No Text"
                    text = f"{display_text} ({confidence:.2f})"
                    cv2.putText(image, text, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return {
            'image': image,
            'detections': detections
        }