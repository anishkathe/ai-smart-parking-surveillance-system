import cv2
import pytesseract
import re
from collections import Counter
from plate_preprocessing import PlatePreprocessing,cv2_imshow
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

class PlateOCR(PlatePreprocessing):
    def ocr_with_manual_backup(self, plate_image):
        """if advance ocr fails runs manual ocr
        """
        # Run advanced ocr
        text, conf = self.extract_best_text(plate_image)

        # if advanced ocr fails  run manual OCR
        if not text:
            print("Running manual ocr(no validation).....")
            text, conf = self.manual_ocr(plate_image)
            return text, conf  # raw result no validation check

        return text, conf

    def extract_best_text(self, plate_image):
        """
         Tries multiple ocr configrations  and picks the cleanest plate text

        """
        processed_images = self.enhanced_preprocess(plate_image)
        self.debug_save_plate_image(plate_image, "original_plate.jpg")
        for i, proc_img in enumerate(processed_images):
            self.debug_save_plate_image(proc_img, f"processed_{i}.jpg")

        configs = {
            8: r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',   #good
            7: r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',     #bad
            13: r'--oem 3 --psm 13 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',    #good
            6: r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',      #some times good some times bad
            10: r'--oem 3 --psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',    #mid
        }

        # tracks of best results per PSM
        results_per_psm = {}
        best_text = ""
        best_confidence = 0

        for psm, config in configs.items():
            psm_best_text = ""
            psm_best_conf = -1  # start from -1 to include 0-confidence text we mostly get o.oo confid

            for i, processed_img in enumerate(processed_images):
                try:
                    data = pytesseract.image_to_data(
                        processed_img,
                        config=config,
                        output_type=pytesseract.Output.DICT
                    )

                    text_parts = []
                    total_confidence = 0
                    count = 0

                    for j in range(len(data['text'])):
                        text = data['text'][j].strip()
                        try:
                            conf = int(data['conf'][j])
                        except:
                            conf = 0
                        # Relaxed filter: accept non-empty text
                        if text:
                            text_parts.append(text)
                            total_confidence += conf
                            count += 1

                    if count > 0:
                        avg_conf = total_confidence / count
                        current_text = ''.join(text_parts)

                        print(f"[PSM {psm}] Preprocess {i}: '{current_text}' (Conf: {avg_conf:.2f})")

                        # Choose the best from all preprocessed images
                        if avg_conf > psm_best_conf:
                            psm_best_conf = avg_conf
                            psm_best_text = current_text

                        if avg_conf > best_confidence:
                            best_confidence = avg_conf
                            best_text = current_text

                except Exception as e:
                    print(f"OCR error PSM {psm}: {e}")
                    continue

            # Force inclusion of Original Gray (processed_images[0]) if all failed
            if not psm_best_text and len(processed_images) >= 0:
                try:
                    text = pytesseract.image_to_string(processed_images[0], config=config).strip()
                    if text:
                        psm_best_text = text
                        psm_best_conf = 0
                except:
                    pass

            # Validate PSM result
            validated = self.fix_plate_text(psm_best_text)
            results_per_psm[psm] = {
                'raw_text': psm_best_text,
                'confidence': psm_best_conf,
                'validated_plate': validated
            }

        print("\nOCR RESULTS____")
        for psm, result in results_per_psm.items():
            print(f"PSM {psm}:")
            print(f"  Raw Text: {result['raw_text']}")
            print(f"  Confidence: {result['confidence']:.2f}")
            print(f"  Validated Plate: {result['validated_plate']}")
            print("-" * 35)

        # print("Debug:", text)

        best_text, best_confidence = smart_select_best(results_per_psm)
        print(f"\n✅ Final Smart Selected Plate: {best_text} (Conf: {best_confidence:.2f})")
        return best_text, best_confidence

    def manual_ocr(self, plate_image):
        """
        Manual back up ocr if enhance ocr fails
        Returns raw OCR text as it is no validation applied because it almost correct every time so its better then nothing
        """
        print("Manual processing started...")

        # Convert to gray
        if len(plate_image.shape) == 3:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_image

        # Resize if too small
        height, width = gray.shape
        if height < 30 or width < 100:
            scale = 3.0
            new_size = (int(width * scale), int(height * scale))
            gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_CUBIC)


        results = []
        processed = gray
        custom_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        try:
            text = pytesseract.image_to_string(processed, config=custom_config).strip()
            data = pytesseract.image_to_data(processed, config=custom_config, output_type=pytesseract.Output.DICT)
            confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
            avg_conf = sum(confidences) / len(confidences) if confidences else 0
            print(f"Result (raw): '{text}', Confidence: {avg_conf:.2f}")
            results.append((text, avg_conf))
        except Exception as e:
            print(f"Manual ocr error: {e}")


        if results:
            return max(results, key=lambda x: x[1])
        return "", 0

    def fix_plate_text(self, text):
        """
        Validate and correction the ocr text to indian number plate format: AA11AA1111
        and ocr corrections like 0>O , Z>2 etc
        """
        if not text or text.isspace():
            return ""

        # Clean and uppercase
        original_text = text.upper()
        text = re.sub(r'[^A-Z0-9]', '', original_text)

        if len(text) < 5:
            return ""

        print(f"🔧 Validating: '{original_text}' -> '{text}'")

        # Valid Indian state codes
        state_codes = {
            'AN', 'AP', 'AR', 'AS', 'BR', 'CH', 'CG', 'DD', 'DL', 'DN', 'GA', 'GJ',
            'HP', 'HR', 'JH', 'JK', 'KA', 'KL', 'LA', 'LD', 'MH', 'ML', 'MN', 'MP',
            'MZ', 'NL', 'OD', 'PB', 'PY', 'RJ', 'SK', 'TN', 'TR', 'TS', 'UK', 'UP', 'WB'
        }

        # try exact pattern matching
        match = re.match(r'^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})$', text)  # Changed to 1-2 letters for series
        if match:
            state, district, series, number = match.groups()
            if state in state_codes:
                formatted = f"{state}{district.zfill(2)}{series}{number.zfill(4)}"
                print(f"✅ Exact match: {formatted}")
                return formatted

        # advance ocr corrections

        # try to identify state code
        state_candidate = text[:2]

        # Correct common misreads. It was reading a extra I at the start
        if text.startswith("IMH"):
            text = text[1:]
            state_candidate = text[:2]

        # Common state code corrections
        state_corrections = {
            'OD': 'OD', 'OR': 'OD', '0D': 'OD', 'O1': 'OD',
            'KA': 'KA', 'K4': 'KA', 'K0': 'KA',
            'MH': 'MH', 'IM': 'MH', 'BM':'MH', 'IT':'TN',
            'M4': 'MH', 'M1': 'MH', 'GJ': 'GJ', 'IJ': 'GJ', 'PJ': 'GJ', '6J': 'GJ', 'GI': 'GJ'
        }
        if state_candidate not in state_codes:
            state_candidate = state_corrections.get(state_candidate, state_candidate)

        if state_candidate not in state_codes:
            print(f"Invalid state code: {state_candidate}")
            return ""

        # Process remaining text after state code
        remaining_text = text[2:]
        print(f"    State: {state_candidate}, Remaining: {remaining_text}")

        # District part digits only
        district_match = re.match(r'^([A-Z0-9]{1,2})', remaining_text)
        if not district_match:
            return ""

        district_raw = district_match.group(1)
        # Digit corrections to district letter>digit
        district = (district_raw.replace('O', '0').replace('D', '0')
                    .replace('I', '1').replace('L', '1')
                    .replace('S', '5').replace('B', '8')
                    .replace('Z', '2').replace('A', '4'))

        # makes sure district is only digits
        district = re.sub(r'[^0-9]', '', district)
        if not district:
            return ""

        remaining_text = remaining_text[len(district_raw):]
        print(f"    District: {district} (from {district_raw}), Remaining: {remaining_text}")

        #Series part letters
        #extracts 2 letters from the oce text
        series_match = re.match(r'^([A-Z0-9]{1,2})', remaining_text)  # Limit to 2 characters
        if not series_match:
            return ""

        series_raw = series_match.group(1)
        # letter corrections to series digit>letter
        series = (series_raw.replace('0', 'O').replace('1', 'I')
                  .replace('4', 'A').replace('5', 'S')
                  .replace('8', 'B').replace('2', 'Z'))

        # Remove any remaining digits from series and ensure max 2 letters
        series = re.sub(r'[^A-Z]', '', series)
        if not series:
            return ""

        # Limits series to 2 characters
        if len(series) > 2:
            series = series[:2]
            print(f"Warning: Series changed from {series_raw} to {series}")


        remaining_text = remaining_text[len(series_raw):]
        print(f"Series: {series} From {series_raw}, Remaining: {remaining_text}")

        #Number part digits only

        number_raw = remaining_text[:4]  # Max 4 digits
        # digit corrections to number letter>digit
        number = (number_raw.replace('O', '0').replace('D', '0')
                  .replace('I', '1').replace('L', '4')
                  .replace('S', '5').replace('B', '8')
                  .replace('Z', '2').replace('A', '4')
                  .replace('T', '1').replace('J', '1'))

        # ensures its is only digit and max 4
        number = re.sub(r'[^0-9]', '', number)
        if len(number) > 4:
            number = number[:4]  # Take only first 4 digits
        if not number:
            return ""

        print(f"Number: {number} from {number_raw}")

        # Final validation and formatting
        formatted = f"{state_candidate}{district.zfill(2)}{series}{number.zfill(4)}"

        # Validate total length should be 10
        if len(formatted) != 10:
            print(f"Invalid length: {formatted} ({len(formatted)} chars, expected 10)")
            # Try to auto-correct
            if len(formatted) == 11 and len(series) == 3:
                # If series has 3 letters shorterns  to 2
                series = series[:2]
                formatted = f"{state_candidate}{district.zfill(2)}{series}{number.zfill(4)}"
                if len(formatted) == 10:
                    print(f"Auto-corrected: {formatted}")
                    return formatted
            return ""

        print(f"Validated plate: {formatted}")
        return formatted

def smart_select_best(results_per_psm, debug=False):
    """
    Picks the best ocr result
    when confidences is 0
    """

    entries = []
    for psm, info in results_per_psm.items():
        raw = (info.get('raw_text') or "").upper().strip()
        raw = re.sub(r'[^A-Z0-9]', '', raw)  # clean
        validated = (info.get('validated_plate') or "").upper().strip()
        conf = float(info.get('confidence') or 0.0)
        if raw:
            entries.append({'raw': raw, 'validated': validated, 'conf': conf, 'psm': psm})

    if not entries:
        return "", 0.0

    # Frequency
    freq = Counter(e['raw'] for e in entries)
    first_index = {}
    for idx, e in enumerate(entries):
        if e['raw'] not in first_index:
            first_index[e['raw']] = idx

    # common OCR confusions
    confusion_map = str.maketrans({
        'O': '0', 'D': '0', 'Q': '0',
        'I': '1', 'L': '1',
        'Z': '2', 'S': '5', 'B': '8', 'G':'6', 'T':'7'
    })

    def plate_score(text):
        """Return integer score higher = more plate-like"""
        if not text:
            return 0
        score = 0
        # direct regex match
        m = re.match(r'^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{4})$', text)
        if m:
            score += 200
            # reward 2-digit RTO
            if len(m.group(2)) == 2:
                score += 15
        # mapped text and test again
        mapped = text.translate(confusion_map)
        m2 = re.match(r'^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{4})$', mapped)
        if m2:
            score += 100
            if len(m2.group(2)) == 2:
                score += 8
        # reward digits count
        score += sum(1 for c in text if c.isdigit()) * 3
        # reward reasonable length
        if 8 <= len(text) <= 10:
            score += 8
        # reward if starts with two letters
        if re.match(r'^[A-Z]{2}', text):
            score += 2
        return score

    # calculates avg confidence per output
    avg_conf = {}
    for cand in freq:
        confs = [e['conf'] for e in entries if e['raw'] == cand]
        avg_conf[cand] = sum(confs) / len(confs) if confs else 0.0

    # sorting
    scored = []
    for cand in freq:
        s = plate_score(cand)
        scored.append((s, freq[cand], avg_conf[cand], -first_index[cand], cand))

    # Sort descending higher score wins
    scored.sort(reverse=True)

    if debug:
        print("SMART SELECT CANDIDATES (score, count, avg_conf, -first_index, cand):")
        for t in scored:
            print(" ", t)

    best = scored[0][-1]
    return best, avg_conf[best]
