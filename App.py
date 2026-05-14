import io
import qrcode
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import Table, TableStyle
from reportlab.lib.units import inch
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

from flask import Flask, render_template, request, jsonify, g, send_file
from main import process_plate
import base64
import cv2
import numpy as np
import sqlite3
from datetime import datetime, date
import os
from db import init_db, car_entry, car_exit, get_dashboard_stats, get_all_active_vehicles
#New
from db import validate_admin

from billing import compute_fee

DB_PATH = 'parking.db'
TOTAL_SLOTS = 20  # match this with db.py


app = Flask(__name__, template_folder='templates')


@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

# helper
def now_iso():
    return datetime.now().isoformat(sep=' ', timespec='seconds')

# get db connection
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

#NEw
@app.route('/')
def login_page():
    return render_template('login.html')

#New Dashboard root
@app.route('/dashboard')
def dashboard():
    return render_template('index.html', total_slots=TOTAL_SLOTS)



# api endpoint
@app.route('/api/capture', methods=['POST'])
def api_capture():
    body = request.get_json()
    image_data = body.get('image')  # expecting base64 string

    if not image_data:
        return jsonify({"error": "No image received"}), 400

    # convert base64 to OpenCV image
    header, encoded = image_data.split(',', 1)
    data = base64.b64decode(encoded)
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Calls detection pipeline
    result = process_plate(img, debug=False)
    # print("OCR result:", result)

    # Convert the image to base64
    _, buffer = cv2.imencode('.jpg', result['image'])
    img_base64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode()

    # convert ocr output to match frontend
    for det in result['detections']:
        x1, y1, x2, y2 = det['bbox']
        plate_crop = result['image'][y1:y2, x1:x2]
        _, buf_crop = cv2.imencode('.jpg', plate_crop)
        det['crop'] = "data:image/jpeg;base64," + base64.b64encode(buf_crop).decode()

        # map keys for frontend
        det['plate'] = det.get('plate_text', '')  # for frontend
        det['confidence'] = det.get('ocr_confidence', 0.0)

    return jsonify({"detections": result['detections'], "annotated_image": img_base64})



@app.route('/api/ocr', methods=['POST'])
def api_ocr():
    body = request.get_json()
    img_data = body.get('image')

    if not img_data:
        return jsonify({"error": "No image"}), 400

    # decode base64 to opencv
    header, encoded = img_data.split(',', 1)
    data = base64.b64decode(encoded)
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    result = process_plate(img, debug=False)

    if result['detections']:
        plate_text = result['detections'][0]['plate_text']
        ocr_conf = result['detections'][0]['ocr_confidence']
    else:
        plate_text = ""
        ocr_conf = 0.0

    return jsonify({"plate": plate_text, "confidence": ocr_conf})



@app.route('/api/entry', methods=['POST'])
def api_entry():
    data = request.get_json() or {}
    plate = (data.get('plate') or '').strip().upper()
    if not plate:
        return jsonify({"error": "plate required"}), 400

    result = car_entry(plate)
    if result["status"] == "blocked":
        return jsonify({"error": result["message"]}), 403
    if result["status"] == "exists":
        return jsonify({"error": result["message"]}), 400
    elif result["status"] == "full":
        return jsonify({"error": result["message"]}), 400
    else:
        return jsonify(result)


@app.route('/api/exit', methods=['POST'])
def api_exit():
    data = request.get_json() or {}
    plate = (data.get('plate') or '').strip().upper()
    if not plate:
        return jsonify({"error": "plate required"}), 400


    result = car_exit(plate)
    if result["status"] == "not_found":
        return jsonify({"error": result["message"]}), 404
    else:
        return jsonify(result)


@app.route('/api/vehicles/current')
def api_current():
    vehicles = get_all_active_vehicles()
    return jsonify({"vehicles": vehicles})


@app.route('/api/history', methods=['GET'])
def api_history():
    db = get_db()
    c = db.cursor()
    c.execute("""
        SELECT p.id, p.plate, p.slot, p.entry_time, p.exit_time, p.fee,
               vs.status as manual_status
        FROM parking p
        LEFT JOIN vehicle_status vs ON vs.plate = p.plate
        ORDER BY p.entry_time DESC
    """)
    rows = [dict(r) for r in c.fetchall()]
    db.close()
    return jsonify({"history": rows})


@app.route('/api/stats')
def api_stats():
    stats = get_dashboard_stats()
    return jsonify(stats)

#New
@app.route('/api/admin/login', methods=['POST'])
def admin_login():
    data = request.get_json()
    user = data.get("username")
    pwd = data.get("password")

    if validate_admin(user,pwd):
        return jsonify({"status":"ok"})
    else:
        return jsonify({"status":"fail"}),401

#new
@app.route('/api/vehicle/status', methods=['POST'])
def change_vehicle_status():
    data = request.get_json() or {}
    plate = (data.get("plate") or "").strip().upper()
    status = (data.get("status") or "").strip().upper()  # expected 'BLACKLIST' or 'WHITELIST'

    if not plate or status not in ("BLACKLIST", "WHITELIST"):
        return jsonify({"error": "plate and valid status required"}), 400

    from db import set_vehicle_status
    set_vehicle_status(plate, status)
    return jsonify({"status":"ok", "plate": plate, "new_status": status})

#new
@app.route("/slots")
def slots_page():
    return render_template("slots.html")

#new
from db import get_all_slots

@app.route("/api/slots")
def api_slots():
    slots = get_all_slots()
    return jsonify({"slots": slots})

#Billing system
@app.route('/api/receipt/<plate>')
def generate_receipt(plate):
    db = get_db()
    c = db.cursor()

    # Get latest exited record
    c.execute("""
        SELECT * FROM parking 
        WHERE plate=? AND exit_time IS NOT NULL
        ORDER BY exit_time DESC LIMIT 1
    """, (plate,))
    row = c.fetchone()

    if not row:
        return jsonify({"error": "No completed parking record found"}), 404

    entry_time = row["entry_time"]
    exit_time = row["exit_time"]
    fee = row["fee"]
    slot = row["slot"]

    # Create memory buffer
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    elements = []

    styles = {
        "title": ParagraphStyle(
            name="TitleStyle",
            fontSize=18,
            textColor=colors.HexColor("#4361ee"),
            spaceAfter=10
        ),
        "normal": ParagraphStyle(
            name="NormalStyle",
            fontSize=12,
            spaceAfter=6
        )
    }

    # Title
    elements.append(Paragraph("SMART PARKING MANAGER", styles["title"]))
    elements.append(Paragraph("Automated Parking Receipt", styles["normal"]))
    elements.append(Spacer(1, 0.3 * inch))

    # Receipt table
    data = [
        ["Vehicle Plate:", plate],
        ["Slot:", str(slot)],
        ["Entry Time:", entry_time],
        ["Exit Time:", exit_time],
        ["Total Amount:", f"₹{fee}"]
    ]

    table = Table(data, colWidths=[150, 300])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.whitesmoke),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONTNAME", (0,0), (-1,-1), "Helvetica"),
        ("FONTSIZE", (0,0), (-1,-1), 12),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8)
    ]))

    elements.append(table)
    elements.append(Spacer(1, 0.5 * inch))

    # Generate QR
    upi_link = f"upi://pay?pa=smartparking@upi&pn=SmartParking&am={fee}&cu=INR"
    qr = qrcode.make(upi_link)

    qr_buffer = io.BytesIO()
    qr.save(qr_buffer)
    qr_buffer.seek(0)

    elements.append(Paragraph("Scan to Pay (UPI)", styles["normal"]))
    elements.append(Image(qr_buffer, width=2*inch, height=2*inch))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph("Thank you for using Smart Parking", styles["normal"]))

    doc.build(elements)
    buffer.seek(0)

    return send_file(buffer,
                     as_attachment=False,
                     download_name=f"{plate}_receipt.pdf",
                     mimetype='application/pdf')
    
#new
#Revenue Stats
@app.route('/analytics')
def analytics_page():
    return render_template('analytics.html')

@app.route("/api/analytics/revenue")
def revenue_analytics():
    db = get_db()
    c = db.cursor()

    c.execute("""
        SELECT DATE(exit_time) as day, SUM(fee) as total
        FROM parking
        WHERE exit_time IS NOT NULL
        GROUP BY DATE(exit_time)
        ORDER BY day
    """)

    rows = c.fetchall()

    data = [
        {"date": row["day"], "total": row["total"] or 0}
        for row in rows
    ]

    return jsonify({"data": data})

#New
#Ocupency Analysis
@app.route("/api/analytics/occupancy")
def occupancy_analytics():
    db = get_db()
    c = db.cursor()

    # count parked vehicles
    c.execute("SELECT COUNT(*) as cnt FROM parking WHERE exit_time IS NULL")
    parked = c.fetchone()["cnt"]

    total = TOTAL_SLOTS

    percentage = 0
    if total > 0:
        percentage = round((parked / total) * 100)

    return jsonify({
        "parked": parked,
        "total": total,
        "percentage": percentage
    })
    
#New
@app.route('/api/report/today')
def generate_today_report():
    db = get_db()
    c = db.cursor()

    today = datetime.now().date()

    c.execute("""
        SELECT plate, entry_time, exit_time, fee
        FROM parking
        WHERE DATE(entry_time) = ?
    """, (today,))
    
    rows = c.fetchall()

    total_vehicles = len(rows)
    total_revenue = sum([r["fee"] or 0 for r in rows])

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    elements = []

    title_style = ParagraphStyle(
        name="Title",
        fontSize=18,
        textColor=colors.HexColor("#4361ee"),
        spaceAfter=15
    )

    normal_style = ParagraphStyle(
        name="Normal",
        fontSize=12,
        spaceAfter=6
    )

    elements.append(Paragraph("SMART PARKING MANAGER", title_style))
    elements.append(Paragraph("Full Day Parking Report", normal_style))
    elements.append(Paragraph(f"Date: {today}", normal_style))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph(f"Total Vehicles: {total_vehicles}", normal_style))
    elements.append(Paragraph(f"Total Revenue: ₹{total_revenue}", normal_style))
    elements.append(Spacer(1, 0.3 * inch))

    table_data = [["Plate", "Entry Time", "Exit Time", "Fee"]]

    for r in rows:
        table_data.append([
            r["plate"],
            r["entry_time"],
            r["exit_time"] or "-",
            f"₹{r['fee']}" if r["fee"] else "-"
        ])

    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONTSIZE", (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6)
    ]))

    elements.append(table)

    doc.build(elements)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=False,
        download_name=f"Parking_Report_{today}.pdf",
        mimetype="application/pdf"
    )










# db setup
if __name__ == '__main__':
    if not os.path.exists(DB_PATH):
        open(DB_PATH, 'a').close()
    with app.app_context():
        init_db()
    print("App running on http://127.0.0.1:5000")
    app.run(debug=True)


