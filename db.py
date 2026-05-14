import sqlite3
from flask import g
from datetime import datetime, date
from billing import compute_fee

DB_PATH = 'parking.db'
TOTAL_SLOTS = 20

#connection
def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

def close_db(e=None):
    db = g.pop('db', None)
    if db is not None:
        db.close()

# db
def init_db():
    db = get_db()
    c = db.cursor()

    # Parking table
    c.execute("""
    CREATE TABLE IF NOT EXISTS parking (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plate TEXT NOT NULL,
        status TEXT DEFAULT 'WHITELIST',
        slot INTEGER,
        entry_time TEXT NOT NULL,
        exit_time TEXT,
        fee REAL DEFAULT 0
    )
    """)

    # Admin table
    c.execute("""
    CREATE TABLE IF NOT EXISTS admin (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT
    )
    """)

    # inside init_db() after parking and admin table creation
    c.execute("""
    CREATE TABLE IF NOT EXISTS vehicle_status (
        plate TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        updated_at TEXT
    )
    """)

    # Insert default admin
    c.execute("DELETE FROM admin")  # clear old
    c.execute(
        "INSERT INTO admin (username, password) VALUES (?, ?)",
        ("anish", "anish123")
    )

    db.commit()



#find empty slot
def get_next_slot():
    db = get_db()
    c = db.cursor()
    c.execute("SELECT slot FROM parking WHERE exit_time IS NULL ORDER BY slot")
    occupied = [row['slot'] for row in c.fetchall()]
    for s in range(1, TOTAL_SLOTS+1):
        if s not in occupied:
            return s
    return None

# Entry
def car_entry(plate):
    db = get_db()
    c = db.cursor()
    # BEFORE checking existing parked rows, add:
    c.execute("SELECT status FROM vehicle_status WHERE plate=?", (plate,))
    vs = c.fetchone()
    if vs and vs['status'] == 'BLACKLIST':
        return {"status": "blocked", "message": "Vehicle is blacklisted (manual block)"}

    # check if car already exists
    c.execute("SELECT * FROM parking WHERE plate=? AND exit_time IS NULL", (plate,))
    if c.fetchone():
        return {"status":"exists","message":"Car already parked"}

    # find available slot
    c.execute("SELECT slot FROM parking WHERE exit_time IS NULL")
    occupied_slots = [r[0] for r in c.fetchall()]
    available_slot = next((s for s in range(1, TOTAL_SLOTS+1) if s not in occupied_slots), None)
    if not available_slot:
        return {"status":"full","message":"Parking full"}

    entry_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO parking (plate, entry_time, slot) VALUES (?, ?, ?)", (plate, entry_time, available_slot))
    db.commit()  # <-- VERY IMPORTANT
    return {"status":"ok","plate":plate,"slot":available_slot,"entry_time":entry_time}


# exit
def car_exit(plate):
    db = get_db()
    c = db.cursor()
    c.execute("SELECT id, entry_time, slot FROM parking WHERE plate=? AND exit_time IS NULL", (plate,))
    row = c.fetchone()
    if not row:
        return {"status":"not_found","message":"Car not found"}

    exit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fee = compute_fee(row[1], exit_time)   # <-- Pass exit_time as second argument
    c.execute("UPDATE parking SET exit_time=?, fee=? WHERE id=?", (exit_time, fee, row[0]))
    db.commit()
    return {"status":"ok","plate":plate,"slot":row[2],"fee":fee,"exit_time":exit_time}


# parked vehicles
def get_all_active_vehicles():
    db = get_db()
    c = db.cursor()
    c.execute("SELECT * FROM parking WHERE exit_time IS NULL ORDER BY entry_time DESC")
    rows = [dict(r) for r in c.fetchall()]
    return rows

# Get details like sots, total parked cars, earnings, avilabel slots
def get_dashboard_stats():
    db = get_db()
    c = db.cursor()

    c.execute("SELECT COUNT(*) as cnt FROM parking WHERE exit_time IS NULL")
    parked_count = c.fetchone()['cnt']
    available_slots = TOTAL_SLOTS - parked_count

    today_str = date.today().isoformat()
    c.execute("SELECT SUM(fee) as total FROM parking WHERE exit_time LIKE ?", (today_str+'%',))
    row = c.fetchone()
    earnings_today = row['total'] if row['total'] else 0

    return {
        "parked_count": parked_count,
        "available_slots": available_slots,
        "earnings_today": round(earnings_today,2),
        "total_slots": TOTAL_SLOTS
    }

#New
def validate_admin(username, password):
    db = get_db()
    c = db.cursor()
    c.execute("SELECT * FROM admin")
    rows = c.fetchall()
    print("ADMINS IN DB:", rows)   # DEBUG LINE

    c.execute("SELECT * FROM admin WHERE username=? AND password=?",
              (username,password))
    row = c.fetchone()
    print("LOGIN RESULT:", row)   # DEBUG LINE
    return row is not None

#New
from datetime import datetime

def set_vehicle_status(plate, status):
    """
    Upsert into vehicle_status so we can store a blacklist/whitelist
    even for plates not currently in parking table.
    """
    db = get_db()
    c = db.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Upsert: insert or replace the status row
    c.execute("""
        INSERT INTO vehicle_status (plate, status, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(plate) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at
    """, (plate, status, now))
    db.commit()
    
#New
def get_all_slots():
    db = get_db()
    c = db.cursor()

    # Get all currently occupied slots
    c.execute("""
        SELECT slot, plate
        FROM parking
        WHERE exit_time IS NULL
    """)
    occupied_rows = c.fetchall()

    occupied_map = {row["slot"]: row["plate"] for row in occupied_rows}

    slots = []
    for slot_num in range(1, TOTAL_SLOTS + 1):
        if slot_num in occupied_map:
            slots.append({
                "slot_number": slot_num,
                "occupied": True,
                "plate": occupied_map[slot_num]
            })
        else:
            slots.append({
                "slot_number": slot_num,
                "occupied": False,
                "plate": None
            })

    return slots


