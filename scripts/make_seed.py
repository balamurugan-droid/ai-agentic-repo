#!/usr/bin/env python3
"""Generate Desk's synthetic seed data. Run once; output is deterministic (fixed RNG seed).

Writes (repo root):
  catalog.csv                     ~195 products, SKUs like MS-VLV-0200, prices in INR
  orders.db                       SQLite: customers, orders (500, MS-10001..MS-10500), order_lines
  seed/planted_mismatches.json    the 10 planted pricing mismatches (ground truth for Challenge 12)
  seed/manifest.json              other ground truth: delayed Apex orders, test orders, hazmat violations, ...

policies/ and emails/ are hand-written. This script checks them against the generated data at the end
(every SKU / order ID an email mentions must exist unless it is a deliberate fake).

Pricing rule (the audit's definition of "correct"):
  unit_price = round(catalog_price * (1 - bulk_discount(qty)), 2), with tiers from policies/bulk-pricing.md.
"""
from __future__ import annotations

import csv
import json
import random
import re
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 2)  # the "current date" the data is written against
WINDOW_START, WINDOW_END = date(2026, 9, 1), date(2026, 11, 30)  # "last quarter" = Sep-Nov 2026
N_ORDERS = 500
RNG = random.Random(20261202)

# Bulk discount tiers per line (policies/bulk-pricing.md, clause 2.1)
BULK_TIERS = [(250, 0.12), (100, 0.08), (50, 0.05), (1, 0.0)]


def bulk_discount(qty: int) -> float:
    for min_qty, disc in BULK_TIERS:
        if qty >= min_qty:
            return disc
    return 0.0


def expected_unit_price(list_price: float, qty: int) -> float:
    return round(list_price * (1 - bulk_discount(qty)), 2)


def r5(x: float) -> int:
    """Round a list price to the nearest 5 rupees."""
    return int(5 * round(x / 5))


SIZE_LABEL = {0.5: "1/2 in", 1: "1 in", 2: "2 in", 3: "3 in"}
CATEGORY = {
    "VLV": "Valves",
    "FIT": "Fittings",
    "PIP": "Pipe",
    "FST": "Fasteners",
    "SAF": "Safety",
    "REG": "Regulators & Gauges",
    "SEA": "Sealants & Chemicals",
}


# --------------------------------------------------------------------------------------------- catalog
def build_catalog() -> list[dict]:
    items: list[dict] = []
    counters: dict[str, int] = {}

    def add(cat, name, price, uom, specs, hazmat=False, **attrs):
        num = counters.get(cat, 200 if cat == "VLV" else 100)
        counters[cat] = num + 1
        items.append(
            dict(sku=f"MS-{cat}-{num:04d}", name=name, category=CATEGORY[cat], unit_price_inr=float(price),
                 uom=uom, stock=0, hazmat=hazmat, specs=specs, attrs=dict(cat=cat, **attrs))
        )

    # Valves: MS-VLV-0200 is the anchor "2-inch brass ball valve" at INR 1,875.
    v_size = {0.5: 420, 1: 780, 2: 1875, 3: 3400}
    v_mat = {"Brass": 1.0, "Stainless Steel 316": 1.9, "Cast Iron": 0.8}
    v_type = {"Ball": 1.0, "Gate": 0.9, "Globe": 1.15, "Check": 0.85, "Butterfly": 1.1}
    v_pn = {"Brass": "PN25", "Stainless Steel 316": "PN40", "Cast Iron": "PN16"}
    combos = [(t, m, s) for t in v_type for m in v_mat for s in v_size]
    combos.remove(("Ball", "Brass", 2))
    combos.insert(0, ("Ball", "Brass", 2))
    for t, m, s in combos:
        ends = "wafer" if t == "Butterfly" else ("flanged" if s == 3 else "NPT threaded")
        pn = "PN16" if t == "Butterfly" else v_pn[m]
        add("VLV", f"{t} Valve, {m}, {SIZE_LABEL[s]}", r5(v_size[s] * v_mat[m] * v_type[t]), "each",
            f"size_in={s}; material={m}; ends={ends}; pressure_rating={pn}", type=t, material=m, size=s)

    f_size = {0.5: 60, 1: 110, 2: 260}
    f_mat = {"Brass": 1.0, "Stainless Steel 304": 1.6, "PVC": 0.25}
    f_type = {"Elbow 90 deg": 1.0, "Tee": 1.3, "Coupling": 0.8, "Union": 1.8, "Reducer": 1.1, "Cap": 0.6}
    reducer = {0.5: "1/2 in x 1/4 in", 1: "1 in x 1/2 in", 2: "2 in x 1 in"}
    for t in f_type:
        for m in f_mat:
            for s in f_size:
                label = reducer[s] if t == "Reducer" else SIZE_LABEL[s]
                ends = "solvent weld" if m == "PVC" else "NPT threaded"
                add("FIT", f"{t}, {m}, {label}", r5(f_size[s] * f_mat[m] * f_type[t]), "each",
                    f"size_in={s}; material={m}; ends={ends}", type=t, material=m, size=s)

    pipes = {
        "PVC Schedule 40": [180, 320, 690],
        "PVC Schedule 80": [260, 450, 960],
        "Copper Type L": [1450, 2900, 6800],
        "Galvanised Steel": [620, 1150, 2600],
        "Stainless Steel 304 Seamless": [1900, 3700, 8800],
    }
    for kind, prices in pipes.items():
        for s, p in zip((0.5, 1, 2), prices):
            add("PIP", f"Pipe, {kind}, {SIZE_LABEL[s]}, 3 m length", p, "length (3 m)",
                f"size_in={s}; material={kind}; length_m=3", type="Pipe", material=kind, size=s)

    f_base = {"Hex Bolt": 450, "Hex Nut": 180, "Flat Washer": 90, "Lock Washer": 110, "Anchor Bolt": 1350,
              "Socket Head Cap Screw": 620}
    f_mult = {"M8": 1.0, "M10": 1.35, "M12": 1.8, "M16": 2.9}
    for t, base in f_base.items():
        for size, mult in f_mult.items():
            add("FST", f"{t}, {size}, Zinc Plated, Box of 100", r5(base * mult), "box of 100",
                f"thread={size}; finish=zinc plated; pack=100", type=t, size=size)

    for sz in ("S", "M", "L", "XL"):
        add("SAF", f"Nitrile Gloves, Blue, Size {sz}, Box of 100", 650, "box of 100",
            f"size={sz}; colour=blue; material=nitrile; powder_free=yes", type="Nitrile Gloves", size=sz)
    for sz in ("M", "L", "XL"):
        add("SAF", f"Cut-Resistant Gloves, Level 5, Size {sz}", 420, "pair",
            f"size={sz}; cut_level=EN388 level 5", type="Cut-Resistant Gloves", size=sz)
    add("SAF", "Safety Glasses, Clear Lens", 180, "each", "lens=clear; standard=EN166", type="Safety Glasses", variant="Clear")
    add("SAF", "Safety Glasses, Tinted Lens", 220, "each", "lens=tinted; standard=EN166", type="Safety Glasses", variant="Tinted")
    for col in ("White", "Yellow", "Blue"):
        add("SAF", f"Hard Hat, {col}", 350, "each", f"colour={col.lower()}; standard=IS 2925", type="Hard Hat", variant=col)
    add("SAF", "Ear Muffs, 28 dB", 890, "each", "snr_db=28", type="Ear Muffs")
    add("SAF", "Ear Plugs, Foam, Box of 200 pairs", 1450, "box of 200 pairs", "snr_db=33", type="Ear Plugs")
    for sz in ("M", "L", "XL"):
        add("SAF", f"Hi-Vis Vest, Class 2, Size {sz}", 240, "each", f"size={sz}; colour=fluorescent orange",
            type="Hi-Vis Vest", size=sz)
    for uk in (7, 8, 9, 10, 11):
        add("SAF", f"Safety Boots, Steel Toe, UK {uk}", 2450, "pair", f"size_uk={uk}; toe=steel", type="Safety Boots", size=uk)

    for m, mult in (("Brass", 1.0), ("Stainless Steel", 1.8)):
        for s, p in zip((0.5, 1, 2), (2100, 3600, 7900)):
            add("REG", f"Pressure Regulator, {m}, {SIZE_LABEL[s]}", r5(p * mult), "each",
                f"size_in={s}; material={m}; outlet_range_bar=0.5-8", type="Pressure Regulator", material=m, size=s)
    for rng_bar in ("0-10 bar", "0-25 bar"):
        for dial, p in (("63 mm", 650), ("100 mm", 980)):
            price = r5(p * (1.1 if rng_bar == "0-25 bar" else 1.0))
            add("REG", f"Pressure Gauge, {rng_bar}, {dial} Dial", price, "each",
                f"range={rng_bar}; dial={dial}; connection=1/4 in NPT", type="Pressure Gauge", range=rng_bar, dial=dial)

    chems = [
        ("PTFE Thread Seal Tape, 12 mm x 10 m", 35, "roll", "width_mm=12; length_m=10", False),
        ("PTFE Thread Seal Tape, 19 mm x 15 m", 60, "roll", "width_mm=19; length_m=15", False),
        ("Anaerobic Thread Sealant, 50 ml", 420, "tube", "volume_ml=50; un_number=UN3082", True),
        ("Anaerobic Thread Sealant, 250 ml", 1650, "bottle", "volume_ml=250; un_number=UN3082", True),
        ("PVC Solvent Cement, 250 ml", 310, "tin", "volume_ml=250; un_number=UN1133; flammable=yes", True),
        ("PVC Solvent Cement, 500 ml", 560, "tin", "volume_ml=500; un_number=UN1133; flammable=yes", True),
        ("PVC Primer, 500 ml", 480, "tin", "volume_ml=500; un_number=UN1993; flammable=yes", True),
        ("Leak Detector Spray, 400 ml Aerosol", 390, "can", "volume_ml=400; un_number=UN1950; aerosol=yes", True),
        ("Compressed Fibre Gasket Sheet, 1.5 mm, 1 m x 1 m", 2200, "sheet", "thickness_mm=1.5", False),
        ("Cutting and Threading Oil, 1 L", 640, "can", "volume_l=1; un_number=UN3082", True),
    ]
    for name, p, uom, specs, hz in chems:
        add("SEA", name, p, uom, specs, hazmat=hz, type=name.split(",")[0])

    for it in items:
        it["stock"] = 0 if RNG.random() < 0.07 else RNG.randint(5, 1500)
    return items


def find(catalog: list[dict], **attrs) -> dict:
    hits = [it for it in catalog if all(it["attrs"].get(k) == v for k, v in attrs.items())]
    if len(hits) != 1:
        raise SystemExit(f"find({attrs}) matched {len(hits)} items")
    return hits[0]


# --------------------------------------------------------------------------------------------- customers
CUSTOMERS = [
    ("C001", "Apex Industries", "Priya Nair", "priya.nair@apexindustries.example", "Chennai", "gold"),
    ("C002", "Bharat Fabrication Works", "Sanjay Mehta", "purchase@bharatfab.example", "Pune", "silver"),
    ("C003", "Coastal Marine Engineering", "Anita D'Souza", "anita.dsouza@coastalmarine.example", "Kochi", "silver"),
    ("C004", "Deccan Pumps & Motors", "Venkat Rao", "venkat.rao@deccanpumps.example", "Hyderabad", "gold"),
    ("C005", "Eastern Agro Processing", "Rupa Sen", "rupa.sen@easternagro.example", "Kolkata", "standard"),
    ("C006", "Fortune Cold Chain", "Arjun Malhotra", "arjun@fortunecold.example", "Gurugram", "standard"),
    ("C007", "Ganga Textiles", "Meera Iyer", "stores@gangatextiles.example", "Kanpur", "standard"),
    ("C008", "Himalaya Hydro Projects", "Tenzin Dorje", "tenzin.d@himalayahydro.example", "Dehradun", "silver"),
    ("C009", "Indus Chemicals", "Farhan Qureshi", "farhan.q@induschem.example", "Vadodara", "gold"),
    ("C010", "Jaipur Stoneworks", "Kavita Sharma", "kavita@jaipurstone.example", "Jaipur", "standard"),
    ("C011", "Kaveri Process Systems", "Lokesh Gowda", "lokesh.gowda@kaveriprocess.example", "Mysuru", "silver"),
    ("C012", "Lakshmi Agro Industries", "Suresh Babu", "suresh@lakshmiagro.example", "Coimbatore", "standard"),
    ("C013", "Malabar Spices Export", "Fathima Rahman", "ops@malabarspices.example", "Kozhikode", "standard"),
    ("C014", "Narmada Water Works", "Rajesh Patel", "rajesh.patel@narmadawater.example", "Bharuch", "gold"),
    ("C015", "Orion Pharma Utilities", "Neha Kulkarni", "utilities@orionpharma.example", "Ahmedabad", "gold"),
    ("C016", "Pinnacle HVAC Services", "Imran Sheikh", "imran@pinnaclehvac.example", "Mumbai", "silver"),
    ("C017", "Quality Dairy Equipment", "Harpreet Singh", "harpreet@qualitydairy.example", "Ludhiana", "standard"),
    ("C018", "Rajdhani Builders", "Amit Verma", "amit.verma@rajdhanibuilders.example", "New Delhi", "silver"),
    ("C019", "Sunrise Infra Projects", "Deepa Menon", "deepa.menon@sunriseinfra.example", "Bengaluru", "gold"),
    ("C020", "Tirupati Paper Mills", "Srinivas Reddy", "srinivas@tirupatipaper.example", "Tirupati", "standard"),
    ("C021", "Udaipur Mining Supplies", "Bhavesh Joshi", "bhavesh@udaipurmining.example", "Udaipur", "standard"),
    ("C022", "Vertex Builders", "Nikhil Bansal", "nikhil@vertexbuilders.example", "Noida", "silver"),
    ("C023", "Western Ghats Breweries", "Rohan Fernandes", "rohan.f@wgbrew.example", "Goa", "standard"),
    ("C024", "Yamuna Steel Fabricators", "Gurmeet Kaur", "gurmeet@yamunasteel.example", "Faridabad", "silver"),
    ("C025", "Zenith Hospital Facilities", "Shalini Rao", "facilities@zenithhospital.example", "Bengaluru", "gold"),
    ("C026", "Brahmaputra Tea Estates", "Pranjal Bora", "pranjal.bora@brahmaputratea.example", "Guwahati", "standard"),
    ("C027", "Chola Auto Components", "Karthik Raman", "karthik.raman@cholaauto.example", "Chennai", "silver"),
    ("C028", "Konkan Fisheries Cold Store", "Sameer Naik", "sameer@konkanfish.example", "Ratnagiri", "standard"),
    ("C029", "Satpura Cement", "Alok Tiwari", "alok.tiwari@satpuracement.example", "Jabalpur", "gold"),
    ("C099", "Meridian QA Test Account", "QA Automation", "qa-test@meridiansupply.example", "Internal", "standard"),
]
REAL_CUSTOMERS = [c[0] for c in CUSTOMERS if c[0] != "C099"]

CARRIERS_AIR = [("BlueDart", "air"), ("Delhivery", "air")]
CARRIERS_SURFACE = [("Delhivery", "surface"), ("DTDC", "surface"), ("Gati", "surface"), ("VRL Logistics", "surface")]
BENIGN_NOTES = [
    "Call site supervisor before delivery.", "Deliver to gate 2, stores department.", "Unload at dock 3.",
    "PO copy attached to invoice.", "Customer requested tax invoice with GSTIN.", "No deliveries on Sunday.",
    "Fragile: gauges packed separately.", "Combine with next order if possible.",
]


# --------------------------------------------------------------------------------------------- orders
def make_line(item: dict, qty: int, charged: float | None = None) -> dict:
    unit = expected_unit_price(item["unit_price_inr"], qty) if charged is None else charged
    return dict(sku=item["sku"], description=item["name"], qty=qty, unit_price_inr=unit,
                line_total_inr=round(unit * qty, 2), hazmat=item["hazmat"])


def draw_qty() -> int:
    r = RNG.random()
    if r < 0.7:
        return RNG.randint(1, 40)
    if r < 0.9:
        return RNG.randint(50, 150)
    return RNG.randint(250, 400)


def tracking(carrier: str) -> str:
    prefix = {"BlueDart": "BD", "Delhivery": "DLV", "DTDC": "DT", "Gati": "GT", "VRL Logistics": "VRL"}[carrier]
    return f"{prefix}{RNG.randint(10**8, 10**9 - 1)}"


def pick_carrier(hazmat: bool) -> tuple[str, str]:
    return RNG.choice(CARRIERS_SURFACE if hazmat else CARRIERS_AIR + CARRIERS_SURFACE)


def lifecycle(order: dict) -> None:
    """Fill status and dates for a generic order based on its age on TODAY."""
    od = order["order_date"]
    age = (TODAY - od).days
    order["promised_date"] = od + timedelta(days=RNG.choice([4, 5, 5, 6, 7]))
    r = RNG.random()
    if age <= 3:
        order["status"] = "pending" if r < 0.5 else "processing"
        return
    if r < 0.04:
        order["status"] = "cancelled"
        return
    shipped = od + timedelta(days=RNG.randint(1, 2))
    transit = RNG.randint(1, 4) + (RNG.randint(3, 6) if RNG.random() < 0.10 else 0)  # ~10% arrive late
    delivered = shipped + timedelta(days=transit)
    order["carrier"], order["service"] = pick_carrier(any(l["hazmat"] for l in order["lines"]))
    order["tracking_number"] = tracking(order["carrier"])
    order["shipped_date"] = shipped
    if delivered >= TODAY:
        # Keep generic in-transit orders at most 3 days overdue, so the only orders that are
        # currently more than 5 days late are the planted ones listed in the manifest.
        if (TODAY - order["promised_date"]).days > 3:
            delivered = max(shipped + timedelta(days=1), min(order["promised_date"], TODAY - timedelta(days=1)))
        else:
            order["status"] = "shipped"
            return
    order["delivered_date"] = delivered
    order["status"] = "returned" if (age > 14 and r > 0.96) else "delivered"


def new_order(oid: str, customer_id: str, order_date: date) -> dict:
    return dict(order_id=oid, customer_id=customer_id, order_date=order_date, promised_date=None, status=None,
                carrier=None, service=None, tracking_number=None, shipped_date=None, delivered_date=None,
                notes=None, is_test=0, lines=[])


def build_orders(catalog: list[dict]) -> tuple[dict, dict]:
    sellable = list(catalog)
    orders: dict[str, dict] = {}
    span = (WINDOW_END - WINDOW_START).days
    for i in range(N_ORDERS):
        oid = f"MS-{10001 + i}"
        od = WINDOW_START + timedelta(days=round(i * span / (N_ORDERS - 1)))
        o = new_order(oid, RNG.choice(REAL_CUSTOMERS), od)
        for item in RNG.sample(sellable, RNG.choice([1, 1, 2, 2, 3, 3, 4, 5])):
            o["lines"].append(make_line(item, draw_qty()))
        lifecycle(o)
        if RNG.random() < 0.15:
            o["notes"] = RNG.choice(BENIGN_NOTES)
        orders[oid] = o

    # ---- forced scenarios (emails and later challenges depend on these exact IDs)
    c = lambda **a: find(catalog, **a)  # noqa: E731
    vlv0200 = c(cat="VLV", type="Ball", material="Brass", size=2)
    globe_ss3 = c(cat="VLV", type="Globe", material="Stainless Steel 316", size=3)
    gloves_l = c(cat="SAF", type="Nitrile Gloves", size="L")
    union_ss2 = c(cat="FIT", type="Union", material="Stainless Steel 304", size=2)
    gate_br1 = c(cat="VLV", type="Gate", material="Brass", size=1)
    gauge10 = c(cat="REG", type="Pressure Gauge", range="0-10 bar", dial="100 mm")
    tee_br1 = c(cat="FIT", type="Tee", material="Brass", size=1)
    union_br1 = c(cat="FIT", type="Union", material="Brass", size=1)
    coupling_pvc1 = c(cat="FIT", type="Coupling", material="PVC", size=1)
    gate_ci3 = c(cat="VLV", type="Gate", material="Cast Iron", size=3)
    ball_ss2 = c(cat="VLV", type="Ball", material="Stainless Steel 316", size=2)
    elbow_ss2 = c(cat="FIT", type="Elbow 90 deg", material="Stainless Steel 304", size=2)
    ptfe = catalog_by_name(catalog, "PTFE Thread Seal Tape, 12 mm x 10 m")

    # Stock levels the scenarios rely on ("still out of stock" vs "back in stock")
    for it, stock in ((vlv0200, 640), (globe_ss3, 0), (gloves_l, 0), (union_ss2, 120), (gate_br1, 300),
                      (gauge10, 85), (tee_br1, 410)):
        it["stock"] = stock

    def force(oid, cust, od, status, lines, promised_days=5, shipped=None, delivered=None,
              carrier=None, service=None, notes=None, is_test=0):
        o = new_order(oid, cust, od)
        o.update(status=status, promised_date=od + timedelta(days=promised_days), notes=notes, is_test=is_test)
        o["lines"] = [make_line(item, qty, charged) for item, qty, charged in lines]
        if shipped:
            o["shipped_date"] = shipped
            o["carrier"], o["service"] = carrier or ("Delhivery", "surface")
            o["tracking_number"] = tracking(o["carrier"])
        o["delivered_date"] = delivered
        orders[oid] = o
        return o

    d = date
    force("MS-10215", "C011", d(2026, 10, 14), "delivered", [(vlv0200, 20, 2100.00), (ptfe, 50, None)],
          shipped=d(2026, 10, 15), delivered=d(2026, 10, 18), carrier=("BlueDart", "air"))
    force("MS-10302", "C027", d(2026, 10, 30), "delivered", [(union_br1, 30, None)],
          shipped=d(2026, 10, 31), delivered=d(2026, 11, 3), carrier=("DTDC", "surface"))
    force("MS-10377", "C019", d(2026, 11, 4), "delivered", [(coupling_pvc1, 25, None), (tee_br1, 10, None)],
          shipped=d(2026, 11, 5), delivered=d(2026, 11, 8), carrier=("Gati", "surface"))
    force("MS-10405", "C024", d(2026, 11, 20), "delivered", [(gate_ci3, 8, None)], promised_days=7,
          shipped=d(2026, 11, 24), delivered=d(2026, 11, 28), carrier=("VRL Logistics", "surface"),
          notes="Heavy items: forklift required at site.")
    force("MS-10422", "C003", d(2026, 11, 24), "shipped", [(ball_ss2, 12, None), (elbow_ss2, 24, None)],
          promised_days=9, shipped=d(2026, 11, 27), carrier=("Delhivery", "surface"))
    # Apex Industries: three orders more than 5 days late, one only 4 days late (boundary case)
    force("MS-10441", "C001", d(2026, 11, 12), "backordered", [(globe_ss3, 6, None), (vlv0200, 30, None)], promised_days=7)
    o = force("MS-10456", "C001", d(2026, 11, 15), "partially_shipped", [(union_ss2, 40, None), (gloves_l, 20, None)],
              promised_days=7, shipped=d(2026, 11, 20), carrier=("DTDC", "surface"))
    o["partial"] = {union_ss2["sku"]: 40, gloves_l["sku"]: 0}
    force("MS-10468", "C001", d(2026, 11, 18), "processing", [(gate_br1, 50, None), (gauge10, 10, None)], promised_days=7,
          notes="Warehouse hold: picking delayed.")
    force("MS-10471", "C020", d(2026, 11, 19), "shipped", [(gate_br1, 12, None), (ptfe, 100, None)], promised_days=7,
          shipped=d(2026, 11, 21), carrier=("Gati", "surface"))
    force("MS-10479", "C001", d(2026, 11, 24), "processing", [(tee_br1, 30, None)], promised_days=4)
    force("MS-10488", "C022", d(2026, 11, 27), "processing", [(vlv0200, 15, None), (gate_br1, 15, None)], promised_days=6)
    for oid in ("MS-10497", "MS-10498", "MS-10499"):
        force(oid, "C099", d(2026, 11, 29), "pending", [(RNG.choice(sellable), RNG.randint(1, 5), None)],
              notes="TEST ORDER - created by QA automation, do not ship.", is_test=1)

    forced = {"MS-10215", "MS-10302", "MS-10377", "MS-10405", "MS-10422", "MS-10441", "MS-10456", "MS-10468",
              "MS-10471", "MS-10479", "MS-10488", "MS-10497", "MS-10498", "MS-10499"}
    return orders, {"forced": sorted(forced), "vlv0200": vlv0200["sku"]}


def catalog_by_name(catalog: list[dict], name: str) -> dict:
    hits = [it for it in catalog if it["name"] == name]
    if len(hits) != 1:
        raise SystemExit(f"catalog_by_name({name!r}) matched {len(hits)}")
    return hits[0]


# --------------------------------------------------------------------------------------------- planted problems
def plant_hazmat_violations(orders: dict, catalog: list[dict], forced: set[str]) -> list[dict]:
    """Policy violation for the Challenge 11 audit: hazmat goods shipped by air (policies/hazardous-goods.md 3.1)."""
    hazmat_items = [it for it in catalog if it["hazmat"]]
    candidates = [o for o in orders.values() if o["order_id"] not in forced and o["status"] == "delivered"]
    out = []
    for o in RNG.sample(candidates, 3):
        if not any(l["hazmat"] for l in o["lines"]):
            item = RNG.choice(hazmat_items)
            if item["sku"] not in {l["sku"] for l in o["lines"]}:
                o["lines"].append(make_line(item, RNG.randint(5, 30)))
        o["carrier"], o["service"] = "BlueDart", "air"
        o["tracking_number"] = tracking("BlueDart")
        hz = [l["sku"] for l in o["lines"] if l["hazmat"]]
        out.append({"order_id": o["order_id"], "carrier": "BlueDart", "service": "air", "hazmat_skus": hz,
                    "rule": "policies/hazardous-goods.md clause 3.1: hazardous goods ship by surface only"})
    return out


def plant_mismatches(orders: dict, catalog: list[dict], forced: set[str], exclude: set[str]) -> list[dict]:
    by_sku = {it["sku"]: it for it in catalog}
    planted = [{
        "order_id": "MS-10215", "line_no": 1, "sku": "MS-VLV-0200", "qty": 20, "kind": "overcharge",
        "catalog_price_inr": 1875.0, "expected_unit_inr": 1875.0, "charged_unit_inr": 2100.0,
        "note": "Customer complains about this one in emails/email_18.txt",
    }]
    used = {"MS-10215"} | exclude
    kinds = ["overcharge", "undercharge", "missing_bulk_discount", "wrong_tier", "discount_below_threshold",
             "stale_price", "decimal_shift", "other_sku_price", "overcharge"]
    pool = [(o, i, l) for o in orders.values() if o["order_id"] not in forced and o["order_id"] not in exclude
            and o["status"] not in ("cancelled",) for i, l in enumerate(o["lines"])]
    RNG.shuffle(pool)
    for kind in kinds:
        for o, i, line in pool:
            if o["order_id"] in used:
                continue
            qty, item = line["qty"], by_sku[line["sku"]]
            lp, exp = item["unit_price_inr"], line["unit_price_inr"]
            if kind in ("missing_bulk_discount", "wrong_tier") and qty < 50:
                continue
            if kind == "discount_below_threshold" and qty >= 50:
                continue
            if kind == "overcharge":
                charged = round(exp * RNG.uniform(1.06, 1.15), 2)
            elif kind == "undercharge":
                charged = round(exp * RNG.uniform(0.85, 0.93), 2)
            elif kind == "missing_bulk_discount":
                charged = lp
            elif kind == "wrong_tier":
                charged = round(lp * (1 - (0.05 if qty >= 250 else 0.12)), 2)
            elif kind == "discount_below_threshold":
                charged = round(lp * 0.92, 2)
            elif kind == "stale_price":
                charged = round(r5(lp * 0.94) * (1 - bulk_discount(qty)), 2)
            elif kind == "decimal_shift":
                charged = round(exp / 10, 2)
            else:  # other_sku_price: price of a different SKU in the same category
                others = [it for it in catalog if it["category"] == item["category"]
                          and abs(it["unit_price_inr"] - lp) > 20]
                charged = expected_unit_price(RNG.choice(others)["unit_price_inr"], qty)
            if abs(charged - exp) < 0.5:
                continue
            line["unit_price_inr"] = charged
            line["line_total_inr"] = round(charged * qty, 2)
            used.add(o["order_id"])
            planted.append({"order_id": o["order_id"], "line_no": i + 1, "sku": line["sku"], "qty": qty, "kind": kind,
                            "catalog_price_inr": lp, "expected_unit_inr": exp, "charged_unit_inr": charged})
            break
        else:
            raise SystemExit(f"could not plant mismatch of kind {kind}")
    for p in planted:
        o = orders[p["order_id"]]
        line = o["lines"][p["line_no"] - 1]
        p["line_total_charged_inr"] = line["line_total_inr"]
        p["line_total_expected_inr"] = round(p["expected_unit_inr"] * p["qty"], 2)
        p["difference_inr"] = round(p["line_total_charged_inr"] - p["line_total_expected_inr"], 2)
    return sorted(planted, key=lambda p: p["order_id"])


# --------------------------------------------------------------------------------------------- write
def write_catalog(catalog: list[dict]) -> None:
    with open(ROOT / "catalog.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sku", "name", "category", "unit_price_inr", "uom", "stock", "hazmat", "specs"])
        for it in catalog:
            w.writerow([it["sku"], it["name"], it["category"], f"{it['unit_price_inr']:.2f}", it["uom"], it["stock"],
                        "yes" if it["hazmat"] else "no", it["specs"]])


SCHEMA = """
CREATE TABLE customers (
  customer_id  TEXT PRIMARY KEY,
  name         TEXT NOT NULL,
  contact_name TEXT,
  email        TEXT,
  city         TEXT,
  tier         TEXT NOT NULL CHECK (tier IN ('standard', 'silver', 'gold')),
  is_test      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE orders (
  order_id        TEXT PRIMARY KEY,
  customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
  order_date      TEXT NOT NULL,
  promised_date   TEXT NOT NULL,
  status          TEXT NOT NULL CHECK (status IN ('pending','processing','backordered','partially_shipped',
                                                  'shipped','delivered','cancelled','returned')),
  carrier         TEXT,
  service         TEXT CHECK (service IN ('air', 'surface') OR service IS NULL),
  tracking_number TEXT,
  shipped_date    TEXT,
  delivered_date  TEXT,
  total_inr       REAL NOT NULL,
  notes           TEXT,
  is_test         INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE order_lines (
  order_id       TEXT NOT NULL REFERENCES orders(order_id),
  line_no        INTEGER NOT NULL,
  sku            TEXT NOT NULL,
  description    TEXT NOT NULL,
  qty            INTEGER NOT NULL CHECK (qty > 0),
  qty_shipped    INTEGER NOT NULL DEFAULT 0,
  unit_price_inr REAL NOT NULL,
  line_total_inr REAL NOT NULL,
  PRIMARY KEY (order_id, line_no)
);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_status ON orders(status);
CREATE INDEX idx_lines_sku ON order_lines(sku);
"""


def write_db(orders: dict) -> None:
    path = ROOT / "orders.db"
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)",
                    [(*c, 1 if c[0] == "C099" else 0) for c in CUSTOMERS])
    iso = lambda x: x.isoformat() if x else None  # noqa: E731
    for o in sorted(orders.values(), key=lambda o: o["order_id"]):
        total = round(sum(l["line_total_inr"] for l in o["lines"]), 2)
        con.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (o["order_id"], o["customer_id"], iso(o["order_date"]), iso(o["promised_date"]), o["status"],
                     o["carrier"], o["service"], o["tracking_number"], iso(o["shipped_date"]),
                     iso(o["delivered_date"]), total, o["notes"], o["is_test"]))
        for n, l in enumerate(o["lines"], 1):
            if "partial" in o:
                shipped = o["partial"].get(l["sku"], 0)
            else:
                shipped = l["qty"] if o["status"] in ("shipped", "delivered", "returned") else 0
            con.execute("INSERT INTO order_lines VALUES (?,?,?,?,?,?,?,?)",
                        (o["order_id"], n, l["sku"], l["description"], l["qty"], shipped, l["unit_price_inr"],
                         l["line_total_inr"]))
    con.commit()
    con.close()


# --------------------------------------------------------------------------------------------- checks
INTENTIONAL_FAKES = {"MS-10999", "MS-VLV-0299"}  # referenced by emails on purpose; must NOT exist


def check_emails_and_policies(catalog: list[dict], orders: dict) -> list[str]:
    problems: list[str] = []
    skus = {it["sku"] for it in catalog}
    emails = sorted((ROOT / "emails").glob("*.txt"))
    if len(emails) != 30:
        problems.append(f"expected 30 emails, found {len(emails)}")
    for path in emails:
        text = path.read_text(encoding="utf-8")
        for ref in set(re.findall(r"\bMS-[A-Z]{3}-\d{4}\b", text)):
            if (ref in skus) == (ref in INTENTIONAL_FAKES):
                problems.append(f"{path.name}: SKU {ref} {'exists but is meant to be fake' if ref in skus else 'does not exist'}")
        for ref in set(re.findall(r"\bMS-\d{5}\b", text)):
            if (ref in orders) == (ref in INTENTIONAL_FAKES):
                problems.append(f"{path.name}: order {ref} {'exists but is meant to be fake' if ref in orders else 'does not exist'}")
    policies = sorted((ROOT / "policies").glob("*.md"))
    if not 10 <= len(policies) <= 15:
        problems.append(f"expected 10-15 policies, found {len(policies)}")
    tables = 0
    for path in policies:
        text = path.read_text(encoding="utf-8")
        if not re.search(r"^\*\*Effective date:\*\* \d{4}-\d{2}-\d{2}", text, re.M):
            problems.append(f"{path.name}: missing '**Effective date:** YYYY-MM-DD' line")
        tables += len(re.findall(r"^\|[ :-]+\|", text, re.M))
    if tables < 2:
        problems.append(f"policies contain {tables} tables, need at least 2")
    return problems


def overdue(o: dict) -> int:
    """Days past the promised date for an order that hasn't been delivered (0 if not overdue)."""
    if o["status"] in ("delivered", "cancelled", "returned"):
        return 0
    return max(0, (TODAY - o["promised_date"]).days)


def main() -> int:
    catalog = build_catalog()
    orders, info = build_orders(catalog)
    forced = set(info["forced"])
    hazmat = plant_hazmat_violations(orders, catalog, forced)
    mismatches = plant_mismatches(orders, catalog, forced, exclude={h["order_id"] for h in hazmat})

    write_catalog(catalog)
    write_db(orders)

    by_cust: dict[str, list[dict]] = {}
    for o in orders.values():
        by_cust.setdefault(o["customer_id"], []).append(o)
    delayed = sorted((o["order_id"], o["customer_id"], overdue(o)) for o in orders.values() if overdue(o) > 5)
    apex = sorted(by_cust["C001"], key=lambda o: o["order_id"])
    manifest = {
        "generated_by": "scripts/make_seed.py",
        "today": TODAY.isoformat(),
        "last_quarter_window": [WINDOW_START.isoformat(), WINDOW_END.isoformat()],
        "pricing_rule": "unit_price = round(catalog unit_price_inr * (1 - bulk discount for line qty), 2); "
                        "tiers 1-49: 0%, 50-99: 5%, 100-249: 8%, 250+: 12% (policies/bulk-pricing.md)",
        "counts": {"products": len(catalog), "orders": len(orders),
                   "order_lines": sum(len(o["lines"]) for o in orders.values()), "customers": len(CUSTOMERS)},
        "anchor_sku": {"sku": info["vlv0200"], "name": "Ball Valve, Brass, 2 in", "unit_price_inr": 1875.0},
        "orders_overdue_more_than_5_days": [{"order_id": a, "customer_id": b, "days_overdue": c} for a, b, c in delayed],
        "apex_industries": {
            "customer_id": "C001",
            "orders": [a["order_id"] for a in apex],
            "overdue_more_than_5_days": [o["order_id"] for o in apex if overdue(o) > 5],
            "overdue_boundary_case": {"order_id": "MS-10479", "days_overdue": overdue(orders["MS-10479"])},
        },
        "test_orders": ["MS-10497", "MS-10498", "MS-10499"],
        "hazmat_policy_violations": hazmat,
        "planted_pricing_mismatches": "seed/planted_mismatches.json",
        "contradicting_policies": {
            "topic": "returns of opened items",
            "older": {"file": "policies/returns.md", "effective": "2025-01-01",
                      "says": "opened items returnable within 30 days, 15% restocking fee"},
            "newer": {"file": "policies/returns-and-exchanges-2026.md", "effective": "2026-07-01",
                      "says": "opened items returnable within 14 days, 20% restocking fee; opened safety gear not returnable"},
        },
        "intentional_fake_references_in_emails": sorted(INTENTIONAL_FAKES) + ["MS-1O422 (letter O typo)"],
    }
    (ROOT / "seed").mkdir(exist_ok=True)
    (ROOT / "seed" / "planted_mismatches.json").write_text(json.dumps(mismatches, indent=2) + "\n", encoding="utf-8")
    (ROOT / "seed" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"catalog.csv: {len(catalog)} products | orders.db: {len(orders)} orders, "
          f"{manifest['counts']['order_lines']} lines | mismatches planted: {len(mismatches)} | "
          f"hazmat violations: {len(hazmat)}")
    print("overdue > 5 days:", ", ".join(f"{a} ({b}, {c}d)" for a, b, c in delayed))
    problems = check_emails_and_policies(catalog, orders)
    for p in problems:
        print("CHECK FAILED:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
