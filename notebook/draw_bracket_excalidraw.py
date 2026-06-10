"""Generate an .excalidraw scene of the WC2026 projected knockout bracket.

Reads predictions/bracket.json and emits predictions/worldcup_bracket.excalidraw,
a left-to-right tournament tree (R32 -> Final) with winners highlighted and
each team's advance probability labelled. Open it at excalidraw.com (File > Open)
or in the Excalidraw desktop app.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "predictions" / "bracket.json"
OUT = ROOT / "predictions" / "worldcup_bracket.excalidraw"

data = json.loads(SRC.read_text(encoding="utf-8"))
R = data["results"]
CHAMPION = data["champion"]

# --- Bracket topology: which match feeds which (match_id -> (feeder_a, feeder_b))
FEEDS = {
    # Round of 16
    89: (74, 77), 90: (73, 75), 91: (76, 78), 92: (79, 80),
    93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87),
    # Quarter-finals
    97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96),
    # Semi-finals
    101: (97, 98), 102: (99, 100),
    # Final
    104: (101, 102),
}

ROUNDS = [
    ("Round of 32", [74, 77, 73, 75, 83, 84, 81, 82, 76, 78, 79, 80, 86, 88, 85, 87]),
    ("Round of 16", [89, 90, 93, 94, 91, 92, 95, 96]),
    ("Quarter-finals", [97, 98, 99, 100]),
    ("Semi-finals", [101, 102]),
    ("Final", [104]),
]

# --- Layout constants
COL_W = 280
BOX_W = 218
BOX_H = 62
GAP = 26               # vertical gap between R32 boxes
X0, Y0 = 40, 120
COL_X = {i: X0 + i * COL_W for i in range(len(ROUNDS))}

# --- Excalidraw element scaffolding
rnd = random.Random(20260610)
def nonce():
    return rnd.randint(1, 2_000_000_000)

elements = []
def base(eid, etype, x, y, w, h, **kw):
    el = {
        "id": eid, "type": etype, "x": round(x, 2), "y": round(y, 2),
        "width": round(w, 2), "height": round(h, 2), "angle": 0,
        "strokeColor": "#1e1e1e", "backgroundColor": "transparent",
        "fillStyle": "solid", "strokeWidth": 1, "strokeStyle": "solid",
        "roughness": 0, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": None, "seed": nonce(), "version": 1, "versionNonce": nonce(),
        "isDeleted": False, "boundElements": [], "updated": 1, "link": None,
        "locked": False,
    }
    el.update(kw)
    return el

def rect(eid, x, y, w, h, **kw):
    e = base(eid, "rectangle", x, y, w, h, **kw)
    e.setdefault("roundness", {"type": 3})
    elements.append(e); return e

def text(eid, x, y, s, size=14, color="#1e1e1e", w=None, align="left", bold=False):
    w = w if w is not None else len(s) * size * 0.6
    e = base(eid, "text", x, y, w, size * 1.25, strokeColor=color)
    e.update({
        "text": s, "originalText": s, "fontSize": size,
        "fontFamily": 2 if bold else 3,  # 2=normal sans, 3=code (we fake bold via family)
        "textAlign": align, "verticalAlign": "top", "baseline": size,
        "containerId": None, "lineHeight": 1.25,
    })
    elements.append(e); return e

def line(eid, pts, color="#868e96"):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x, y = min(xs), min(ys)
    e = base(eid, "line", x, y, max(xs) - min(xs), max(ys) - min(ys),
             strokeColor=color, strokeWidth=1.5)
    e["points"] = [[round(px - x, 2), round(py - y, 2)] for px, py in pts]
    e["roundness"] = {"type": 2}
    elements.append(e); return e

# --- Compute vertical centers per match, round by round
centers = {}   # match_id -> y center of its box
# R32 first
r32 = ROUNDS[0][1]
for i, m in enumerate(r32):
    centers[m] = Y0 + i * (BOX_H + GAP) + BOX_H / 2
# Later rounds: center between feeders
for _, matches in ROUNDS[1:]:
    for m in matches:
        a, b = FEEDS[m]
        centers[m] = (centers[a] + centers[b]) / 2

WIN = "#2f9e44"        # green winner
LOSE = "#868e96"       # grey loser
GOLD = "#f08c00"       # champion accent
BORDER = "#ced4da"

def match_box(m, col):
    """Draw a match box with two team rows. Returns (x, y_center)."""
    info = R[str(m)]
    x = COL_X[col]
    yc = centers[m]
    y = yc - BOX_H / 2
    rect(f"box{m}", x, y, BOX_W, BOX_H, strokeColor=BORDER, backgroundColor="#ffffff")
    # divider
    line(f"div{m}", [(x, y + BOX_H / 2), (x + BOX_W, y + BOX_H / 2)], color="#e9ecef")
    rows = [
        (info["team_a"], info["p_a_adv"]),
        (info["team_b"], info["p_b_adv"]),
    ]
    for r, (team, p) in enumerate(rows):
        won = team == info["winner"]
        ty = y + 7 + r * (BOX_H / 2)
        col_c = WIN if won else LOSE
        text(f"t{m}_{r}", x + 10, ty, team, size=13, color=col_c, bold=won)
        text(f"p{m}_{r}", x + BOX_W - 52, ty, f"{p*100:.0f}%", size=12, color=col_c)
    return x, yc

# --- Connector lines between a match and its feeders (drawn first, behind boxes)
for _, matches in ROUNDS[1:]:
    col = next(i for i, (_, ms) in enumerate(ROUNDS) if ms is matches)
    for m in matches:
        a, b = FEEDS[m]
        # feeders are in column col-1
        xf = COL_X[col - 1] + BOX_W
        xm = COL_X[col]
        xmid = (xf + xm) / 2
        for f in (a, b):
            yf = centers[f]
            line(f"c{m}_{f}", [(xf, yf), (xmid, yf), (xmid, centers[m]), (xm, centers[m])])

# --- Round headers
for col, (name, _) in enumerate(ROUNDS):
    text(f"hdr{col}", COL_X[col], 70, name, size=18, color="#1e1e1e", bold=True, w=BOX_W, align="left")

# --- Match boxes
for col, (_, matches) in enumerate(ROUNDS):
    for m in matches:
        match_box(m, col)

# --- Champion callout (right of the final)
final = R["104"]
fx = COL_X[len(ROUNDS) - 1]
fyc = centers[104]
cx = fx + COL_W
rect("champ_box", cx, fyc - 36, 230, 72, strokeColor=GOLD, backgroundColor="#fff9db", strokeWidth=2)
text("champ_lbl", cx + 14, fyc - 26, "PROJECTED CHAMPION", size=11, color=GOLD, bold=True)
text("champ_name", cx + 14, fyc - 6, f"\U0001F3C6 {CHAMPION}", size=22, color="#e8590c", bold=True)
line("champ_link", [(fx + BOX_W, fyc), (cx, fyc)], color=GOLD)

# --- Title
text("title", X0, 24, "FIFA World Cup 2026 — Projected Knockout Bracket", size=26, color="#1e1e1e", bold=True, w=900)
text("subtitle", X0, 1300, "Winners in green with advancement probability · model projection (4yr training, holdout-validated)",
     size=12, color="#868e96", w=900)

scene = {
    "type": "excalidraw",
    "version": 2,
    "source": "wc2026-bracket-generator",
    "elements": elements,
    "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
    "files": {},
}
OUT.write_text(json.dumps(scene, indent=2), encoding="utf-8")
print(f"Wrote {OUT}  ({len(elements)} elements)")
