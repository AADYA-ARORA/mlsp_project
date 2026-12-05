"""Mascot for the story deck: a small self-driving pod car, drawn as SVG and rendered to PNG.

One car definition (car()) is reused in every pose; only the face, tilt and props change.
Palette: ink #22262B, blue #2B7BD6, amber #F2B705, white (plus alpha tints of these).
Outputs (16:9, transparent): results/figures/final/car_{happy_intro,scared,thinking,happy_end}.png

Usage: python scripts/story_mascot.py [--preview]   (--preview also writes composites on dark/white to runs/story_preview)
"""
import argparse
import math
import os

import cairosvg

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "figures", "final")
INK, BLUE, AMBER, WHITE = "#22262B", "#2B7BD6", "#F2B705", "#FFFFFF"
VW, VH = 1600, 900          # SVG view box (16:9)
GROUND = 700                # y of the road line the wheels sit on
ROAD_TOP, ROAD_BOT = 640, 830


# ---------------------------------------------------------------- the car
def face(expr):
    """Eyes + mouth drawn inside the dark window band (window spans y -300..-206, eyes near the front)."""
    ex1, ex2, ey = 52, 112, -262
    s = []
    if expr == "happy":
        # closed, smiling eyes (upward arcs) + big smile + amber cheeks
        for x in (ex1, ex2):
            s.append(f'<path d="M {x-18} {ey+5} Q {x} {ey-20} {x+18} {ey+5}" fill="none" stroke="{WHITE}" '
                     f'stroke-width="8.5" stroke-linecap="round"/>')
        s.append(f'<path d="M {ex1+4} {ey+26} Q {(ex1+ex2)/2} {ey+50} {ex2-4} {ey+26}" fill="none" '
                 f'stroke="{WHITE}" stroke-width="7" stroke-linecap="round"/>')
        for x in (ex1 - 26, ex2 + 24):
            s.append(f'<ellipse cx="{x}" cy="{ey+24}" rx="9" ry="5.5" fill="{AMBER}" opacity="0.85"/>')
    elif expr == "open":
        # open, cheerful eyes (for driving) + smile
        for x in (ex1, ex2):
            s.append(f'<ellipse cx="{x}" cy="{ey-3}" rx="15" ry="19" fill="{WHITE}"/>')
            s.append(f'<circle cx="{x+5}" cy="{ey-6}" r="6" fill="{INK}"/>')
            s.append(f'<circle cx="{x+7}" cy="{ey-9}" r="2" fill="{WHITE}"/>')
        s.append(f'<path d="M {ex1+2} {ey+25} Q {(ex1+ex2)/2} {ey+48} {ex2-2} {ey+25}" fill="none" '
                 f'stroke="{WHITE}" stroke-width="7" stroke-linecap="round"/>')
        for x in (ex1 - 26, ex2 + 24):
            s.append(f'<ellipse cx="{x}" cy="{ey+24}" rx="9" ry="5.5" fill="{AMBER}" opacity="0.85"/>')
    elif expr == "scared":
        # huge round eyes with tiny pupils, raised brows, small "o" mouth
        for x in (ex1, ex2):
            s.append(f'<circle cx="{x}" cy="{ey}" r="19" fill="{WHITE}"/>')
            s.append(f'<circle cx="{x+6}" cy="{ey}" r="5" fill="{INK}"/>')
        s.append(f'<path d="M {ex1-16} {ey-30} L {ex1+12} {ey-36}" stroke="{WHITE}" stroke-width="6" stroke-linecap="round"/>')
        s.append(f'<path d="M {ex2-12} {ey-36} L {ex2+16} {ey-30}" stroke="{WHITE}" stroke-width="6" stroke-linecap="round"/>')
        s.append(f'<ellipse cx="{(ex1+ex2)/2+4}" cy="{ey+36}" rx="9" ry="11" fill="{WHITE}"/>')
    elif expr == "thinking":
        # eyes looking down-forward (towards the lens), one brow raised, small sideways mouth
        for x in (ex1, ex2):
            s.append(f'<ellipse cx="{x}" cy="{ey}" rx="15" ry="19" fill="{WHITE}"/>')
            s.append(f'<circle cx="{x+7}" cy="{ey+7}" r="6.2" fill="{INK}"/>')
        s.append(f'<path d="M {ex1-14} {ey-27} Q {ex1} {ey-33} {ex1+14} {ey-27}" fill="none" stroke="{WHITE}" stroke-width="6" stroke-linecap="round"/>')
        s.append(f'<path d="M {ex2-14} {ey-36} Q {ex2} {ey-44} {ex2+14} {ey-36}" fill="none" stroke="{WHITE}" stroke-width="6" stroke-linecap="round"/>')
        s.append(f'<path d="M {ex1+18} {ey+33} Q {(ex1+ex2)/2+8} {ey+28} {ex2} {ey+36}" fill="none" stroke="{WHITE}" stroke-width="6.5" stroke-linecap="round"/>')
    return "\n".join(s)


def wheel(cx, spin=0.0):
    s = [f'<circle cx="{cx}" cy="-62" r="60" fill="{INK}"/>',
         f'<circle cx="{cx}" cy="-62" r="36" fill="{WHITE}"/>',
         f'<circle cx="{cx}" cy="-62" r="27" fill="{BLUE}"/>']
    for k in range(5):  # small hub bolts so motion is visible
        a = spin + k * 2 * math.pi / 5
        s.append(f'<circle cx="{cx + 15*math.cos(a):.1f}" cy="{-62 + 15*math.sin(a):.1f}" r="4.3" fill="{WHITE}"/>')
    s.append(f'<circle cx="{cx}" cy="-62" r="6" fill="{INK}"/>')
    return "\n".join(s)


def car(x, y, expr="happy", tilt=0.0, scale=1.0, spin=0.0, arm=False, pivot=0):
    """Car facing right. (x, y) = ground point under the car centre. tilt in degrees (negative = nose up)."""
    body = ("M -250 -72 L 238 -72 C 266 -72 282 -92 282 -122 L 282 -160 C 282 -205 256 -238 200 -262 "
            "L 128 -300 C 108 -312 88 -318 60 -318 L -185 -318 C -232 -318 -258 -292 -261 -250 "
            "L -268 -118 C -270 -90 -266 -72 -250 -72 Z")
    window = ("M -226 -236 L -219 -278 C -216 -296 -204 -302 -186 -302 L 92 -302 C 112 -302 126 -297 142 -288 "
              "L 214 -236 C 226 -227 222 -212 206 -212 L -214 -212 C -226 -212 -229 -222 -226 -236 Z")
    s = [f'<g transform="translate({x},{y}) scale({scale}) rotate({tilt} {pivot} 0)">',
         # soft contact shadow under the car
         f'<ellipse cx="0" cy="0" rx="285" ry="14" fill="{INK}" opacity="0.35"/>',
         f'<path d="{body}" fill="{BLUE}"/>',
         # lower skirt (slightly darker band) and door seam
         f'<path d="M -268 -118 L 282 -118 L 282 -122 C 282 -92 266 -72 238 -72 L -250 -72 C -266 -72 -270 -90 -268 -118 Z" fill="{INK}" opacity="0.18"/>',
         f'<path d="M -40 -205 L -40 -122" stroke="{INK}" stroke-width="3.5" opacity="0.22" stroke-linecap="round"/>',
         f'<rect x="-14" y="-182" width="30" height="7" rx="3.5" fill="{WHITE}" opacity="0.55"/>',
         f'<path d="{window}" fill="{INK}"/>',
         # glare stripe on the window
         f'<path d="M -170 -296 L -150 -296 L -186 -218 L -206 -218 Z" fill="{WHITE}" opacity="0.10"/>',
         face(expr),
         # headlight + tail light
         f'<path d="M 270 -170 C 282 -168 284 -150 280 -138 L 262 -140 C 258 -152 259 -164 270 -170 Z" fill="{AMBER}"/>',
         f'<rect x="-270" y="-205" width="13" height="38" rx="6" fill="{WHITE}" opacity="0.85"/>',
         # roof sensor (lidar) on a short stem
         f'<rect x="-92" y="-338" width="16" height="22" fill="{INK}"/>',
         f'<rect x="-128" y="-366" width="88" height="34" rx="17" fill="{AMBER}"/>',
         f'<rect x="-114" y="-356" width="60" height="9" rx="4.5" fill="{INK}" opacity="0.85"/>',
         wheel(-158, spin), wheel(170, spin + 0.7)]
    if arm:
        s.append(arm_with_lens())
    s.append("</g>")
    return "\n".join(s)


def arm_with_lens(c=(520, -230)):
    """A small jointed arm from the roof sensor holding a magnifying glass over the road ahead."""
    j1, j2, r = (-60, -352), (260, -470), 92
    ang = math.atan2(c[1] - j2[1], c[0] - j2[0])
    hx, hy = c[0] - (r + 6) * math.cos(ang), c[1] - (r + 6) * math.sin(ang)
    return "\n".join([
        f'<path d="M {j1[0]} {j1[1]} L {j2[0]} {j2[1]} L {hx:.1f} {hy:.1f}" fill="none" stroke="{INK}" stroke-width="15" '
        f'stroke-linecap="round" stroke-linejoin="round"/>',
        f'<circle cx="{j2[0]}" cy="{j2[1]}" r="14" fill="{AMBER}"/>',
        f'<circle cx="{j1[0]}" cy="{j1[1]}" r="11" fill="{AMBER}"/>',
        # lens: the shadow edge, magnified and cut into small windows (the method's 32x32 windows)
        f'<clipPath id="lens"><circle cx="{c[0]}" cy="{c[1]}" r="{r}"/></clipPath>',
        f'<circle cx="{c[0]}" cy="{c[1]}" r="{r}" fill="{WHITE}"/>',
        f'<g clip-path="url(#lens)">',
        f'<path d="M {c[0]-110} {c[1]+30} C {c[0]-60} {c[1]-30} {c[0]-20} {c[1]+40} {c[0]+20} {c[1]-10} '
        f'C {c[0]+50} {c[1]-50} {c[0]+80} {c[1]+5} {c[0]+120} {c[1]-20} L {c[0]+120} {c[1]+120} L {c[0]-120} {c[1]+120} Z" '
        f'fill="{INK}" opacity="0.85"/>',
        "".join(f'<path d="M {c[0]-105+k*35} {c[1]-110} L {c[0]-105+k*35} {c[1]+110}" stroke="{BLUE}" stroke-width="3.5"/>' for k in range(7)),
        "".join(f'<path d="M {c[0]-110} {c[1]-105+k*35} L {c[0]+110} {c[1]-105+k*35}" stroke="{BLUE}" stroke-width="3.5"/>' for k in range(7)),
        "</g>",
        f'<circle cx="{c[0]}" cy="{c[1]}" r="{r}" fill="none" stroke="{INK}" stroke-width="17"/>',
        f'<path d="M {c[0]-46} {c[1]-58} Q {c[0]-66} {c[1]-38} {c[0]-66} {c[1]-12}" fill="none" stroke="{WHITE}" stroke-width="8" stroke-linecap="round" opacity="0.9"/>',
    ])


# ---------------------------------------------------------------- scenery
def road(dark=True, dash_offset=0):
    """Road band seen from the side-ish: a band with white edge lines and dashed centre markings."""
    fill = f'fill="{WHITE}" opacity="0.16"' if dark else f'fill="{INK}" opacity="0.10"'
    edge = WHITE if dark else INK
    s = [f'<rect x="0" y="{ROAD_TOP}" width="{VW}" height="{ROAD_BOT-ROAD_TOP}" {fill}/>',
         f'<rect x="0" y="{ROAD_TOP}" width="{VW}" height="5" fill="{edge}" opacity="{0.55 if dark else 0.35}"/>',
         f'<rect x="0" y="{ROAD_BOT-5}" width="{VW}" height="5" fill="{edge}" opacity="{0.55 if dark else 0.35}"/>']
    y = (ROAD_TOP + ROAD_BOT) / 2 + 28
    x = -dash_offset
    while x < VW:
        s.append(f'<rect x="{x}" y="{y}" width="90" height="10" rx="5" fill="{WHITE if dark else INK}" opacity="{0.8 if dark else 0.35}"/>')
        x += 170
    return "\n".join(s)


def sun(cx=1395, cy=170, r=62):
    s = [f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{AMBER}"/>']
    for k in range(10):
        a = k * 2 * math.pi / 10
        x1, y1 = cx + (r + 22) * math.cos(a), cy + (r + 22) * math.sin(a)
        x2, y2 = cx + (r + 50) * math.cos(a), cy + (r + 50) * math.sin(a)
        s.append(f'<path d="M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}" stroke="{AMBER}" stroke-width="11" stroke-linecap="round"/>')
    return "\n".join(s)


def cloud(x, y, sc=1.0, dark=True):
    col, op = (WHITE, 0.16) if dark else (INK, 0.08)
    return (f'<g transform="translate({x},{y}) scale({sc})" fill="{col}" opacity="{op}">'
            '<circle cx="0" cy="0" r="38"/><circle cx="45" cy="-18" r="50"/><circle cx="98" cy="0" r="36"/>'
            '<rect x="-38" y="0" width="172" height="36" rx="18"/></g>')


def tree_shadow(cx, width=430, dark=True, op=None):
    """A dappled tree-canopy shadow lying across the road (blobby outline + a few light holes)."""
    t, b = ROAD_TOP + 8, ROAD_BOT - 8
    w = width / 2
    d = (f"M {cx-w} {t+30} C {cx-w+30} {t-6} {cx-w+90} {t+14} {cx-w+130} {t+2} C {cx-w+180} {t-12} {cx-30} {t+18} {cx+20} {t+4} "
         f"C {cx+80} {t-12} {cx+w-60} {t+16} {cx+w-10} {t+30} C {cx+w+28} {t+62} {cx+w-20} {t+92} {cx+w+6} {b-50} "
         f"C {cx+w+20} {b-10} {cx+w-60} {b+4} {cx+w-120} {b-8} C {cx+60} {b+8} {cx-20} {b-16} {cx-80} {b} "
         f"C {cx-w+100} {b+10} {cx-w+20} {b-6} {cx-w+6} {b-40} C {cx-w-20} {b-80} {cx-w+20} {t+90} {cx-w} {t+30} Z")
    fill, opa = (INK, 1.0) if dark else (INK, 0.78)
    if op is not None:
        opa = op
    holes = "".join(f'<ellipse cx="{cx+dx}" cy="{(t+b)/2+dy}" rx="{rx}" ry="{ry}" fill="{WHITE}" opacity="{0.10 if dark else 0.5}"/>'
                    for dx, dy, rx, ry in ((-120, -20, 16, 8), (-40, 35, 12, 6), (60, -35, 18, 7), (130, 20, 11, 6), (10, 5, 9, 5)))
    return f'<path d="{d}" fill="{fill}" opacity="{opa}"/>' + holes


def tree(cx, dark=True):
    """The tree that casts the shadow, standing behind the road: trunk + a few round leaf clumps."""
    col = WHITE if dark else INK
    op = 0.30 if dark else 0.18
    base = ROAD_TOP
    return (f'<g fill="{col}" opacity="{op}">'
            f'<path d="M {cx-20} {base} L {cx-12} {base-210} L {cx+12} {base-210} L {cx+20} {base} Z"/>'
            f'<path d="M {cx-6} {base-150} L {cx-70} {base-215} L {cx-58} {base-224} L {cx+4} {base-170} Z"/>'
            f'<circle cx="{cx}" cy="{base-330}" r="96"/><circle cx="{cx-92}" cy="{base-262}" r="66"/>'
            f'<circle cx="{cx+92}" cy="{base-270}" r="70"/><circle cx="{cx-46}" cy="{base-400}" r="62"/>'
            f'<circle cx="{cx+58}" cy="{base-392}" r="58"/><circle cx="{cx}" cy="{base-250}" r="70"/></g>')


def speed_lines(x, y, n=3, length=150, dark=True):
    col = WHITE if dark else INK
    s = []
    for k in range(n):
        yy = y + k * 46
        ln = length - abs(k - (n - 1) / 2) * 50
        s.append(f'<path d="M {x-ln} {yy} L {x} {yy}" stroke="{col}" stroke-width="10" stroke-linecap="round" opacity="0.55"/>')
    return "\n".join(s)


def skid_marks(x0, x1, ys):
    s = []
    for y in ys:
        s.append(f'<path d="M {x0} {y} L {x1} {y}" stroke="{INK}" stroke-width="13" stroke-linecap="round" opacity="0.9"/>')
        s.append(f'<path d="M {x0+40} {y+8} L {x1-30} {y+8}" stroke="{INK}" stroke-width="5" stroke-linecap="round" opacity="0.6"/>')
    return "\n".join(s)


def alarm_bubble(x, y):
    """Speech bubble with "!!" drawn as shapes (no font dependency)."""
    s = [f'<path d="M {x-95} {y-70} Q {x-95} {y-110} {x-55} {y-110} L {x+55} {y-110} Q {x+95} {y-110} {x+95} {y-70} '
         f'L {x+95} {y+10} Q {x+95} {y+50} {x+55} {y+50} L {x-5} {y+50} L {x-45} {y+95} L {x-35} {y+50} '
         f'L {x-55} {y+50} Q {x-95} {y+50} {x-95} {y+10} Z" fill="{AMBER}"/>']
    for dx in (-24, 24):
        s.append(f'<path d="M {x+dx-12} {y-84} L {x+dx+12} {y-84} L {x+dx+7} {y+4} L {x+dx-7} {y+4} Z" fill="{INK}"/>')
        s.append(f'<circle cx="{x+dx}" cy="{y+26}" r="11" fill="{INK}"/>')
    return "\n".join(s)


def phantom_wall(x0, x1):
    """What the car imagines: the shadow standing up as a wall (dashed outline, faint brick pattern)."""
    top, bot = 330, ROAD_TOP + 50
    s = [f'<path d="M {x0} {bot} L {x0} {top+30} L {x0+40} {top} L {x0+90} {top+26} L {x0+140} {top-6} L {x0+200} {top+22} '
         f'L {x0+250} {top-4} L {x0+300} {top+24} L {x1} {top+6} L {x1} {bot} Z" fill="{INK}" opacity="0.92" '
         f'stroke="{WHITE}" stroke-width="6" stroke-dasharray="22 16" stroke-linejoin="round"/>']
    rows = range(top + 70, bot - 10, 58)
    for i, yy in enumerate(rows):
        s.append(f'<path d="M {x0+14} {yy} L {x1-14} {yy}" stroke="{WHITE}" stroke-width="3" opacity="0.18"/>')
        off = 0 if i % 2 else 45
        xx = x0 + 30 + off
        while xx < x1 - 20:
            s.append(f'<path d="M {xx} {yy} L {xx} {yy-58}" stroke="{WHITE}" stroke-width="3" opacity="0.18"/>')
            xx += 90
    return "\n".join(s)


def wobble(x, y, dark=True):
    """Little shake marks around the scared car."""
    col = WHITE if dark else INK
    return "\n".join(f'<path d="M {x+dx} {y+dy} q 10 -10 0 -20 q -10 -10 0 -20" fill="none" stroke="{col}" stroke-width="6" '
                     f'stroke-linecap="round" opacity="0.7"/>' for dx, dy in ((0, 0), (22, 30)))


# ---------------------------------------------------------------- scenes
def svg(body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{VW}" height="{VH}" viewBox="0 0 {VW} {VH}">\n{body}\n</svg>')


def scene_intro():
    return svg("\n".join([sun(), road(True, 30),
                          speed_lines(430, 470, 3, 190), car(800, GROUND, "open", 0, 1.0, 0.4)]))


def scene_scared():
    cx_sh = 1215
    return svg("\n".join([tree(1480), road(True, 0),
                          tree_shadow(cx_sh, 470),
                          skid_marks(120, 520, (GROUND - 4, GROUND + 22)),
                          phantom_wall(cx_sh - 200, cx_sh + 200),
                          car(600, GROUND, "scared", 4, 1.0, 0.0, pivot=170),
                          wobble(300, 400),
                          alarm_bubble(905, 205)]))


def road_segment(x0=60, x1=1540):
    """Light-background road drawn as a rounded segment (reads as a vignette when placed in a slide corner)."""
    s = [f'<rect x="{x0}" y="{ROAD_TOP}" width="{x1-x0}" height="{ROAD_BOT-ROAD_TOP}" rx="40" fill="{INK}" opacity="0.08"/>']
    x = x0 + 70
    y = (ROAD_TOP + ROAD_BOT) / 2 + 28
    while x + 90 < x1 - 50:
        s.append(f'<rect x="{x}" y="{y}" width="90" height="10" rx="5" fill="{INK}" opacity="0.30"/>')
        x += 170
    return "\n".join(s)


def scene_thinking(dark=False):
    return svg("\n".join([road_segment(), tree_shadow(1110, 470, dark),
                          car(560, GROUND, "thinking", 0, 1.0, 0.0, arm=True)]))


def scene_end():
    cx_sh = 820
    return svg("\n".join([sun(250, 160), tree(1300), road(True, 110),
                          tree_shadow(cx_sh, 560),
                          speed_lines(470, 480, 3, 190),
                          car(cx_sh + 60, GROUND, "happy", 0, 1.0, 1.3)]))


def render(name, s, w=3200):
    os.makedirs(OUT, exist_ok=True)
    svg_path = os.path.join(ROOT, "runs", "story_preview", name + ".svg")
    os.makedirs(os.path.dirname(svg_path), exist_ok=True)
    open(svg_path, "w").write(s)
    p = os.path.join(OUT, name + ".png")
    cairosvg.svg2png(bytestring=s.encode(), write_to=p, output_width=w, output_height=w * 9 // 16)
    return p


def preview(p, bg):
    from PIL import Image
    im = Image.open(p).convert("RGBA")
    base = Image.new("RGBA", im.size, bg)
    base.alpha_composite(im)
    out = os.path.join(ROOT, "runs", "story_preview", os.path.basename(p)[:-4] + f"_{'dark' if bg[0] < 100 else 'white'}.png")
    base.convert("RGB").resize((1600, 900)).save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    outs = {"car_happy_intro": scene_intro(), "car_scared": scene_scared(),
            "car_thinking": scene_thinking(False), "car_happy_end": scene_end()}
    for k, s in outs.items():
        p = render(k, s)
        print("wrote", p)
        if a.preview:
            bgs = [(255, 255, 255, 255)] if k == "car_thinking" else [(23, 26, 30, 255)]
            for bg in bgs:
                print("  preview", preview(p, bg))


if __name__ == "__main__":
    main()
