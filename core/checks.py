"""
"Klar til print?": what is worth a look before a blade is exported and printed.

Nothing new is calculated about the turbine here. The list gathers what the
analysis already found, plus how many parts the club's printer needs.
"""
from dataclasses import replace

import numpy as np

from .design import Design, stations, thickness_ratio
from .parts import has_club_hub

MIN_SAFETY = 2.0            # same limit as the blade search
MIN_TIP_MM = 3.0            # section thickness at the tip, before it is shaped
GOOD_START = 4.0            # m/s, about the mean wind at an open site in Denmark
PRINTER = ("Bambu Lab H2S", 340.0, 320.0, 340.0)    # mm: width, depth, height
MARGIN = 5.0                # mm kept free at the top

# The standard foot, mm: a 30.3 x 4.6 plate that sticks out about 2.5 mm on each
# side of a neck of radius 15.2. The plate's two edges carry the blade's pull. The
# blade is printed standing, so the plate bends along its layers, where PETG is
# stronger than between them.
PLATE_BENDING = 30.3 * 4.6 ** 2 / 6.0
PLATE_STRENGTH = 40.0       # MPa, along layers
PLATE_ARM = 2.5
NECK_AREA, NECK_BENDING = np.pi * 15.2 ** 2, np.pi * 15.2 ** 3 / 4.0


def club_foot(structure, layer_strength):
    """(safety factor, pull in N) of the standard foot in the worst case. Rough: no
    stress concentration and nothing for wear; printed solid and standing."""
    worst, pull = 0.0, 0.0
    for s in structure:
        plate = 0.5 * s["root_pull"] * PLATE_ARM / PLATE_BENDING
        neck = s["root_pull"] / NECK_AREA + s["root_moment"] * 1000.0 / NECK_BENDING
        worst, pull = max(worst, plate / PLATE_STRENGTH, neck / layer_strength), max(pull, s["root_pull"])
    return (1.0 / worst if worst > 0 else None), pull


def _printer(design):
    """Longer than the printer is tall is fine: the club prints blades in parts."""
    name, _, _, height = PRINTER
    length = design.blade_length * 1000.0
    parts = int(np.ceil(length / (height - MARGIN)))
    if parts == 1:
        return "ok", f"{length:.0f} mm kan stå op i {name} i ét stykke."
    return "ok", (f"Del vingen i {parts} stykker à ca. {length / parts:.0f} mm, så de kan stå op i {name}. "
                  "Samlingen er ikke med i styrken.")


def ready_to_print(design: Design, gen, result):
    """List of {title, state, text}; state is "ok", "warn" or "bad"."""
    out = []

    def add(title, state, text):
        out.append({"title": title, "state": state, "text": text})

    safety = [s["safety_factor"] for s in result["structure"] if s["safety_factor"] is not None]
    if safety:
        low = min(safety)
        add("Styrke", "ok" if low >= MIN_SAFETY else "bad",
            f"Laveste sikkerhedsfaktor er {low:.1f}; den skal være mindst {MIN_SAFETY:.0f}.")

    if has_club_hub(design) and result["structure"]:
        factor, pull = club_foot(result["structure"], result["limits"]["layer_strength"])
        if factor is not None:
            add("Klubnav", "ok" if factor >= MIN_SAFETY else "bad",
                f"Bladet trækker op til {pull:.0f} N i foden. Sikkerhedsfaktoren er cirka {factor:.1f}, når bladet "
                f"printes stående og foden er massiv; den skal være mindst {MIN_SAFETY:.0f}."
                + ("" if factor >= MIN_SAFETY else " Vælg et kortere blad."))

    start = result["start"]["wind"]
    if start is None:
        add("Start", "bad", "Møllen starter ikke selv i nogen vind op til 9 m/s.")
    else:
        add("Start", "ok" if start <= GOOD_START else "warn", f"Starter selv fra {start:.1f} m/s."
            + ("" if start <= GOOD_START else " Et lavere gear eller en større korde hjælper."))

    usual = [o for o in result["operating"] if o["ok"] and o["wind"] <= 8.0]
    if usual:
        fastest = max(o["tip_speed"] for o in usual)
        limit = result["limits"]["tip_speed"]
        add("Spidshastighed", "ok" if fastest <= limit else "bad",
            f"Højst {fastest:.0f} m/s med belastning i vind op til 8 m/s; grænsen er {limit:.0f} m/s.")
        rpm = max(o["gen_rpm"] for o in usual)
        add("Generatorens omdrejninger", "ok" if rpm <= gen.tested_rpm else "warn",
            f"Op til {rpm:.0f} o/min ved 8 m/s; den er målt op til {gen.tested_rpm:.0f}."
            + ("" if rpm <= gen.tested_rpm else " Derover er tallene regnet videre, ikke målt."))

    if result["cutout"]["reason"] == "current":
        add("Strøm", "warn", f"Når {gen.max_current:.1f} A ved {result['cutout']['wind']:.1f} m/s. "
                             "Stop møllen dér, eller brug en højere modstand.")
    else:
        add("Strøm", "ok", f"Holder sig under {gen.max_current:.1f} A.")

    plain = replace(design, tip_shape="straight")
    st = stations(plain)
    tip = float(thickness_ratio(plain, st["shape"][-1], st["chord"][-1]) * st["chord"][-1] * 1000.0)
    add("Tykkelse ved spidsen", "ok" if tip >= MIN_TIP_MM else "warn",
        f"{tip:.1f} mm" + (", før spidsen formes" if design.tip_shape != "straight" else "")
        + f"; mindst {MIN_TIP_MM:.0f} mm er nemt at printe.")

    state, text = _printer(design)
    add("Printer", state, text)
    return out
