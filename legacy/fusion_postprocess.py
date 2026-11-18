"""
Task 4, post-loft steps. Run this Fusion 360 script AFTER YBlade_v2 has imported
the .bld/.afl exported by export_qblade.py and produced one solid blade body.

It:
  1. Splits the blade into 2 printable segments at r = SPLIT_RADIUS_CM (default
     20 cm), since the ~40 cm blade won't fit most print beds in one piece.
  2. Adds a simple interlocking dowel joint across the split: a DOWEL_DIAMETER_MM
     round hole bored along the blade's spanwise (Z) axis on both segments,
     centered at the split-plane's aerofoil centroid, sized for a press-fit dowel
     (printed rod or a bought steel/brass rod) that the builder glues in.
  3. Adds a solid, high-infill-friendly cylindrical hub-mount boss at the root
     (radius HUB_MOUNT_RADIUS_CM, extending HUB_MOUNT_LENGTH_CM below the blade
     root), replacing whatever thin aerofoil cross-section the loft produced there
     -- the real motor-shaft coupling geometry (set-screw hole, flat, etc.) still
     needs to be added by hand once the actual motor-mount hardware is chosen.
  4. Exports each segment as its own STL, plus the pre-split combined body as one
     STEP file, into OUTPUT_DIR.

NOT independently tested: this repo has no Fusion 360 install to run this script
against. It follows the same adsk.core/adsk.fusion API patterns YBlade.py itself
uses (same author's own working script), but verify each step interactively in
Fusion's Text Commands / by stepping through before trusting the STL output.

Install alongside YBlade_v2's own script folder and run it as a second, separate
script AFTER the YBlade import (Scripts and Add-Ins -> run this one by name).
"""
import math
import os

import adsk.core
import adsk.fusion

SPLIT_RADIUS_CM = 20.0
DOWEL_DIAMETER_MM = 4.0
DOWEL_SOCKET_DEPTH_CM = 1.5  # into each side of the split
HUB_MOUNT_RADIUS_CM = 4.0    # matches RHUB=0.04 m used throughout the BEM design;
                             # update to match whatever motor mount you actually buy
HUB_MOUNT_LENGTH_CM = 2.0
OUTPUT_DIR = os.path.expanduser("~/Desktop/blade_export")


def find_blade_body(design):
    root = design.rootComponent
    if root.bRepBodies.count == 0:
        raise RuntimeError("No solid body found -- run the YBlade import first.")
    # YBlade produces a single body; take the largest by volume in case others exist
    bodies = [root.bRepBodies.item(i) for i in range(root.bRepBodies.count)]
    return max(bodies, key=lambda b: b.physicalProperties.volume)


def split_at_radius(design, body, split_radius_cm):
    root = design.rootComponent
    planes = root.constructionPlanes
    plane_input = planes.createInput()
    offset = adsk.core.ValueInput.createByReal(split_radius_cm)
    plane_input.setByOffset(root.xYConstructionPlane, offset)
    split_plane = planes.add(plane_input)

    split_input = root.features.splitBodyFeatures.createInput(body, split_plane, True)
    split_feature = root.features.splitBodyFeatures.add(split_input)
    bodies = split_feature.bodies
    root_seg = min(bodies, key=lambda b: b.boundingBox.minPoint.z)
    tip_seg = max(bodies, key=lambda b: b.boundingBox.minPoint.z)
    return root_seg, tip_seg, split_plane


def add_dowel_holes(design, root_seg, tip_seg, split_plane, dowel_diameter_mm, socket_depth_cm):
    root = design.rootComponent
    dowel_radius_cm = (dowel_diameter_mm / 10.0) / 2.0

    for seg, direction in [(root_seg, 1), (tip_seg, -1)]:
        centroid = seg.physicalProperties.centerOfMass
        sketch = root.sketches.add(split_plane)
        center_2d = sketch.modelToSketchSpace(adsk.core.Point3D.create(centroid.x, centroid.y, centroid.z))
        circles = sketch.sketchCurves.sketchCircles
        circles.addByCenterRadius(center_2d, dowel_radius_cm)
        prof = sketch.profiles.item(0)
        extrudes = root.features.extrudeFeatures
        ext_input = extrudes.createInput(prof, adsk.fusion.FeatureOperations.CutFeatureOperation)
        distance = adsk.core.ValueInput.createByReal(socket_depth_cm * direction)
        ext_input.setDistanceExtent(False, distance)
        ext_input.participantBodies = [seg]
        extrudes.add(ext_input)


def add_hub_boss(design, root_seg, hub_radius_cm, hub_length_cm):
    root = design.rootComponent
    bbox = root_seg.boundingBox
    root_z = bbox.minPoint.z
    sketch = root.sketches.add(root.xYConstructionPlane)
    center = sketch.modelToSketchSpace(adsk.core.Point3D.create(0, 0, root_z))
    circles = sketch.sketchCurves.sketchCircles
    circles.addByCenterRadius(center, hub_radius_cm)
    prof = sketch.profiles.item(0)
    extrudes = root.features.extrudeFeatures
    ext_input = extrudes.createInput(prof, adsk.fusion.FeatureOperations.JoinFeatureOperation)
    distance = adsk.core.ValueInput.createByReal(-hub_length_cm)
    ext_input.setDistanceExtent(False, distance)
    ext_input.participantBodies = [root_seg]
    extrudes.add(ext_input)


def export_stl(design, body, path):
    export_mgr = design.exportManager
    stl_options = export_mgr.createSTLExportOptions(body, path)
    stl_options.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
    export_mgr.execute(stl_options)


def export_step(design, occurrence_or_component, path):
    export_mgr = design.exportManager
    step_options = export_mgr.createSTEPExportOptions(path, occurrence_or_component)
    export_mgr.execute(step_options)


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        body = find_blade_body(design)
        combined_step_path = os.path.join(OUTPUT_DIR, "blade_combined.step")
        export_step(design, design.rootComponent, combined_step_path)

        root_seg, tip_seg, split_plane = split_at_radius(design, body, SPLIT_RADIUS_CM)
        add_dowel_holes(design, root_seg, tip_seg, split_plane, DOWEL_DIAMETER_MM, DOWEL_SOCKET_DEPTH_CM)
        add_hub_boss(design, root_seg, HUB_MOUNT_RADIUS_CM, HUB_MOUNT_LENGTH_CM)

        export_stl(design, root_seg, os.path.join(OUTPUT_DIR, "blade_root_segment.stl"))
        export_stl(design, tip_seg, os.path.join(OUTPUT_DIR, "blade_tip_segment.stl"))

        ui.messageBox(f"Done. Exported to {OUTPUT_DIR}:\n"
                       f"  blade_root_segment.stl\n  blade_tip_segment.stl\n  blade_combined.step")
    except Exception as e:  # noqa: BLE001
        if ui:
            ui.messageBox(f"fusion_postprocess failed:\n{e}")
