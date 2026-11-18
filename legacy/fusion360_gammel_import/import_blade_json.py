#Author-Python-BEM design pipeline
#Description-Import a blade .json file exported by Vindmolle Designer and build a solid blade. No other options -- just pick a file and go.

import adsk.core
import adsk.fusion
import traceback
import json
import math
import os

from adsk.core import Point3D, Vector3D, Matrix3D

handlers = []

# Skip a station if BOTH chord and twist changed less than this since the last KEPT
# station -- avoids wasting Fusion's time on hundreds of nearly-identical profile
# sketches/planes/loft-sections when a file has a lot of resolution far from any
# sharply-curved region (e.g. most of the tip). Always keeps the first and last row,
# and any row with a custom 'points' override (its shape isn't just chord+twist).
THIN_CHORD_TOL_M = 0.001    # 1 mm
THIN_TWIST_TOL_DEG = 0.5    # 0.5 degrees


def thin_blade_rows(blade_rows):
    if len(blade_rows) < 3:
        return blade_rows
    kept = [blade_rows[0]]
    prev_chord = float(blade_rows[0]['chord'])
    prev_twist = float(blade_rows[0]['twist'])
    for i, row in enumerate(blade_rows[1:-1], start=1):
        chord = float(row['chord'])
        twist = float(row['twist'])
        if ('points' not in row
                and abs(chord - prev_chord) < THIN_CHORD_TOL_M
                and abs(twist - prev_twist) < THIN_TWIST_TOL_DEG):
            continue
        kept.append(row)
        prev_chord, prev_twist = chord, twist
    kept.append(blade_rows[-1])
    return kept


def build_station_point(x_norm, y_norm, chord, twist_deg, p_axis, z_pos):
    """Same transform as YBlade_v2's profilePoints()/drawGuideLine(): scale by
    chord, shift by the pitch-axis offset, rotate by twist about Z, place at z_pos."""
    p = Point3D.create(x_norm * chord, y_norm * chord, z_pos)
    p.translateBy(Vector3D.create(-chord * p_axis, 0, 0))
    m = Matrix3D.create()
    m.setToRotation(math.radians(twist_deg), Vector3D.create(0, 0, 1), Point3D.create(0, 0, 0))
    p.transformBy(m)
    return p


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface

        fileDlg = ui.createFileDialog()
        fileDlg.isMultiSelectEnabled = False
        fileDlg.title = 'Select combined blade .json file'
        fileDlg.filter = 'JSON files (*.json)'
        if fileDlg.showOpen() != adsk.core.DialogResults.DialogOK:
            return
        json_path = fileDlg.filenames[0]

        with open(json_path, 'r') as f:
            data = json.load(f)

        def dedupe_closed_loop(pts):
            # Some airfoil datasets (ours included, S822/S823) have a perfectly
            # sharp trailing edge: first and last coordinate are the SAME point.
            # A closing line between two identical points is a zero-length,
            # invalid edge that stops Fusion recognizing a valid closed profile.
            if len(pts) > 1 and abs(pts[0][0] - pts[-1][0]) < 1e-9 and abs(pts[0][1] - pts[-1][1]) < 1e-9:
                return pts[:-1]
            return pts

        profile_data = dedupe_closed_loop([(float(x), float(y)) for x, y in data['airfoil']['coordinates']])
        blade_rows = data.get('blade', [])
        if len(blade_rows) < 2:
            raise RuntimeError('File needs at least two blade sections.')

        num_rows_in_file = len(blade_rows)
        blade_rows = thin_blade_rows(blade_rows)
        num_skipped = num_rows_in_file - len(blade_rows)

        UNIT_FACTOR = 100.0  # file is in meters; Fusion's internal unit is cm

        design = app.activeProduct
        rootComp = design.activeComponent
        sketches = rootComp.sketches
        planes = rootComp.constructionPlanes
        xyPlane = rootComp.xYConstructionPlane

        stations = []
        for row in blade_rows:
            row_points = row.get('points')
            if row_points is not None:
                row_points = dedupe_closed_loop([(float(x), float(y)) for x, y in row_points])
                if len(row_points) != len(profile_data):
                    raise RuntimeError(
                        f'Station at pos={row["pos"]} has a custom point count '
                        f'({len(row_points)}) that does not match the shared airfoil '
                        f'point count ({len(profile_data)}) -- every profile in one '
                        f'loft needs matching topology.')
            stations.append((
                float(row['pos']) * UNIT_FACTOR,
                float(row['chord']) * UNIT_FACTOR,
                float(row['twist']),
                float(row.get('p_axis', 0.25)),
                row_points,  # None -> use the shared profile_data
            ))

        # One profile sketch per station (each on its own construction plane).
        # Most stations use the shared airfoil profile_data; a station may instead
        # carry its own 'points' (e.g. a circle-to-airfoil blend near a hub
        # transition) -- same point count/order, just a different shape, so the
        # loft's point-to-point correspondence across ALL stations stays consistent.
        profileSketches = []
        for i, (pos, chord, twist, p_axis, row_points) in enumerate(stations):
            planeInput = planes.createInput()
            planeInput.setByOffset(xyPlane, adsk.core.ValueInput.createByReal(pos))
            plane = planes.add(planeInput)
            plane.name = f'station_{i}'

            sketch = sketches.add(plane)
            sketch.isLightBulbOn = False

            points_to_use = row_points if row_points is not None else profile_data
            pointSet = adsk.core.ObjectCollection.create()
            for x_norm, y_norm in points_to_use:
                pointSet.add(build_station_point(x_norm, y_norm, chord, twist, p_axis, 0))
            spline = sketch.sketchCurves.sketchFittedSplines.add(pointSet)
            first, last = pointSet.item(0), pointSet.item(pointSet.count - 1)
            sketch.sketchCurves.sketchLines.addByTwoPoints(first, last)

            profileSketches.append(sketch)

        # --- Try a railless loft through every station's own true profile first ---
        # Earlier loft attempts (in YBlade.py) failed, but every one of them was
        # made against airfoil data with the zero-length-closing-line bug fixed
        # above -- that degenerate edge in every single profile is a very plausible
        # cause of those failures, so it's worth retrying now that it's fixed.
        method_used = None
        bladeBody = None
        bodyCountBefore = rootComp.bRepBodies.count
        try:
            loftFeats = rootComp.features.loftFeatures
            loftInput = loftFeats.createInput(adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
            loftInput.isSolid = True
            loftSections = loftInput.loftSections
            for sketch in profileSketches:
                if sketch.profiles.count == 0:
                    raise RuntimeError('A station profile has no closed region.')
                loftSections.add(sketch.profiles.item(0))
            loftFeats.add(loftInput)

            bodies = rootComp.bRepBodies
            if bodies.count <= bodyCountBefore:
                raise RuntimeError('Loft did not produce a new body.')
            newBody = bodies.item(bodies.count - 1)
            bbox = newBody.boundingBox
            dx = bbox.maxPoint.x - bbox.minPoint.x
            dy = bbox.maxPoint.y - bbox.minPoint.y
            if dx < 0.3 or dy < 0.3:  # cm -- degenerate sliver check
                newBody.deleteMe()
                raise RuntimeError(f'Loft body looks degenerate (dx={dx:.3f}cm, dy={dy:.3f}cm).')
            method_used = 'loft (all station profiles, no rails)'
            bladeBody = newBody
        except Exception as loft_error:
            print(f'Loft failed or looked wrong ({loft_error}); falling back to sweep.')

        # --- Fallback: proven sweep-with-guide-rail (single profile + rail) ---
        if method_used is None:
            guideSketch = sketches.add(xyPlane)
            guidePoints = adsk.core.ObjectCollection.create()
            for pos, chord, twist, p_axis, _ in stations:
                guidePoints.add(build_station_point(0, 0, chord, twist, p_axis, pos))
            guideLine = guideSketch.sketchCurves.sketchFittedSplines.add(guidePoints)
            sweepLine = guideSketch.sketchCurves.sketchLines.addByTwoPoints(
                Point3D.create(0, 0, stations[0][0]),
                Point3D.create(0, 0, stations[-1][0]))

            sweepProfile = adsk.core.ObjectCollection.create()
            sweepProfile.add(profileSketches[0].profiles.item(0))

            path = rootComp.features.createPath(sweepLine)
            guide = rootComp.features.createPath(guideLine)

            sweeps = rootComp.features.sweepFeatures
            sweepInput = sweeps.createInput(sweepProfile, path, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
            sweepInput.guideRail = guide
            sweepInput.profileScaling = adsk.fusion.SweepProfileScalingOptions.SweepProfileScaleOption
            sweeps.add(sweepInput)
            method_used = 'sweep (single profile + guide rail, approximate)'
            bladeBody = rootComp.bRepBodies.item(rootComp.bRepBodies.count - 1)

        # --- Optional hub mounting cylinder: built as its own simple solid (a
        # plain circle extruded straight) and unioned onto the blade body,
        # rather than blended into the same loft/sweep -- mixing a circular
        # profile into a twisted-airfoil loft chain is exactly the kind of thing
        # that caused repeated Fusion kernel failures earlier in this project. ---
        hub_cylinder = data.get('hub_cylinder')
        cylinder_note = ''
        if hub_cylinder:
            diameter = float(hub_cylinder['diameter']) * UNIT_FACTOR
            length = float(hub_cylinder['length']) * UNIT_FACTOR
            start_pos = float(hub_cylinder['start_pos']) * UNIT_FACTOR

            cylPlaneInput = planes.createInput()
            cylPlaneInput.setByOffset(xyPlane, adsk.core.ValueInput.createByReal(start_pos))
            cylPlane = planes.add(cylPlaneInput)
            cylPlane.name = 'hub_cylinder_base'

            cylSketch = sketches.add(cylPlane)
            cylSketch.sketchCurves.sketchCircles.addByCenterRadius(Point3D.create(0, 0, 0), diameter / 2.0)

            extrudes = rootComp.features.extrudeFeatures
            extInput = extrudes.createInput(cylSketch.profiles.item(0),
                                             adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
            extInput.setDistanceExtent(False, adsk.core.ValueInput.createByReal(length))
            extrudes.add(extInput)

            cylBody = rootComp.bRepBodies.item(rootComp.bRepBodies.count - 1)

            combineFeats = rootComp.features.combineFeatures
            toolBodies = adsk.core.ObjectCollection.create()
            toolBodies.add(cylBody)
            combineInput = combineFeats.createInput(bladeBody, toolBodies)
            combineInput.operation = adsk.fusion.FeatureOperations.JoinFeatureOperation
            combineFeats.add(combineInput)
            cylinder_note = (f'\nHub cylinder added: {hub_cylinder["diameter"]*1000:.0f}mm diameter, '
                              f'{hub_cylinder["length"]*1000:.0f}mm long, joined to the blade.')

        for sketch in sketches:
            sketch.isLightBulbOn = False

        # The sweep fallback drags the root outline along the whole blade. If the
        # file gives every station its own outline (thick root, thin tip), that
        # thickness change is lost -- say so instead of handing over a blade that
        # silently differs from the design.
        shape_note = ''
        if method_used.startswith('sweep') and any(st[4] is not None for st in stations):
            shape_note = ('\n\nNOTE: the loft failed, so the fallback sweep used the ROOT '
                          'outline for the whole blade. The thickness change along the '
                          'blade is missing -- do not print this body.')

        ui.messageBox(f'Blade imported via {method_used}.\n'
                       f'{len(profileSketches)} sections used ({num_skipped} near-identical '
                       f'stations skipped out of {num_rows_in_file} in the file), '
                       f'{len(profile_data)} airfoil points.'
                       f'{cylinder_note}\n'
                       f'File: {os.path.basename(json_path)}'
                       f'{shape_note}')

    except Exception:
        if ui:
            ui.messageBox('Import failed:\n{}'.format(traceback.format_exc()))
