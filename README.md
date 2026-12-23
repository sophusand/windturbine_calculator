# Wind Turbine Designer

A tool for designing and analysing small wind turbine blades, made for school
use. You change the parameters in a browser, see the result as charts, and
export the blade straight to Fusion 360.

![Wind Turbine Designer](docs/app.png)

![The hub taken apart](docs/hub.png)

## Getting started

1. Get the folder: **Code → Download ZIP** on GitHub, and unpack it.
2. Double-click **`start.command`** (Mac). The first time it fetches numpy and scipy by itself; you
   need [Python 3](https://www.python.org/downloads/).

The browser opens by itself at <http://localhost:8765>. Close the window or press
Ctrl+C in the terminal to stop.

On Windows and Linux, or if double-clicking does not work:

```bash
pip install -r requirements.txt
python3 server.py
```

## How the page is laid out

You take one step at a time and move on with **Next**. The settings for the step
are on the left, the turbine is in the middle in 3D, and the most important
numbers are always below it. The app recalculates by itself shortly after you
change something; the numbers are grey in the meantime.

1. **Size**: blade length, number of blades, TSR and average wind.
2. **Find the blade**: press "Find the best blade", and choose one with "Use".
   Chord and twist are shown below.
3. **Blade tip**: choose the shape, and see it close up.
4. **Check**: gear and load on the left and the results in tabs: "Ready to
   print?", the rotor, generator and energy, strength, comparison with another
   design, and measurements on the real turbine.
5. **Export**: saves the file for YBlade v5.

**The 3D view.** Drag to turn, scroll to zoom, double-click to reset; the arrow
keys and + and - work too. Drag "Wind right now" below it, and the rotor turns at
the speed calculated for that wind. Both rotor and wind are shown 10 times
slower, otherwise it would only flicker. When the turbine cannot start, or is
stopped because of the current, it stands still. The sea, the tower and the red
stripes are only decoration; the blades have your real shape.

**Forces** colours the blade by how hard the air takes hold, from blue to red,
and adds arrows. The white ones push the blade back, and the yellow ones turn the
rotor. Both kinds are drawn to the same scale, so you can see how small a part
drives the turbine. The colours always run from 0 to the largest force right now;
the arrows get longer when the wind is stronger. **Vortices** shows the air
rolling off the blade tips. The distance between them follows from the wind, the
speed and how much the rotor slows the air. The forces come from the same
calculation as everything else; the vortices are a simplified model and are not
used in the numbers.

**My designs** at the top right saves and opens designs. **Ask AI** sends the
design to Claude Code. The old page is still at
<http://localhost:8765/klassisk/> and uses the same saved designs.

Once the turbine is built, measure on it and enter the numbers under "Measured".
Use what you learn in the next blade, and compare the two under "Compare".

## Blade tip

- **Straight**: the blade is cut off. This is the default, so old designs are unchanged.
- **Rounded**: both edges curve in to an oval.
- **Swept back**: the leading edge curves back, so the tip points away from the
  direction of rotation. "Sweep" is how far.

"Length" is how much of the blade is shaped, at most a quarter. The sweep can be
at most half the length, so the trailing edge does not lean more than 45° in a
standing print. The tip ends in a small flat instead of in nothing, so that it can
be printed.

The narrower chord is part of the calculation: on the default blade the tip costs
less than 1 % of the energy, far less than the uncertainty. The sweep itself (that
the tip is moved back) and lower noise are *not* included, so choose it for its
looks. A winglet that bends out of the rotor plane cannot be made: YBlade v5
ignores `offset_x` and `offset_y`. The tip here goes through `p_axis`, which
YBlade uses.

A 40 cm blade is too tall to stand up in a Bambu Lab H2S (34 cm), so split it in two before
printing. The list "Ready to print?" says how many parts it takes. The joint is
not part of the strength calculation.

## What you can do

**Find the best blade** (step 2) is the easy way: choose TSR, blade length, number
of blades and airfoil family, and press the button. The Schmitz formulas give
chord and twist from the TSR, which is all of QBlade's Schmitz/Betz optimisation.
What they leave open, and what QBlade also leaves you to guess, the app finds by
itself: the design angle, the thickness at root and tip, and the largest chord.
It tries 180 blades, each with the gear and resistance that suit it best, sorts
them by energy per year at the average wind, and recalculates the best at full
resolution. Only blades that are strong enough (safety factor at least 2) and
have a tip of at least 3 mm are shown. It takes about a minute.

The energy changes very little over a wide range: the best blades are within
1–2 % of each other, far less than the calculation's own uncertainty. The app
therefore recommends the lightest blade that gives at least 98 % of the best
energy, and shows the blade with the most energy next to it. For the default setup
(TSR 4, 40 cm) the recommended blade is 4°, 14/12 % thickness and 100 mm largest
chord: about 132 kWh/year with gear 6 and 33 Ω, and 174 g. The generator then runs
far above the measured speeds; with "Only within the measured speeds" ticked it is
4° and 80 mm with gear 2.25 and 12 Ω: about 71 kWh/year, 108 g, starting at
2.6 m/s. "Use" puts the blade, gear and resistance on the sliders. The sliders are
under "Adjust it yourself" if you want to try something else.

**Use the best glide ratio (like QBlade)** below the design angle sets the angle
where the airfoil at 75 % radius has the best ratio of lift to drag, which is what
QBlade's Schmitz optimisation does for every section. It gives a narrower blade.
For our generator it is not the best: at 8° instead of 6° the default blade starts
at 3.8 instead of 3.25 m/s and gives about 5 % less energy, because the small
generator with friction rewards starting torque over glide ratio. Try it yourself
with "Set as reference".

**The calculation** runs by itself, takes a couple of seconds and gives you:

- what the rotor alone can take out of the wind (Cp against tip speed ratio)
- where the turbine actually ends up when rotor, gear, generator and load are
  connected: speed, current, voltage and power at each wind speed
- how light a wind it can start in by itself, and which resistance suits it best
- strength: stresses in the blade, the pull at the blade root and the tip speed,
  both with the load and when it runs away without it
- energy per year (kWh) and average power at the average wind you set in step 1,
  with a bar chart of which wind the energy comes from

**Energy per year** spreads the wind over a Rayleigh distribution, the one used
when only the average wind is known, and adds up the power at each wind speed over
a year. Only the power the turbine reaches by itself from standstill counts: in
wind where it does not start by itself it gives 0, and where the load holds it in
stall, the low power it is held at counts. A gust can start a turbine, so the real
one gets a little more than that. The turbine counts as stopped above 12 m/s,
because it must be stopped in strong wind, and already from the wind where the
current reaches the generator's largest current (the field "Largest current"),
because nobody has run the generator harder than that. The slider "Average wind"
updates the number at once without recalculating the rotor. If you have not
measured the wind, 4–5 m/s is a reasonable guess for an open site in Denmark;
between buildings it is lower.

**Find the best gear and resistance** (step 4) tries 361 combinations, gear 1.5 to
6 in steps of 0.25 and resistances from the E12 series between 2.2 and 68 Ω, so
the answer is a resistor you can buy. It shows the five that give the most energy
per year at the chosen average wind. The energy is counted exactly as in "Energy
per year", so a gear that is too high to start, or a resistance that draws too
much current, gets a low number by itself. The table also shows when each
combination starts and stops. "Use" puts the gear and resistance on the sliders
and recalculates. It takes a couple of seconds, because the rotor is only
calculated once.

For the default blade at 4.5 m/s, 3:1 and 12 Ω give about 80 kWh/year: the current
reaches 2 A at 8.4 m/s, so the turbine stops there. The best is gear 5.25 and 33 Ω
with about 122 kWh/year; it does not start until 4.1 m/s, but keeps the current
down, so it runs up to about 11.7 m/s. The generator then runs at about 6200 rpm
at 8 m/s, far above the 3200 it was measured at. If you tick "Only within the
measured speeds", the best is gear 2 and 12 Ω with about 69 kWh/year. Find out how
fast the generator can safely run before you choose.

**Load from a dyno test** (at the bottom of "Generator constants") fits the
generator's constants to your own dynamometer runs in
`~/Desktop/Fysik Klubben/dyno motor tester/runs` (another folder can be typed in
the field). Tick one or more runs and press **Fit**. The app only uses the
measurements the dyno program has approved, and shows the new numbers next to the
current ones, how many measurements they rest on, and how closely the model
matches the measured voltages. **Use these** puts them in the fields and
recalculates. "Largest current" and "Measured up to" become the highest current and
the highest speed in the runs, so the app marks everything above them in red. There
must be measurements at 0 A and at two or more different currents above 0 A (e.g.
0.5 and 1 A). If the fit gives a generator that cannot exist, for example with a
negative internal resistance, the app says so instead of using the numbers. The
friction is fitted too, but only used if you tick "Use the friction too": the load
cell's zero moved about ±0.03 Nm between the levels in the October runs, as much
as the friction itself. The app never changes anything in the dyno folder.

With `first_real` and `full_2` it gives almost exactly the default values
(7.708 V, 1.364 V, 1.395 Ω and 0.550 Ω; 68 measurements, 0.05 V on average), but
the largest current becomes 1.0 A instead of 2 A, because none of the real runs
reached 1.5 or 2 A. Once the dyno plan has been run up to 2 A, the new runs can be
loaded the same way.

**Save and open designs** (under "My designs"). Enter a name and press **Save**:
everything needed to calculate the design again (the blade, the generator
constants, gear, load and average wind) is saved as a `.json` file in `designs/`.
Choose a design in the list under "Open" and press **Open** to get it all back and
calculate it again. The list also shows the blades in `exports/`; they only bring
back the blade, because the generator and the load are not part of an export. The
name becomes the file name, so it may only have letters, digits, spaces and
`- _ . , ( ) +`. If the name exists already, the app asks before replacing the file.

**Compare with a reference** (the tab "Compare" in step 4). Calculate a design and
press **Set as reference**. When you then change something and recalculate, the
reference's curves are shown dashed in the charts for efficiency, power and
torque, and the card "Compared with the reference" shows the two side by side:
power at 4, 6 and 8 m/s, starting wind, energy per year, where the turbine stops at
the current limit, the largest current before that, and the tip speed at 8 m/s
with the load, with the difference in percent. Green is better, red is worse; the
tip speed is red if it is above the limit. You can also choose a saved design and
press **Use**; it is then calculated first. Energy per year is counted for both at
the average wind on the slider. The reference is remembered in the browser, also
when the page is closed; **Remove reference** deletes it.

**Measured on the real turbine** (the tab "Measured" in step 4). Put the turbine
in front of a large fan, or fasten it to a car driven at a steady speed by an adult on a day
without wind (km/h divided by 3.6 gives m/s). Measure the wind with an anemometer
right in front of the rotor, use the same gear and resistance as in the app, and
measure the voltage across the resistor and the current through it once the speed
is steady. Enter wind and power (voltage times current) in the table, and
preferably the current. "Add measurement" gives a new row, × removes it; both comma
and point work as the decimal mark. The measurements are shown as dots in the power
charts next to the calculated electrical power, and "Measured / calculated" is the
average of measured power divided by calculated power at the same wind (read off a
straight line between the wind speeds in the table). Measurements below the lightest
wind where the calculation has it running, or above 12 m/s, do not count. The app
expects 75–90 %. If the number is much lower, the cause may be the airfoil data, the
friction, the generator constants or the wind measurement itself. The measurements
are saved in the design file and in the browser, and a new calculation or a
corrected measurement compares again at once.

The browser also remembers the settings, so the page opens where you left off.
**Reset** sets everything back to the app's defaults; your saved designs are not
touched.

**Export to Fusion** saves the blade as one `.json` file in `exports/`. It is the
format YBlade v5 imports: every station with its chord, twist and own section, so
the thickness changes along the blade just as in the design.

**Ask AI** sends your design and the results to Claude Code and answers questions
such as "how do I get it to start in lighter wind?", in the language you ask in.
It needs `claude` to be installed on the computer.

## Airfoil families

Under "Airfoil family" you can choose between four kinds of section:

- **NACA 44xx** (default). The thickness can be set from 9 to 20 %.
- **NREL S823 → S822.** A thick S823 at the root, blending into S822 at the tip.
- **SG6043.** Made for small wind turbines: thin and strongly cambered (10 % thick,
  5.5 % camber). The thickness can be set from 8 to 20 %.
- **Eppler E387.** The most measured airfoil at low Reynolds numbers (9 % thick,
  3.8 % camber). The thickness can be set from 8 to 20 %.

SG6043 and E387 are built from the published coordinates (UIUC's airfoil database,
see `data/sections_lowre.json`). When you change the thickness, only the thickness
is scaled; the camber, which gives the lift, stays the same. If you change family,
the thicknesses are set to the family's own defaults.

With the default design (design angle 6°) they give roughly:

| Family (root → tip) | 4 m/s | 6 m/s | 8 m/s | Starts from |
|---|---|---|---|---|
| NACA 44xx (18 → 10 %) | 5.0 W | 19.3 W | 43.1 W | 3.25 m/s |
| S823 → S822 | 3.7 W | 14.6 W | 35.7 W | 3.0 m/s |
| SG6043 (16 → 10 %) | 4.2 W | 15.8 W | 35.0 W | 3.3 m/s |
| E387 (16 → 9 %) | 5.1 W | 19.7 W | 44.3 W | 3.2 m/s |

E387 and NACA 44xx are equally good: the difference of 2–3 % is far smaller than the
uncertainty in the airfoil data, so NACA 44xx is still the default. SG6043 has a
better glide ratio than NACA 44xx at Re 60,000–100,000 but still gives less power
here: the small generator lets the rotor run above its design point, and there
SG6043's efficiency drops faster. It also gives more lift, so the blade becomes
narrower and the Reynolds number lower.

## Into Fusion 360

Every choice is made in the app and saved in the `.json` file. **YBlade v5** just builds what the
file says. Get it on [GitHub](https://github.com/sophusand/YBlade_v2).

The first time:

1. Fusion 360: **Utilities → Add-Ins → Scripts and Add-Ins**
2. At "My Scripts": press **+** and choose the folder `YBlade_v5` (rename the downloaded folder to that)

Every time:

1. In the app, step 5: choose whether the blade is split and whether the whole rotor is assembled. Press **Export to Fusion**
2. In Fusion: choose **YBlade_v5** in the list → **Run**. The newest export is already chosen
3. Press **Import**

The app tells you before you export if the pins or the cut do not fit in the blade.
An export with 5 blades has been built in the real Fusion, but the parts have not been printed yet.

**The club hub.** Every blade gets the same foot, taken from the club's "Wing Grabber", so
the same hub fits every blade length. The app always uses that hub, also when you
open an old design with another hub radius. One hub must be printed for each number of
blades (2 to 5). The dome has a printed thread, fits them all and clamps only on the
blade feet: there must still be a gap between the two halves of the hub when it is
tightened. The checklist in step 4 makes a rough check of whether the foot can hold the
pull of the blade. The strength of the hub itself and of the glued joint is not included.

**Hub** above the 3D picture takes the hub apart. It shows the parts Fusion built (`web/hub.json`),
and the hub's measures are part of the export. YBlade refuses a file with other measures. If the
hub is changed, `core/parts.py`, `YBlade.py` and `web/hub.json` (with `tools/hub_mesh.py`) must
change together; the tests tell you if they do not.

## The default design

The app opens with the blade that is matched to Fysik Klubben's generator: 3 blades of
40 cm, NACA 44xx, design TSR 4, gear 3:1 and a 12 Ω load.

- **Low design TSR (4).** Wide blades give more starting torque and keep the
  Reynolds number up where the airfoils work. A narrower blade for a higher TSR
  does not give more power with this generator, but starts less easily.
- **Thickness 18 % → 10 %.** The root must be stiff; further out it is thin
  airfoils that work at the low Reynolds numbers.
- **The generator is small compared with the rotor.** Above about 5 m/s it cannot
  hold the rotor down at its best speed, so the rotor runs faster than the design
  point. That limits the current by itself, but also means high tip speeds in
  strong wind.

## How accurate are the numbers?

**Convergence.** The button "Check whether the result has converged" runs the same
operating point with more and more sections. 24 sections are plenty.

**Airfoil data.** Lift and drag come from NeuralFoil (a model trained on XFOIL)
for each section's own thickness and Reynolds number, and from a flat-plate model
after stall. Methods of this kind are optimistic below Re ≈ 100,000, where a small
blade works. Expect the real turbine to give 10–25 % less than calculated. Under
"Surface and air" you can see how much a rough surface or turbulent air moves the
result.

**The generator.** The constants are fitted to the dynamometer runs of 7 October
2026 (see "Load from a dyno test" above) and match the measured voltages within
0.1 V at 0–1 A and 600–3200 rpm. Above 1 A and above 3200 rpm the numbers are
extrapolated from the measurements, not measured; the app marks them in red.
Three things have not been measured and should be:

1. *The friction at start.* It decides how light a wind the turbine starts in, and
   is only known as "somewhere between 0 and 0.04 Nm". Wind a thread around the
   generator shaft, hang weights from it, and see when it starts to turn.
2. *How hot the generator gets at 2 A.* That is the current limit the app uses.
3. *Whether the generator can take more than 3200 rpm.*

The numbers from the report of 13 September (0.26 Ω, friction 0.10–0.13 Nm) are no
longer used. All runs since 23 September show a higher voltage, ten times the
resistance and far less friction; see the comment at the top of
`core/generator.py`.

**The solver.** `tools/crosscheck.py` compares the app's BEM solver with the original
[Python-BEM](https://github.com/mihasm/Python-BEM) section by section. Put it in the folder
`Python-BEM` next to the app's folder.

## Safety

Always keep a load connected, and stop the turbine in strong wind. Without a load
only the friction brakes the rotor: at 8 m/s the tips reach about 80 m/s, at 10 m/s
more than 100 m/s. The app shows both under "Strength and safety".

## Tests

The tests check the calculations without starting the app: the shape of the
airfoils, the polar tables, the BEM solver, that the generator model matches the
dyno measurements, the performance of the default design (about 19 W at 6 m/s,
starting at about 3.25 m/s), that YBlade v5 can read the exported file, and the
server's API. They take a little over a minute:

```bash
python3 -m unittest discover -s tests
```

Run them before you change anything in `core/`, and again afterwards. If a test
fails, the change has moved the numbers. That may be the intention, but then the
test must be changed on purpose. The test that reads the export with YBlade v5 is
skipped if YBlade is not in `~/Desktop/Fysik Klubben/YBlade_v5`; if it is somewhere
else, set `YBLADE_DIR` to the folder.

## What is in the folder

```
server.py          web server + API
core/              the calculations
  design.py        parameters and blade geometry (Schmitz)
  airfoil.py       the shape of the sections
  polars.py        lift and drag
  bem.py           the BEM solver
  analysis.py      performance, coupling to the generator, strength
  energy.py        energy per year at a given average wind
  tuning.py        the search for the best gear and resistance
  dyno.py          generator constants fitted to the dyno runs
  designs.py       save and open designs
  parts.py         the hub, the split and what YBlade shall build
  checks.py        the list "Ready to print?"
  measured.py      measurements on the real turbine against the calculation
  generator.py     generator, gear and load
  export.py        export to CAD
web/               the page: app.js (logic), shell.js (steps and tabs),
                   stage3d.js (3D), chart.js (charts), klassisk/ (the old page)
data/              polar tables and airfoil coordinates
tools/             build_polars.py (makes the polar tables), crosscheck.py,
                   hub_mesh.py (the hub for the 3D view)
tests/             tests of the calculations (see "Tests")
exports/           your exported .json files
designs/           your saved designs
docs/              pictures for this page
old-calculator/    the first version from February 2026, a Streamlit app in Danish
```
