# Vindmølle Designer

Et værktøj til at designe og analysere små vindmøllevinger — lavet til
skolebrug. Du ændrer parametre i en browser, ser resultatet som grafer, og
eksporterer vingen direkte til Fusion 360.

## Sådan starter du

Dobbeltklik på **`start.command`**.

Browseren åbner af sig selv på <http://localhost:8765>. Luk vinduet eller tryk
Ctrl+C i terminalen for at stoppe.

Hvis dobbeltklik ikke virker, kan du starte den fra terminalen:

```bash
cd "Q blade esay/vindmoelle-designer"
source ../venv/bin/activate
python3 server.py
```

## Hvad du kan

**Bladets form** opdateres med det samme, når du flytter en skyder — korde og
vridning er formler, ikke tunge beregninger.

**Beregn ydelse** tager et par sekunder og giver dig:

- hvad rotoren alene kan trække ud af vinden (Cp mod spidshastighedsforhold)
- hvor møllen faktisk lander, når rotor, gear, generator og belastning er
  koblet sammen: omdrejninger, strøm, spænding og effekt ved hver vindhastighed
- hvor svag vind den selv kan starte i, og hvilken modstand der passer bedst
- styrke: spændinger i bladet, trækket i bladroden og spidshastigheden — både
  med belastning og når den løber løbsk uden

**Eksportér til Fusion** gemmer vingen som én `.json`-fil i `exports/`. Det er
formatet, som YBlade v3 importerer: alle stationer med korde, vridning og hver
stations eget tværsnit, så tykkelsen ændrer sig langs bladet ligesom i designet.

**AI-assistent** sender dit design og resultaterne til Claude Code og giver
svar på spørgsmål som "hvordan får jeg den til at starte i svagere vind?".
Kræver at `claude` er installeret på maskinen.

## Ind i Fusion 360

Vingen importeres med **YBlade v3**, som ligger i `~/Desktop/Fysik Klubben/YBlade_v3`.

Første gang:

1. Fusion 360: **Utilities → Add-Ins → Scripts and Add-Ins**
2. Ved "My Scripts": tryk **+** og vælg mappen `YBlade_v3`

Hver gang:

1. Vælg **YBlade_v3** i listen → **Run**
2. **Choose blade file...** → vælg din `.json` fra `exports/`
3. Tjek *What will be built*, og tryk **Import**

Bladet bliver ét solidt legeme, loftet gennem stationerne. Under *Settings*
kan du ændre bagkantens mindste tykkelse og fjerne flueben ved *Root at Z = 0*,
hvis bladet skal sidde i sin rigtige afstand fra rotorens centrum.

## Standarddesignet

Appen åbner med det blad, der er tilpasset Fysikklubbens generator: 3 blade på
40 cm, NACA 44xx, design-TSR 4, gear 3:1 og 12 Ω belastning.

- **Lavt design-TSR (4).** Brede blade giver mere startmoment og holder
  Reynolds-tallet oppe, hvor profilerne virker. Et smallere blad til højere TSR
  giver ikke mere effekt med denne generator, men starter dårligere.
- **Tykkelse 18 % → 10 %.** Roden skal være stiv; længere ude er det tynde
  profiler, der virker ved de lave Reynolds-tal.
- **Generatoren er lille i forhold til rotoren.** Over ca. 5 m/s kan den ikke
  holde rotoren nede på dens bedste omdrejningstal, så rotoren løber hurtigere
  end designpunktet. Det begrænser strømmen af sig selv, men betyder også høje
  spidshastigheder i hård vind.

## Hvor præcise er tallene?

**Konvergens.** Knappen "Tjek om resultatet er konvergeret" kører samme
driftspunkt med flere og flere sektioner. 24 sektioner er rigeligt.

**Profildata.** Løft og modstand kommer fra NeuralFoil (en model trænet på
XFOIL) for hver sektions egen tykkelse og Reynolds-tal, og fra en
fladplade-model efter stall. Den slags metoder er optimistiske under
Re ≈ 100.000, hvor et lille blad arbejder. Regn med, at den virkelige mølle
giver 10–25 % mindre end beregnet. Under "Overflade og luft" kan du se, hvor
meget en ru overflade eller turbulent luft flytter resultatet.

**Generatoren.** Konstanterne er tilpasset dynamometer-kørslerne fra 7. oktober
2026 og rammer de målte spændinger inden for 0,1 V ved 0–1 A og 600–3200 o/min.
Over 1 A og over 3200 o/min er tallene regnet videre fra målingerne, ikke målt
— appen markerer dem med rødt. Tre ting er ikke målt og bør måles:

1. *Friktionen ved start.* Den afgør, hvor svag vind møllen starter i, og er
   kun kendt som "et sted mellem 0 og 0,04 Nm". Vikl en tråd om generatorakslen,
   hæng lodder i, og se hvornår den begynder at dreje.
2. *Hvor varm generatoren bliver ved 2 A.* Det er den strømgrænse, appen regner
   med.
3. *Om generatoren tåler mere end 3200 o/min.*

Tallene fra rapporten af 13. september (0,26 Ω, friktion 0,10–0,13 Nm) bruges
ikke længere. Alle kørsler siden 23. september viser højere spænding, ti gange
højere modstand og langt mindre friktion — se kommentaren øverst i
`core/generator.py`.

**Beregneren.** `tools/crosscheck.py` sammenligner appens BEM-beregner med den
oprindelige Python-BEM sektion for sektion.

## Sikkerhed

Hold altid en belastning tilsluttet, og stop møllen i hård vind. Uden
belastning er det kun friktionen, der bremser rotoren: ved 8 m/s når spidserne
ca. 80 m/s, ved 10 m/s over 100 m/s. Appen viser begge dele under "Styrke og
sikkerhed".

## Tests

Testene tjekker beregningerne uden at starte appen: profilernes form,
polartabellerne, BEM-beregneren, at generatormodellen rammer dyno-målingerne,
standarddesignets ydelse (ca. 19 W ved 6 m/s, start ved ca. 3,25 m/s), at
YBlade v3 kan læse den eksporterede fil, og serverens API. De tager under et
halvt minut:

```bash
cd "Q blade esay/vindmoelle-designer"
../venv/bin/python -m unittest discover -s tests
```

Kør dem, før du ændrer noget i `core/`, og igen bagefter. Fejler en test, har
ændringen flyttet tallene — det kan være meningen, men så skal testen rettes
med vilje. Eksport-testen springes over, hvis YBlade v3 ikke ligger i
`~/Desktop/Fysik Klubben/YBlade_v3`.

## Mappens indhold

```
server.py          webserver + API
core/              beregningerne
  design.py        parametre og bladgeometri (Schmitz)
  airfoil.py       tværsnittenes form
  polars.py        løft og modstand
  bem.py           BEM-beregneren
  analysis.py      ydelse, kobling til generatoren, styrke
  generator.py     generator, gear og belastning
  export.py        eksport til CAD
web/               brugerfladen
data/              polartabeller og profilkoordinater
tools/             build_polars.py (laver polartabellerne), crosscheck.py
tests/             test af beregningerne (se "Tests")
exports/           dine eksporterede .json-filer
legacy/            de oprindelige scripts (bruges ikke af appen)
```

`legacy/` er gemt, hvis du får brug for at slå noget op. Den gamle
Fusion-importer ligger i `legacy/fusion360_gammel_import`; brug YBlade v3 i stedet. Polarerne derinde
(`airfoil_data.json`) er defekte: XFOIL konvergerede ikke ved lave
Reynolds-tal, og hullerne blev fyldt med en ret løftelinje uden stall, så de
gamle beregninger var for optimistiske.
