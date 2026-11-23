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
vridning er formler, ikke tunge beregninger. Øverst er en **3D-model** af vingen:
træk i den for at dreje, rul for at zoome, og dobbeltklik for at stille den
tilbage. "Hele rotoren" viser alle bladene på navet, set som vinden ser dem.
Linjerne på overfladen er tværsnit, så du kan se, hvordan vingen vrider sig.

**Find det bedste blad** (under "Profil") er den nemme vej: vælg TSR,
bladlængde, antal blade og profilfamilie, og tryk på knappen. Schmitz-formlerne
giver korde og vridning ud fra TSR — det er hele QBlades Schmitz/Betz-
optimering. Det, de lader åbent, og som QBlade også lader dig gætte på, finder
appen selv: design-vinkel, tykkelse ved rod og spids og største korde. Den
afprøver 180 blade, hvert med det gear og den modstand, der passer det bedst,
sorterer dem efter energi pr. år ved gennemsnitsvinden og regner de bedste igen
i fuld opløsning. Kun blade, der er stærke nok (sikkerhedsfaktor mindst 2) og har
en spids på mindst 3 mm, vises. Det tager omkring et minut.

Energien ændrer sig meget lidt over et bredt område — de bedste blade ligger
inden for 1–2 % af hinanden, langt mindre end beregningens egen usikkerhed. Derfor
anbefaler appen det letteste blad, der giver mindst 98 % af den bedste energi, og
viser bladet med mest energi ved siden af. Til standardopsætningen (TSR 4, 40 cm)
er det anbefalede blad 4°, 14/12 % tykkelse og 100 mm største korde: ca. 132
kWh/år med gear 6 og 33 Ω, og 174 g. Generatoren kører så langt over de målte
omdrejninger; med flueben ved "Kun inden for de målte omdrejninger" (under
"Generator og drivlinje") er det 4° og 80 mm med gear 2,25 og 12 Ω: ca. 71 kWh/år,
108 g, og det starter ved 2,6 m/s. "Brug" sætter bladet, gearet og modstanden på
skyderne. Skyderne ligger under "Juster selv", hvis du vil prøve noget andet.

**Brug bedste glidetal (som QBlade)** under design-vinklen sætter vinklen,
hvor profilet ved 75 % radius har det bedste forhold mellem løft og modstand —
det gør QBlades Schmitz-optimering for hvert tværsnit. Det giver en smallere
vinge. Til jeres generator er det ikke bedst: ved 8° i stedet for 6° starter
standardbladet ved 3,8 i stedet for 3,25 m/s og giver ca. 5 % mindre energi,
fordi den lille generator med friktion belønner startmoment frem for glidetal.
Prøv selv med "Sæt som reference".

**Beregn ydelse** tager et par sekunder og giver dig:

- hvad rotoren alene kan trække ud af vinden (Cp mod spidshastighedsforhold)
- hvor møllen faktisk lander, når rotor, gear, generator og belastning er
  koblet sammen: omdrejninger, strøm, spænding og effekt ved hver vindhastighed
- hvor svag vind den selv kan starte i, og hvilken modstand der passer bedst
- styrke: spændinger i bladet, trækket i bladroden og spidshastigheden — både
  med belastning og når den løber løbsk uden
- energi pr. år (kWh) og middeleffekt ved den gennemsnitsvind, du sætter under
  "Beregning", med et søjlediagram over hvilken vind energien kommer fra

**Energi pr. år** fordeler vinden efter en Rayleigh-fordeling — den man bruger,
når man kun kender gennemsnitsvinden — og lægger effekten i hver vindhastighed
sammen over et år. Kun den effekt, møllen selv når op på fra stilstand, tæller
med: i vind, hvor den ikke selv starter, giver den 0, og hvor belastningen
holder den fast i stall, tæller den lave effekt, den bliver holdt på. Et
vindstød kan få en mølle i gang, så den virkelige mølle får lidt mere end det.
Møllen regnes som stoppet over 12 m/s, fordi den skal stoppes i hård vind, og
allerede fra den vind, hvor strømmen når generatorens største strøm (feltet
"Største strøm"), fordi ingen har kørt generatoren hårdere end det. Skyderen
"Gennemsnitsvind" opdaterer tallet med det samme uden at regne rotoren om.
Har I ikke målt vinden, er 4–5 m/s et rimeligt gæt for et åbent sted i Danmark;
mellem bygninger er den lavere.

**Find bedste gear og modstand** (under "Generator og drivlinje") afprøver
361 kombinationer — gear 1,5 til 6 i trin på 0,25 og modstande fra E12-rækken
mellem 2,2 og 68 Ω, så svaret er en modstand, du kan købe — og viser de fem, der
giver mest energi pr. år ved den valgte gennemsnitsvind. Energien regnes præcis
som i "Energi pr. år", så et gear, der er for højt til at starte, eller en
modstand, der trækker for meget strøm, får selv et lavt tal. Tabellen viser
også, hvornår hver kombination starter og stopper. "Brug" sætter gear og
modstand på skyderne og regner igen. Det tager et par sekunder, fordi rotoren
kun regnes én gang.

Til standardbladet ved 4,5 m/s giver 3:1 og 12 Ω ca. 80 kWh/år: strømmen når
2 A ved 8,4 m/s, så møllen stopper dér. Det bedste er gear 5,25 og 33 Ω med ca.
122 kWh/år; den starter først ved 4,1 m/s, men holder strømmen nede, så den
kører til ca. 11,7 m/s. Generatoren kører så ca. 6200 o/min ved 8 m/s — langt
over de 3200, den er målt ved. Sætter du flueben ved "Kun inden for de målte
omdrejninger", er det bedste gear 2 og 12 Ω med ca. 69 kWh/år. Find ud af, hvor
hurtigt generatoren tåler at køre, før I vælger.

**Hent fra dyno-måling** (nederst under "Generatorkonstanter") tilpasser
generatorens konstanter til jeres egne dynamometer-kørsler i
`~/Desktop/Fysik Klubben/dyno motor tester/runs` (en anden mappe kan skrives i
feltet). Sæt flueben ved en eller flere kørsler, og tryk **Tilpas**. Appen
bruger kun de målinger, dyno-programmet har godkendt, og viser de nye tal ved
siden af de nuværende, hvor mange målinger de bygger på, og hvor tæt modellen
rammer de målte spændinger. **Brug disse** sætter dem ind i felterne og regner
igen. Største strøm og "Målt op til" bliver den højeste strøm og de højeste
omdrejninger i kørslerne, så appen markerer alt derover med rødt. Der skal være
målinger ved 0 A og ved mindst to forskellige strømme over 0 A (fx 0,5 og 1 A).
Giver tilpasningen en generator, der ikke kan findes — fx en negativ indre
modstand — siger appen det i stedet for at bruge tallene.
Friktionen tilpasses også, men bruges kun, hvis du sætter flueben ved
"Brug også friktionen": vejecellens nulpunkt flyttede sig ca. ±0,03 Nm mellem
niveauerne i oktober-kørslerne, lige så meget som selve friktionen. Appen
ændrer aldrig noget i dyno-mappen.

Med `first_real` og `full_2` giver den næsten præcis standardværdierne
(7,708 V, 1,364 V, 1,395 Ω og 0,550 Ω; 68 målinger, 0,05 V i gennemsnit), men
største strøm bliver 1,0 A i stedet for 2 A, fordi ingen af de rigtige kørsler
nåede 1,5 eller 2 A. Når I har kørt dyno-planen op til 2 A, kan de nye kørsler
hentes ind på samme måde.

**Gem og åbn designs** (øverst i panelet under "Design"). Skriv et navn, og
tryk **Gem**: alt, der skal til for at regne designet igen — bladet,
generatorkonstanterne, gear, belastning og gennemsnitsvind — gemmes som en
`.json`-fil i `designs/`. Vælg et design i listen under "Åbn", og tryk **Åbn**
for at få det hele tilbage og regne det igen. Listen viser også vingerne i
`exports/`; de giver kun bladet tilbage, fordi generatoren og belastningen ikke
står i en eksport. Navnet bliver filnavnet, så det må kun have bogstaver, tal,
mellemrum og `- _ . , ( ) +`. Findes navnet i forvejen, spørger appen, før den
erstatter filen.

**Sammenlign med en reference** (under "Reference" i "Design"). Regn et design,
og tryk **Sæt som reference**. Når du derefter ændrer noget og regner igen,
vises referencens kurver stiplet i graferne for virkningsgrad, effekt og moment,
og kortet "Sammenlignet med reference" viser de to side om side: effekt ved 4, 6
og 8 m/s, startvind, energi pr. år, hvor møllen stopper ved strømgrænsen,
største strøm før det og spidshastighed ved 8 m/s med belastning, med forskellen i procent. Grøn er bedre, rød er
dårligere; spidshastigheden er rød, hvis den er over grænsen. Du kan
også vælge et gemt design og trykke **Brug** — så regnes det først. Energi pr.
år regnes for begge ved gennemsnitsvinden på skyderen. Referencen huskes i
browseren, også når siden lukkes; **Fjern reference** sletter den.

**Målt på den rigtige mølle** (nederst i "Med generator og belastning").
Sæt møllen foran en stor ventilator, eller spænd den fast på en bil, der kører
med jævn fart på en dag uden vind (km/t divideret med 3,6 giver m/s). Mål vinden
med en vindmåler lige foran rotoren, brug samme gear og modstand som i appen,
og mål spændingen over modstanden og strømmen gennem den, når omdrejningerne
ligger fast. Skriv vind og effekt (spænding gange strøm) i tabellen, og gerne
strømmen. "Tilføj måling" giver en ny række, × fjerner den; komma og punktum
virker begge. Målingerne vises som prikker i effektgraferne ved siden af den
beregnede elektriske effekt, og "Målt / beregnet" er gennemsnittet af målt
effekt divideret med beregnet effekt ved samme vind (læst af på en ret linje
mellem vindhastighederne i tabellen). Målinger under den svageste vind, hvor
beregningen har drift, eller over 12 m/s tæller ikke med. Appen regner med
75–90 %. Er tallet meget lavere, kan det ligge i profildataene, friktionen,
generatorkonstanterne eller i selve vindmålingen.
Målingerne gemmes i designfilen og i browseren, og en ny beregning eller en
rettet måling sammenligner igen med det samme.

Browseren husker desuden indstillingerne, så siden åbner, hvor du slap.
**Nulstil** sætter alt tilbage til appens standard; dine gemte designs bliver
ikke rørt.

**Eksportér til Fusion** gemmer vingen som én `.json`-fil i `exports/`. Det er
formatet, som YBlade v3 importerer: alle stationer med korde, vridning og hver
stations eget tværsnit, så tykkelsen ændrer sig langs bladet ligesom i designet.

**AI-assistent** sender dit design og resultaterne til Claude Code og giver
svar på spørgsmål som "hvordan får jeg den til at starte i svagere vind?".
Kræver at `claude` er installeret på maskinen.

## Profilfamilier

Under "Profilfamilie" kan du vælge mellem fire slags tværsnit:

- **NACA 44xx** (standard). Tykkelsen kan sættes fra 9 til 20 %.
- **NREL S823 → S822.** Tykt S823 ved roden, glidende over i S822 ved spidsen.
- **SG6043.** Lavet til små vindmøller: tyndt og stærkt krummet (10 % tykt,
  5,5 % krumning). Tykkelsen kan sættes fra 8 til 20 %.
- **Eppler E387.** Det mest målte profil ved lave Reynolds-tal (9 % tykt,
  3,8 % krumning). Tykkelsen kan sættes fra 8 til 20 %.

SG6043 og E387 er bygget af de offentliggjorte koordinater (UIUC's
profildatabase, se `data/sections_lowre.json`). Når du ændrer tykkelsen, er
det kun tykkelsen, der skaleres; krumningen, som giver løftet, bliver den samme.
Skifter du familie, sættes tykkelserne til familiens egne standardværdier.

Med standarddesignet (design-vinkel 6°) giver de omtrent:

| Familie (rod → spids) | 4 m/s | 6 m/s | 8 m/s | Starter fra |
|---|---|---|---|---|
| NACA 44xx (18 → 10 %) | 5,0 W | 19,3 W | 43,1 W | 3,25 m/s |
| S823 → S822 | 3,7 W | 14,6 W | 35,7 W | 3,0 m/s |
| SG6043 (16 → 10 %) | 4,2 W | 15,8 W | 35,0 W | 3,3 m/s |
| E387 (16 → 9 %) | 5,1 W | 19,7 W | 44,3 W | 3,2 m/s |

E387 og NACA 44xx er lige gode — forskellen på 2–3 % er langt mindre end
usikkerheden i profildataene, så NACA 44xx er fortsat standard. SG6043 har
bedre glidetal end NACA 44xx ved Re 60.000–100.000, men giver alligevel mindre
strøm her: den lille generator lader rotoren køre over sit designpunkt, og der
falder SG6043's virkningsgrad hurtigere. Den giver også mere løft, så bladet
bliver smallere og Reynolds-tallet lavere.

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
2026 (se "Hent fra dyno-måling" ovenfor) og rammer de målte spændinger inden for 0,1 V ved 0–1 A og 600–3200 o/min.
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
godt et minut:

```bash
cd "Q blade esay/vindmoelle-designer"
../venv/bin/python -m unittest discover -s tests
```

Kør dem, før du ændrer noget i `core/`, og igen bagefter. Fejler en test, har
ændringen flyttet tallene — det kan være meningen, men så skal testen rettes
med vilje. Testen, der læser eksporten med YBlade v3, springes over, hvis YBlade
ikke ligger i `~/Desktop/Fysik Klubben/YBlade_v3`; ligger den et andet sted, så
sæt `YBLADE_DIR` til mappen.

## Mappens indhold

```
server.py          webserver + API
core/              beregningerne
  design.py        parametre og bladgeometri (Schmitz)
  airfoil.py       tværsnittenes form
  polars.py        løft og modstand
  bem.py           BEM-beregneren
  analysis.py      ydelse, kobling til generatoren, styrke
  energy.py        energi pr. år ved en given gennemsnitsvind
  tuning.py        søgning efter bedste gear og modstand
  dyno.py          generatorkonstanter tilpasset dyno-kørslerne
  designs.py       gem og åbn designs
  measured.py      målinger på den rigtige mølle mod beregningen
  generator.py     generator, gear og belastning
  export.py        eksport til CAD
web/               brugerfladen
data/              polartabeller og profilkoordinater
tools/             build_polars.py (laver polartabellerne), crosscheck.py
tests/             test af beregningerne (se "Tests")
exports/           dine eksporterede .json-filer
designs/           dine gemte designs
legacy/            de oprindelige scripts (bruges ikke af appen)
```

`legacy/` er gemt, hvis du får brug for at slå noget op. Den gamle
Fusion-importer ligger i `legacy/fusion360_gammel_import`; brug YBlade v3 i stedet. Polarerne derinde
(`airfoil_data.json`) er defekte: XFOIL konvergerede ikke ved lave
Reynolds-tal, og hullerne blev fyldt med en ret løftelinje uden stall, så de
gamle beregninger var for optimistiske.
