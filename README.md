# Kalix Schmelzwasser

Lokale Anwendung für Wetter- und Abflusszeitreihen im Kalixälven-Einzugsgebiet:
Daten werden über austauschbare Provider (derzeit **SMHI Open Data**) inkrementell
abgerufen, mit Originalwerten und Qualitätscodes in **DuckDB** gespeichert und in
einer **Dash/Plotly**-Oberfläche angezeigt. Ein unkalibriertes Gradtag-Schneemodell
(SWE) lässt sich interaktiv mit Parametern und Szenarien rechnen.

## Schnellstart (PowerShell, Projektwurzel)

```powershell
.\.tools\uv.exe sync --locked
.\.tools\uv.exe run kalix init      # Datenbank anlegen, Serien aus config/catalog.toml registrieren
.\.tools\uv.exe run kalix sync      # Erstsync: komplette Historie (~61.000 Tageswerte)
.\.tools\uv.exe run kalix app       # http://127.0.0.1:8050
```

Ist `uv` im `PATH`, kann es `.\.tools\uv.exe` ersetzen.

| Befehl | Zweck |
| --- | --- |
| `kalix sync [--series a,b] [--archive]` | Neue Daten holen; `--archive` lädt das geprüfte Archiv erneut |
| `kalix status` | Abdeckung, Sync-Stand, letzte Abrufe |
| `kalix prepare` | Temperaturreihen neu aufbereiten (läuft nach `sync` automatisch) |
| `kalix reparse` | Archivierte Rohdaten erneut einlesen (z. B. nach Parser-Fix) |
| `kalix export out.csv\|out.parquet [--series …] [--start …] [--end …]` | Breite Tagestabelle exportieren |
| `kalix app [--port 8050]` | Weboberfläche |

DuckDB erlaubt nur einen schreibenden Prozess: Während die App läuft, meldet die CLI
„Database … is in use“. Synchronisieren geht dann über die Seite **Daten & Sync**.

## Oberfläche

- **Chart Viewer** – Serien und Zeitraum wählen, dazu Winter-Voreinstellungen (jeweils
  1. Oktober bis 31. Juli des Folgejahres: der laufende bzw. kommende Winter und die fünf davor).
  Pro Einheit ein Diagramm; Lücken bleiben als Unterbrechung sichtbar; der
  Originalqualitätscode steht im Tooltip. Gezeigt werden nur aufbereitete Daten (Zeitraum und
  aufbereitete Temperaturen der Datenaufbereitung); der Knopf „Gesamter aufbereiteter Zeitraum“
  setzt den Zeitraum auf das gespeicherte Fenster.
- **Datenaufbereitung** – Lücken der Temperaturreihen: Quelle je Tag als Kalender, Lückenliste
  mit Ergebnis, Höhenoffset-Modell (Koeffizienten, Offsetkurve, Restabweichung), Holdout-Fehler.
  „Neu aufbereiten“ rechnet neu.
- **SWE-Modell** – Warm-up, Anzeigezeitraum, Zonengewichte, Gradtagfaktor,
  Phasenschwellen, Szenarioraster und Temperaturquelle (aufbereitet / Rohdaten) einstellen. Ergebnis: zentraler Verlauf,
  Szenario-Spannweite, Zonen-SWE und Abfluss; Download als CSV und JSON (Metadaten).
- **Daten & Sync** – Stationen (Koordinaten, Höhe, Messhöhe, Betreiber, Stationsnetz,
  Aktivstatus, Beobachtungszeitraum, Einzugsgebiet) als Tabelle und Karte (OpenStreetMap,
  benötigt Internet; Farbe je Kategorie: Wetter, Abfluss, gemischt), Serien mit Abdeckung und Lücken, jährliche Vollständigkeit,
  Abruf-Historie, Sync-Button.

## Architektur

```
src/kalix/
  core/        Domänenmodell (SeriesSpec, Station, Observation-Schema, Qualitätsklassen), Konfiguration
  providers/   DataProvider-Protocol + Registry; smhi/ (HTTP-Client, CSV-Parser, Parameterkatalog)
  storage/     TimeSeriesStore (DuckDB, schema.sql), RawArchive (Rohdaten, content-addressed)
  sync/        SyncService (inkrementell, idempotent, transaktional)
  analysis/    snow, snow_scenarios, forcing, coverage, resample – nur pandas, keine I/O
  services.py  Anwendungsfälle für App/CLI (Store lesen + Analyse)
  app/         Dash-Seiten; figures.py = reine Plotly-Builder
  cli.py       Konsolenbefehl `kalix`
config/catalog.toml   Serien (provider, station, parameter, alias) und Standard-Schneemodell
data/                 kalix.duckdb und raw/<provider>/<sha256>.csv (nicht versioniert)
```

### Datenmodell

Jede Serie hat die ID `provider:station:parameter` und einen `alias`, der als
Spaltenname dient. Kanonische Parameter: `air_temperature_daily_mean` (°C),
`precipitation_daily_sum` (mm), `discharge_daily_mean` (m³/s).

`observations` speichert pro Serie und Tageslabel: Wert (NULL, wenn die Quelle keinen
liefert), Originalqualitätscode, normalisierte Klasse (`verified`/`suspect`/
`unverified`/`unknown`), UTC-Messfenster (falls vorhanden), Priorität und Ingest-ID.
`TimeSeriesStore.read_frame()` liefert eine breite Tabelle auf lückenlosem
Tageskalender mit `<alias>`, `<alias>_quality` und `<alias>_missing`.

Gespeichert wird ohne Interpolation, Null-Auffüllung oder Qualitätsfilter. Die
Tagesfenster sind nicht synchron (Temperatur endet 00 UTC, Niederschlag 06 UTC,
Abfluss: Datum in schwedischer Lokalzeit).

### Synchronisierung

1. Payload laden, SHA-256 bilden; unverändert gegenüber dem letzten erfolgreichen
   Abruf derselben URL → nichts tun.
2. Rohdaten unverändert unter `data/raw/` ablegen.
3. Parsen und in **einer Transaktion** upserten. Eine Lieferung ersetzt einen Wert
   nur bei mindestens gleicher Priorität (`corrected-archive` 20 >
   `latest-months` 10); ersetzte Werte landen in `observation_revisions`.
   Fehler → Rollback, Eintrag `failed` in `ingests`.
4. SMHI metobs: Erstsync und alle `archive_refresh_days` (Standard 30)
   `corrected-archive` + `latest-months`, sonst nur `latest-months`. SMHI hydroobs
   bietet nur `corrected-archive` (reicht bis gestern) und wird jedes Mal geladen.

### Stationsdaten

Die Stationsinformationen kommen aus zwei Quellen, die sich nicht überschreiben:

- **Datendatei** (CSV-Kopf bei jedem Datenabruf): Name, Breite/Länge, Höhe über dem
  Meer, Messhöhe über dem Boden (nur metobs), Positionshistorie (`station_periods`).
- **Stationsbeschreibung** (`…/station/<id>.json`, bei jedem Sync ein zusätzlicher
  kleiner Abruf je Serie): Betreiber, Stationsnetz (`CORE`/`ADDITIONAL`), Aktivstatus,
  Beobachtungszeitraum und – nur hydroobs – Einzugsgebiet, Fläche (km²), Region.

Schlägt die Beschreibung fehl, bleiben die Daten vollständig gespeichert; im Sync-Protokoll
steht dann ein „Hinweis“. Null-Felder der Antwort überschreiben keine gespeicherten Werte.
Die Beschreibung gilt je Station; metobs-Stationen mit zwei Parametern werden zweimal
abgefragt, der jeweils letzte Abruf gewinnt.

Die Schema-Version ist 2. Bestehende Datenbanken werden beim Öffnen automatisch ergänzt.

### Neuen Provider hinzufügen

1. Klasse mit `name`, `describe_series`, `list_stations`, `fetch` (liefert
   `RawPayload` mit Priorität) und `parse` (liefert `ParsedBatch` mit den Spalten aus
   `kalix.core.models.OBSERVATION_COLUMNS`) implementieren.
2. In `kalix/providers/__init__.py` mit `register_provider()` registrieren.
3. Serien in `config/catalog.toml` mit `provider = "<name>"` eintragen.

Neue Parameter werden in `kalix.core.models.PARAMETERS` definiert.

### Datenaufbereitung

Beobachtungen werden nie verändert. Die Tab „Datenaufbereitung“ und `kalix prepare`
erzeugen daraus eine abgeleitete Tabelle `prepared_observations` mit Quelle je Tag
(`observed`, `interpolated`, `regression`) und, bei `regression`, Donor und Restabweichung.
Für die beiden Temperaturreihen gilt (Konfiguration `[preparation]` in
`config/catalog.toml`), in dieser Reihenfolge:

1. **Donor-Modell** (die andere Temperaturstation, keine neuen Stationen): an jedem Tag,
   an dem die Reihe fehlt und der Donor einen *beobachteten* Wert hat – unabhängig von der
   Lückenlänge –, gilt `Ziel = Donor + Offset(Tag im Jahr) + γ · Donor`. Der Höhenoffset
   wird aus allen gemeinsamen Tagen als glatte Jahreskurve (zwei Harmonische, kein
   Monatssprung) gelernt; γ erlaubt eine Abhängigkeit von der Donortemperatur
   (Inversionen). Voraussetzung sind mindestens 60 gemeinsame Tage, es gibt kein
   R²-Kriterium. Die Restabweichung ist die Unsicherheit, die Güte zeigt der Holdout.
   Aufgefüllt wird die Vereinigung der beobachteten Spannen beider Stationen, also auch
   vor dem ersten und nach dem letzten eigenen Wert. Ergänzte Donorwerte werden nie als
   Eingabe weiterverwendet.
2. **Interpolation** über Tage, an denen beide Stationen fehlen. Stützstellen sind
   beobachtete und per Donor-Modell ergänzte Tage; nur Lücken von höchstens 3 Tagen
   (`max_interp_days`).
3. Sonst bleibt der Tag offen.

Der Zeitraum wird oben in der Tab gewählt (Von–Bis, Standard: gemeinsame Überlappung
aller Reihen) und beim Drücken von „Aufbereiten“ gespeichert (Tabelle
`preparation_window`). Es gibt einen globalen Zeitraum für alle Reihen. Modell und
Holdout verwenden nur Daten innerhalb des Zeitraums; Tage außerhalb fehlen in
`prepared_observations`. Die Rohdaten bleiben unverändert. Der gespeicherte Zeitraum gilt
auch für `kalix prepare` (optional `--from`/`--to`), den Sync und das SWE-Modell, das
Zeiträume außerhalb ablehnt. Die Tab zeigt die aktuellen Daten und die aufbereiteten Daten
als jährliche Vollständigkeit (alle Reihen; nur Temperaturen werden ergänzt). Ein Klick
auf ein Jahr unter 100 % öffnet ein Fenster mit den Lücken dieser Reihe (mindestens ein
Monat Umfeld) und beiden Temperaturstationen – in beiden Heatmaps, vor und nach der
Aufbereitung.

Niederschlag wird nicht aufbereitet. Qualitätscodes spielen keine Rolle: jeder
gespeicherte Messwert wird verwendet. Die Aufbereitung wird nach jedem erfolgreichen
Sync neu berechnet. Die Güte des Donor-Modells wird per Leave-one-year-out (Holdout)
geschätzt: Bias und RMSE je Reihe stehen in der Übersicht.

Das SWE-Modell verwendet die aufbereiteten Temperaturen standardmäßig; „Rohdaten“
schaltet zurück. Niederschlag und Abfluss bleiben unverändert.

## SWE-Modell

Jede Zone (Temperaturreihe + Gewicht) hat einen eigenen Schneespeicher; alle Zonen
erhalten den Niederschlag von Nikkaluokta. Schneeanteil linear zwischen −1 °C
(alles Schnee) und +1 °C (alles Regen); Schmelze = Gradtagfaktor × (T − 0 °C),
begrenzt auf den verfügbaren Schnee. Das Szenarioraster kombiniert Faktoren 2/3/5
mit Gewichten 0,75/0,25 … 0,25/0,75. Ob der Warm-up reicht, wird geprüft:
Startzustände 0 und 1000 mm müssen vor Anzeigebeginn übereinstimmen. Fehlende
Antriebsdaten werden mit genauen Lücken gemeldet, nie aufgefüllt.

Die Gewichte sind Annahmen, keine gemessenen Flächenanteile; die Spannweite ist
kein Konfidenzintervall. Nicht modelliert: Wasserrückhalt im Schnee, Wiedergefrieren,
Sublimation, Gletscher und Abflusskonzentration.

## Checks

```powershell
.\.tools\uv.exe run pytest              # offline, mit aufgezeichneten SMHI-Antworten
.\.tools\uv.exe run pytest -m network   # Live-Test gegen SMHI Open Data
.\.tools\uv.exe run ruff check .
.\.tools\uv.exe run ruff format --check .
```
