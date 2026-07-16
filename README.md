# Structural Triage Engine

**Offline-first post-disaster LiDAR structural anomaly detection and inspection prioritization.**

A standalone Python CLI tool that ingests any post-event airborne LiDAR point cloud, computes four geometric indicators per building footprint, ranks structures by anomaly score, and outputs a self-contained interactive HTML platform and an optimized GPX inspection route — with no internet connection required at runtime.

---

## Why This Exists

When an earthquake strikes a dense urban area, rescue and inspection teams face an immediate prioritization problem: which buildings do you enter first? Manual street-by-street assessment is slow, dangerous, and inconsistent. Human inspectors operating under time pressure in unfamiliar damaged terrain make prioritization decisions with incomplete information.

Post-event airborne LiDAR — collected within hours to days of a disaster — captures the three-dimensional geometry of an affected area at centimeter-scale resolution. A collapsed building leaves a measurable geometric signature in that point cloud: disrupted roof planarity, smeared vertical return distribution, irregular debris scatter.

This engine reads that signature deterministically — no machine learning, no GPU, no cloud inference — and produces a ranked list of buildings most likely to warrant priority visual inspection.

**This tool does not replace human inspection. It directs it.**

---

## What It Builds

Given a `.laz` point cloud and an internet connection for a one-time OSM footprint fetch:

```
input/scan.laz
      ↓
python engine.py --input input/scan.laz --epsg 32618 --gpx
      ↓
output/scan_triage.html        ← self-contained interactive priority map
output/scan_triage_route.gpx   ← optimized inspection route for GPS devices
```

The HTML platform embeds all building data as JSON — no API calls at runtime. Open it in any browser, on any laptop, with no internet. The GPX route visits Critical buildings first using a nearest-neighbor algorithm, then High, Moderate, and Low.

---

## Architecture and Code Logic

### Step 1 — Point Cloud Loading

The engine reads `.laz` / `.las` files via `laspy` with the `laszip` decompression backend. It separates returns by classification:

- **Class 1** — Unclassified (above-ground: building surfaces, debris, vegetation)
- **Class 2** — Ground returns (bare earth)
- **Class 7** — Noise (filtered and discarded)

Only above-ground returns (Class 1) are used for indicator computation. Ground returns are retained for context but not scored.

### Step 2 — Building Footprint Acquisition

The engine converts the point cloud bounding box from its native CRS to WGS84 using `pyproj`, then queries the Overpass API for OSM building footprints covering that extent. Two mirror servers are tried in sequence for resilience. Footprints are reprojected back to the point cloud CRS using `geopandas` and filtered by area (20–5,000 m²) to remove mapping artifacts and oversized polygons.

This is the only step requiring an internet connection. Once footprints are fetched, the full pipeline runs offline.

### Step 3 — Spatial Indexing

A `scipy.cKDTree` is built on the (x, y) coordinates of all above-ground returns. This enables O(log n) radius queries per building rather than brute-force distance computation across 17+ million points. For a 2×2 km AOI with ~16M above-ground returns, index build takes under 5 seconds.

### Step 4 — Geometric Indicator Computation

For each building footprint, the engine extracts point returns via radius query then filters to points geometrically inside the polygon using `shapely`. Buildings with fewer than 50 returns are flagged as No Data.

Four geometric indicators are computed per building:

#### Indicator 1 — Vertical Distribution Entropy (weight: 0.40)

**Physics:** An intact building concentrates LiDAR returns at two height bands — the ground surface and the roof plane — with a structural void between them. A collapsed building fills that void with debris, smearing returns across all height levels.

**Computation:** Z values are binned into 10 equal-width histogram bins between the building's minimum and maximum return height. Shannon entropy is computed on the normalized histogram. Entropy is divided by the theoretical maximum (uniform distribution across 10 bins) to produce a 0–100 score. High entropy indicates a smeared, debris-consistent vertical distribution.

#### Indicator 2 — Point Density Irregularity (weight: 0.30)

**Physics:** An intact roof surface produces relatively uniform point density across the building footprint. Debris scatter after collapse creates spatially irregular density — some areas dense with rubble returns, others sparse where structural voids exist.

**Computation:** The building footprint bounding box is divided into a 4×4 grid of equal cells. Returns are counted per cell. The coefficient of variation (standard deviation / mean) of cell counts is computed and scaled to 0–100. High coefficient of variation indicates irregular, debris-consistent scatter patterns.

#### Indicator 3 — Roof Planarity RMSE (weight: 0.20)

**Physics:** An intact flat roof has top returns that cluster tightly on a geometric plane. A damaged or collapsed roof has deformed geometry — returns scatter away from any fitted plane.

**Computation:** The top 20th percentile of Z returns over the footprint are selected. A least-squares plane is fitted to these points using `numpy.linalg.lstsq`. The RMSE of residuals from the fitted plane is computed and scaled by a factor of 20 (capped at 100). High RMSE indicates deformed roof geometry.

#### Indicator 4 — Point Count Deficit (weight: 0.10)

**Physics:** A collapsed structure exposes rubble and debris rather than a flat roof surface. Debris absorbs and scatters laser pulses differently than a specular roof surface, producing systematically fewer returns per unit area.

**Computation:** Expected return count is estimated from the dataset mean density (8.0 returns/m²) multiplied by footprint area. The deficit ratio — max(0, 1 − actual/expected) — is scaled to 0–100. High deficit indicates fewer returns than a structurally intact roof would produce.

### Step 5 — Scoring and Tier Assignment

The four indicators are combined into a single risk score using fixed weights:

```
risk_score = 0.40 × entropy + 0.30 × density + 0.20 × planarity + 0.10 × deficit
```

Tiers are assigned using **percentile-based thresholds** rather than absolute cutoffs. This is deliberate: it answers the operationally correct question — *which buildings are most anomalous relative to their neighbors in this scan* — rather than whether a building crosses an arbitrary absolute threshold. In a heavily damaged neighborhood, absolute thresholds compress all scores into a narrow band and lose discrimination.

| Tier | Percentile | Interpretation |
|------|-----------|----------------|
| Critical | Top 25% | Most geometrically anomalous — inspect first |
| High | 50–75th | Elevated anomaly signal |
| Moderate | 25–50th | Below-median anomaly |
| Low | Bottom 25% | Least anomalous — lower priority |
| No Data | — | Fewer than 50 LiDAR returns over footprint |

### Step 6 — Route Optimization

The GPX inspection route uses a greedy nearest-neighbor algorithm within each priority tier. Critical buildings are visited first. Within the Critical tier, the route starts at the highest-ranked building and at each step moves to the nearest unvisited Critical building. This repeats across High, Moderate, and Low tiers. The result is a practical field route that respects both priority order and travel efficiency.

### Step 7 — Output Generation

**HTML platform:** All building data (geometry, scores, tiers, indicators) is serialized to JSON and embedded directly in the HTML file as a JavaScript constant. The Leaflet.js map renders from this embedded data with no API calls. Satellite and dark basemap tiles are loaded from CDN on demand but the building data and engine output require no connectivity.

**GPX file:** Contains both `<rte>` route elements (for navigation devices) and `<wpt>` waypoint elements (for pin display on mapping platforms). Compatible with OsmAnd, Garmin, Google My Maps, and any GPX-capable device.

---

## Validation

The engine was validated on two independent post-disaster LiDAR datasets from different countries, coordinate reference systems, and seismic contexts:

### Haiti 2010 — M7.0 Earthquake, Port-au-Prince
- **Dataset:** World Bank / ImageCat / RIT Haiti Earthquake LiDAR · OpenTopography
- **Survey dates:** January 21–27, 2010 (9–15 days post-event)
- **CRS:** EPSG:32618 (WGS84 / UTM Zone 18N)
- **AOI:** 2×2 km, Carrefour-Feuilles / Port-au-Prince
- **Points processed:** 17,829,030 filtered returns
- **Buildings scored:** 223 of 250 footprints
- **Construction type:** Informal reinforced concrete block, high collapse rate

### Kumamoto 2016 — M7.0 Earthquake, Kyushu Island, Japan
- **Dataset:** Asia Air Survey Co. · OpenTopography
- **Survey date:** April 23, 2016 (7 days post-event)
- **CRS:** EPSG:2444 (Japan Plane Rectangular CS System 2)
- **AOI:** ~1.5×1.5 km, Mashiki town center
- **Points processed:** 8,057,332 returns
- **Buildings scored:** 222 of 3,595 footprints
- **Construction type:** Japanese wood frame, documented damage along Futagawa fault zone

The high No Data count in Kumamoto (3,373 buildings) reflects the dataset's primary purpose as a fault rupture scan rather than an urban building survey — point density over structures is lower than Haiti. The 222 scored buildings are those within zones of sufficient return density for geometric analysis.

---

## Known Limitations

**No pre-event baseline.** All indicators measure post-event geometry without comparison to pre-event state. A building that was always geometrically irregular (informal construction, rooftop additions) may score elevated without damage. Pre/post differencing would require a matching pre-event dataset.

**Single scan geometry.** Airborne LiDAR from a single flight pass produces occlusion — buildings hidden behind taller structures receive zero or few returns and are flagged No Data rather than scored.

**No structural material classification.** Concrete, timber, and masonry collapse differently and produce different LiDAR signatures. The engine treats all building types identically.

**Temporal gap.** Post-event datasets are collected days to weeks after the event. Debris clearance and aftershock damage between the event and scan date affect the geometric record.

**Percentile thresholds are relative.** A "Critical" building in this dataset is anomalous relative to its neighbors in this scan, not relative to a universal damage threshold. In a lightly damaged neighborhood, Critical buildings may have only minor geometric irregularities.

These limitations are documented here and in the platform methodology note. The engine is designed for inspection prioritization under uncertainty — not definitive damage assessment.

---

## Stack

| Component | Tool | Purpose |
|-----------|------|---------|
| Point cloud I/O | `laspy` + `laszip` | LAZ/LAS loading and decompression |
| Geometric computation | `numpy` + `scipy` | Indicator math, spatial indexing, plane fitting |
| Spatial operations | `geopandas` + `shapely` | Footprint handling, polygon intersection |
| CRS transformation | `pyproj` | Coordinate system conversion |
| Building footprints | OSM via Overpass API | Free, global, no registration required |
| Frontend | `Leaflet.js` | Interactive map rendering |
| Output | Self-contained HTML + GPX | No server, no database, offline-first |

---

## Installation

```bash
git clone https://github.com/Goheist01/structural-triage-engine.git
cd structural-triage-engine
conda create -n triage-env python=3.11 -y
conda activate triage-env
pip install -r requirements.txt
```

Drop your `.laz` file in the `input/` folder. Results write to `output/`.

---

## Usage

### Basic — HTML platform only
```bash
python engine.py --input input/scan.laz
```

### With CRS specification
```bash
python engine.py --input input/scan.laz --epsg 32618
```

### With GPX inspection route
```bash
python engine.py --input input/scan.laz --epsg 32618 --gpx
```

### Full options
```bash
python engine.py --input input/scan.laz \
                 --epsg 32618 \
                 --output output/my_report.html \
                 --min-points 30 \
                 --gpx
```

### CLI flags

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--input` | Yes | — | Path to `.laz` or `.las` point cloud |
| `--epsg` | Recommended | Auto-detect | CRS EPSG code of the point cloud |
| `--output` | No | `output/<input>_triage.html` | Output HTML path |
| `--min-points` | No | 50 | Minimum LiDAR returns to score a building |
| `--gpx` | No | False | Export optimized GPX inspection route |

### Known EPSG codes for common post-disaster datasets

| Dataset | EPSG |
|---------|------|
| Haiti 2010 (OpenTopography) | 32618 |
| Kumamoto 2016 (OpenTopography) | 2444 |
| Most US FEMA/USGS datasets | 32614–32619 (UTM) |
| New Zealand / Christchurch | 2193 |

---

## Output Files

### `output/<name>_triage.html`
Self-contained interactive platform. All building data embedded as JSON — no API calls at runtime. Open in any browser. Features: tier filter buttons, click-to-inspect indicator breakdown, satellite/dark basemap toggle, reset filters.

### `output/<name>_triage_route.gpx`
Optimized inspection route. Contains `<rte>` navigation elements and `<wpt>` waypoint pins. Load into:
- **Google My Maps** — mymaps.google.com → Create map → Import
- **OsmAnd** (mobile) — recommended for field use
- **Garmin devices** — direct GPX import
- **QGIS** — Layer → Add Layer → Add Vector Layer

---

## Examples

Pre-computed outputs from both validation datasets are in the `examples/` folder:

```
examples/
├── haiti_2010/
│   ├── haiti_lidar_triage.html      ← open directly in browser
│   └── haiti_lidar_triage_route.gpx
└── kumamoto_2016/
    ├── kumamoto_lidar_triage.html
    └── kumamoto_lidar_triage_route.gpx
```

---

## Data Sources

Both validation datasets are freely available from OpenTopography (registration required):

- **Haiti 2010:** [doi.org/10.5069/G96Q1V50](https://doi.org/10.5069/G96Q1V50)
- **Kumamoto 2016:** [portal.opentopography.org](https://portal.opentopography.org/lidarDataset?opentopoID=OTLAS.052018.2444.1)

Building footprints: OpenStreetMap contributors, via Overpass API.

---

## Conclusion

The Structural Triage Engine demonstrates that deterministic geometric analysis of post-disaster LiDAR point clouds can produce actionable inspection prioritization outputs without machine learning, cloud infrastructure, or internet connectivity at runtime. The same codebase — unchanged — processed datasets from Haiti and Japan with different coordinate systems, point densities, construction typologies, and seismic contexts.

The tool is designed for the conditions under which it would actually be used: a laptop, a LAZ file, and no reliable internet connection. One command produces a priority map and a field navigation route in under 60 seconds for a neighborhood-scale scan.

The engine is a preview assessment tool. It identifies geometric anomalies that warrant human inspection — it does not replace that inspection.

---

## Author

**Jose Escobar** — Geospatial Intelligence & Automation Engineer  
[goheist01.github.io/jose-escobar-cv](https://goheist01.github.io/jose-escobar-cv)  
[github.com/Goheist01](https://github.com/Goheist01)
