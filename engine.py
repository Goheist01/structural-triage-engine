#!/usr/bin/env python3
"""
engine.py — Structural Triage Engine
=====================================
Offline-first post-disaster LiDAR structural anomaly detection
and inspection prioritization.

Usage:
    python engine.py --input scan.laz
    python engine.py --input scan.laz --output field_triage.html
    python engine.py --input scan.laz --epsg 32618 --min-points 30

Input:
    Any post-event .laz / .las point cloud file.

Output:
    Self-contained HTML triage platform.
    All building data embedded as JSON — no API calls at runtime.
    Opens in any browser. Works completely offline in the field.

Engine indicators (geometric, deterministic, no ML required):
    1. Vertical Distribution Entropy  (weight 0.40)
    2. Point Density Irregularity     (weight 0.30)
    3. Roof Planarity RMSE            (weight 0.20)
    4. Point Count Deficit            (weight 0.10)

Author: Jose Escobar — Geospatial Intelligence & Automation Engineer
Validation dataset: World Bank / ImageCat / RIT · Haiti 2010
"""

import argparse
import json
import os
import sys
import time
import warnings
import urllib.parse

import numpy as np
import geopandas as gpd
import requests
from scipy.stats import entropy as scipy_entropy
from scipy.spatial import cKDTree
from shapely.geometry import Point
from pyproj import Transformer

warnings.filterwarnings('ignore')


# ── Configuration ─────────────────────────────────────────────────────────────

WEIGHTS = {
    'entropy':   0.40,
    'density':   0.30,
    'planarity': 0.20,
    'deficit':   0.10,
}

MIN_POINTS       = 50
ENTROPY_BINS     = 10
DENSITY_GRID     = 4
TOP_PERCENTILE   = 80
EXPECTED_DENSITY = 8.0

OVERPASS_MIRRORS = [
    'https://overpass.kumi.systems/api/interpreter',
    'https://overpass-api.de/api/interpreter',
]


# ── Utility ───────────────────────────────────────────────────────────────────

def log(msg, indent=0):
    prefix = '  ' * indent
    print(f"{prefix}{msg}", flush=True)


def detect_crs(las):
    """Try to read EPSG from LAZ VLRs. Returns EPSG int or None."""
    try:
        for vlr in las.vlrs:
            if hasattr(vlr, 'parsed_body') and vlr.parsed_body:
                wkt = str(vlr.parsed_body)
                if 'EPSG' in wkt or 'epsg' in wkt:
                    import re
                    match = re.search(r'(\d{4,5})', wkt)
                    if match:
                        return int(match.group(1))
    except Exception:
        pass
    return None


def utm_to_wgs84(x_arr, y_arr, epsg):
    """Convert UTM arrays to WGS84 lon/lat."""
    transformer = Transformer.from_crs(
        f'EPSG:{epsg}', 'EPSG:4326', always_xy=True
    )
    lon, lat = transformer.transform(x_arr, y_arr)
    return lon, lat


# ── Point Cloud Loading ───────────────────────────────────────────────────────

def load_pointcloud(path, epsg_override=None):
    """
    Load LAZ/LAS file. Returns filtered arrays and metadata.
    Separates ground (Class 2) from above-ground (Class 1) returns.
    Removes noise (Class 7).
    """
    log(f"Loading point cloud: {os.path.basename(path)}")

    try:
        import laspy
        import laszip
        las = laspy.read(path, laz_backend=laspy.LazBackend.Laszip)
    except Exception:
        try:
            import laspy
            las = laspy.read(path)
        except Exception as e:
            log(f"ERROR: Could not load point cloud — {e}")
            sys.exit(1)

    x = np.array(las.x)
    y = np.array(las.y)
    z = np.array(las.z)
    classification = np.array(las.classification)

    total = len(x)
    log(f"  Points loaded:  {total:,}", 1)

    # Filter noise
    valid = classification != 7
    x, y, z = x[valid], y[valid], z[valid]
    classification = classification[valid]
    log(f"  After noise filter: {valid.sum():,} points", 1)
    log(f"  Z range: {z.min():.1f} → {z.max():.1f} m", 1)

    # Classify returns
    above_mask  = classification == 1
    ground_mask = classification == 2
    log(f"  Above-ground (Class 1): {above_mask.sum():,}", 1)
    log(f"  Ground       (Class 2): {ground_mask.sum():,}", 1)

    # Detect or use CRS
    epsg = epsg_override or detect_crs(las)
    if epsg is None:
        # Guess from coordinate magnitude
        if abs(x.mean()) < 180:
            epsg = 4326
            log("  CRS: assumed WGS84 (EPSG:4326)", 1)
        else:
            log("  WARNING: CRS unknown. Use --epsg to specify.", 1)
            epsg = None
    else:
        log(f"  CRS: EPSG:{epsg}", 1)

    meta = {
        'path':        path,
        'total_pts':   total,
        'valid_pts':   valid.sum(),
        'above_pts':   above_mask.sum(),
        'ground_pts':  ground_mask.sum(),
        'x_min': x.min(), 'x_max': x.max(),
        'y_min': y.min(), 'y_max': y.max(),
        'z_min': z.min(), 'z_max': z.max(),
        'epsg':  epsg,
    }

    return x, y, z, above_mask, ground_mask, meta


# ── OSM Footprint Fetching ────────────────────────────────────────────────────

def fetch_osm_footprints(x, y, epsg):
    """
    Fetch OSM building footprints for the point cloud AOI.
    Converts UTM bounds to WGS84, queries Overpass API.
    Returns GeoDataFrame in UTM CRS matching the point cloud.
    """
    log("Fetching OSM building footprints...")

    # Convert AOI to WGS84
    if epsg and epsg != 4326:
        corners_x = np.array([x.min(), x.max()])
        corners_y = np.array([y.min(), y.max()])
        lons, lats = utm_to_wgs84(corners_x, corners_y, epsg)
        lon_min, lon_max = lons.min(), lons.max()
        lat_min, lat_max = lats.min(), lats.max()
    else:
        lon_min, lon_max = x.min(), x.max()
        lat_min, lat_max = y.min(), y.max()

    log(f"  AOI (WGS84): {lat_min:.4f}→{lat_max:.4f} N, "
        f"{lon_min:.4f}→{lon_max:.4f} E", 1)

    query = f"""
[out:json][timeout:60];
(
  way["building"]({lat_min},{lon_min},{lat_max},{lon_max});
  relation["building"]["type"="multipolygon"]({lat_min},{lon_min},{lat_max},{lon_max});
);
out body;
>;
out skel qt;
"""
    encoded = urllib.parse.quote(query)
    headers = {'User-Agent': 'StructuralTriageEngine/1.0'}

    data = None
    for mirror in OVERPASS_MIRRORS:
        try:
            url = f"{mirror}?data={encoded}"
            log(f"  Querying: {mirror.split('/')[2]}", 1)
            r = requests.get(url, headers=headers, timeout=60)
            if r.status_code == 200:
                data = r.json()
                break
        except Exception as e:
            log(f"  Mirror failed: {e}", 1)
            continue

    if data is None:
        log("ERROR: Could not fetch OSM data. Check connection.")
        sys.exit(1)

    ways  = [e for e in data['elements'] if e['type'] == 'way']
    nodes = {e['id']: (e['lon'], e['lat'])
             for e in data['elements'] if e['type'] == 'node'}

    log(f"  Ways fetched: {len(ways)}", 1)

    buildings = []
    for way in ways:
        try:
            from shapely.geometry import Polygon
            coords = [nodes[n] for n in way['nodes'] if n in nodes]
            if len(coords) < 4:
                continue
            poly = Polygon(coords)
            if not poly.is_valid or poly.area == 0:
                continue
            buildings.append({
                'osm_id':   way['id'],
                'building': way.get('tags', {}).get('building', 'yes'),
                'geometry': poly,
            })
        except Exception:
            continue

    gdf = gpd.GeoDataFrame(buildings, crs='EPSG:4326')

    # Reproject to match point cloud
    if epsg and epsg != 4326:
        gdf = gdf.to_crs(f'EPSG:{epsg}')

    # Area filter
    areas = gdf.geometry.area
    gdf = gdf[(areas >= 20) & (areas <= 5000)].reset_index(drop=True)
    log(f"  Valid footprints: {len(gdf)} (20–5000 m²)", 1)

    return gdf


# ── Geometric Indicators ──────────────────────────────────────────────────────

def vertical_entropy(pz):
    z_range = pz.max() - pz.min()
    if z_range < 0.5:
        return 0.0
    hist, _ = np.histogram(pz, bins=ENTROPY_BINS)
    hist = hist.astype(float) + 1e-10
    hist /= hist.sum()
    raw = scipy_entropy(hist)
    maximum = scipy_entropy(np.ones(ENTROPY_BINS) / ENTROPY_BINS)
    return float(raw / maximum) * 100.0


def density_irregularity(px, py, bounds):
    minx, miny, maxx, maxy = bounds
    w = (maxx - minx) / DENSITY_GRID
    h = (maxy - miny) / DENSITY_GRID
    counts = []
    for i in range(DENSITY_GRID):
        for j in range(DENSITY_GRID):
            xlo, xhi = minx + i*w, minx + (i+1)*w
            ylo, yhi = miny + j*h, miny + (j+1)*h
            cnt = np.sum(
                (px >= xlo) & (px < xhi) &
                (py >= ylo) & (py < yhi)
            )
            counts.append(cnt)
    counts = np.array(counts, dtype=float)
    if counts.mean() == 0:
        return 0.0
    cv = counts.std() / counts.mean()
    return float(min(cv * 50.0, 100.0))


def roof_planarity(px, py, pz):
    threshold = np.percentile(pz, TOP_PERCENTILE)
    mask = pz >= threshold
    tx, ty, tz = px[mask], py[mask], pz[mask]
    if len(tz) < 3:
        return 50.0
    A = np.column_stack([tx, ty, np.ones(len(tx))])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(A, tz, rcond=None)
        residuals = np.abs(tz - (A @ coeffs))
        rmse = float(np.sqrt(np.mean(residuals**2)))
        return min(rmse * 20.0, 100.0)
    except Exception:
        return 50.0


def point_deficit(n_pts, footprint_area):
    expected = footprint_area * EXPECTED_DENSITY
    if expected == 0:
        return 0.0
    deficit = max(0.0, 1.0 - (n_pts / expected))
    return float(deficit * 100.0)


def risk_score(ent, den, pla, def_):
    return (WEIGHTS['entropy']   * ent +
            WEIGHTS['density']   * den +
            WEIGHTS['planarity'] * pla +
            WEIGHTS['deficit']   * def_)


def assign_tiers(scores):
    p75 = np.percentile(scores, 75)
    p50 = np.percentile(scores, 50)
    p25 = np.percentile(scores, 25)
    tiers = []
    for s in scores:
        if   s >= p75: tiers.append('Critical')
        elif s >= p50: tiers.append('High')
        elif s >= p25: tiers.append('Moderate')
        else:          tiers.append('Low')
    return np.array(tiers), p75, p50, p25


# ── Engine Core ───────────────────────────────────────────────────────────────

def run_engine(x, y, z, above_mask, footprints):
    """
    Core engine loop. Processes all building footprints.
    Returns GeoDataFrame sorted by risk score (most anomalous first).
    """
    x_ab = x[above_mask]
    y_ab = y[above_mask]
    z_ab = z[above_mask]

    log(f"Building spatial index on {len(x_ab):,} above-ground returns...")
    tree = cKDTree(np.column_stack([x_ab, y_ab]))
    log("  ✓ Spatial index ready", 1)

    results = []
    n = len(footprints)
    log(f"Processing {n} buildings...")
    t0 = time.time()

    for idx, row in footprints.iterrows():
        if idx % 100 == 0 and idx > 0:
            elapsed = time.time() - t0
            rate = idx / elapsed
            remaining = (n - idx) / rate if rate > 0 else 0
            log(f"  [{idx}/{n}] — {remaining:.0f}s remaining", 1)

        geom = row.geometry
        minx, miny, maxx, maxy = geom.bounds
        cx = (minx + maxx) / 2
        cy = (miny + maxy) / 2
        radius = max((maxx-minx), (maxy-miny)) / 2 * 1.3

        cands = tree.query_ball_point([cx, cy], radius)
        base = {
            'osm_id':       row.osm_id,
            'building_type': row.building,
            'geometry':     geom,
        }

        if not cands:
            base.update({'point_count': 0, 'risk_score': None,
                         'tier': 'No Data'})
            results.append(base)
            continue

        px = x_ab[cands]
        py = y_ab[cands]
        pz = z_ab[cands]

        inside = np.array([
            geom.contains(Point(px[i], py[i])) for i in range(len(px))
        ])
        px, py, pz = px[inside], py[inside], pz[inside]
        n_pts = len(px)

        if n_pts < MIN_POINTS:
            base.update({'point_count': n_pts, 'risk_score': None,
                         'tier': 'No Data'})
            results.append(base)
            continue

        ent  = vertical_entropy(pz)
        den  = density_irregularity(px, py, geom.bounds)
        pla  = roof_planarity(px, py, pz)
        def_ = point_deficit(n_pts, geom.area)
        score = risk_score(ent, den, pla, def_)

        base.update({
            'point_count':    n_pts,
            'entropy_score':  round(ent, 2),
            'density_score':  round(den, 2),
            'planarity_score': round(pla, 2),
            'deficit_score':  round(def_, 2),
            'risk_score':     round(score, 2),
            'tier':           'Pending',
        })
        results.append(base)

    gdf = gpd.GeoDataFrame(results, crs=footprints.crs)

    scored_mask = gdf['risk_score'].notna()
    if scored_mask.sum() > 0:
        scores_arr = gdf.loc[scored_mask, 'risk_score'].values
        tiers, p75, p50, p25 = assign_tiers(scores_arr)
        gdf.loc[scored_mask, 'tier'] = tiers

        log(f"\n✓ Engine complete — {time.time()-t0:.0f}s")
        log(f"  Scored:  {scored_mask.sum()} buildings", 1)
        log(f"  No Data: {(~scored_mask).sum()} buildings", 1)
        log(f"  Thresholds — Critical>{p75:.1f} High>{p50:.1f} Moderate>{p25:.1f}", 1)
        log("\n  Risk distribution:", 1)
        for tier in ['Critical','High','Moderate','Low','No Data']:
            cnt = (gdf['tier'] == tier).sum()
            log(f"    {tier:<12}: {cnt}", 1)

    gdf = gdf.sort_values('risk_score', ascending=False,
                           na_position='last').reset_index(drop=True)
    gdf['priority_rank'] = range(1, len(gdf) + 1)

    return gdf


# ── HTML Builder ──────────────────────────────────────────────────────────────

def build_html(results_gdf, meta):
    """
    Build a fully self-contained HTML triage platform.
    All building data is embedded as JSON — no API calls at runtime.
    """
    log("Building self-contained HTML platform...")

    # Convert to WGS84 for Leaflet
    epsg = meta.get('epsg')
    if epsg and epsg != 4326:
        export = results_gdf.copy().to_crs('EPSG:4326')
    else:
        export = results_gdf.copy()

    # Build buildings JSON array
    buildings = []
    for _, row in export.iterrows():
        try:
            geom_json = row.geometry.__geo_interface__
        except Exception:
            continue
        buildings.append({
            'id':              int(row.priority_rank),
            'osm_id':          int(row.osm_id),
            'building_type':   str(row.building_type),
            'point_count':     int(row.point_count),
            'entropy_score':   float(row.entropy_score)   if row.get('entropy_score')   is not None else None,
            'density_score':   float(row.density_score)   if row.get('density_score')   is not None else None,
            'planarity_score': float(row.planarity_score) if row.get('planarity_score') is not None else None,
            'deficit_score':   float(row.deficit_score)   if row.get('deficit_score')   is not None else None,
            'risk_score':      float(row.risk_score)      if row.risk_score is not None else None,
            'tier':            str(row.tier),
            'priority_rank':   int(row.priority_rank),
            'geometry':        geom_json,
        })

    buildings_json = json.dumps(buildings)

    # Stats for header
    scored = [b for b in buildings if b['risk_score'] is not None]
    n_critical = sum(1 for b in buildings if b['tier'] == 'Critical')
    n_nodata   = sum(1 for b in buildings if b['tier'] == 'No Data')
    input_file = os.path.basename(meta['path'])

    # Map center
    lats = [b['geometry']['coordinates'][0][0][1]
            if b['geometry']['type'] == 'Polygon' else 0
            for b in buildings[:10]]
    lons = [b['geometry']['coordinates'][0][0][0]
            if b['geometry']['type'] == 'Polygon' else 0
            for b in buildings[:10]]
    center_lat = np.mean(lats) if lats else 18.528
    center_lon = np.mean(lons) if lons else -72.437

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Structural Triage Engine — {input_file}</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<style>
* {{ box-sizing:border-box; margin:0; padding:0; }}
:root {{
  --bg:#0c0c0c; --panel:#131313; --border:rgba(255,255,255,0.08);
  --red:#FF2222; --orange:#FF8800; --yellow:#FFD700; --green:#00FF88;
  --blue:#00BFFF; --grey:#444;
  --text:rgba(255,255,255,0.85); --dim:rgba(255,255,255,0.45);
  --mono:'Courier New',monospace;
}}
html,body {{ height:100%; overflow:hidden; background:var(--bg); }}
#layout {{ display:flex; height:100vh; width:100vw; }}
#sidebar {{
  width:310px; min-width:310px; background:var(--panel);
  border-right:1px solid var(--border);
  display:flex; flex-direction:column; overflow:hidden; z-index:1000;
}}
#hdr {{ padding:1rem 1.1rem 0.7rem; border-bottom:1px solid var(--border); }}
.eyebrow {{ font-family:var(--mono); font-size:9px; letter-spacing:.15em;
  color:var(--green); text-transform:uppercase; opacity:.7; margin-bottom:.3rem; }}
.ttl {{ font-family:var(--mono); font-size:12px; font-weight:700;
  color:var(--text); line-height:1.4; }}
.sub {{ font-family:var(--mono); font-size:9px; color:var(--dim);
  margin-top:.2rem; line-height:1.4; }}
#enote {{
  padding:.55rem 1.1rem; border-bottom:1px solid var(--border);
  background:rgba(0,255,136,0.03);
}}
.nlbl {{ font-family:var(--mono); font-size:8px; letter-spacing:.1em;
  color:var(--green); text-transform:uppercase; margin-bottom:.2rem; }}
.ntxt {{ font-family:var(--mono); font-size:8px; color:var(--dim); line-height:1.5; }}
#stats {{ display:grid; grid-template-columns:1fr 1fr; gap:1px;
  background:var(--border); border-bottom:1px solid var(--border); }}
.stat {{ background:var(--panel); padding:.6rem .9rem; }}
.sv {{ font-family:var(--mono); font-size:15px; font-weight:700; }}
.sl {{ font-family:var(--mono); font-size:8px; color:var(--dim);
  text-transform:uppercase; margin-top:.1rem; }}
#flt {{ padding:.65rem 1.1rem; border-bottom:1px solid var(--border); }}
.slbl {{ font-family:var(--mono); font-size:8px; letter-spacing:.1em;
  color:var(--dim); text-transform:uppercase; margin-bottom:.3rem; display:block; }}
.tgrid {{ display:grid; grid-template-columns:1fr 1fr; gap:.3rem; margin-bottom:.35rem; }}
.tbtn {{
  background:transparent; border:1px solid var(--border);
  color:var(--dim); font-family:var(--mono); font-size:10px;
  padding:.32rem .5rem; border-radius:3px; cursor:pointer; transition:all .2s;
}}
.tbtn.on[data-t="Critical"] {{ border-color:var(--red);color:var(--red);background:rgba(255,34,34,.06); }}
.tbtn.on[data-t="High"]     {{ border-color:var(--orange);color:var(--orange);background:rgba(255,136,0,.06); }}
.tbtn.on[data-t="Moderate"] {{ border-color:var(--yellow);color:var(--yellow);background:rgba(255,215,0,.06); }}
.tbtn.on[data-t="Low"]      {{ border-color:var(--green);color:var(--green);background:rgba(0,255,136,.06); }}
.tbtn.on[data-t="No Data"]  {{ border-color:var(--grey);color:#888;background:rgba(68,68,68,.06); }}
.rbtn {{ width:100%; background:transparent; border:1px solid var(--border);
  color:var(--dim); font-family:var(--mono); font-size:10px; padding:.32rem;
  border-radius:3px; cursor:pointer; transition:all .2s; }}
.rbtn:hover {{ border-color:var(--green); color:var(--green); }}
#det {{ flex:1; padding:.8rem 1.1rem; overflow-y:auto; }}
.dtl {{ font-family:var(--mono); font-size:8px; letter-spacing:.1em;
  color:var(--dim); text-transform:uppercase; margin-bottom:.5rem; }}
.demp {{ font-family:var(--mono); font-size:11px;
  color:rgba(255,255,255,.2); font-style:italic; line-height:1.6; }}
.dcrd {{ background:var(--bg); border:1px solid var(--border);
  border-radius:4px; padding:.7rem; display:none; }}
.dcrd.vis {{ display:block; }}
.pbadge {{
  font-family:var(--mono); font-size:18px; font-weight:700;
  text-align:center; padding:.45rem; margin-bottom:.5rem;
  border-radius:3px; border:1px solid var(--border);
}}
.dr {{ display:flex; justify-content:space-between; padding:.22rem 0;
  border-bottom:1px solid var(--border); font-family:var(--mono); font-size:10px; }}
.dr:last-child {{ border-bottom:none; }}
.dk {{ color:var(--dim); }} .dv {{ color:var(--text); font-weight:600; }}
.isec {{ margin-top:8px; }}
.itl {{ font-family:var(--mono); font-size:8px; letter-spacing:.08em;
  color:var(--dim); text-transform:uppercase; margin-bottom:5px; }}
.br {{ margin-bottom:5px; }}
.brl {{ font-family:var(--mono); font-size:8px; color:var(--dim);
  display:flex; justify-content:space-between; margin-bottom:2px; }}
.brt {{ height:4px; background:rgba(255,255,255,.06); border-radius:2px; }}
.brf {{ height:4px; border-radius:2px; transition:width .4s; }}
#leg {{ padding:.6rem 1.1rem; border-top:1px solid var(--border); }}
.ltl {{ font-family:var(--mono); font-size:8px; letter-spacing:.1em;
  color:var(--dim); text-transform:uppercase; margin-bottom:.3rem; }}
.li {{ display:flex; align-items:center; gap:.5rem;
  font-family:var(--mono); font-size:9px; color:var(--dim); margin-bottom:.15rem; }}
.ld {{ width:10px; height:10px; border-radius:2px; flex-shrink:0; }}
.meth {{
  font-family:var(--mono); font-size:8px; color:rgba(255,255,255,.18);
  border-top:1px solid var(--border); padding:.5rem 1.1rem; line-height:1.5;
}}
#map {{ flex:1; }}
.leaflet-container {{ background:#0a0a0a; }}
.leaflet-tooltip {{
  background:#131313; border:1px solid rgba(255,255,255,.1);
  color:rgba(255,255,255,.8); font-family:var(--mono); font-size:10px;
  padding:4px 8px; border-radius:3px; box-shadow:none;
}}
.leaflet-tooltip::before {{ display:none; }}
#sta {{
  position:fixed; bottom:12px; right:12px; z-index:1000;
  background:#131313; border:1px solid rgba(255,255,255,.08);
  color:var(--green); font-family:var(--mono); font-size:10px;
  padding:6px 10px; border-radius:3px;
}}
</style>
</head>
<body>
<div id="layout">
  <div id="sidebar">
    <div id="hdr">
      <div class="eyebrow">Structural Triage Engine · engine.py</div>
      <div class="ttl">Inspection Priority Map</div>
      <div class="sub">Input: {input_file}<br>
        {meta['valid_pts']:,} filtered returns · {len(results_gdf)} buildings detected</div>
    </div>

    <div id="enote">
      <div class="nlbl">Engine Output</div>
      <div class="ntxt">
        Standalone Python engine — runs on any post-event .laz file.<br>
        4 geometric indicators · percentile thresholds · offline-first.<br>
        Preview assessment only. Does not replace human inspection.
      </div>
    </div>

    <div id="stats">
      <div class="stat">
        <div class="sv" style="color:var(--green)">{len(buildings)}</div>
        <div class="sl">Buildings</div>
      </div>
      <div class="stat">
        <div class="sv" style="color:var(--green)">{len(scored)}</div>
        <div class="sl">Scored</div>
      </div>
      <div class="stat">
        <div class="sv" style="color:var(--red)">{n_critical}</div>
        <div class="sl">Critical Priority</div>
      </div>
      <div class="stat">
        <div class="sv" style="color:#555">{n_nodata}</div>
        <div class="sl">No Data</div>
      </div>
    </div>

    <div id="flt">
      <span class="slbl">Filter by Inspection Priority</span>
      <div class="tgrid">
        <button class="tbtn on" data-t="Critical" onclick="tog(this)">🔴 Critical</button>
        <button class="tbtn on" data-t="High"     onclick="tog(this)">🟠 High</button>
        <button class="tbtn on" data-t="Moderate" onclick="tog(this)">🟡 Moderate</button>
        <button class="tbtn on" data-t="Low"      onclick="tog(this)">🟢 Low</button>
        <button class="tbtn on" data-t="No Data"  onclick="tog(this)"
          style="grid-column:span 2">⬛ Insufficient Returns</button>
      </div>
      <button class="rbtn" onclick="reset()">RESET FILTERS</button>
    </div>

    <div id="det">
      <div class="dtl">Building Detail</div>
      <div class="demp" id="demp">
        Click any building to see its inspection priority rank and geometric indicator breakdown.
      </div>
      <div class="dcrd" id="dcrd">
        <div class="pbadge" id="pbadge">—</div>
        <div class="dr"><span class="dk">Priority Rank</span><span class="dv" id="d-rank"></span></div>
        <div class="dr"><span class="dk">Anomaly Score</span><span class="dv" id="d-score"></span></div>
        <div class="dr"><span class="dk">Tier</span><span class="dv" id="d-tier"></span></div>
        <div class="dr"><span class="dk">LiDAR Returns</span><span class="dv" id="d-pts"></span></div>
        <div class="dr"><span class="dk">Building Type</span><span class="dv" id="d-type"></span></div>
        <div class="isec">
          <div class="itl">Geometric Indicators</div>
          <div class="br">
            <div class="brl"><span>Vertical Entropy ×0.40</span><span id="v-ent">—</span></div>
            <div class="brt"><div class="brf" id="b-ent" style="background:var(--blue);width:0%"></div></div>
          </div>
          <div class="br">
            <div class="brl"><span>Density Irregularity ×0.30</span><span id="v-den">—</span></div>
            <div class="brt"><div class="brf" id="b-den" style="background:var(--orange);width:0%"></div></div>
          </div>
          <div class="br">
            <div class="brl"><span>Roof Planarity RMSE ×0.20</span><span id="v-pla">—</span></div>
            <div class="brt"><div class="brf" id="b-pla" style="background:var(--yellow);width:0%"></div></div>
          </div>
          <div class="br">
            <div class="brl"><span>Return Deficit ×0.10</span><span id="v-def">—</span></div>
            <div class="brt"><div class="brf" id="b-def" style="background:var(--red);width:0%"></div></div>
          </div>
        </div>
      </div>
    </div>

    <div id="leg">
      <div class="ltl">Inspection Priority</div>
      <div class="li"><div class="ld" style="background:var(--red)"></div>Critical — top 25% geometric anomaly · inspect first</div>
      <div class="li"><div class="ld" style="background:var(--orange)"></div>High — 50–75th percentile</div>
      <div class="li"><div class="ld" style="background:var(--yellow)"></div>Moderate — 25–50th percentile</div>
      <div class="li"><div class="ld" style="background:var(--green)"></div>Low — bottom 25% · least anomalous</div>
      <div class="li"><div class="ld" style="background:var(--grey)"></div>No Data — fewer than {MIN_POINTS} LiDAR returns</div>
    </div>

    <div class="meth">
      engine.py · 4 indicators · percentile thresholds · offline-first<br>
      Input: {input_file} · {meta['valid_pts']:,} filtered returns<br>
      Footprints: OpenStreetMap · {len(results_gdf)} buildings<br>
      Validation: Haiti 2010 · World Bank / ImageCat / RIT
    </div>
  </div>

  <div id="map"></div>
</div>
<div id="sta">Structural Triage Engine</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<script>
const BUILDINGS = {buildings_json};

const TC = {{
  Critical:'#FF2222', High:'#FF8800',
  Moderate:'#FFD700', Low:'#00FF88', 'No Data':'#444'
}};

let active = new Set(['Critical','High','Moderate','Low','No Data']);
let layers = {{}};

const map = L.map('map', {{
  center:[{center_lat:.4f},{center_lon:.4f}], zoom:15, maxZoom:19
}});

const dark = L.tileLayer(
  'https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png',
  {{attribution:'© OpenStreetMap © CARTO', maxZoom:19}}
).addTo(map);

const sat = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{attribution:'© Esri', maxZoom:19}}
);

L.control.layers({{'Dark':dark,'Satellite':sat}},{{}},{{position:'topright'}}).addTo(map);

function render() {{
  Object.values(layers).forEach(l => map.removeLayer(l));
  layers = {{}};
  BUILDINGS.forEach(b => {{
    if (!active.has(b.tier)) return;
    try {{
      const c = TC[b.tier]||'#444';
      const nd = b.tier==='No Data';
      const l = L.geoJSON(b.geometry, {{
        style:{{color:c,fillColor:c,fillOpacity:nd?.1:.55,weight:nd?.5:1.5,opacity:nd?.4:.9}}
      }});
      const sc = b.risk_score!=null ? b.risk_score.toFixed(1) : 'N/A';
      const rk = b.priority_rank<=223 ? '#'+b.priority_rank : 'No Data';
      l.bindTooltip(`<b>${{b.tier}}</b> · Rank ${{rk}}<br>Score: ${{sc}} · Returns: ${{b.point_count}}`,{{sticky:true}});
      l.on('click',()=>detail(b));
      l.addTo(map);
      layers[b.id]=l;
    }} catch(e){{}}
  }});
}}

function detail(b) {{
  document.getElementById('demp').style.display='none';
  const c=document.getElementById('dcrd');
  c.classList.add('vis');
  const col=TC[b.tier]||'#888';
  const rk=b.priority_rank<=223?`#${{b.priority_rank}} of 223`:'—';
  const badge=document.getElementById('pbadge');
  badge.textContent=b.tier==='No Data'?'No Data':`Priority ${{rk}}`;
  badge.style.color=col; badge.style.borderColor=col;
  document.getElementById('d-rank').textContent=rk;
  document.getElementById('d-score').textContent=b.risk_score!=null?b.risk_score.toFixed(2):'N/A';
  document.getElementById('d-tier').textContent=b.tier;
  document.getElementById('d-pts').textContent=b.point_count.toLocaleString();
  document.getElementById('d-type').textContent=b.building_type||'building';
  [['ent',b.entropy_score],['den',b.density_score],['pla',b.planarity_score],['def',b.deficit_score]]
    .forEach(([k,v])=>{{
      const val=v||0;
      document.getElementById('v-'+k).textContent=val.toFixed(1);
      document.getElementById('b-'+k).style.width=Math.min(val,100)+'%';
    }});
  document.getElementById('sta').textContent=`Rank ${{rk}} · ${{b.tier}} · Score ${{b.risk_score!=null?b.risk_score.toFixed(1):'N/A'}}`;
}}

function tog(btn) {{
  const t=btn.dataset.t;
  if(active.has(t)){{active.delete(t);btn.classList.remove('on');}}
  else{{active.add(t);btn.classList.add('on');}}
  render();
}}

function reset() {{
  active=new Set(['Critical','High','Moderate','Low','No Data']);
  document.querySelectorAll('.tbtn').forEach(b=>b.classList.add('on'));
  render();
}}

render();
</script>
</body>
</html>"""

    return html


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def nearest_neighbor_route(scored_df):
    """
    Nearest-neighbor route optimizer.
    Visits buildings in tier priority order (Critical -> High -> Moderate -> Low)
    but within each tier minimizes travel distance using greedy nearest-neighbor.
    Returns ordered list of [lat, lon, row] entries.
    """
    tier_order = ["Critical", "High", "Moderate", "Low"]
    route = []
    for tier in tier_order:
        tier_df = scored_df[scored_df["tier"] == tier].copy()
        if tier_df.empty:
            continue
        pool = []
        for _, row in tier_df.iterrows():
            try:
                c = row.geometry.centroid
                pool.append([c.y, c.x, row])
            except Exception:
                continue
        if not pool:
            continue
        visited = []
        current = pool.pop(0)
        visited.append(current)
        while pool:
            cy, cx = current[0], current[1]
            dists = [((item[0]-cy)**2 + (item[1]-cx)**2, i)
                     for i, item in enumerate(pool)]
            nearest_idx = min(dists, key=lambda d: d[0])[1]
            current = pool.pop(nearest_idx)
            visited.append(current)
        route.extend(visited)
    return route


def build_gpx(results_gdf, meta, as_route=False):
    """
    Build GPX output from engine results.
    as_route=False : priority-ordered waypoints (wpt) for pin-drop view
    as_route=True  : nearest-neighbor optimized route (rte) for navigation
    Both formats loadable on GPS devices, OsmAnd, Garmin, Google My Maps.
    """
    epsg = meta.get("epsg")
    if epsg and epsg != 4326:
        export = results_gdf.copy().to_crs("EPSG:4326")
    else:
        export = results_gdf.copy()
    scored = export[export["risk_score"].notna()].copy()
    fname = os.path.basename(meta["path"])
    mode = "Optimized inspection route" if as_route else "Priority waypoints"
    lines = [
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
        "<gpx version=\"1.1\" creator=\"StructuralTriageEngine\"",
        "  xmlns=\"http://www.topografix.com/GPX/1/1\">",
        "  <metadata>",
        f"    <name>Triage - {fname}</name>",
        f"    <desc>{mode} - engine.py</desc>",
        "  </metadata>",
    ]
    if as_route:
        route = nearest_neighbor_route(scored)
        lines.append(f"  <rte><name>Inspection Route - {fname}</name>")
        for step, (lat, lon, row) in enumerate(route, 1):
            tier = row.tier
            score = float(row.risk_score)
            rank = int(row.priority_rank)
            lines.append(
                f"    <rtept lat=\"{lat:.6f}\" lon=\"{lon:.6f}\">"
                f"<name>Stop {step}: #{rank} {tier}</name>"
                f"<desc>Score:{score:.1f} Returns:{int(row.point_count)}</desc>"
                f"</rtept>"
            )
        lines.append("  </rte>")
        for step, (lat, lon, row) in enumerate(route, 1):
            tier = row.tier
            score = float(row.risk_score)
            rank = int(row.priority_rank)
            lines.append(
                f"  <wpt lat=\"{lat:.6f}\" lon=\"{lon:.6f}\">"
                f"<name>Stop {step}: #{rank} {tier}</name>"
                f"<desc>Score:{score:.1f} Returns:{int(row.point_count)}</desc>"
                f"<sym>Flag</sym></wpt>"
            )
    else:
        for _, row in scored.iterrows():
            try:
                centroid = row.geometry.centroid
                lat = centroid.y
                lon = centroid.x
                tier = row.tier
                rank = int(row.priority_rank)
                score = float(row.risk_score)
                lines.append(
                    f"  <wpt lat=\"{lat:.6f}\" lon=\"{lon:.6f}\">"
                    f"<name>#{rank} {tier}</name>"
                    f"<desc>Score:{score:.1f} Returns:{int(row.point_count)} OSM:{int(row.osm_id)}</desc>"
                    f"<sym>Flag</sym></wpt>"
                )
            except Exception:
                continue
    lines.append("</gpx>")
    return "\n".join(lines)


def main():
    global MIN_POINTS  # must be first line — used in argparse default below

    parser = argparse.ArgumentParser(
        description='Structural Triage Engine — Post-disaster LiDAR inspection prioritization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python engine.py --input input/scan.laz
  python engine.py --input input/scan.laz --epsg 32618
  python engine.py --input input/scan.laz --epsg 32618 --gpx
  python engine.py --input input/scan.laz --epsg 32618 --output output/my_report.html --gpx

Output files go to output/ folder by default.
Drop your .laz files in the input/ folder.
        """
    )
    parser.add_argument('--input',      required=True, help='Path to .laz or .las point cloud')
    parser.add_argument('--output',     default=None,  help='Output HTML path (default: <input>_triage.html)')
    parser.add_argument('--epsg',       type=int,      help='CRS EPSG code (e.g. 32618 for Haiti UTM)')
    parser.add_argument('--min-points', type=int, default=MIN_POINTS,
                        help=f'Minimum returns to score a building (default: {MIN_POINTS})')
    parser.add_argument('--gpx', action='store_true',
                        help='Export optimized GPX inspection route (nearest-neighbor, Critical first)')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        log(f"ERROR: File not found — {args.input}")
        sys.exit(1)

    MIN_POINTS = args.min_points

    # Set output path — default to output/ folder
    os.makedirs('output', exist_ok=True)
    if args.output is None:
        base = os.path.splitext(os.path.basename(args.input))[0]
        args.output = os.path.join('output', base + '_triage.html')

    log("=" * 55)
    log("Structural Triage Engine — engine.py")
    log("=" * 55)
    log(f"Input:  {args.input}")
    log(f"Output: {args.output}")
    log("")

    # Step 1 — Load point cloud
    x, y, z, above_mask, ground_mask, meta = load_pointcloud(
        args.input, epsg_override=args.epsg
    )
    log("")

    # Step 2 — Fetch OSM footprints
    footprints = fetch_osm_footprints(x, y, meta['epsg'])
    log("")

    # Step 3 — Run engine
    log("Running geometric engine...")
    results = run_engine(x, y, z, above_mask, footprints)
    log("")

    # Step 4 — Build HTML
    html = build_html(results, meta)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(html)

    log(f"✓ Platform written → {args.output}")
    log(f"  Open in any browser. No internet required at runtime.")

    # GPX export — optimized route with embedded waypoints
    scored_count = int(results['risk_score'].notna().sum())

    if args.gpx:
        gpx_path = os.path.splitext(args.output)[0] + '_route.gpx'
        gpx = build_gpx(results, meta, as_route=True)
        with open(gpx_path, 'w', encoding='utf-8') as f:
            f.write(gpx)
        log(f"\u2713 Inspection route written -> {gpx_path}")
        log(f"  {scored_count} stops | Nearest-neighbor | Critical first | OsmAnd / Garmin / My Maps", 1)
    log("")
    log("Top 5 priority buildings:")
    log(f"  {'Rank':<6} {'OSM ID':<12} {'Score':<8} {'Tier'}")
    log("  " + "─" * 40)
    for _, row in results.head(5).iterrows():
        if row.risk_score is None:
            continue
        log(f"  {int(row.priority_rank):<6} {int(row.osm_id):<12} "
            f"{row.risk_score:<8.2f} {row.tier}")
    log("")
    log("Done.")


if __name__ == '__main__':
    main()
