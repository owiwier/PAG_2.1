import os
import math
import networkx as nx
import osmnx as ox
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, MultiPoint
from typing import List, Dict, Any, Optional
import json


class RoadNetworkEngine:
    def __init__(self, filepath_graph: str = "torun_final.graphml", filepath_poi: str = "torun_pois.gpkg"):
        self.fp_graph = filepath_graph
        self.fp_poi = filepath_poi
        self.fp_bounds_file = "torun_boundary.geojson"

        self.G = None
        self.pois = None
        self.bounds = None
        self.city_boundary_gdf = None

        self.CENTER_POINT = (53.0105, 18.6050)
        self.CENTER_RADIUS_M = 2500
        self.SPEED_CENTER = 32
        self.SPEED_OUTSIDE = 38

    def load_data(self):
        # 1. Graf drogowy
        if os.path.exists(self.fp_graph):
            print("INFO: Ładowanie grafu z pliku lokalnego...")
            self.G = ox.load_graphml(self.fp_graph)
        else:
            print("INFO: Pobieranie sieci drogowej (Drive) z OSM...")
            self.G = ox.graph_from_place("Toruń, Poland", network_type='drive')
            print("INFO: Aplikowanie modelu średnich prędkości...")
            self._apply_avg_speed_model()
            ox.save_graphml(self.G, self.fp_graph)

        nodes_gdf, _ = ox.graph_to_gdfs(self.G)
        self.bounds = nodes_gdf.total_bounds
        print(f"INFO: Granice obszaru (Bounds): {self.bounds}")

        # 2. POI
        if os.path.exists(self.fp_poi):
            print("INFO: Ładowanie POI z pliku lokalnego...")
            self.pois = gpd.read_file(self.fp_poi)
        else:
            print("INFO: Pobieranie punktów POI...")
            tags = {
                'amenity': ['school', 'pharmacy', 'cafe', 'restaurant'],
                'shop': ['supermarket', 'convenience']
            }
            self.pois = ox.features_from_place("Toruń, Poland", tags=tags)
            self.pois['geometry'] = self.pois.geometry.centroid
            target_cols = ['name', 'amenity', 'shop', 'addr:street', 'addr:housenumber', 'geometry']
            available_cols = [c for c in target_cols if c in self.pois.columns]
            self.pois = self.pois[available_cols]
            self.pois = self.pois.dropna(subset=['name'])
            self.pois.to_file(self.fp_poi, driver="GPKG")

        # 3. Granice miasta (do weryfikacji punktów)
        if os.path.exists(self.fp_bounds_file):
            print("INFO: Ładowanie granic miasta z pliku lokalnego...")
            self.city_boundary_gdf = gpd.read_file(self.fp_bounds_file)
        else:
            print("INFO: Pobieranie granic administracyjnych Torunia...")
            self.city_boundary_gdf = ox.geocode_to_gdf("Toruń, Poland")
            self.city_boundary_gdf.to_file(self.fp_bounds_file, driver="GeoJSON")

        print("INFO: Silnik gotowy.")

    def _apply_avg_speed_model(self):
        center_lat, center_lng = self.CENTER_POINT
        sc = self.SPEED_CENTER / 3.6
        so = self.SPEED_OUTSIDE / 3.6
        for u, v, k, data in self.G.edges(keys=True, data=True):
            node_u = self.G.nodes[u]
            dist = ox.distance.great_circle(center_lat, center_lng, node_u['y'], node_u['x'])
            speed = sc if dist <= self.CENTER_RADIUS_M else so
            length = data.get('length', 10.0)
            data['travel_time'] = length / speed

    def get_city_boundary(self):
        if self.city_boundary_gdf is not None:
            return self.city_boundary_gdf.to_json()
        return None

    def calculate_isochrone(self, lat: float, lng: float, minutes: int, traffic_factor: float = 1.0):
        if not self.G: raise Exception("Brak danych")
        point = Point(lng, lat)

        if self.city_boundary_gdf is not None:
            if not self.city_boundary_gdf.contains(point).any():
                return {"error": "Wybrany punkt znajduje się poza granicami administracyjnymi Torunia."}
        else:
            min_lng, min_lat, max_lng, max_lat = self.bounds
            margin = 0.005
            if not ((min_lat - margin) <= lat <= (max_lat + margin) and (min_lng - margin) <= lng <= (
                    max_lng + margin)):
                return {"error": "Punkt poza mapą!"}

        center_node = ox.distance.nearest_nodes(self.G, X=lng, Y=lat)
        max_time = (minutes * 60) / traffic_factor
        if max_time <= 0: max_time = 1

        times = nx.single_source_dijkstra_path_length(self.G, center_node, cutoff=max_time, weight='travel_time')

        segments = []
        reachable_points = []

        for u in times:
            for v, data in self.G[u].items():
                for key, edge_data in data.items():
                    if v in times:
                        val = times[v] / max_time
                        if math.isnan(val) or math.isinf(val): val = 1.0

                        if 'geometry' in edge_data:
                            c = [[p[1], p[0]] for p in edge_data['geometry'].coords]
                        else:
                            nu, nv = self.G.nodes[u], self.G.nodes[v]
                            c = [[nu['y'], nu['x']], [nv['y'], nv['x']]]
                        segments.append({"c": c, "f": round(val, 2)})

            node = self.G.nodes[u]
            reachable_points.append(Point(node['x'], node['y']))

        poi_summary = {}
        found_pois = []
        if reachable_points:
            hull = MultiPoint(reachable_points).convex_hull
            subset = self.pois[self.pois.within(hull)]

            for idx, row in subset.iterrows():
                raw_cat = row['amenity'] if not pd.isna(row['amenity']) else row['shop']
                d_name = {'school': 'Szkoła', 'pharmacy': 'Apteka', 'cafe': 'Kawiarnia', 'restaurant': 'Restauracja',
                          'supermarket': 'Market', 'convenience': 'Sklep'}.get(raw_cat, raw_cat)

                poi_summary[d_name] = poi_summary.get(d_name, 0) + 1

                street = row['addr:street'] if 'addr:street' in row and not pd.isna(row['addr:street']) else ''
                number = row['addr:housenumber'] if 'addr:housenumber' in row and not pd.isna(
                    row['addr:housenumber']) else ''
                addr = f"{street} {number}".strip() or "Brak adresu"

                found_pois.append({
                    "lat": row.geometry.y, "lng": row.geometry.x,
                    "name": row['name'] if row['name'] else d_name,
                    "type": raw_cat,
                    "display_category": d_name,
                    "address": addr
                })

        return {"segments": segments, "pois": found_pois, "poi_stats": poi_summary}

    def get_shortest_path(self, start_lat, start_lng, end_lat, end_lng):
        if not self.G: raise Exception("Brak danych")
        orig = ox.distance.nearest_nodes(self.G, X=start_lng, Y=start_lat)
        dest = ox.distance.nearest_nodes(self.G, X=end_lng, Y=end_lat)

        try:
            route_nodes = nx.shortest_path(self.G, orig, dest, weight='travel_time')

            full_geometry = []

            for u, v in zip(route_nodes[:-1], route_nodes[1:]):
                edge_data = list(self.G[u][v].values())[0]

                if 'geometry' in edge_data:
                    coords = [[p[1], p[0]] for p in edge_data['geometry'].coords]
                else:
                    nu, nv = self.G.nodes[u], self.G.nodes[v]
                    coords = [[nu['y'], nu['x']], [nv['y'], nv['x']]]

                if full_geometry and full_geometry[-1] == coords[0]:
                    full_geometry.extend(coords[1:])
                else:
                    full_geometry.extend(coords)

            return full_geometry

        except nx.NetworkXNoPath:
            return None