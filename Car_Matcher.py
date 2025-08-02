import pandas as pd    
import re
from geopy.geocoders import Nominatim
import time
import folium
from sklearn.cluster import KMeans
import matplotlib.cm as cm
import matplotlib.colors as colors
from datetime import timedelta
import matplotlib.pyplot as plt
from math import radians, sin, cos, sqrt, atan2
from dataclasses import dataclass, field
from typing import Optional

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Tuple
import random

@dataclass
class FuelingEventGroup:
    group_id: int
    datetime_start: pd.Timestamp
    datetime_end: pd.Timestamp
    station: str
    lat: float
    lon: float
    total_fuel_liters: float
    tickets: pd.DataFrame

@dataclass
class Waypoint:
    id: int
    name: str               # Optional descriptive name
    lat: float
    lon: float
    subset: int             # 1 or 2 to indicate which subset this waypoint belongs to

@dataclass
class RouteLeg:
    start: Waypoint
    end: Waypoint
    distance_km: float
    fuel_used: float        # Calculated for this leg based on consumption

@dataclass
class Route:
    legs: List[RouteLeg] = field(default_factory=list)
    total_distance_km: float = 0.0
    total_fuel_used: float = 0.0
    start_time: datetime = None
    end_time: datetime = None
    fuel_at_start: float = 0.0  # Fuel left at the start of the route
    fuel_at_end: float = 0.0    # Fuel left at the end of the route

# Example car definitions
def create_fueling_event_groups(df: pd.DataFrame) -> List[FuelingEventGroup]:
    groups = []
    # Assuming df has 'global_group_id', 'Дата', 'АЗС', 'lat', 'lon', 'Кількість (л.)' columns
    grouped = df.groupby('global_group_id')

    for group_id, group_df in grouped:
        datetime_start = group_df['Дата'].min()
        datetime_end = group_df['Дата'].max()
        station = group_df['АЗС'].iloc[0]
        lat = group_df['lat'].iloc[0]
        lon = group_df['lon'].iloc[0]
        total_fuel = group_df['Кількість (л.)'].sum()
        groups.append(FuelingEventGroup(
            group_id=group_id,
            datetime_start=datetime_start,
            datetime_end=datetime_end,
            station=station,
            lat=lat,
            lon=lon,
            total_fuel_liters=total_fuel,
            tickets=group_df
        ))
    return groups


def create_waypoints(subset1_coords: List[tuple], subset2_coords: List[tuple], names: List[str]) -> List[Waypoint]:
    waypoints = []
    id_counter = 1

    for coord in subset1_coords:
        waypoints.append(Waypoint(id=id_counter, lat=coord[0], lon=coord[1], subset=1,name = names[id_counter-1]))
        id_counter += 1

    for coord in subset2_coords:
        waypoints.append(Waypoint(id=id_counter, lat=coord[0], lon=coord[1], subset=2,name = names[id_counter-1]))
        id_counter += 1
    return waypoints
cars = [
    {
        "name": "Car 1",
        "consumption": 15,   # L/100km
        "tank_capacity": 70.0,
        'fuel_left':0.0,
        'routes':[],
        'used_fuelings':set()
    },
    {
        "name": "Car 2",
        "consumption": 23.0,
        "tank_capacity": 650.0,
        'fuel_left':200.0,
        'routes':[],
        'used_fuelings':set()
    }
]

def normalize_fuel(fuel_str):
    if 'дизель' in fuel_str.lower():
        return 'Diesel'
    elif 'бензин' in fuel_str.lower() or 'газ' in fuel_str.lower():
        return 'Gasoline'
    else:
        return 'Other'

def haversine(coord1, coord2):
    R = 6371.0  # km
    lat1, lon1 = map(radians, coord1)
    lat2, lon2 = map(radians, coord2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c

DISTANCE_COEFFICIENT = 1.3

def distance_between_waypoints(wp1: Waypoint, wp2: Waypoint) -> float:
    straight_distance = haversine((wp1.lat, wp1.lon), (wp2.lat, wp2.lon))
    adjusted_distance = straight_distance * DISTANCE_COEFFICIENT
    return adjusted_distance

def generate_random_routes(waypoints: List[Waypoint], n_routes: int = 100) -> List[RouteLeg]:
    subset1 = [wp for wp in waypoints if wp.subset == 1]
    subset2 = [wp for wp in waypoints if wp.subset == 2]
    
    routes = []
    for _ in range(n_routes):
        start = random.choice(subset1)
        end = random.choice(subset2)
        dist = distance_between_waypoints(start, end)
        routes.append(RouteLeg(start=start, end=end, distance_km=dist, fuel_used=0))  # fuel_used to be calculated later
    return routes

def simulate_routes_for_car(car: dict, fuel_groups: List[FuelingEventGroup], candidate_routes: List[RouteLeg]):
    car['routes'] = []
    
    consumption_per_km = car['consumption'] / 100
    
    for i in range(len(fuel_groups) - 1):
        fueling_start = fuel_groups[i]
        fueling_end = fuel_groups[i+1]
        
        # Add fuel from start fueling event, limit to tank capacity
        car['fuel_left'] = min(car['fuel_left'] + fueling_start.total_fuel_liters, car['tank_capacity'])
        
        # Filter candidate routes that fit into current fuel_left
        feasible_routes = []
        for leg in candidate_routes:
            fuel_needed = leg.distance_km * consumption_per_km
            if fuel_needed <= car['fuel_left']:
                feasible_routes.append((leg, fuel_needed))
        
        if not feasible_routes:
            print(f"No feasible routes found between fueling {fueling_start.group_id} and {fueling_end.group_id}")
            continue
        
        # Pick one route at random or you can pick best (longest, shortest, etc)
        selected_leg, fuel_used = random.choice(feasible_routes)
        
        # Create a Route object (single leg route for now)
        route = Route(
            legs=[selected_leg],
            total_distance_km=selected_leg.distance_km,
            total_fuel_used=fuel_used,
            start_time=fueling_start.datetime_end,
            end_time=fueling_end.datetime_start
        )
        
        # Append route and update fuel left
        car['routes'].append(route)
        car['fuel_left'] -= fuel_used
        if car['fuel_left'] < 0:
            car['fuel_left'] = 0
    
    return car['routes']


def extract_district_and_locality(address):
    if pd.isna(address):
        return None

    # Extract district (e.g. "Львівський р-н")
    district_match = re.search(r'\b[А-ЯҐЄІЇ][а-яґєії\-]*\s*р-н\b', address)
    district = district_match.group(0) if district_match else ''

    # Extract city/village as before
    locality_match = re.search(
    r'\b([мm]\.|[сc]\.)\s?[А-ЯҐЄІЇA-Z][^,\d]{1,}', address)

    if not locality_match:
        locality_match = re.search(
            r'\b(с/р|селище)\s?[А-ЯҐЄІЇA-Z][а-яґєіїa-zʼ’\'\-\s]{1,}', address)
    if not locality_match:
        locality_match = re.search(
            r'\b[А-ЯҐЄІЇ][а-яґєії\'’\-\s]{1,}', address)

    if locality_match:
        # Remove р-н from district if it exists
        if district:
            district = district.replace(' р-н', '').strip()
        locality = locality_match.group(0).strip().rstrip(', ')
        # Combine district + locality if district exists
        if district:
            district = district + " район"
            full_location = f"{district} {locality}"
        else:
            full_location = locality
        return full_location.strip()

    # If nothing found
    print(f"Could not extract locality from address: {address}")
    return None



def extract_station_info(azs_string):
    match = re.search(r"АЗС\s*(\d+)\s+(.*?)\s+([A-ZА-ЯЇІЄҐ\-]+)", azs_string)
    if match:
        return pd.Series({
            'Station №': int(match.group(1)),  # e.g., 4
            'City': match.group(2),            # e.g., Донецьк
            'Brand': match.group(3)            # e.g., ОККО-Лайт
        })
    return pd.Series({'Station №': None, 'City': None, 'Brand': None})

geolocator = Nominatim(user_agent="fuel_tickets_geocoder")

def normalize_brand(brand):
    if pd.isna(brand):
        return brand
    brand = brand.upper()
    if "ОККО" in brand:
        return "ОККО"
    # Add other normalization rules if needed
    return brand


def geocode_address(address):
#Take only the city or village name

    address = extract_district_and_locality(address)
    print(f"Geocoding address: {address}")
    try:
        location = geolocator.geocode(address,country_codes='ua')
        if location:
            print(f"Found coordinates for {address}: {location.latitude}, {location.longitude}")
            return location.latitude, location.longitude
        else:
            return None, None
    except Exception as e:
        return None, None

def group_by_time_window(df, time_window=1):
    df = df.sort_values(['АЗС', 'Дата']).reset_index(drop=True)
    df['time_diff'] = df.groupby('АЗС')['Дата'].diff()
    df['new_group'] = (df['time_diff'].isna()) | (df['time_diff'] > timedelta(hours=time_window))
    df['group_id'] = df.groupby('АЗС')['new_group'].cumsum()
    df['global_group_id'] = (df['АЗС'] + df['group_id'].astype(str)).astype('category').cat.codes
    return df


def can_reach(distance_km, fuel_left, consumption_l_per_100km):
    fuel_needed = distance_km * (consumption_l_per_100km / 100)
    return  fuel_left >= fuel_needed

def fuel_needed_for_distance(distance_km, consumption_l_per_100km):
    return distance_km * (consumption_l_per_100km / 100)
FUEL_DISTANCE_COEF = 1.3
def distance_with_coef(coord1, coord2):
    return haversine(coord1, coord2) * FUEL_DISTANCE_COEF

def find_closest_unused_feg(
    current_point: Tuple[float, float],
    fuel_left: float,
    consumption: float,
    tank_capacity: float,
    feg_list: List[FuelingEventGroup],
    used_feg_ids: set,
    min_datetime: pd.Timestamp,
    max_attempts: int = 500,
    max_distance_km: float = 0
) -> Optional[FuelingEventGroup]:

    # Filter initial pool of FEGs to those not used and after min_datetime
    candidate_pool = [
        feg for feg in feg_list
        if feg.group_id not in used_feg_ids
        and feg.datetime_start >= min_datetime
        and feg.total_fuel_liters <= tank_capacity - fuel_left  # Avoid overfilling
    ]

    if not candidate_pool:
        return None

    attempts = 0
    while attempts < max_attempts:
        feg = random.choice(candidate_pool)
        dist_to_feg = distance_with_coef(current_point, (feg.lat, feg.lon))
        fuel_needed = fuel_needed_for_distance(dist_to_feg, consumption)
        max_distance_km = fuel_left * 100/consumption
        if dist_to_feg <= max_distance_km and fuel_needed <= fuel_left:
            return feg

        attempts += 1
    return None

def plot_route_on_map(route: Route):
    if not route or not route.legs:
        print("Empty or invalid route")
        return None
    
    # Create map centered at start location
    start_leg = route.legs[0]
    start_lat, start_lon = start_leg.start.lat, start_leg.start.lon
    fmap = folium.Map(location=[start_lat, start_lon], zoom_start=7)
    
    # Colors for legs
    colors = ['blue', 'green', 'red', 'orange', 'purple', 'darkred', 'cadetblue', 'darkgreen']
    
    for i, leg in enumerate(route.legs):
        start = leg.start
        end = leg.end
        color = colors[i % len(colors)]
        
        # Mark start point if subset != 0 (real waypoint)
        if start.subset != 0:
            folium.Marker(
                location=[start.lat, start.lon],
                popup=f"Start: {start.name}",
                icon=folium.Icon(color='green', icon='play')
            ).add_to(fmap)
        
        # Mark end point
        if end.subset != 0:
            folium.Marker(
                location=[end.lat, end.lon],
                popup=f"End: {end.name}",
                icon=folium.Icon(color='red', icon='stop')
            ).add_to(fmap)
        else:
            # For FEG points (subset=0), show distinct marker
            folium.Marker(
                location=[end.lat, end.lon],
                popup=f"FEG: {end.name}",
                icon=folium.Icon(color='blue', icon='gas-pump', prefix='fa')  # Requires font-awesome
            ).add_to(fmap)
        
        # Draw line between start and end
        folium.PolyLine(
            locations=[(start.lat, start.lon), (end.lat, end.lon)],
            color=color,
            weight=5,
            opacity=0.8,
            popup=f"Distance: {leg.distance_km:.1f} km, Fuel used: {leg.fuel_used:.2f} L"
        ).add_to(fmap)
    
    return fmap

a = 1.5
b = 1
c = 2
d = -3


def find_next_feg_towards_destination(
    current_point: Tuple[float,float],
    fuel_left: float,
    consumption: float,
    tank_capacity: float,
    feg_list: List[FuelingEventGroup],
    used_feg_ids: set,
    last_feg_datetime: pd.Timestamp,
    destination_point: Tuple[float,float]
) -> Optional[FuelingEventGroup]:
    available_space = tank_capacity-fuel_left
    candidates = []
    # print(feg_list)
    for feg in feg_list:
        if feg.group_id in used_feg_ids:
            continue
        if feg.datetime_start < last_feg_datetime:
            # print(f"{feg.datetime_start}|{last_feg_datetime}")
            continue
        dist_to_feg = distance_with_coef(current_point, (feg.lat, feg.lon))
        if feg.total_fuel_liters > tank_capacity - fuel_left - dist_to_feg*(100/consumption):
            continue
        if not can_reach(dist_to_feg, fuel_left, consumption):
            continue
        dist_feg_to_dest = distance_with_coef((feg.lat, feg.lon), destination_point)

        Fuel_gap = abs(tank_capacity - (fuel_left + feg.total_fuel_liters))
        time_diff = (feg.datetime_start - last_feg_datetime).total_seconds()
        score = dist_feg_to_dest * a + dist_to_feg * b + Fuel_gap * c + time_diff*d
        candidates.append((score, feg))
    if not candidates:
        return None
    # Pick FEG minimizing distance to destination
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]

def build_route(
    start_waypoint: Waypoint,
    destination_waypoint: Waypoint,
    feg_list: List[FuelingEventGroup],
    used_feg_ids: set,  # pass global set here
    car: dict
) -> Optional[Route]:
    only_st = 1
    start_fuel_left = car['fuel_left']  # Save before any fuel is used
    fuel_left = car['fuel_left']
    tank_capacity = car['tank_capacity']
    consumption = car['consumption']
    route_legs = []
    temp_used_feg_ids = set()

    current_point = (start_waypoint.lat, start_waypoint.lon)
    current_time = pd.Timestamp.min  # earliest possible
    combined_used = lambda: used_feg_ids.union(temp_used_feg_ids)

    # Step 1: find starting FEG near start_waypoint
    start_feg = find_closest_unused_feg(current_point, fuel_left, consumption, tank_capacity,feg_list, combined_used(), current_time)
    if not start_feg:
        print("No starting fueling event group reachable from start waypoint.")
        return None

    # Add initial leg from start waypoint to start FEG
    dist_start = distance_with_coef(current_point, (start_feg.lat, start_feg.lon))
    fuel_used_start = fuel_needed_for_distance(dist_start, consumption)
    fuel_left -= fuel_used_start
    if fuel_left < 0:
        fuel_left = 0  # no negative fuel

    # Fuel added at start FEG
    fuel_added = min(start_feg.total_fuel_liters, tank_capacity - fuel_left)
    fuel_left += fuel_added
    temp_used_feg_ids.add(start_feg.group_id)

    route_legs.append(RouteLeg(
        start=start_waypoint,
        end=Waypoint(-start_feg.group_id, f"FEG {start_feg.group_id}", start_feg.lat, start_feg.lon, subset=0),
        distance_km=dist_start,
        fuel_used=fuel_used_start
    ))
    only_st = 0
    current_point = (start_feg.lat, start_feg.lon)
    current_time = start_feg.datetime_end

    last_feg_datetime = start_feg.datetime_end

    while True:
        # Check if can reach destination from current point with current fuel
        dist_to_dest = distance_with_coef(current_point, (destination_waypoint.lat, destination_waypoint.lon))
        if can_reach(dist_to_dest, fuel_left, consumption):
            # Add final leg to destination
            fuel_used = fuel_needed_for_distance(dist_to_dest, consumption)
            route_legs.append(RouteLeg(
                start=Waypoint(-1, "Last FEG or Start", current_point[0], current_point[1], subset=0),
                end=destination_waypoint,
                distance_km=dist_to_dest,
                fuel_used=fuel_used
            ))
            fuel_left -= fuel_used
            break

        # Otherwise find next FEG in chronological order towards destination
        next_feg = find_next_feg_towards_destination(
            current_point, fuel_left, consumption, tank_capacity, feg_list,  combined_used(), last_feg_datetime,
            (destination_waypoint.lat, destination_waypoint.lon)
        )
        if not next_feg:
            # Can't continue route
            # used_feg_ids.add(start_feg.group_id)
            return None

        # Add leg to next FEG
        dist_to_next = distance_with_coef(current_point, (next_feg.lat, next_feg.lon))
        fuel_used = fuel_needed_for_distance(dist_to_next, consumption)
        fuel_left -= fuel_used
        if fuel_left < 0:
            # Should not happen since we filtered candidates, but safe-guard
            print("Ran out of fuel unexpectedly.")
            return None

        fuel_added = min(next_feg.total_fuel_liters, tank_capacity - fuel_left)
        fuel_left += fuel_added
        temp_used_feg_ids.add(next_feg.group_id)

        route_legs.append(RouteLeg(
            start=Waypoint(-1, "Current FEG", current_point[0], current_point[1], subset=0),
            end=Waypoint(-next_feg.group_id, f"FEG {next_feg.group_id}", next_feg.lat, next_feg.lon, subset=0),
            distance_km=dist_to_next,
            fuel_used=fuel_used
        ))
        current_point = (next_feg.lat, next_feg.lon)
        current_time = next_feg.datetime_end
        last_feg_datetime = next_feg.datetime_end

    # Build Route object
    total_dist = sum(leg.distance_km for leg in route_legs)
    total_fuel_used = sum(leg.fuel_used for leg in route_legs)
    route = Route(
        legs=route_legs,
        total_distance_km=total_dist,
        total_fuel_used=total_fuel_used,
        start_time=route_legs[0].start.datetime_start if hasattr(route_legs[0].start, 'datetime_start') else None,
        end_time=current_time
    )
    route.fuel_at_start = start_fuel_left
    route.fuel_at_end = fuel_left
    used_feg_ids.update(temp_used_feg_ids)
    return route

def generate_and_plot_n_routes(
    start_waypoints: List[Waypoint], 
    end_waypoints: List[Waypoint], 
    feg_list: List[FuelingEventGroup], 
    car: dict, 
    n: int = 5
):
    """
    Generate and plot n routes on a Folium map.
    
    Parameters:
    - start_waypoints: list of Waypoints in subset 1 (start points)
    - end_waypoints: list of Waypoints in subset 2 (end points)
    - feg_list: list of fueling event groups
    - car: dictionary with car properties (tank_capacity, consumption, fuel_left)
    - n: number of routes to generate
    
    Returns:
    - folium.Map object with routes displayed
    """
    valid_routes = []

    global_used_feg_ids = set()

    colors = ['blue', 'green', 'red', 'orange', 'purple', 'darkred', 'cadetblue', 'darkgreen', 'pink', 'black']
    
    # Center map roughly at average of all start points
    avg_lat = sum(wp.lat for wp in start_waypoints) / len(start_waypoints)
    avg_lon = sum(wp.lon for wp in start_waypoints) / len(start_waypoints)
    fmap = folium.Map(location=[avg_lat, avg_lon], zoom_start=7)
    fmap_unused_fegs = folium.Map(location=[avg_lat, avg_lon], zoom_start=7)

    successful_routes =0 
    for i in range(n):
        # Choose random start and end waypoints
        start_wp = random.choice(start_waypoints)
        end_wp = random.choice(end_waypoints)
        
        # Make a copy of car dict to avoid mutating original fuel_left
        car_copy = car.copy()
        
        route = build_route(start_wp, end_wp, feg_list, global_used_feg_ids, car_copy)
        if not route:
            print(f"Route {i+1}: No route found.")
            continue
        successful_routes += 1
        valid_routes.append(route)
        color = colors[i % len(colors)]
        
        for leg in route.legs:
            start = leg.start
            end = leg.end
            
            # Markers
            if start.subset != 0:
                folium.CircleMarker(
                    location=[start.lat, start.lon],
                    radius=5,
                    color='green',
                    fill=True,
                    fill_opacity=0.7,
                    popup=f"Start: {start.name}"
                ).add_to(fmap)
            if end.subset != 0:
                folium.CircleMarker(
                    location=[end.lat, end.lon],
                    radius=5,
                    color='red',
                    fill=True,
                    fill_opacity=0.7,
                    popup=f"End: {end.name}"
                ).add_to(fmap)
            else:
                folium.CircleMarker(
                    location=[end.lat, end.lon],
                    radius=5,
                    color='blue',
                    fill=True,
                    fill_opacity=0.7,
                    popup=f"FEG: {end.name}"
                ).add_to(fmap)
            
            # Polyline for leg
            folium.PolyLine(
                locations=[(start.lat, start.lon), (end.lat, end.lon)],
                color=color,
                weight=5,
                opacity=0.7,
                popup=f"Distance: {leg.distance_km:.1f} km, Fuel used: {leg.fuel_used:.2f} L"
            ).add_to(fmap)
        
        print(f"Route {i+1} plotted.")
    print(f"Successfully found and plotted routes: {successful_routes}")
    total_fegs = len(feg_list)
    used_fegs = len(global_used_feg_ids)
    remaining_fegs = total_fegs - used_fegs
    print(f"FEGs remaining unused: {remaining_fegs}")
    unused_fegs = [feg for feg in feg_list if feg.group_id not in global_used_feg_ids]





    for feg in unused_fegs:
        if pd.isna(feg.lat) or pd.isna(feg.lon):
            continue

        folium.CircleMarker(
            location=[feg.lat, feg.lon],
            radius=6,
            color='gray',
            fill=True,
            fill_opacity=0.5,
            popup=f"Unused FEG {feg.group_id}, Fuel: {feg.total_fuel_liters:.1f}L, Date: {feg.datetime_start.date()}"
        ).add_to(fmap_unused_fegs)

    return fmap, fmap_unused_fegs,valid_routes

def get_used_feg_ids(routes: List[Route]) -> set:
    used_fegs = set()
    for route in routes:
        for leg in route.legs:
            # FEG waypoints have negative IDs
            if leg.end.id < 0:
                used_fegs.add(-leg.end.id)
    return used_fegs

def export_routes_to_tickets_excel(routes: List[Route], tickets_df: pd.DataFrame, output_path: str):
    export_rows = []

    for route in routes:
        route_start = route.legs[0].start
        route_end = route.legs[-1].end

        for leg in route.legs:
            # FEG waypoints have negative IDs
            if leg.end.id < 0 and leg.end.name.startswith("FEG"):
                group_id = -leg.end.id
                related_tickets = tickets_df[tickets_df['global_group_id'] == group_id]

                for _, ticket in related_tickets.iterrows():
                    export_rows.append({
                        "Дата": ticket["Дата"],
                        "Талон": ticket.get("Бланк-дозволу", ""),
                        "Авто": ticket.get("Авто", ""),
                        "Разом": ticket.get("Кількість (л.)", 0),
                        "Залишок Пального Виїзд": f"{route.fuel_at_start:.1f}",
                        "Залишок пального повернення": f"{route.fuel_at_end:.1f}",
                        "Пробіг": f"{route.total_distance_km:.2f}",
                        "Пробіг з вантажем": f"{route.total_distance_km:.2f}",
                        "Найменування вантажу": "",
                        "Вага вантажу, т": "",
                        "Звідки взяти вантаж": route_start.name,
                        "Куди доставити вантаж": route_end.name,
                    })

    df_export = pd.DataFrame(export_rows)

    # Ensure all expected columns exist
    desired_columns = [
        "Дата", "Талон", "Авто", "Разом", 
        "Залишок Пального Виїзд", "Залишок пального повернення", 
        "Пробіг", "Пробіг з вантажем", "Найменування вантажу", 
        "Вага вантажу, т", "Звідки взяти вантаж", "Куди доставити вантаж"
    ]
    for col in desired_columns:
        if col not in df_export.columns:
            df_export[col] = ""

    df_export = df_export[desired_columns]
    df_export.to_excel(output_path, index=False)
    print(f"Exported {len(df_export)} ticket rows to {output_path}")

def compare_route_origins(routes: List[Route], subset_1: List[Waypoint], subset_2: List[Waypoint]) -> bool:
    def is_same_location(wp1: Waypoint, wp2: Waypoint) -> bool:
        return wp1.lat == wp2.lat and wp1.lon == wp2.lon

    count_subset_1 = 0
    count_subset_2 = 0

    for route in routes:
        start = route.legs[0].start
        if any(is_same_location(start, wp) for wp in subset_1):
            count_subset_1 += 1
        elif any(is_same_location(start, wp) for wp in subset_2):
            count_subset_2 += 1

    print(f"Routes starting from subset_1: {count_subset_1}")
    print(f"Routes starting from subset_2: {count_subset_2}")

    return count_subset_1 , count_subset_2
cars_data = pd.read_excel('Реєстр маршрутних листів.xlsx')
fuel_data1 = pd.read_excel('Талони - Акт звірки по талонах.xlsx',skiprows=7,)
fuel_data2 = pd.read_excel('Талони - Акт звірки по талонах (1).xlsx',skiprows=7)
fuel_data1 = fuel_data1.iloc[0:363]
fuel_data1 = fuel_data1.loc[:, fuel_data1.columns.str.contains('Unnamed') == False]
fuel_data2 = fuel_data2.iloc[0:4272]
fuel_data2 = fuel_data2.loc[:, fuel_data2.columns.str.contains('Unnamed') == False]
fuel_data_full = pd.concat([fuel_data1, fuel_data2], ignore_index=True)
gas_stations = pd.read_excel('АЗК_актуальний перелік.xlsx')
fuel_data_full['Паливо'] = fuel_data_full['Паливо'].apply(normalize_fuel)
diesel_df = fuel_data_full[fuel_data_full['Паливо'] == 'Diesel']

station_info = diesel_df['АЗС'].apply(extract_station_info)
diesel_df = pd.concat([diesel_df, station_info], axis=1)

station_addresses = pd.read_excel("АЗК_актуальний перелік.xlsx")
station_addresses.rename(columns={
    '№АЗК': 'Station №',
    'Адреса АЗК': 'АЗС',
    'бренд': 'Brand'
}, inplace=True)
diesel_df['Brand'] = diesel_df['Brand'].apply(normalize_brand)
station_addresses['Brand'] = station_addresses['Brand'].apply(normalize_brand)
station_addresses = station_addresses.drop_duplicates(subset=['Station №', 'Brand'])


diesel_df['Дата'] = pd.to_datetime(diesel_df['Дата'], dayfirst=True)
diesel_df = diesel_df.sort_values('Дата')


diesel_df = diesel_df.dropna(subset=['Station №'])  # drop rows with missing Station №, if applicable
diesel_df['Station №'] = diesel_df['Station №'].astype(int)
station_addresses['Station №'] = station_addresses['Station №'].astype(int)
diesel_df['Brand'] = diesel_df['Brand'].astype(str).str.strip().str.upper()
station_addresses['Brand'] = station_addresses['Brand'].astype(str).str.strip().str.upper()
diesel_df['merge_key'] = diesel_df['Station №'].astype(str) + "_" + diesel_df['Brand']
station_addresses['merge_key'] = station_addresses['Station №'].astype(str) + "_" + station_addresses['Brand']

missing_keys = set(diesel_df['merge_key']) - set(station_addresses['merge_key'])
diesel_df = diesel_df[~diesel_df['merge_key'].isin(missing_keys)]

diesel_stations = set(diesel_df['Station №'])
address_stations = set(station_addresses['Station №'])




diesel_df = pd.merge(
    diesel_df,
    station_addresses[['Station №','Brand','АЗС']],
    on=['Station №','Brand'],
    how='left',
    suffixes=('','_master')  # so you know which AZS came from the master table
)

diesel_df['АЗС'] = diesel_df['АЗС_master']
diesel_df.drop(columns=['АЗС_master'], inplace=True)






coords_df = pd.read_excel("address_coords.xlsx")  # with columns ['АЗС', 'lat', 'lon']
# Count how many times each address appears

# Strip spaces, convert to lowercase for consistent merging
diesel_df['АЗС'] = diesel_df['АЗС'].astype(str).str.strip().str.lower()

coords_df['АЗС'] = coords_df['АЗС'].astype(str).str.strip().str.lower()
diesel_df = pd.merge(diesel_df, coords_df, on='АЗС', how='left')

diesel_df = diesel_df.sort_values( ['АЗС','Дата'])
diesel_df = group_by_time_window(diesel_df,1)
diesel_df = diesel_df.sort_values('Дата')

fuel_groups = create_fueling_event_groups(diesel_df)
print(len(fuel_groups))
subset_1_coords = [(49.80600892877601, 24.07102318622144),(50.78087521360943, 25.368772671681562),(49.83796092398475, 24.010047586247676)]
subset_2_coords = [(49.93232302877567, 36.382446922090175),(47.851622241390665, 35.257324138615346),(47.85561294515704, 35.16545905396282),(50.00830321550698, 36.244559471042834)]
waypoints = create_waypoints(subset_1_coords,subset_2_coords,["м. Львів вул. Пасічна 127","м. Луцькк вул. Кабишева 1","м. Львів вул. Шептицьких 16","м. Харків вул. Михайла Водяного 175","м. Запоріжжя, вул.Теплобудівна, 28","м. Харків, вул.Гаршина 3","м. Запоріжжя, вул. Курчатова, 1"])
# route = build_route(waypoints[0], waypoints[-1], fuel_groups, cars[1])
subset_1 = [wp for wp in waypoints if wp.subset == 1]
subset_2 = [wp for wp in waypoints if wp.subset == 2]
car = cars[1]  # or any car dict
valid_routes = []
map_with_routes,unused_map,valid_routes = generate_and_plot_n_routes(subset_1, subset_2, fuel_groups, car, n=5000)
map_with_routes.save("multiple_routes_map.html")
unused_map.save("Unused.html")
used_feg_ids = get_used_feg_ids(valid_routes)
print(f"Actual used FEGs{len(used_feg_ids)}")
used_ticket_df = diesel_df[diesel_df['global_group_id'].isin(used_feg_ids)]
print(f"Tickets found: {len(used_ticket_df)}")
print(f"Used FEGs in tickets: {used_ticket_df['global_group_id'].nunique()}")
# Check which group_ids weren't found in the main DataFrame
missing_fegs = used_feg_ids - set(diesel_df['global_group_id'].unique())
print(f"Missing FEGs in ticket data: {len(missing_fegs)}")
print(missing_fegs)

export_routes_to_tickets_excel(valid_routes, used_ticket_df, "exported_routes.xlsx")
print(compare_route_origins(valid_routes, subset_1, subset_2))