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
        'fuel_left':50.0,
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
    current_point: Tuple[float,float],
    fuel_left: float,
    consumption: float,
    tank_capacity: float,
    feg_list: List[FuelingEventGroup],
    used_feg_ids: set,
    min_datetime: pd.Timestamp
) -> Optional[FuelingEventGroup]:
    candidates = []
    for feg in feg_list:
        if feg.datetime_start < min_datetime:
            continue
        if feg.total_fuel_liters > tank_capacity - fuel_left:
            continue
        if feg.group_id in used_feg_ids:
            continue
        dist_to_feg = distance_with_coef(current_point, (feg.lat, feg.lon))
        candidates.append((dist_to_feg,feg))
    candidates.sort(key=lambda x:x[0])
    return candidates[0][1]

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
    print(f"Used FEG IDs: {used_feg_ids}")

    # print(feg_list)
    for feg in feg_list:
        if feg.group_id in used_feg_ids:
            continue
        if feg.datetime_start < last_feg_datetime:
            print("d")
            continue
        dist_to_feg = distance_with_coef(current_point, (feg.lat, feg.lon))
        if feg.total_fuel_liters > tank_capacity - fuel_left - dist_to_feg*(100/consumption):
            print("f")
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
    print("candidates chosen")
    return candidates[0][1]

def build_route(
    start_waypoint: Waypoint,
    destination_waypoint: Waypoint,
    feg_list: List[FuelingEventGroup],
    car: dict
) -> Optional[Route]:

    fuel_left = car['fuel_left']
    tank_capacity = car['tank_capacity']
    consumption = car['consumption']

    used_feg_ids = set()
    route_legs = []

    current_point = (start_waypoint.lat, start_waypoint.lon)
    current_time = pd.Timestamp.min  # earliest possible

    # Step 1: find starting FEG near start_waypoint
    start_feg = find_closest_unused_feg(current_point, fuel_left, consumption, tank_capacity,feg_list, used_feg_ids, current_time)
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
    used_feg_ids.add(start_feg.group_id)

    route_legs.append(RouteLeg(
        start=start_waypoint,
        end=Waypoint(-start_feg.group_id, f"FEG {start_feg.group_id}", start_feg.lat, start_feg.lon, subset=0),
        distance_km=dist_start,
        fuel_used=fuel_used_start
    ))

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
            current_point, fuel_left, consumption, tank_capacity, feg_list, used_feg_ids, last_feg_datetime,
            (destination_waypoint.lat, destination_waypoint.lon)
        )
        if not next_feg:
            # Can't continue route
            print("No further fueling event group reachable, terminating route.")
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
        used_feg_ids.add(next_feg.group_id)

        route_legs.append(RouteLeg(
            start=Waypoint(-1, "Current FEG", current_point[0], current_point[1], subset=0),
            end=Waypoint(-next_feg.group_id, f"FEG {next_feg.group_id}", next_feg.lat, next_feg.lon, subset=0),
            distance_km=dist_to_next,
            fuel_used=fuel_used
        ))
        print(dist_to_next)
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
    return route
