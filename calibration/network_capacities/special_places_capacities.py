from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class Segments:    
    street_name: str = None    
    maximum_capacity_veh_h_lane: Optional[float] = None
    osm_id: Optional[str] = None  
    maximum_speed_km_h: Optional[float] = None


CAPACITY_SEGMENTS = [
   Segments(street_name="Boulevard Helvétique", maximum_capacity_veh_h_lane=700.0),
   Segments(street_name="Boulevard du Pont-d'Arve", maximum_capacity_veh_h_lane=700.0),
   Segments(street_name="Route de Meyrin", maximum_capacity_veh_h_lane=700.0),
   Segments(street_name="Pont du Mont-Blanc", maximum_capacity_veh_h_lane=1000.0),
   Segments(street_name="Rue de la Servette", maximum_capacity_veh_h_lane=800.0),
   Segments(street_name="Quai Gustave-Ador", maximum_capacity_veh_h_lane=1000.0),
   Segments(street_name="Route de Malagnou", maximum_capacity_veh_h_lane=1100.0),
   Segments(street_name="Quai du Mont-Blanc", maximum_capacity_veh_h_lane=1000.0),
   Segments(street_name="Route Blanche", maximum_capacity_veh_h_lane=1250.0),
   Segments(street_name="Quai Charles-Page", maximum_capacity_veh_h_lane=300.0, maximum_speed_km_h=30.0),
   Segments(street_name="Quai Ernest-Ansermet", maximum_capacity_veh_h_lane=500.0, maximum_speed_km_h=30.0),
   Segments(street_name="Rue du Stand", maximum_capacity_veh_h_lane=500.0, maximum_speed_km_h=30.0),
   Segments(street_name="Rue du Mont-Blanc", maximum_capacity_veh_h_lane=1100.0, maximum_speed_km_h=30.0),
   Segments(street_name="Passage Cabriol", maximum_capacity_veh_h_lane=10.0, maximum_speed_km_h=5.0),
   Segments(street_name="Rue de Saint-Jean", maximum_capacity_veh_h_lane=400.0, maximum_speed_km_h=30.0),
   Segments(street_name="Route de Veyrier", maximum_capacity_veh_h_lane=550.0),
   Segments(osm_id="5196943", maximum_capacity_veh_h_lane=1200),
   Segments(osm_id="346933058", maximum_capacity_veh_h_lane=500),
   Segments(osm_id="35278450", maximum_capacity_veh_h_lane=400, maximum_speed_km_h=30.0),
   Segments(osm_id="306853594", maximum_capacity_veh_h_lane=400, maximum_speed_km_h=30.0),
   Segments(osm_id="345328474", maximum_capacity_veh_h_lane=400, maximum_speed_km_h=30.0),
]