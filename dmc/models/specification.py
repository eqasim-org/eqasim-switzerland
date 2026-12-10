"""Active linear controls shared by the production utility backends."""

MODES = ("car", "pt", "bike", "walk", "car_passenger")
MODEL_VERSION = 2
DESTINATION_CITIES = ("zurich", "geneva", "basel", "lausanne", "luzern", "bern")

LINEAR_TERMS = {
    'car': [
        ('destination_work', 'destination_work'),
        ('destination_home', 'destination_home'),
        ('destination_education', 'destination_education'),
        ('destination_shopping', 'destination_shopping'),
        ('destination_leisure', 'destination_leisure'),
        ('destination_other', 'destination_other'),
        ('destination_urban', 'urban_destination'),
        ('destination_urbancore', 'urbancore_destination'),
        ('sex', 'sex'),
        ('ownership_ratio', 'car_ownership_ratio'),
        ('region_1', 'region_1'),
        ('region_2', 'region_2'),
        ('origin_home', 'origin_home'),
        *[(f"destination_{city}", f"destination_{city}") for city in DESTINATION_CITIES],
    ],
    'pt': [
        ('sex', 'sex'),
        ('destination_work', 'destination_work'),
        ('destination_home', 'destination_home'),
        ('destination_education', 'destination_education'),
        ('destination_shopping', 'destination_shopping'),
        ('destination_leisure', 'destination_leisure'),
        ('destination_other', 'destination_other'),
        ('destination_urban', 'urban_destination'),
        ('destination_urbancore', 'urbancore_destination'),
        ('region_1', 'region_1'),
        ('region_2', 'region_2'),
        ('origin_home', 'origin_home'),
        *[(f"destination_{city}", f"destination_{city}") for city in DESTINATION_CITIES],
    ],
    'bike': [
        ('sex', 'sex'),
        ('destination_work', 'destination_work'),
        ('destination_home', 'destination_home'),
        ('destination_education', 'destination_education'),
        ('destination_shopping', 'destination_shopping'),
        ('destination_leisure', 'destination_leisure'),
        ('destination_other', 'destination_other'),
        ('destination_urban', 'urban_destination'),
        ('destination_urbancore', 'urbancore_destination'),
        ('region_1', 'region_1'),
        ('region_2', 'region_2'),
        ('origin_home', 'origin_home'),
    ],
    'walk': [
        ('sex', 'sex'),
        ('destination_work', 'destination_work'),
        ('destination_home', 'destination_home'),
        ('destination_education', 'destination_education'),
        ('destination_shopping', 'destination_shopping'),
        ('destination_leisure', 'destination_leisure'),
        ('destination_other', 'destination_other'),
        ('destination_urban', 'urban_destination'),
        ('destination_urbancore', 'urbancore_destination'),
        ('region_1', 'region_1'),
        ('region_2', 'region_2'),
        ('origin_home', 'origin_home'),
    ],
    'car_passenger': [
        ('driving_permit', 'driving_license'),
        ('sex', 'sex'),
        ('destination_education', 'destination_education'),
        ('destination_shopping', 'destination_shopping'),
        ('destination_leisure', 'destination_leisure'),
        ('destination_other', 'destination_other'),
        ('destination_urban', 'urban_destination'),
        ('destination_urbancore', 'urbancore_destination'),
        ('region_1', 'region_1'),
        ('region_2', 'region_2'),
        ('ownership_ratio', 'car_ownership_ratio'),
        ('has_car', 'has_car'),
    ],
}


def linear_terms(mode):
    return LINEAR_TERMS[mode]
