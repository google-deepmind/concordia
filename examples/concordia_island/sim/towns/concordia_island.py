# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Concordia Island: a fictional Pacific island of about 1000 residents.

Scales the original island setting up to the 1000-resident layout. Place ids
and display names of the original island (Town Square, Sunrise Cafe, Swell,
The Rooftop, the beach, lighthouse, fishing dock and marina, and the five
residential complexes) are kept so that older runs still resolve.

Geography: Harbour Town sits on the sheltered western harbour. North of it
the coast curves around a coral lagoon; the eastern windward coast takes the
trade winds and surf; the leeward hills rise behind the town; and the
lighthouse stands on the rocky southern point.
"""

from examples.concordia_island.sim import town_presets

_P = town_presets.Place
_A = town_presets.Amenity
_B = town_presets.Building

SPEC = town_presets.TownSpec(
    name='concordia_island_1000',
    display_name='Concordia Island',
    community_description=(
        'residents of Concordia Island, a small island community in the'
        ' Pacific'
    ),
    intro=(
        'Concordia Island is a small island in the Pacific Ocean,'
        ' home to roughly one thousand residents, almost all of them born and'
        ' raised on the island. Harbour Town, the only town, sits on the'
        ' sheltered western harbour, where a daily ferry links the island to'
        ' the mainland several hours away. Around it lie a coral lagoon to'
        ' the north, the surf-battered windward coast to the east, green'
        ' leeward hills inland, and an old lighthouse on the rocky southern'
        ' point. Everyone knows everyone, news travels fast, and life follows'
        ' the tides, the ferry timetable and the fishing season.'
    ),
    downtown_heading='HARBOUR TOWN',
    downtown=(
        _P(
            'town_square',
            'Town Square',
            'The central gathering place of Harbour Town, with a fountain,'
            ' benches under the banyan tree and the noticeboard where island'
            ' news is posted.',
        ),
        _P(
            'cafe',
            'Sunrise Cafe',
            'A cozy cafe on the square serving coffee, pastries and'
            ' banana bread. Fishermen at dawn, remote workers by mid-morning.',
        ),
        _P(
            'general_store',
            'General Store',
            'The island general store selling everyday necessities, hardware,'
            ' fishing tackle and whatever came in on the last ferry.',
        ),
        _P(
            'restaurant',
            'Oceanside Restaurant',
            'An upscale restaurant with ocean views over the harbour.'
            ' Anniversaries, birthdays and the catch of the day.',
        ),
        _P(
            'shopping_plaza',
            'Harbour Arcade',
            'A covered shopping strip along the harbour front with a'
            ' pharmacy, a hardware and dive shop, a hair salon, a bank'
            ' branch and the post office.',
        ),
        _P(
            'market',
            'Island Market',
            'An open-air market with fresh produce, tropical fruit, fish'
            ' and handicrafts. Busiest on Saturday mornings.',
        ),
        _P(
            'school',
            'Island School',
            "The island's only school, teaching children from kindergarten"
            ' through high school. Friday sports matches draw half the town.',
        ),
        _P(
            'library',
            'Island Library',
            'A quiet place for reading and study, with free WiFi, a'
            " children's corner and the island's historical archive.",
        ),
        _P(
            'medical_clinic',
            'Medical Clinic',
            "The island's healthcare facility: two doctors, nurses, a small"
            ' emergency room and a helipad for medevac to the mainland.',
        ),
        _P(
            'community_center',
            'Community Center',
            'A large hall for island meetings, dances, fundraisers and'
            ' youth programs. Where the island council holds town meetings.',
        ),
        _P(
            'city_hall',
            'Island Council Hall',
            'The seat of the elected island council: permits, harbour'
            ' fees, the registry office and the council chamber.',
        ),
        _P(
            'office_cafeteria',
            'Office Building Cafeteria',
            'A spacious cafeteria on the first floor of the harbour-front'
            ' office building, where workers from all floors eat, drink'
            ' coffee and socialize.',
        ),
        _P(
            'office_floor_tech',
            'Office Building - Floor 2 (Tech)',
            'The second floor of the office building: software developers,'
            ' IT support, systems administrators and the island telecom'
            ' crew.',
        ),
        _P(
            'office_floor_finance',
            'Office Building - Floor 3 (Finance & Legal)',
            'The third floor of the office building: accountants, financial'
            ' analysts, lawyers, the shipping agency and administrative'
            ' staff.',
        ),
        _P(
            'office_floor_creative',
            'Office Building - Floor 4 (Creative & Support)',
            'The fourth floor of the office building: designers, writers,'
            ' tourism marketing and customer support representatives.',
        ),
        _P(
            'church',
            'Island Church',
            'A small white chapel above the harbour for worship and'
            ' reflection. Sunday services, weddings and potluck suppers.',
        ),
        _P(
            'park',
            'Island Park',
            'A green space with trees, paths, a playground and picnic'
            ' areas between Harbour Town and the lagoon.',
        ),
        _P(
            'sunset_cafe',
            'Tidepool Cafe',
            'A small seaside cafe on the western shore with a deck over the'
            ' rocks, iced coffee, smoothies and the best sunset view on the'
            ' island. A favourite for first dates.',
        ),
        _P(
            'swell_bar',
            'Swell',
            'A hip beachside bar with string lights, local DJs on weekends,'
            " cheap beer, natural wine and a sandy floor. The island's most"
            ' popular hangout for young residents.',
        ),
        _P(
            'rooftop_lounge',
            'The Rooftop',
            'An upscale cocktail lounge on top of the office building with'
            ' panoramic ocean views, craft cocktails and dim ambient'
            ' lighting. Popular with professionals and for special'
            ' occasions.',
        ),
        _P(
            'lighthouse_hike',
            'Lighthouse Trail',
            'A cliff-top hiking trail from the edge of town out along the'
            ' southern point to the lighthouse, with lookouts over the reef'
            ' and whales passing in season.',
        ),
        _P(
            'lighthouse',
            'The Lighthouse',
            'An old lighthouse on the rocky southern peninsula, still'
            ' lit every night; the keeper gives tours on weekends.',
        ),
        _P(
            'beach',
            'The Beach',
            'The main beach just north of town: sandy shores, palm trees,'
            ' gentle waves, volleyball nets and a lifeguard tower.',
        ),
        _P(
            'fishing_dock',
            'Fishing Dock',
            'Where the fishing boats come and go each day and the morning'
            ' catch is unloaded, weighed and sold.',
        ),
        _P(
            'marina',
            'The Marina',
            'Where private boats, charter boats and the occasional visiting'
            ' yacht are docked.',
        ),
        _P(
            'ferry_terminal',
            'Ferry Terminal',
            'The harbour ferry terminal with a ticket office and waiting'
            ' room. The daily ferry to the mainland brings mail, supplies'
            ' and visitors.',
        ),
        _P(
            'sunset_apartments_common_room',
            'Sunset Apartments Common Room',
            'A shared lounge in the Sunset Apartments building with couches,'
            ' a TV, a small kitchen and a bulletin board. Popular with'
            ' residents before and after work.',
        ),
    ),
    neighborhoods=(
        ('harbourside', 'Harbourside'),
        ('coral_bay', 'Coral Bay'),
        ('lagoon_side', 'Lagoon Side'),
        ('palm_grove', 'Palm Grove'),
        ('windward', 'Windward'),
        ('reef_point', 'Reef Point'),
        ('saltmarsh', 'Saltmarsh'),
        ('leeward_hills', 'Leeward Hills'),
        ('banyan_heights', 'Banyan Heights'),
        ('lighthouse_point', 'Lighthouse Point'),
    ),
    amenities=(
        _A(
            'fish_stall',
            '{nbr} Fish Stall',
            'A roadside stall in {nbr} selling the morning catch on ice.',
        ),
        _A(
            'plate_lunch',
            '{nbr} Plate Lunch Shack',
            'A plate-lunch and poke shack in {nbr} with picnic tables out'
            ' front.',
        ),
        _A(
            'surf_shop',
            '{nbr} Surf Shop',
            'A small surf and snorkel shop in {nbr} that rents boards and'
            ' fixes dings.',
        ),
        _A(
            'chapel',
            '{nbr} Chapel',
            'A small neighbourhood chapel in {nbr} with a Sunday service and'
            ' a weekday youth group.',
        ),
        _A(
            'bus_stop',
            '{nbr} Bus Stop',
            'The island shuttle bus stop in {nbr}, with a tin-roofed shelter'
            ' and a bench.',
        ),
        _A(
            'dive_bar',
            '{nbr} Tavern',
            'A no-frills local bar in {nbr} with a dartboard, cold beer and'
            ' regulars at the counter.',
        ),
        _A(
            'laundromat',
            '{nbr} Laundromat',
            'A coin laundromat in {nbr} where neighbours chat while their'
            ' washing spins.',
        ),
        _A(
            'corner_store',
            '{nbr} Corner Store',
            'A family-run corner store in {nbr} with snacks, shave ice and'
            ' basic groceries.',
        ),
        _A(
            'barber',
            '{nbr} Salon & Barber',
            'A hair salon and barber shop in {nbr}, the best place on the'
            ' block for gossip.',
        ),
        _A(
            'daycare',
            '{nbr} Daycare',
            'A small daycare in {nbr} looking after young children while'
            ' their parents work.',
        ),
        _A(
            'beach_access',
            '{nbr} Beach Access',
            'The public path and little park leading down to the shore in'
            ' {nbr}, with a shower and a shady bench.',
        ),
        _A(
            'community_hall',
            '{nbr} Community Hall',
            'The neighbourhood hall in {nbr} for meetings, birthday parties'
            ' and Friday-night bingo.',
        ),
    ),
    buildings=(
        _B(
            'sunset_apartments',
            'Sunset Apartments',
            'A modest apartment complex near the harbour for working-class'
            ' residents',
            'lower_middle',
        ),
        _B(
            'coral_village',
            'Coral Village',
            'A comfortable townhouse community for middle-class families',
            'middle',
        ),
        _B(
            'palm_heights',
            'Palm Heights',
            'An upscale condominium with garden views in the hills',
            'upper_middle',
        ),
        _B(
            'ocean_view_estates',
            'Ocean View Estates',
            'Luxurious waterfront properties for wealthy residents',
            'upper',
        ),
        _B(
            'paradise_point',
            'Paradise Point Mansions',
            "Exclusive gated mansions on the point for the community's elite",
            'elite',
        ),
    ),
    tier_neighborhoods={
        'lower_middle': (
            'harbourside',
            'saltmarsh',
            'windward',
            'palm_grove',
            'lagoon_side',
        ),
        'middle': ('coral_bay', 'palm_grove', 'lagoon_side', 'windward'),
        'upper_middle': ('leeward_hills', 'banyan_heights', 'coral_bay'),
        'upper': ('reef_point', 'banyan_heights'),
        'elite': ('lighthouse_point',),
    },
    occupations={
        'lower_middle': (
            'cafe',
            'general_store',
            'restaurant',
            'shopping_plaza',
            'market',
            'medical_clinic',
            'community_center',
            'office_floor_creative',
        ),
        'middle': (
            'school',
            'library',
            'medical_clinic',
            'city_hall',
            'community_center',
            'shopping_plaza',
            'office_floor_tech',
            'office_floor_finance',
            'office_floor_creative',
        ),
        'upper_middle': (
            'office_floor_tech',
            'office_floor_finance',
            'office_floor_creative',
            'medical_clinic',
            'school',
            'city_hall',
        ),
        'upper': (
            'office_floor_finance',
            'office_floor_tech',
            'medical_clinic',
            'restaurant',
        ),
        'elite': ('office_floor_finance', 'office_floor_tech', 'city_hall'),
    },
    sources='',
)
