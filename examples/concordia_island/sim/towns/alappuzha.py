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

"""Alappuzha (Alleppey), Kerala: a 1000-resident canal-town preset.

Modelled on the real town of Alappuzha. Landmarks and neighborhoods use real
names (municipal ward names, temples, churches, the lighthouse, the beach,
the Nehru Trophy finishing point). Businesses whose real names were not
verified use generic descriptive names instead of invented proper nouns.
"""

from examples.concordia_island.sim import town_presets

Place = town_presets.Place
Amenity = town_presets.Amenity
Building = town_presets.Building

_DOWNTOWN = (
    # === Workplace-compatible places (persona work_place ids) ===
    Place(
        id='cafe',
        display_name='Mullakkal Coffee House',
        description=(
            'A busy coffee house on Mullakkal Street serving filter coffee,'
            ' parotta and egg roast. Clerks, students and retirees read the'
            ' morning papers here.'
        ),
    ),
    Place(
        id='general_store',
        display_name='Mullakkal Street Supermarket',
        description=(
            'A family-run supermarket and provision store near Mullakkal'
            ' Junction selling rice, coconut oil, spices and household goods.'
        ),
    ),
    Place(
        id='restaurant',
        display_name='Canal-Side Seafood Restaurant',
        description=(
            'A popular restaurant beside the town canal serving karimeen'
            ' fry, fish curry meals on banana leaf and appam with stew.'
            ' Family dinners and date nights.'
        ),
    ),
    Place(
        id='shopping_plaza',
        display_name='Mullakkal Street Shops',
        description=(
            'The main commercial street of Alappuzha: jewellers, textile'
            ' and sari shops, coir handicrafts, spice sellers and mobile'
            ' phone stores.'
        ),
    ),
    Place(
        id='market',
        display_name='Alappuzha Town Market',
        description=(
            'The town fish and vegetable market near the canals. Morning'
            ' catch from the coast, Kuttanad vegetables and loud bargaining.'
        ),
    ),
    Place(
        id='school',
        display_name='Leo XIII Higher Secondary School',
        description=(
            'A long-established higher secondary school near Convent Square,'
            ' run under the Catholic Diocese of Alleppey.'
        ),
    ),
    Place(
        id='library',
        display_name='Municipal Public Library',
        description=(
            'The town public library and reading room. Newspapers in'
            ' Malayalam and English, PSC exam study groups and book talks.'
        ),
    ),
    Place(
        id='medical_clinic',
        display_name='Government General Hospital, Alappuzha',
        description=(
            'The government general hospital in the town centre. Busy'
            ' outpatient wing, casualty and specialist clinics.'
        ),
    ),
    Place(
        id='community_center',
        display_name='T.V. Thomas Municipal Town Hall',
        description=(
            'The municipal town hall used for public meetings, cultural'
            ' programmes, weddings, exhibitions and community organizing.'
        ),
    ),
    Place(
        id='city_hall',
        display_name='Alappuzha Municipal Office',
        description=(
            'The offices of the Alappuzha Municipality: councillors,'
            ' certificates, building permits and ward welfare schemes.'
        ),
    ),
    Place(
        id='office_cafeteria',
        display_name='IT Park Canteen',
        description=(
            'The shared canteen of the town IT park. Workers from all wings'
            ' eat meals and drink chai here.'
        ),
    ),
    Place(
        id='office_floor_tech',
        display_name='Town IT Park - Tech Wing',
        description=(
            'The tech wing of the town IT park. Software developers, IT'
            ' support staff and data analysts, many working for Kochi and'
            ' Gulf clients.'
        ),
    ),
    Place(
        id='office_floor_finance',
        display_name='Town IT Park - Finance Wing',
        description=(
            'The finance wing of the town IT park. Accountants, bank back'
            ' office staff, insurance agents and remittance advisors.'
        ),
    ),
    Place(
        id='office_floor_creative',
        display_name='Town IT Park - Creative Wing',
        description=(
            'The creative wing of the town IT park. Tourism marketing,'
            ' design and video teams promoting houseboats and resorts.'
        ),
    ),
    # === Required non-workplace places ===
    Place(
        id='town_square',
        display_name='Mullakkal Junction',
        description=(
            'The heart of the town near the Mullakkal temple, with shops,'
            ' autorickshaw stands, festival lights and crowds in the evening.'
        ),
    ),
    Place(
        id='sunset_cafe',
        display_name='Beach Road Tea Stall',
        description=(
            'A tea stall on Beach Road where people watch the sun set over'
            ' the Arabian Sea with chai, pazhampori and peanuts.'
        ),
    ),
    Place(
        id='swell_bar',
        display_name='Canal-Side Toddy Shop',
        description=(
            'A traditional kallu shaap by the canal serving palm toddy with'
            ' spicy fish curry and tapioca. Loud, cheap and friendly.'
        ),
    ),
    Place(
        id='rooftop_lounge',
        display_name='Beach Road Hotel Rooftop',
        description=(
            'The rooftop restaurant and bar of a hotel on Beach Road, with'
            ' sea breezes, live music on weekends and views of the lighthouse.'
        ),
    ),
    Place(
        id='lighthouse_hike',
        display_name='Alappuzha Lighthouse',
        description=(
            'The historic 1862 lighthouse near the beach. Visitors climb the'
            ' spiral staircase for views of the sea, the town and the'
            ' backwaters.'
        ),
    ),
    Place(
        id='church',
        display_name='Our Lady of Mount Carmel Cathedral',
        description=(
            'The Latin Catholic cathedral of the Diocese of Alleppey near'
            ' Convent Square. Sunday Mass, feasts and parish gatherings.'
        ),
    ),
    Place(
        id='park',
        display_name='Vijaya Beach Park',
        description=(
            'A family park beside Alappuzha Beach with rides, lawns and'
            ' snack stalls. Busy on evenings and holidays.'
        ),
    ),
    Place(
        id='sunset_apartments_common_room',
        display_name='Canal Row Flats Common Room',
        description=(
            'The shared common room of the Canal Row Flats, with plastic'
            ' chairs, a TV and a carrom board. Residents gather here.'
        ),
    ),
    # === Other landmarks ===
    Place(
        id='alappuzha_beach',
        display_name='Alappuzha Beach and Pier',
        description=(
            'The long sandy beach on the Arabian Sea with the ruins of the'
            ' 19th-century pier. Evening walks and fishing boats.'
        ),
    ),
    Place(
        id='finishing_point_jetty',
        display_name='Finishing Point Boat Jetty',
        description=(
            'The jetty on Punnamada Lake where the Nehru Trophy Boat Race'
            ' ends and where houseboats and shikaras start backwater trips.'
        ),
    ),
    Place(
        id='rajarajeswari_temple',
        display_name='Mullakkal Rajarajeswari Temple',
        description=(
            'The revered Devi temple in the town centre. Daily worship and'
            ' the lamp-lit Mullakkal Chirappu festival in December.'
        ),
    ),
    Place(
        id='maqam_masjid',
        display_name='Maqam Juma Masjid',
        description=(
            'One of the oldest mosques in the town, near the commercial'
            ' canal. Friday prayers and community meals during Ramadan.'
        ),
    ),
)

_NEIGHBORHOODS = (
    ('thumpoly', 'Thumpoly'),
    ('kommady', 'Kommady'),
    ('punnamada', 'Punnamada'),
    ('kalarcode', 'Kalarcode'),
    ('pazhaveedu', 'Pazhaveedu'),
    ('mullakkal', 'Mullakkal'),
    ('thathampally', 'Thathampally'),
    ('kidangamparambu', 'Kidangamparambu'),
    ('sanathanapuram', 'Sanathanapuram'),
    ('eravukad', 'Eravukad'),
)

_AMENITIES = (
    Amenity(
        suffix='tea_shop',
        display_template='{nbr} Tea Shop',
        description_template=(
            'A roadside chaya kada in {nbr} with tea, snacks and political'
            ' gossip on the bench outside.'
        ),
    ),
    Amenity(
        suffix='temple',
        display_template='{nbr} Bhagavathy Temple',
        description_template=(
            'A small neighborhood temple in {nbr} with evening lamps and an'
            ' annual festival.'
        ),
    ),
    Amenity(
        suffix='mosque',
        display_template='{nbr} Juma Masjid',
        description_template=(
            'The neighborhood mosque in {nbr}, with Friday prayers and a'
            ' madrasa for children.'
        ),
    ),
    Amenity(
        suffix='church',
        display_template='{nbr} Parish Church',
        description_template=(
            'A parish church in {nbr} with Sunday Mass and a youth group.'
        ),
    ),
    Amenity(
        suffix='toddy_shop',
        display_template='{nbr} Toddy Shop',
        description_template=(
            'A licensed toddy shop in {nbr} serving palm toddy and spicy'
            ' fish fry.'
        ),
    ),
    Amenity(
        suffix='ration_shop',
        display_template='{nbr} Ration Shop',
        description_template=(
            'The public distribution ration shop in {nbr} selling'
            ' subsidised rice, wheat and kerosene.'
        ),
    ),
    Amenity(
        suffix='bus_stop',
        display_template='{nbr} Bus Stop',
        description_template=(
            'A private and KSRTC bus stop in {nbr} connecting to the town'
            ' centre.'
        ),
    ),
    Amenity(
        suffix='kudumbashree',
        display_template='{nbr} Kudumbashree Unit',
        description_template=(
            "The Kudumbashree women's self-help group in {nbr}: weekly"
            ' thrift meetings, a small canteen and micro-enterprises.'
        ),
    ),
    Amenity(
        suffix='reading_room',
        display_template='{nbr} Vayanasala',
        description_template=(
            'A volunteer-run reading room and library in {nbr} with'
            ' newspapers, a carrom board and arts club evenings.'
        ),
    ),
    Amenity(
        suffix='ayurveda_clinic',
        display_template='{nbr} Ayurveda Clinic',
        description_template=(
            'A small Ayurvedic clinic and pharmacy in {nbr} offering'
            ' consultations and oil massage.'
        ),
    ),
    Amenity(
        suffix='barber',
        display_template='{nbr} Barber Shop',
        description_template=(
            'A barber shop in {nbr} with a radio, film posters and men'
            ' waiting their turn.'
        ),
    ),
    Amenity(
        suffix='canal_ghat',
        display_template='{nbr} Canal Ghat',
        description_template=(
            'Stone steps down to the canal in {nbr} where people wash,'
            ' fish, chat and catch country boats.'
        ),
    ),
)

_BUILDINGS = (
    Building(
        id='canal_row_flats',
        display_name='Canal Row Flats',
        description=(
            'Rows of small rented flats and line houses along the canals,'
            ' home to fish workers, coir workers, shop staff and drivers'
        ),
        tier='lower_middle',
    ),
    Building(
        id='thottam_colony',
        display_name='Thottam Colony',
        description=(
            'A housing colony of modest tiled-roof houses with small'
            ' coconut gardens, home to teachers, clerks and nurses'
        ),
        tier='middle',
    ),
    Building(
        id='paddy_view_villas',
        display_name='Paddy View Villas',
        description=(
            'Two-storey villas overlooking paddy fields, many built with'
            ' Gulf remittances, home to engineers, doctors and officers'
        ),
        tier='upper_middle',
    ),
    Building(
        id='backwater_estates',
        display_name='Backwater Estates',
        description=(
            'Spacious houses with private jetties on the backwaters, home to'
            ' houseboat owners, senior professionals and business families'
        ),
        tier='upper',
    ),
    Building(
        id='coconut_grove',
        display_name='Coconut Grove',
        description=(
            'Old tharavad mansions and gated bungalows in large coconut'
            ' groves, home to coir exporters, landowners and resort owners'
        ),
        tier='elite',
    ),
)

_TIER_NEIGHBORHOODS = {
    'lower_middle': ('kalarcode', 'eravukad', 'kidangamparambu', 'thumpoly'),
    'middle': ('pazhaveedu', 'thathampally', 'sanathanapuram', 'thumpoly'),
    'upper_middle': ('kommady', 'mullakkal', 'sanathanapuram'),
    'upper': ('punnamada', 'mullakkal'),
    'elite': ('punnamada', 'kommady'),
}

_OCCUPATIONS = {
    'lower_middle': (
        'cafe',
        'general_store',
        'restaurant',
        'shopping_plaza',
        'market',
        'school',
    ),
    'middle': (
        'school',
        'office_floor_tech',
        'office_floor_finance',
        'office_floor_creative',
        'library',
        'medical_clinic',
        'community_center',
        'restaurant',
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
        'office_floor_tech',
        'office_floor_finance',
        'medical_clinic',
        'city_hall',
    ),
    'elite': (
        'office_floor_finance',
        'office_floor_tech',
        'medical_clinic',
        'city_hall',
    ),
}

_INTRO = (
    'The simulation takes place in a community of about 1000 residents in'
    ' Alappuzha (Alleppey), a canal town on the Arabian Sea coast of Kerala,'
    ' India, known for its backwaters, houseboats, coir industry and the'
    ' Nehru Trophy Boat Race. Daily life mixes fishing and coir work, small'
    ' shops, government jobs, tourism and a growing number of IT and remote'
    ' workers, with many families supported by relatives in the Gulf.'
    ' Residents speak Malayalam and many speak English. The town centre'
    ' around Mullakkal and the beach is shared by everyone, while each'
    ' neighborhood has its own tea shop, places of worship and canal ghat.'
)

_SOURCES = (
    'Ward names: Alappuzha Municipality ward list (Kerala LSGD,'
    ' https://lsgkerala.gov.in), wards 1 Thumpoly, 2 Kommady, 6 Punnamada,'
    ' 10 Kalarcode, 12 Pazhaveedu, 14 Mullakkal, 16 Thathampally,'
    ' 23 Kidangamparambu, 29 Sanathanapuram, 30 Eravukad. Landmarks:'
    ' https://en.wikipedia.org/wiki/Alappuzha,'
    ' https://en.wikipedia.org/wiki/Alappuzha_Lighthouse,'
    ' https://en.wikipedia.org/wiki/Mullakkal_Temple,'
    ' https://en.wikipedia.org/wiki/Nehru_Trophy_Boat_Race,'
    ' https://www.keralatourism.org/destination/alappuzha-beach/,'
    ' https://alappuzha.nic.in (beach, pier, Vijaya Beach Park),'
    ' https://en.wikipedia.org/wiki/Roman_Catholic_Diocese_of_Alleppey'
    ' (Mount Carmel Cathedral, Leo XIII HSS),'
    ' https://www.dtpcalappuzha.com (Maqam Juma Masjid, heritage project),'
    ' https://www.onmanorama.com (T.V. Thomas Municipal Town Hall).'
    ' Businesses without verified names use generic descriptive names.'
)

SPEC = town_presets.TownSpec(
    name='kerala_1000',
    display_name='Alappuzha, Kerala',
    community_description=(
        'residents of Alappuzha, a canal town in Kerala, India'
    ),
    intro=_INTRO,
    downtown_heading='TOWN CENTRE',
    downtown=_DOWNTOWN,
    neighborhoods=_NEIGHBORHOODS,
    amenities=_AMENITIES,
    buildings=_BUILDINGS,
    tier_neighborhoods=_TIER_NEIGHBORHOODS,
    occupations=_OCCUPATIONS,
    sources=_SOURCES,
)
