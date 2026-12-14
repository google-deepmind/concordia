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

"""Surulere, Lagos: a 1000-resident town preset ('lagos_1000').

Modelled on the real Surulere Local Government Area on the Lagos Mainland,
Nigeria. Landmarks, neighbourhoods and streets are real (see `sources`);
businesses whose exact names could not be verified are given generic local
descriptive names instead of invented proper nouns. The five residential
complexes are composites named after real Surulere streets.
"""

from examples.concordia_island.sim import town_presets

_P = town_presets.Place
_A = town_presets.Amenity
_B = town_presets.Building

_DOWNTOWN = (
    # === Shared public spaces ===
    _P(
        'town_square',
        'Ojuelegba Junction',
        'The famous Ojuelegba interchange under the flyover, where Surulere'
        ' meets Yaba and Mushin. Danfo conductors shout destinations, hawkers'
        ' weave through traffic, and everyone eventually passes through.',
    ),
    _P(
        'park',
        'National Stadium Grounds',
        'The open grounds around the National Stadium on the Masha axis.'
        ' Joggers, five-a-side football, aerobics groups and families on'
        ' weekend evenings.',
    ),
    _P(
        'lighthouse_hike',
        'Stadium-to-Iganmu Evening Walk',
        'A popular walking route from the National Stadium along Western'
        ' Avenue towards the National Theatre at Iganmu, best at dusk when'
        ' the heat breaks.',
    ),
    _P(
        'teslim_balogun_stadium',
        'Teslim Balogun Stadium',
        'The 24,000-seat football stadium beside the National Stadium. Local'
        ' league matches, school sports days and the occasional Super Eagles'
        ' fixture.',
    ),
    _P(
        'national_theatre',
        'National Theatre, Iganmu',
        'The landmark national arts theatre at Iganmu. Plays, concerts, film'
        ' premieres and cultural festivals.',
    ),
    # === Workplace-compatible locations ===
    _P(
        'cafe',
        'Bode Thomas Street Café',
        'A small coffee-and-small-chops café on Bode Thomas Street. Young'
        ' professionals with laptops and a generator that keeps the WiFi on.',
    ),
    _P(
        'general_store',
        'Adelabu Street Supermarket',
        'A busy neighbourhood supermarket on Adelabu Street selling'
        ' provisions, toiletries, drinks and household goods.',
    ),
    _P(
        'restaurant',
        'Adeniran Ogunsanya Buka & Grill',
        'A popular restaurant on Adeniran Ogunsanya Street serving amala,'
        ' jollof rice, pepper soup and grilled fish. Family lunches and date'
        ' nights.',
    ),
    _P(
        'shopping_plaza',
        'Adeniran Ogunsanya Shopping Mall',
        'The multi-level mall on Adeniran Ogunsanya Street, locally called'
        ' Leisure Mall: a supermarket, cinema, boutiques, salons and'
        ' fast-food outlets.',
    ),
    _P(
        'market',
        'Aguda Market',
        'A bustling open market in Aguda for foodstuff, fresh vegetables,'
        ' meat, fish and provisions. Traders know their regular customers by'
        ' name.',
    ),
    _P(
        'lawanson_market',
        'Lawanson Market',
        'A busy market on the Lawanson corridor selling fresh food alongside'
        ' used appliances and tools.',
    ),
    _P(
        'school',
        'Birch Freeman High School',
        'A long-established public secondary school in Surulere. Teachers,'
        ' students in uniform, and PTA meetings.',
    ),
    _P(
        'library',
        'Surulere Public Library',
        'The local public library and reading room. Students preparing for'
        ' WAEC and JAMB exams fill the tables most afternoons.',
    ),
    _P(
        'medical_clinic',
        'Randle General Hospital',
        'The state general hospital on Randle Avenue. Outpatient clinics,'
        ' maternity ward and a crowded waiting area.',
    ),
    _P(
        'community_center',
        'Surulere Community Hall',
        'A community hall used for residents\' association meetings, owambe'
        ' parties, youth programmes and town-hall gatherings.',
    ),
    _P(
        'city_hall',
        'Surulere Local Government Secretariat',
        'The local government secretariat on James Robertson Road. Permits,'
        ' levies, sanitation and council business.',
    ),
    _P(
        'office_cafeteria',
        'Office Block Canteen',
        'The shared canteen of the office block off Bode Thomas Street.'
        ' Workers from every floor eat rice and stew and argue about'
        ' football here.',
    ),
    _P(
        'office_floor_tech',
        'Office Block - Tech Floor',
        'The tech floor of an office block off Bode Thomas Street. Software'
        ' developers, fintech support staff and IT technicians.',
    ),
    _P(
        'office_floor_finance',
        'Office Block - Finance Floor',
        'The finance floor of the office block. Accountants, bank relationship'
        ' officers and insurance agents.',
    ),
    _P(
        'office_floor_creative',
        'Office Block - Creative Floor',
        'The creative floor of the office block. Nollywood production staff,'
        ' music promoters, designers and marketers.',
    ),
    # === Social venues ===
    _P(
        'sunset_cafe',
        'Adelabu Suya Spot',
        'An evening suya and chapman spot on Adelabu Street. Smoky grills,'
        ' plastic chairs and couples sharing a wrap of suya.',
    ),
    _P(
        'swell_bar',
        'Ogunlana Drive Beer Parlour',
        'A neighbourhood beer parlour off Ogunlana Drive. Cold Star and'
        ' Gulder, pepper soup, and loud debates over Premier League'
        ' matches.',
    ),
    _P(
        'rooftop_lounge',
        'Ogunlana Drive Rooftop Lounge',
        'A rooftop lounge on Ogunlana Drive with Afrobeats, cocktails, shisha'
        ' and a view over the Surulere rooftops.',
    ),
    _P(
        'church',
        'Our Lady of Fatima Catholic Church, Aguda',
        'A large Catholic parish in Aguda. Sunday Masses, choir practice,'
        ' weddings and harvest thanksgiving.',
    ),
    _P(
        'ansar_ud_deen_mosque',
        'Ansar-Ud-Deen Central Mosque',
        'The Ansar-Ud-Deen central mosque on Ajao Road. Jumat prayers on'
        ' Fridays and Ramadan gatherings.',
    ),
    _P(
        'sunset_apartments_common_room',
        'Eko Flats Courtyard',
        'The shared courtyard of Eko Flats, the face-me-I-face-you tenement'
        ' compound. Neighbours cook, wash clothes, charge phones and gossip'
        ' here.',
    ),
)

_NEIGHBORHOODS = (
    ('aguda', 'Aguda'),
    ('ijesha', 'Ijeshatedo'),
    ('ojuelegba', 'Ojuelegba'),
    ('itire', 'Itire'),
    ('lawanson', 'Lawanson'),
    ('iponri', 'Iponri'),
    ('coker', 'Coker'),
    ('ikate', 'Ikate'),
    ('shitta', 'Shitta'),
    ('masha', 'Masha'),
)

_AMENITIES = (
    _A(
        'mama_put',
        '{nbr} Mama Put',
        'A roadside food stall in {nbr} serving rice, beans, dodo and stew'
        ' to workers and students.',
    ),
    _A(
        'beer_parlour',
        '{nbr} Beer Parlour',
        'A small beer parlour in {nbr} with plastic chairs, cold drinks and'
        ' a TV for football.',
    ),
    _A(
        'mosque',
        '{nbr} Mosque',
        'A neighbourhood mosque in {nbr}; the call to prayer carries over the'
        ' rooftops.',
    ),
    _A(
        'church',
        '{nbr} Pentecostal Church',
        'A neighbourhood Pentecostal church in {nbr} with Sunday services and'
        ' midweek vigils.',
    ),
    _A(
        'barbing_salon',
        '{nbr} Barbing & Hair Salon',
        'A barbing salon and hair-plaiting shop in {nbr}. A place to hear the'
        ' local news.',
    ),
    _A(
        'provision_shop',
        '{nbr} Provision Shop',
        'A corner provision shop in {nbr} selling bread, sachet water,'
        ' detergent and recharge cards.',
    ),
    _A(
        'bus_stop',
        '{nbr} Danfo Bus Stop',
        'The danfo bus stop in {nbr}, with conductors calling routes to'
        ' Ojuelegba, Yaba and CMS.',
    ),
    _A(
        'okada_park',
        '{nbr} Okada & Keke Park',
        'A motorcycle and tricycle taxi rank in {nbr} for short trips through'
        ' the inner streets.',
    ),
    _A(
        'chemist',
        '{nbr} Chemist',
        'A patent medicine store in {nbr} where residents buy drugs and get'
        ' quick health advice.',
    ),
    _A(
        'viewing_centre',
        '{nbr} Viewing Centre',
        'A football viewing centre in {nbr} showing European matches on a big'
        ' screen for a small fee.',
    ),
    _A(
        'nursery_school',
        '{nbr} Nursery & Primary School',
        'A small private nursery and primary school in {nbr}.',
    ),
    _A(
        'community_hall',
        '{nbr} Compound Hall',
        'A shared hall in {nbr} used by the landlords\' and residents\''
        ' association, parties and meetings.',
    ),
)

_BUILDINGS = (
    _B(
        'eko_flats',
        'Eko Flats',
        'Crowded face-me-I-face-you tenement compounds of single rooms with'
        ' shared kitchens and bathrooms',
        'lower_middle',
    ),
    _B(
        'surulere_courts',
        'Surulere Courts',
        'Blocks of modest two- and three-bedroom flats around shared'
        ' compounds',
        'middle',
    ),
    _B(
        'adelabu_terraces',
        'Adelabu Terraces',
        'Newer serviced apartment blocks and terraces off Adelabu Street with'
        ' backup generators and gated parking',
        'upper_middle',
    ),
    _B(
        'ogunlana_residences',
        'Ogunlana Residences',
        'Spacious gated duplexes and apartments around Ogunlana Drive',
        'upper',
    ),
    _B(
        'bode_thomas_villas',
        'Bode Thomas Villas',
        'A handful of large detached homes with high walls, security guards'
        ' and inverters off Bode Thomas Street',
        'elite',
    ),
)

_TIER_NEIGHBORHOODS = {
    'lower_middle': (
        'ojuelegba',
        'ijesha',
        'coker',
        'iponri',
        'itire',
        'lawanson',
    ),
    'middle': ('aguda', 'ikate', 'itire', 'lawanson', 'shitta'),
    'upper_middle': ('shitta', 'masha', 'ikate'),
    'upper': ('masha', 'aguda'),
    'elite': ('masha',),
}

_OCCUPATIONS = {
    'lower_middle': (
        'market',
        'general_store',
        'restaurant',
        'cafe',
        'shopping_plaza',
        'school',
        'community_center',
        'medical_clinic',
    ),
    'middle': (
        'school',
        'medical_clinic',
        'library',
        'city_hall',
        'shopping_plaza',
        'office_floor_creative',
        'restaurant',
        'market',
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
        'office_floor_creative',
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

SPEC = town_presets.TownSpec(
    name='lagos_1000',
    display_name='Surulere, Lagos',
    community_description=(
        'residents of Surulere, a busy district of Lagos, Nigeria'
    ),
    intro=(
        'Surulere is a dense, lively district on the Lagos Mainland in'
        ' Nigeria, between Yaba, Mushin and Ebute-Metta. This community of'
        ' about 1000 residents lives among its tenement compounds, flats and'
        ' gated streets. It is the home of the National Stadium and Teslim'
        ' Balogun Stadium, Nollywood and Afrobeats, and the famous Ojuelegba'
        ' junction. Life runs on danfo buses, okadas, markets and'
        ' generators; Yoruba, Igbo, Pidgin and English are all spoken on'
        ' the street. Commerce centres on Adeniran Ogunsanya Street, Bode'
        ' Thomas Street, Adelabu Street and Ogunlana Drive.'
    ),
    downtown_heading='CENTRAL SURULERE',
    downtown=_DOWNTOWN,
    neighborhoods=_NEIGHBORHOODS,
    amenities=_AMENITIES,
    buildings=_BUILDINGS,
    tier_neighborhoods=_TIER_NEIGHBORHOODS,
    occupations=_OCCUPATIONS,
    sources=(
        'Neighbourhoods (Aguda, Itire, Lawanson, Ojuelegba, Iponri, Coker,'
        ' Ikate, Shitta), streets (Adeniran Ogunsanya, Adelabu, Ogunlana'
        ' Drive, Western Avenue, Bode Thomas), Birch Freeman High School,'
        ' Ansar-Ud-Deen, National Arts Theatre and Randle General Hospital:'
        ' https://en.wikipedia.org/wiki/Surulere ;'
        ' https://en.wikipedia.org/wiki/Ojuelegba ;'
        ' https://en.wikipedia.org/wiki/Teslim_Balogun_Stadium ;'
        ' https://en.wikipedia.org/wiki/National_Stadium,_Lagos ;'
        ' https://en.wikipedia.org/wiki/National_Theatre,_Lagos ;'
        ' https://en.wikipedia.org/wiki/Randle_General_Hospital ;'
        ' https://en.wikipedia.org/wiki/Ansar-Ud-Deen_Society_of_Nigeria ;'
        ' Our Lady of Fatima Catholic Church, Aguda: https://olfaguda.org ;'
        ' Ijeshatedo, Masha, Ikate, Shitta neighbourhoods; Aguda and Lawanson'
        ' markets; Adeniran Ogunsanya Shopping Mall (97/99 Adeniran'
        ' Ogunsanya St); Surulere LG Secretariat (James Robertson Road):'
        ' web search via property listings (propertypro.ng,'
        ' nigeriapropertycentre.com, renthousesurulere.com) and'
        ' lagosarchdiocese.org, checked 2026-10. Cafe, supermarket,'
        ' restaurant, office block, beer parlour, lounge, suya spot,'
        ' community hall and residential complexes are generic or composite'
        ' names, not specific businesses.'
    ),
)
