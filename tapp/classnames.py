"""Class-name lists copied verbatim from the official Task-Adapter++ utils.py.

Keys must stay byte-identical to ``utils.hmdb_c`` / ``utils.smsm_c`` (corpus keys and
label ids depend on them). ``tests/test_classnames.py`` checks this against the vendored copy.
"""

hmdb_c = [
    'brush hair',
    'catch',
    'chew',
    'clap',
    'climb',
    'climb stairs',
    'dive',
    'draw sword',
    'dribble',
    'drink',
    'fall floor',
    'flic flac',
    'handstand',
    'hug',
    'jump',
    'kiss',
    'pullup',
    'punch',
    'push',
    'ride bike',
    'ride horse',
    'shake hands',
    'shoot bow',
    'situp',
    'stand',
    'sword',
    'sword exercise',
    'throw',
    'turn',
    'walk',
    'wave',
    'cartwheel',
    'eat',
    'golf',
    'hit',
    'laugh',
    'shoot ball',
    'shoot gun',
    'smile',
    'somersault',
    'swing baseball',
    'fencing',
    'kick',
    'kick ball',
    'pick',
    'pour',
    'pushup',
    'run',
    'sit',
    'smoke',
    'talk',
]

smsm_c = [
    'pouring something into something',
    'poking a stack of something without the stack collapsing',
    'pretending to poke something',
    'lifting up one end of something without letting it drop down',
    'moving part of something',
    'moving something and something away from each other',
    'removing something, revealing something behind',
    'plugging something into something',
    'tipping something with something in it over, so something in it falls out',
    'stacking number of something',
    "putting something onto a slanted surface but it doesn't glide down",
    'moving something across a surface until it falls down',
    'throwing something in the air and catching it',
    'putting something that cannot actually stand upright upright on the table, so it falls on its side',
    'holding something next to something',
    'pretending to put something underneath something',
    "poking something so lightly that it doesn't or almost doesn't move",
    'approaching something with your camera',
    'poking something so that it spins around',
    'pushing something so that it falls off the table',
    'spilling something next to something',
    'pretending or trying and failing to twist something',
    'pulling two ends of something so that it separates into two pieces',
    'lifting up one end of something, then letting it drop down',
    "tilting something with something on it slightly so it doesn't fall down",
    'spreading something onto something',
    'touching (without moving) part of something',
    'turning the camera left while filming something',
    'pushing something so that it slightly moves',
    'uncovering something',
    'moving something across a surface without it falling down',
    'putting something behind something',
    'attaching something to something',
    'pulling something onto something',
    'burying something in something',
    'putting number of something onto something',
    'letting something roll along a flat surface',
    'bending something until it breaks',
    'showing something behind something',
    'pretending to open something without actually opening it',
    'pretending to put something onto something',
    'moving away from something with your camera',
    'wiping something off of something',
    'pretending to spread air onto something',
    'holding something over something',
    'pretending or failing to wipe something off of something',
    'pretending to put something on a surface',
    'moving something and something so they collide with each other',
    'pretending to turn something upside down',
    'showing something to the camera',
    'dropping something onto something',
    "pushing something so that it almost falls off but doesn't",
    'piling something up',
    'taking one of many similar things on the table',
    'putting something in front of something',
    'laying something on the table on its side, not upright',
    'lifting a surface with something on it until it starts sliding down',
    'poking something so it slightly moves',
    'putting something into something',
    'pulling something from right to left',
    'showing that something is empty',
    'spilling something behind something',
    'letting something roll down a slanted surface',
    'holding something behind something',
    'lifting something up completely without letting it drop down',
    'pouring something into something until it overflows',
    'putting something, something and something on the table',
    'trying to bend something unbendable so nothing happens',
    'pouring something out of something',
    'throwing something onto a surface',
    'putting something onto something else that cannot support it so it falls down',
    'pretending to pour something out of something, but something is empty',
    'pulling something out of something',
    'holding something in front of something',
    'tilting something with something on it until it falls off',
    'moving something away from the camera',
    'twisting (wringing) something wet until water comes out',
    'poking a hole into something soft',
    'pretending to take something from somewhere',
    'putting something upright on the table',
    'poking a hole into some substance',
    'rolling something on a flat surface',
    'poking a stack of something so the stack collapses',
    'twisting something',
    'something falling like a feather or paper',
    'putting something on the edge of something so it is not supported and falls down',
    'pushing something off of something',
    'dropping something into something',
    'letting something roll up a slanted surface, so it rolls back down',
    'pushing something with something',
    'opening something',
    'putting something on a surface',
    'taking something out of something',
    'spinning something that quickly stops spinning',
    'unfolding something',
    'moving something towards the camera',
    'putting something next to something',
    'scooping something up with something',
    'squeezing something',
    'failing to put something into something because something does not fit',
]

CLASSNAMES = {"hmdb51": hmdb_c, "ssv2": smsm_c}

# dataset key -> official corpus file stem (corpus/classes_<stem>.yml)
OFFICIAL_CORPUS_STEM = {"hmdb51": "hmdb51", "ssv2": "somethingcmn"}

# split label ranges (inclusive), from the official HMDB51 lists and CMN smsm-100
SPLIT_LABELS = {
    "hmdb51": {"train": (0, 30), "val": (31, 40), "test": (41, 50)},
    "ssv2": {"train": (0, 63), "val": (64, 75), "test": (76, 99)},
}


def class_key(dataset: str, label: int) -> str:
    return CLASSNAMES[canonical_dataset(dataset)][label]


def canonical_dataset(name: str) -> str:
    n = name.lower()
    if n in ("ssv2", "ssv2_small", "somethingcmn", "smsm", "ssv2-small"):
        return "ssv2"
    if n in ("hmdb51", "hmdb"):
        return "hmdb51"
    raise ValueError(f"unknown dataset {name!r}")


def data_dirname(dataset: str) -> str:
    """Directory name under $PROJ/data (environment doc uses ssv2_small)."""
    return {"ssv2": "ssv2_small", "hmdb51": "hmdb51"}[canonical_dataset(dataset)]
