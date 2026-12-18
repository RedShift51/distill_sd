"""Generates prompts.json (60 fixed prompts, one fixed seed per prompt). Run once; the committed prompts.json is the source of truth.

Faces: single person, face clearly visible, varied age / gender / lighting / pose. Non-faces: no people at all.
Seed of prompt i (0-based over the whole list) is SEED_BASE + i.
"""
import json
from pathlib import Path

SEED_BASE = 1000

# (age, gender, lighting, pose, text)
FACES = [
    ("child",   "girl",  "natural daylight", "frontal",        "close-up portrait photo of a 7 year old girl with freckles and braided hair, smiling, soft natural daylight, shallow depth of field"),
    ("child",   "boy",   "overcast",         "three-quarter",  "portrait photo of a 9 year old boy with short dark hair and a school uniform, three-quarter view, overcast light, 85mm lens"),
    ("teen",    "girl",  "neon",             "frontal",        "portrait photo of a 16 year old girl with dyed pink hair, lit by neon signs at night, looking at the camera"),
    ("teen",    "boy",   "golden hour",      "profile",        "side profile portrait photo of a 17 year old boy with curly hair, golden hour sunlight, bokeh background"),
    ("young",   "woman", "studio",           "frontal",        "studio headshot of a 24 year old woman with light brown skin and long black hair, softbox lighting, neutral grey backdrop"),
    ("young",   "man",   "studio",           "frontal",        "studio headshot of a 26 year old man with light stubble, short hair, even beauty lighting, white backdrop"),
    ("young",   "woman", "window light",     "three-quarter",  "portrait photo of a 28 year old woman with red wavy hair and green eyes by a window, soft window light, three-quarter view"),
    ("young",   "man",   "harsh midday sun", "frontal",        "portrait photo of a 22 year old man squinting in harsh midday sun, strong shadows under the eyes, sunglasses pushed up on his head"),
    ("young",   "woman", "golden hour",      "looking down",   "portrait photo of a 25 year old woman looking down with closed eyes, golden hour backlight, hair glowing"),
    ("young",   "man",   "low key",          "three-quarter",  "dramatic low-key portrait photo of a 30 year old man with dark skin and a short beard, single light from the left"),
    ("adult",   "woman", "overcast",         "frontal",        "portrait photo of a 35 year old woman wearing a hijab, calm expression, soft overcast light"),
    ("adult",   "man",   "studio",           "tilted head",    "studio portrait photo of a 38 year old man with glasses and a tilted head, thoughtful smile, grey seamless background"),
    ("adult",   "woman", "indoor warm",      "three-quarter",  "portrait photo of a 42 year old woman with short silver-streaked hair in a cozy cafe, warm indoor lighting"),
    ("adult",   "man",   "blue hour",        "profile",        "side profile portrait photo of a 40 year old man with a shaved head, blue hour city lights, cinematic"),
    ("adult",   "woman", "ring light",       "frontal",        "close-up portrait photo of a 33 year old woman with East Asian features and straight black bangs, ring light reflection in the eyes"),
    ("adult",   "man",   "rim light",        "three-quarter",  "portrait photo of a 45 year old man with a thick moustache and a flat cap, rim light from behind, dusty workshop"),
    ("middle",  "woman", "studio",           "frontal",        "studio headshot of a 52 year old woman with curly grey hair and laugh lines, soft light, pastel backdrop"),
    ("middle",  "man",   "window light",     "looking down",   "portrait photo of a 55 year old man with a receding hairline reading a book, looking down, soft window light"),
    ("middle",  "woman", "harsh flash",      "frontal",        "on-camera flash photo of a 48 year old woman with dark skin and large earrings laughing, party, slight motion"),
    ("middle",  "man",   "overcast",         "three-quarter",  "portrait photo of a 50 year old fisherman with a weathered face and a white beard, wearing a yellow raincoat, overcast sea light"),
    ("senior",  "woman", "window light",     "frontal",        "portrait photo of a 72 year old woman with deep wrinkles, white hair in a bun and kind eyes, soft window light"),
    ("senior",  "man",   "golden hour",      "three-quarter",  "portrait photo of a 78 year old man with a wrinkled face, bald head and round glasses, golden hour sunlight, smiling"),
    ("senior",  "woman", "studio",           "profile",        "side profile studio portrait photo of an 80 year old woman with silver hair and a pearl necklace, dark background"),
    ("senior",  "man",   "low key",          "frontal",        "dramatic low-key portrait photo of an 85 year old man with a long white beard and deep-set eyes, candle light"),
    ("senior",  "woman", "overcast",         "tilted head",    "portrait photo of a 68 year old woman with a headscarf and a warm smile, head tilted, overcast outdoor light, market in the background"),
    ("young",   "man",   "backlit",          "frontal",        "backlit portrait photo of a 27 year old man with long hair and a beard, sun flare behind his head, looking at the camera"),
    ("young",   "woman", "neon",             "profile",        "side profile portrait photo of a 23 year old woman with freckles and a nose ring, teal and magenta neon light, rainy street"),
    ("adult",   "man",   "studio",           "frontal",        "passport style photo of a 36 year old man with olive skin, neutral expression, flat even lighting, plain light background"),
    ("adult",   "woman", "outdoor shade",    "three-quarter",  "portrait photo of a 31 year old woman with a South Asian look, a small bindi and long dark hair, open shade, soft light, blurred garden"),
    ("teen",    "girl",  "indoor warm",      "looking down",   "portrait photo of a 14 year old girl with braces and glasses looking down at a book, warm lamp light, library"),
]

# (kind, text)
NOFACES = [
    ("landscape",    "wide landscape photo of snow-capped mountains reflected in a still alpine lake at sunrise, mist over the water"),
    ("landscape",    "photo of a desert with sand dunes and long shadows at golden hour, ripples in the sand, clear sky"),
    ("landscape",    "photo of a misty pine forest in the early morning, sunbeams between the trunks, moss on the ground"),
    ("landscape",    "photo of a rocky coastline with crashing waves and a lighthouse under a stormy sky"),
    ("landscape",    "photo of a terraced green rice field in the rain, low clouds hugging the hills"),
    ("landscape",    "aerial photo of a winding river through an autumn forest, red and yellow leaves"),
    ("landscape",    "photo of a field of lavender in Provence at sunset, a stone farmhouse in the distance"),
    ("landscape",    "photo of a frozen waterfall in a canyon in winter, blue ice, snow on the cliffs"),
    ("landscape",    "long exposure night photo of the Milky Way above a lone tree on a hill"),
    ("landscape",    "photo of a tropical beach with turquoise water, white sand and palm trees, no people"),
    ("object",       "product photo of a ceramic coffee cup with steam on a wooden table, morning light, shallow depth of field"),
    ("object",       "macro photo of a mechanical watch movement with gears and ruby jewels, studio lighting"),
    ("object",       "still life photo of a bowl of fresh oranges and lemons on a linen cloth, window light"),
    ("object",       "photo of a vintage red bicycle leaning against a blue wall, sunny day"),
    ("object",       "product photo of a pair of white leather sneakers on a pastel background, soft shadow"),
    ("object",       "photo of an old brass telescope on a desk next to a globe and a stack of books, warm light"),
    ("object",       "macro photo of a dewdrop on a spider web at dawn, bokeh background"),
    ("object",       "studio photo of a glass perfume bottle with golden liquid, reflections, black background"),
    ("object",       "photo of a steaming bowl of ramen with soft egg, nori and scallions on a dark table"),
    ("object",       "photo of a vintage typewriter with a sheet of paper, on a wooden desk, dramatic side light"),
    ("architecture", "photo of a modern glass skyscraper seen from below against a blue sky, strong perspective lines"),
    ("architecture", "photo of a narrow cobblestone street in an old European town, colorful houses, empty, early morning"),
    ("architecture", "interior photo of a gothic cathedral nave with stained glass windows and light beams"),
    ("architecture", "photo of a minimalist concrete house with large windows in a green forest, overcast light"),
    ("architecture", "photo of a traditional Japanese wooden temple with a red gate and maple trees in autumn"),
    ("architecture", "photo of a futuristic curved white building reflected in a pond at dusk, long exposure"),
    ("architecture", "interior photo of a cozy library with floor to ceiling bookshelves, a spiral staircase and a leather armchair, warm lamps"),
    ("architecture", "photo of an old stone bridge over a river in a medieval village, soft morning fog"),
    ("architecture", "aerial photo of a symmetric neighborhood of white houses with terracotta roofs on a Mediterranean hillside"),
    ("architecture", "photo of an empty subway station with tiled walls and a train arriving, motion blur, cool light"),
]


def build() -> list:
    items = []
    for i, (age, gender, light, pose, text) in enumerate(FACES):
        items.append({"id": f"f{i+1:02d}", "group": "face", "prompt": text,
                      "tags": {"age": age, "gender": gender, "lighting": light, "pose": pose}})
    for i, (kind, text) in enumerate(NOFACES):
        items.append({"id": f"n{i+1:02d}", "group": "noface", "prompt": text, "tags": {"kind": kind}})
    for i, it in enumerate(items):
        it["seed"] = SEED_BASE + i
    return items


if __name__ == "__main__":
    items = build()
    assert len(items) == 60 and sum(i["group"] == "face" for i in items) == 30
    assert len({i["id"] for i in items}) == 60 and len({i["seed"] for i in items}) == 60
    out = Path(__file__).with_name("prompts.json")
    out.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(items)} prompts)")
